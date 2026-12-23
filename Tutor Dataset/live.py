"""Optional, explicitly paid OpenAI client. Importing this module makes no requests.

Each sample has a stable local key. A SQLite transaction reserves its maximum
estimated cost *before* sending. A crash or ambiguous failure leaves that key
reserved; repeating the command cannot silently buy another copy of the sample.
Use the same ledger directory across all stages of a pilot.
"""

import hashlib
import http.client
import json
import os
import re
import sqlite3
from contextlib import closing, contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path


# Short-context Standard prices, in microdollars/token (USD per million).
# Charge every input token at the higher 12h cache-write price, even on hits.
# Review these assumptions before a live run. This is a local estimate, not
# an account-wide billing limit. https://developers.openai.com/api/docs/pricing
RATES = {"gpt-6.2-sol": (5, 10), "gpt-6.2-astra": (20, 40)}
MICRO = 1_000_000


class BudgetExceeded(RuntimeError):
    """The next request cannot fit in this pilot's remaining budget."""


def _encode(data):
    try:
        return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        raise RuntimeError("Expected JSON-compatible UTF-8 data.") from None


def _prepare(model, stage, instructions, payload, schema, max_output_tokens):
    if not isinstance(model, str) or model not in RATES:
        raise RuntimeError("Unknown model or price. Check live.RATES before requesting.")
    if type(max_output_tokens) is not int or not 16 <= max_output_tokens <= 128_000:
        raise RuntimeError("Invalid maximum output token count.")
    if (not isinstance(stage, str) or not stage or not isinstance(instructions, str)
            or not instructions or not isinstance(payload, dict)):
        raise RuntimeError("A stage, instructions and JSON payload are required.")
    fields = schema.get("properties") if isinstance(schema, dict) else None
    if (not isinstance(fields, dict) or not fields or schema.get("type") != "object"
            or schema.get("additionalProperties") is not False
            or not isinstance(schema.get("required"), list)
            or len(schema["required"]) != len(fields)
            or any(name not in schema["required"] for name in fields)
            or any(not isinstance(rule, dict) or rule.get("type") not in ("string", "boolean")
                   for rule in fields.values())):
        raise RuntimeError("Expected a strict object schema with required string or boolean fields.")
    # Only problem-facing inputs go over the wire. Stage and sample key stay local.
    body = _encode({
        "model": model, "store": False, "service_tier": "default",
        "instructions": instructions, "input": _encode(payload).decode("utf-8"),
        "max_output_tokens": max_output_tokens,
        "text": {"format": {"type": "json_schema", "name": "structured_reply",
                            "strict": True, "schema": schema}},
    })
    # Count every serialized UTF-8 byte as a token and allow extra protocol
    # overhead. Restrict the full request to the short-context pricing regime.
    input_bound = len(body) + 2048
    if input_bound + max_output_tokens > 272_000:
        raise RuntimeError("Request too large for the configured short-context rates.")
    price_in, price_out = RATES[model]
    return body, input_bound * price_in + max_output_tokens * price_out


def estimate_usd(*, model: str, stage: str, instructions: str, payload: dict,
                 schema: dict, max_output_tokens: int) -> float:
    """Dry-run reservation in USD. Does not need credentials or open a ledger."""
    _, reserve = _prepare(model, stage, instructions, payload, schema, max_output_tokens)
    return reserve / MICRO


def _post(body, api_key):
    # http.client neither follows redirects nor retries a failed POST.
    with closing(http.client.HTTPSConnection("api.openai.com", timeout=180)) as conn:
        conn.request("POST", "/v1/responses", body=body,
                     headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            # Neither server error bodies nor request headers belong in logs.
            raise RuntimeError(f"OpenAI HTTP {response.status}. Reservation retained.")
        return json.loads(response.read())


def _parse(reply, model, schema, output_limit):
    if (reply.get("status") != "completed" or reply.get("error")
            or reply.get("service_tier") != "default"
            or not re.fullmatch(re.escape(model) + r"(-\d{4}-\d\d-\d\d)?", reply.get("model", ""))):
        raise RuntimeError("Unexpected response status, model or tier. Reservation retained.")
    usage = reply["usage"]
    n_in, n_out = usage["input_tokens"], usage["output_tokens"]
    if (type(n_in) is not int or type(n_out) is not int
            or not 0 < n_in <= 272_000 or not 0 < n_out <= output_limit):
        raise RuntimeError("Invalid token usage. Reservation retained.")
    # output_tokens already includes reasoning tokens.
    price_in, price_out = RATES[model]
    amount = n_in * price_in + n_out * price_out
    parts = [part for item in reply["output"] if item["type"] == "message"
             for part in item["content"]]
    if len(parts) != 1 or parts[0]["type"] != "output_text":
        raise RuntimeError("Missing or refused structured output. Reservation retained.")
    return _validated_result(parts[0]["text"], schema), amount


def _validated_result(raw, schema):
    try:
        result = json.loads(raw)
    except (TypeError, ValueError):
        raise RuntimeError("Invalid JSON output. Reservation retained.") from None
    fields = schema["properties"]
    if not isinstance(result, dict) or result.keys() != fields.keys():
        raise RuntimeError("Incorrect response fields. Reservation retained.")
    for name, rule in fields.items():
        expected = str if rule["type"] == "string" else bool
        if type(result[name]) is not expected or ("enum" in rule and result[name] not in rule["enum"]):
            raise RuntimeError("Incorrect response type or value. Reservation retained.")
    return result


class LiveClient:
    """Serialize budget checks and share cached responses across restarts."""

    @staticmethod
    def preflight(*, budget_usd: str, allow_paid: bool):
        if allow_paid is not True:
            raise RuntimeError("Live generation requires explicit payment authorization.")
        try:
            cap = Decimal(str(budget_usd))
            if not cap.is_finite() or not 0 < cap <= 1_000_000 or cap.as_tuple().exponent < -6:
                raise ValueError
            limit = int(cap * MICRO)
        except (InvalidOperation, ValueError):
            raise RuntimeError("Set a positive USD cap with at most six decimal places.") from None
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            raise RuntimeError("Set OPENAI_API_KEY locally before enabling paid calls.")
        return limit

    def __init__(self, directory: Path, *, budget_usd: str, allow_paid: bool):
        self.limit = self.preflight(budget_usd=budget_usd, allow_paid=allow_paid)
        self._key = os.environ["OPENAI_API_KEY"].strip()
        self.path = Path(directory) / "ledger.sqlite3"
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError:
            raise RuntimeError("Cannot create the spending ledger directory.") from None
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS calls (
                sample TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                estimate INTEGER NOT NULL CHECK(estimate > 0),
                charge INTEGER NOT NULL CHECK(charge > 0), result BLOB
            )""")

    @contextmanager
    def _transaction(self):
        try:
            with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        except sqlite3.Error:
            raise RuntimeError("Cannot read or commit the spending ledger. Preserve it for review.") from None

    @property
    def spent_usd(self) -> float:
        """Conservative charges plus pending reservations for the whole directory."""
        with self._transaction() as db:
            return db.execute("SELECT COALESCE(SUM(charge), 0) FROM calls").fetchone()[0] / MICRO

    def __call__(self, *, key: str, model: str, stage: str, instructions: str,
                 payload: dict, schema: dict, max_output_tokens: int) -> dict:
        if not isinstance(key, str) or not key.strip():
            raise RuntimeError("Supply a stable key for this specific sample.")
        body, reserve = _prepare(model, stage, instructions, payload, schema, max_output_tokens)
        sample = hashlib.sha256(key.encode()).hexdigest()
        fingerprint = hashlib.sha256(_encode(stage) + body).hexdigest()
        with self._transaction() as db:
            old = db.execute("SELECT fingerprint, result FROM calls WHERE sample=?", (sample,)).fetchone()
            if old:
                if old[0] != fingerprint:
                    raise RuntimeError("This key was already used for a different request.")
                if old[1] is None:
                    raise RuntimeError("Request pending or uncertain. Reservation retained, no automatic retry.")
                return _validated_result(old[1], schema)
            spent, overrun = db.execute(
                "SELECT COALESCE(SUM(charge), 0), MAX(charge > estimate) FROM calls"
            ).fetchone()
            if overrun:
                raise BudgetExceeded("Previous usage exceeded the estimate. Check prices before continuing.")
            if spent + reserve > self.limit:
                raise BudgetExceeded(f"Need ${reserve/MICRO:.6f} against ${spent/MICRO:.6f} "
                                     f"already charged or reserved. Cap ${self.limit/MICRO:.6f}.")
            db.execute("INSERT INTO calls VALUES (?, ?, ?, ?, NULL)",
                       (sample, fingerprint, reserve, reserve))
        # Commit first, so another process cannot spend the same money.
        try:
            reply = _post(body, self._key)
            result, charge = _parse(reply, model, schema, max_output_tokens)
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError):
            raise RuntimeError("Connection or response failure. Reservation retained, no automatic retry.") from None
        with self._transaction() as db:
            db.execute("UPDATE calls SET charge=?, result=? WHERE sample=?",
                       (charge, _encode(result) if charge <= reserve else None, sample))
        if charge > reserve:
            raise BudgetExceeded("Usage exceeded the estimate. Recorded the higher amount. Review pricing.")
        return result
