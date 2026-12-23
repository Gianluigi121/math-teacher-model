"""Estimate a request offline with estimate_usd() or send it with LiveClient.

Each paid request has a key in the run's SQLite ledger. Reserve the estimate
before sending, then save the reply and charge. If the request is interrupted,
the reservation stays in place to prevent accidental repeat purchases.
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


# Each (input, output) rate is in microdollars per token. Use the higher
# cache-write price for every input, even on cache hits. Check these local
# estimates before a paid run at https://developers.openai.com/api/docs/pricing
RATES = {"gpt-6.2-sol": (5, 10), "gpt-6.2-astra": (20, 40)}
MICRO = 1_000_000
SHORT_CONTEXT_LIMIT = 272_000


class BudgetExceeded(RuntimeError):
    """The next request cannot fit in this pilot's remaining budget."""


def estimate_usd(*, model: str, stage: str, instructions: str, payload: dict,
                 schema: dict, max_output_tokens: int) -> float:
    """Calculate the reservation without credentials, network access or a ledger."""
    _, estimate = _prepare(model, stage, instructions, payload, schema, max_output_tokens)
    return estimate / MICRO


def _cost_microdollars(model, input_tokens, output_tokens):
    """Use the same rates for the initial estimate and the reported token counts."""
    input_rate, output_rate = RATES[model]
    return input_tokens * input_rate + output_tokens * output_rate


def _encode(data):
    try:
        return json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False,
                          separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError):
        raise RuntimeError("Expected JSON-compatible UTF-8 data.") from None


def _valid_schema(schema):
    """Require a fixed set of fields, each a string or a boolean."""
    if not isinstance(schema, dict) or schema.get("type") != "object":
        return False
    if schema.get("additionalProperties") is not False:
        return False

    fields = schema.get("properties")
    required = schema.get("required")
    if not isinstance(fields, dict) or not fields:
        return False
    if not isinstance(required, list) or len(required) != len(fields):
        return False
    for name, rule in fields.items():
        if name not in required or not isinstance(rule, dict):
            return False
        if rule.get("type") not in ("string", "boolean"):
            return False
    return True


def _prepare(model, stage, instructions, payload, schema, max_output_tokens):
    """Build the request body and estimate its cost in microdollars."""
    if not isinstance(model, str) or model not in RATES:
        raise RuntimeError("Unknown model or price. Check live.RATES before requesting.")
    if type(max_output_tokens) is not int or not 16 <= max_output_tokens <= 128_000:
        raise RuntimeError("Invalid maximum output token count.")
    if (not isinstance(stage, str) or not stage
            or not isinstance(instructions, str) or not instructions
            or not isinstance(payload, dict)):
        raise RuntimeError("A stage, instructions and JSON payload are required.")
    if not _valid_schema(schema):
        raise RuntimeError("Expected a strict object schema with required string or boolean fields.")

    # Stage and sample key stay local.
    output_format = {
        "type": "json_schema",
        "name": "structured_reply",
        "strict": True,
        "schema": schema,
    }
    body = _encode({
        "model": model,
        "store": False,
        "service_tier": "default",
        "instructions": instructions,
        "input": _encode(payload).decode("utf-8"),
        "max_output_tokens": max_output_tokens,
        "text": {"format": output_format},
    })

    # Count each byte as one token and allow extra room for protocol overhead.
    input_bound = len(body) + 2048
    if input_bound + max_output_tokens > SHORT_CONTEXT_LIMIT:
        raise RuntimeError("Request too large for the configured short-context rates.")
    return body, _cost_microdollars(model, input_bound, max_output_tokens)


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
    """Check the reply and return its structured output and charge."""
    # A reply can include a date after the requested model name.
    model_pattern = re.escape(model) + r"(-\d{4}-\d{2}-\d{2})?"
    if (reply.get("status") != "completed" or reply.get("error")
            or reply.get("service_tier") != "default"
            or not re.fullmatch(model_pattern, reply.get("model", ""))):
        raise RuntimeError("Unexpected response status, model or tier. Reservation retained.")

    usage = reply["usage"]
    input_tokens = usage["input_tokens"]
    output_tokens = usage["output_tokens"]  # Includes reasoning tokens.
    if (type(input_tokens) is not int or not 0 < input_tokens <= SHORT_CONTEXT_LIMIT
            or type(output_tokens) is not int or not 0 < output_tokens <= output_limit):
        raise RuntimeError("Invalid token usage. Reservation retained.")
    charge = _cost_microdollars(model, input_tokens, output_tokens)

    parts = []
    for item in reply["output"]:
        if item["type"] == "message":
            parts.extend(item["content"])
    if len(parts) != 1 or parts[0]["type"] != "output_text":
        raise RuntimeError("Missing or refused structured output. Reservation retained.")
    return _validated_result(parts[0]["text"], schema), charge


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
            total = db.execute("SELECT COALESCE(SUM(charge), 0) FROM calls").fetchone()[0]
        return total / MICRO

    def _reserve_or_reuse(self, sample, fingerprint, estimate):
        """Return a cached reply or reserve a new request and return None."""
        # Check and reserve in one transaction so two callers cannot spend the same funds.
        with self._transaction() as db:
            previous = db.execute(
                "SELECT fingerprint, result FROM calls WHERE sample=?", (sample,)
            ).fetchone()
            if previous is not None:
                saved_fingerprint, saved_result = previous
                if saved_fingerprint != fingerprint:
                    raise RuntimeError("This key was already used for a different request.")
                if saved_result is None:
                    raise RuntimeError("Request pending or uncertain. Reservation retained, no automatic retry.")
                return saved_result

            spent, overrun = db.execute(
                "SELECT COALESCE(SUM(charge), 0), MAX(charge > estimate) FROM calls"
            ).fetchone()
            if overrun:
                raise BudgetExceeded("Previous usage exceeded the estimate. Check prices before continuing.")
            if spent + estimate > self.limit:
                raise BudgetExceeded(
                    f"Need ${estimate / MICRO:.6f} against ${spent / MICRO:.6f} "
                    f"already charged or reserved. Cap ${self.limit / MICRO:.6f}."
                )

            # Until the reply arrives, the whole estimate counts towards the budget.
            db.execute(
                "INSERT INTO calls (sample, fingerprint, estimate, charge, result) VALUES (?, ?, ?, ?, NULL)",
                (sample, fingerprint, estimate, estimate),
            )
        return None

    def __call__(self, *, key: str, model: str, stage: str, instructions: str,
                 payload: dict, schema: dict, max_output_tokens: int) -> dict:
        """Reuse a saved reply or send one paid request and record its cost."""
        if not isinstance(key, str) or not key.strip():
            raise RuntimeError("Supply a stable key for this specific sample.")
        body, estimate = _prepare(model, stage, instructions, payload, schema, max_output_tokens)
        sample = hashlib.sha256(key.encode()).hexdigest()
        fingerprint = hashlib.sha256(_encode(stage) + body).hexdigest()
        cached = self._reserve_or_reuse(sample, fingerprint, estimate)
        if cached is not None:
            return _validated_result(cached, schema)

        # The reservation is already saved. Leave it in place on any failure.
        try:
            reply = _post(body, self._key)
            result, charge = _parse(reply, model, schema, max_output_tokens)
        except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, AttributeError):
            raise RuntimeError("Connection or response failure. Reservation retained, no automatic retry.") from None

        # If we exceeded the estimate, record the charge and block reuse of the reply.
        saved_result = _encode(result) if charge <= estimate else None
        with self._transaction() as db:
            db.execute("UPDATE calls SET charge=?, result=? WHERE sample=?",
                       (charge, saved_result, sample))
        if charge > estimate:
            raise BudgetExceeded("Usage exceeded the estimate. Recorded the higher amount. Review pricing.")
        return result
