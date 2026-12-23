"""Offline tests only. Mock the credential source and transport in every test."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import live


def request(**changes):
    params = dict(
        model="gpt-6.2-sol", stage="local-only-stage", instructions="test",
        payload={"text": "α × β"}, max_output_tokens=128,
        schema={"type": "object", "additionalProperties": False,
                "properties": {"text": {"type": "string"}, "flag": {"type": "boolean"}},
                "required": ["text", "flag"]})
    return {**params, **changes}


RESULT = {"text": "placeholder", "flag": False}


def reply(**updates):
    response = {
        "model": "gpt-6.2-sol-2026-12-01", "service_tier": "default", "status": "completed",
        "usage": {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 80},
                  "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 12}},
        "output": [{"type": "reasoning"},
                   {"type": "message", "content": [{"type": "output_text",
                                                    "text": json.dumps(RESULT)}]}],
    }
    return json.dumps({**response, **updates}).encode()


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory())) / "run"
        self.env = {"OPENAI_API_KEY": "local-only-mock-token"}
        self.enterContext(patch.object(live.os, "environ", self.env))
        self.connect = self.enterContext(patch.object(live.http.client, "HTTPSConnection"))
        self.conn = self.connect.return_value
        self.response = self.conn.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = reply()

    def client(self, cap="1", paid=True):
        return live.LiveClient(self.directory, budget_usd=cap, allow_paid=paid)

    def test_requires_explicit_authorization_budget_and_key(self):
        with self.assertRaisesRegex(RuntimeError, "authorization"):
            self.client(paid=False)
        for cap in ("0", "-1", "", "NaN", "Infinity", "0.0000001"):
            with self.subTest(cap=cap), self.assertRaisesRegex(RuntimeError, "USD"):
                self.client(cap)
        self.env.clear()
        with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
            self.client()
        self.assertGreater(live.estimate_usd(**request()), 0)
        self.assertFalse(self.directory.exists())
        self.connect.assert_not_called()

    def test_prices_and_context_guard(self):
        base = live.estimate_usd(**request())
        self.assertAlmostEqual(live.estimate_usd(**request(model="gpt-6.2-astra")), 4 * base + .00004)
        for changes in ({"max_output_tokens": True}, {"max_output_tokens": 128001},
                        {"model": "unknown"}, {"payload": {"text": "×" * 140000}},
                        {"schema": {"type": "string"}}):
            with self.subTest(keys=list(changes)), self.assertRaises(RuntimeError):
                live.estimate_usd(**request(**changes))
        self.connect.assert_not_called()

    def test_wire_request_reconcile_resume_and_independent_samples(self):
        client = self.client()
        key = "key:1.2"
        self.assertEqual(client(key=key, **request()), RESULT)
        self.connect.assert_called_once_with("api.openai.com", timeout=180)
        args, kwargs = self.conn.request.call_args
        self.assertEqual(args, ("POST", "/v1/responses"))
        body = kwargs["body"]
        for private in (key, request()["stage"], self.env["OPENAI_API_KEY"]):
            self.assertNotIn(private.encode(), body)
            self.assertNotIn(private.encode(), client.path.read_bytes())
        wire = json.loads(body)
        self.assertEqual(json.loads(wire["input"]), request()["payload"])
        self.assertEqual(wire["service_tier"], "default")
        self.assertIs(wire["store"], False)
        self.assertNotIn("temperature", wire)
        self.assertIs(wire["text"]["format"]["strict"], True)
        self.assertEqual(wire["text"]["format"]["schema"], request()["schema"])
        # Price even cached input at the highest write rate, count reasoning just once.
        self.assertEqual(client.spent_usd, .000700)
        self.assertEqual(self.client()(key=key, **request()), RESULT)
        for changes in ({"stage": "other"}, {"instructions": "other"}, {"payload": {}},
                        {"model": "gpt-6.2-astra"}, {"max_output_tokens": 256}):
            with self.assertRaisesRegex(RuntimeError, "different request"):
                client(key=key, **request(**changes))
        self.assertEqual(self.conn.request.call_count, 1)
        self.assertEqual(client(key="key:1.3", **request()), RESULT)
        self.assertEqual(self.conn.request.call_count, 2)
        self.assertEqual(client.spent_usd, .001400)

    def test_precommit_prevents_double_spend_even_during_first_call(self):
        amount = live.estimate_usd(**request())
        client = self.client(f"{amount:.6f}")

        def while_pending():
            other = self.client(f"{amount:.6f}")
            self.assertEqual(other.spent_usd, amount)
            with self.assertRaisesRegex(RuntimeError, "uncertain"):
                other(key="sample", **request())
            with self.assertRaises(live.BudgetExceeded):
                other(key="different", **request())
            return self.response

        self.conn.getresponse.side_effect = while_pending
        self.assertEqual(client(key="sample", **request()), RESULT)
        with self.assertRaises(live.BudgetExceeded):
            client(key="different", **request())
        self.assertEqual(self.conn.request.call_count, 1)

    def test_timeout_retains_full_reservation_after_restart(self):
        amount = live.estimate_usd(**request())
        self.conn.getresponse.side_effect = TimeoutError(self.env["OPENAI_API_KEY"])
        with self.assertRaises(RuntimeError) as caught:
            self.client()(key="same", **request())
        self.assertNotIn(self.env["OPENAI_API_KEY"], str(caught.exception))
        resumed = self.client(f"{amount:.6f}")
        self.assertEqual(resumed.spent_usd, amount)
        with self.assertRaisesRegex(RuntimeError, "uncertain"):
            resumed(key="same", **request())
        with self.assertRaises(live.BudgetExceeded):
            resumed(key="different", **request())
        self.assertEqual(self.conn.request.call_count, 1)

    def test_usage_beyond_estimate_blocks_future_spending(self):
        self.response.read.return_value = reply(usage={"input_tokens": 12000, "output_tokens": 20})
        with self.assertRaises(live.BudgetExceeded):
            self.client()(key="first", **request())
        resumed = self.client()
        self.assertEqual(resumed.spent_usd, .0602)
        with self.assertRaises(live.BudgetExceeded):
            resumed(key="second", **request())
        self.assertEqual(self.conn.request.call_count, 1)

    def test_rejected_redirects_and_failures_never_retry(self):
        for code in (307, 429, 503):
            self.response.status = code
            with self.assertRaisesRegex(RuntimeError, str(code)):
                self.client()(key=str(code), **request())
        self.assertEqual(self.conn.request.call_count, 3)
        self.response.read.assert_not_called()

    def test_incomplete_or_invalid_response_cannot_be_bought_twice(self):
        responses = [
            reply(status="incomplete"), reply(model="different"), reply(service_tier="priority"),
            reply(usage={}), reply(usage={"input_tokens": 1, "output_tokens": True}),
            reply(output=[{"type": "message", "content": [{"type": "refusal"}]}]),
            reply(output=[{"type": "message", "content": [
                {"type": "output_text", "text": '{"text":"x","flag":1}'}]}]),
            b"malformed",
        ]
        for index, data in enumerate(responses):
            self.response.read.return_value = data
            with self.assertRaises(RuntimeError):
                self.client()(key=str(index), **request())
            with self.assertRaisesRegex(RuntimeError, "uncertain"):
                self.client()(key=str(index), **request())
        self.assertEqual(self.conn.request.call_count, len(responses))
        self.assertAlmostEqual(self.client().spent_usd, len(responses) * live.estimate_usd(**request()))

    def test_corrupt_ledger_stops_before_network(self):
        self.client().path.write_bytes(b"invalid ledger")
        with self.assertRaisesRegex(RuntimeError, "ledger"):
            self.client()
        self.connect.assert_not_called()
