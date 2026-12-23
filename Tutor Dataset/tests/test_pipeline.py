"""Direct generation tests. All responses are scripted, with no network."""
from fractions import Fraction
from pathlib import Path
import unittest
from unittest.mock import Mock

import example
import pipeline
import prompt_guide
import prompts


def run_with(stage=None, **updates):
    def respond(**kwargs):
        answer = example.scripted(**kwargs)
        if stage == kwargs["stage"]:
            answer.update(updates)
        return answer
    client = Mock(side_effect=respond)
    result = pipeline.generate(example.PROBLEM, pipeline.Settings(), client)
    return result, [call.kwargs for call in client.call_args_list]


class PipelineTests(unittest.TestCase):
    def test_instructions_and_examples_match_review_copy(self):
        path = Path(__file__).resolve().parents[1] / "PROMPTS.md"
        self.assertEqual(path.read_text(encoding="utf-8"), prompt_guide.guide())
        self.assertEqual(len(prompts.TASKS), 5)

    def test_exact_numbers(self):
        for text in ("0.50", ".5", "1/2", "2/4"):
            self.assertEqual(pipeline.number(text), Fraction(1, 2))
        self.assertEqual(pipeline.number(" −1,200.5 "), Fraction(-2401, 2))
        for raw in ("1,20", "$3", "1+2", "1/0", "3 kg", "50%", "1e2", "", None, 3):
            self.assertIsNone(pipeline.number(raw))

    def test_five_stages_in_order_and_no_target_leakage(self):
        result, calls = run_with()
        expected = ["pair"] + ["paraphrase"] * 2 + ["diagnose"] * 4 + ["hint"] * 4 + ["verify"]
        self.assertEqual([q["stage"] for q in calls], expected)
        self.assertEqual(len({c["key"] for c in calls}), len(calls))
        for call in calls:
            t = prompts.TASKS[call["stage"]]
            self.assertEqual(call["schema"], t.schema())
            self.assertEqual(call["payload"]["question"], example.PROBLEM["question"])
            self.assertIn(prompts.COMMON, call["instructions"])
            self.assertEqual(call["model"], pipeline.Settings().reviewer
                             if call["stage"] == "verify" else pipeline.Settings().writer)

        inputs = [q["payload"] for q in calls]
        self.assertEqual(inputs[0], {k: example.PROBLEM[k]
                                     for k in ("question", "correct_answer", "correct_solution")})
        self.assertEqual([p["student_reasoning"] for p in inputs[1:3]], [example.A, example.B])
        for p in inputs[1:3]:
            self.assertEqual(set(p), {"question", "student_reasoning"})

        rows = result["candidate"]["rows"]
        self.assertEqual(tuple(r["variant"] for r in rows), pipeline.VARIANTS)
        for i, row in enumerate(rows):
            self.assertEqual(tuple(row), pipeline.FIELDS)
            self.assertEqual(row["student_wrong_answer"], "5")
            one = dict(question=row["question"], student_wrong_answer="5",
                       student_reasoning=row["student_reasoning"], request=prompts.REQUEST)
            self.assertEqual(inputs[3 + i], one)
            self.assertEqual(inputs[7 + i], dict(one, teacher_diagnosis=row["teacher_diagnosis"]))
        self.assertEqual(set(inputs[-1]), {"question", "attempts", "request"})
        self.assertEqual(len(inputs[-1]["attempts"]), 4)
        for attempt in inputs[-1]["attempts"]:
            self.assertEqual(set(attempt), {"variant", "student_reasoning",
                                            "teacher_diagnosis", "teacher_response"})

    def test_explicit_rejection_costs_one_call(self):
        result, calls = run_with("pair", status="rejected", reason="No natural second error",
                                 a_work="", b_work="", student_wrong_answer="")
        self.assertEqual(len(calls), 1)
        self.assertIsNone(result["candidate"])
        self.assertEqual(result["rejection"], dict(stage="pair", reason="No natural second error"))

    def test_invalid_or_correct_pairs_cannot_progress(self):
        for bad in (dict(student_wrong_answer="6/2"), dict(student_wrong_answer="five"),
                    dict(a_work=""), dict(b_work=example.A.upper()), dict(status="other"),
                    dict(reason="Would require an extra slip")):
            with self.subTest(bad=bad):
                result, calls = run_with("pair", **bad)
                self.assertIsNone(result["candidate"])
                self.assertEqual(len(calls), 1)

    def test_failed_checks_prevent_further_stages(self):
        for stage, changes in (
            ("paraphrase", dict(student_reasoning="I calculated 6.")),
            ("paraphrase", dict(student_reasoning=example.B)),
            ("diagnose", dict(supported=False)),
            ("hint", dict(teacher_response="Is it 6/2?")),
            ("hint", dict(teacher_response="Try again. Why? How?")),
            ("hint", dict(teacher_response="Can you check your work?")),
            ("verify", dict(correct_answer="4")),
            ("verify", dict(a_answer="unknown")),
            ("verify", dict(a_prime_answer="9")),
            ("verify", dict(b_answer="3")),
            ("verify", dict(b_prime_answer="4")),
        ):
            with self.subTest(stage=stage, changes=changes):
                result, calls = run_with(stage, **changes)
                self.assertIsNone(result["candidate"])
                self.assertEqual(result["rejection"]["stage"], stage)
                self.assertEqual(calls[-1]["stage"], stage)
                self.assertEqual(result["stats"]["rejected_" + stage], 1)

    def test_operator_changes_with_unchanged_numbers_are_flagged(self):
        a_prime = example.PRIMES[example.A].replace("2x + 4", "2x - 4")
        with self.assertRaisesRegex(ValueError, "symbols"):
            pipeline.check_work([example.A, a_prime, example.B, example.PRIMES[example.B]])

    def test_all_reviewer_flags_are_required(self):
        for field in prompts.VERIFY.checks:
            with self.subTest(field=field):
                result, _ = run_with("verify", **{field: False})
                self.assertIsNone(result["candidate"])
                self.assertIn(field, result["rejection"]["reason"])

    def test_signed_fraction_disclosure(self):
        result, _ = run_with()
        rows = result["candidate"]["rows"]
        rows[1]["teacher_response"] = "Is your result −1/2?"
        with self.assertRaisesRegex(ValueError, "disclosure"):
            pipeline.review_rows(rows, Fraction(-1, 2))

    def test_bad_input_rejected_before_first_request(self):
        client = Mock()
        for bad in (dict(split="test"), dict(correct_solution=""), dict(correct_answer="unknown")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pipeline.generate(dict(example.PROBLEM, **bad), pipeline.Settings(), client)
        client.assert_not_called()

    def test_malformed_responses_fail_closed(self):
        with self.assertRaisesRegex(RuntimeError, "Invalid pair"):
            run_with("pair", extra_field="teacher target")
        with self.assertRaisesRegex(RuntimeError, "Invalid diagnose"):
            run_with("diagnose", supported="yes")
        with self.assertRaisesRegex(RuntimeError, "Empty hint"):
            run_with("hint", teacher_response="")
