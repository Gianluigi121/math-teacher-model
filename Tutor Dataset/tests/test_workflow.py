"""Exercise CLI, local accounting, review and export in isolated temporary folders."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import example
import live
import pipeline
import prompts
import records
import tutor


DIRECT_CALLS = Counter(pair=1, paraphrase=2, diagnose=4, hint=4, verify=1)


def seed(i=1, **changes):
    # Synthetic fixture shaped like an intake record.
    return dict(example.PROBLEM, id=f"test-{i}", **changes)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.log = self.enterContext(redirect_stdout(io.StringIO()))
        self.err = self.enterContext(redirect_stderr(io.StringIO()))
        self.env = self.enterContext(patch.dict(live.os.environ, {}, clear=True))
        self.connect = self.enterContext(patch.object(live.http.client, "HTTPSConnection",
                                                       side_effect=AssertionError("No network")))
        self.transport = self.enterContext(patch.object(live, "_post", side_effect=self.scripted_post))
        self.counts = Counter()
        self.run_dir = root / "run"
        self.input = root / "seeds.jsonl"
        self.decisions = root / "decisions.json"
        self.output = self.run_dir / "export"
        self.args = ["run", "--input", str(self.input), "--run-dir", str(self.run_dir)]
        self.export_args = ["export", "--run-dir", str(self.run_dir), "--decisions", str(self.decisions)]
        records.write_lines(self.input, [seed()])

    def scripted_post(self, body, key):
        """Answer a request locally with the scripted reply for that prompt."""
        self.assertEqual(key, "unit-test")
        request = json.loads(body)
        schema = request["text"]["format"]["schema"]
        stage = next(name for name, task in prompts.TASKS.items() if task.schema() == schema)
        reply = example.scripted(
            stage=stage, key=f"mock:{self.counts[stage]}", payload=json.loads(request["input"])
        )
        self.counts[stage] += 1
        content = {"type": "output_text", "text": json.dumps(reply)}
        return {
            "model": request["model"],
            "service_tier": "default",
            "status": "completed",
            "usage": {"input_tokens": 100, "output_tokens": 50},
            "output": [{"type": "message", "content": [content]}],
        }

    def simulate(self, budget="2"):
        self.env["OPENAI_API_KEY"] = "unit-test"
        return tutor.main(self.args + ["--allow-paid", "--budget-usd", budget])

    def test_explicit_controls_and_free_preview(self):
        for flags in ([], ["--allow-paid"], ["--budget-usd", "1"],
                      ["--allow", "--budget-usd", "1"]):
            with self.assertRaises(SystemExit):
                tutor.main(self.args + flags)
        self.assertEqual(tutor.main(self.args + ["--allow-paid", "--budget-usd", "1"]), 1)
        self.assertIn("OPENAI_API_KEY", self.err.getvalue())
        self.assertEqual(tutor.main(["plan", "--input", str(self.input)]), 0)
        self.assertIn("12 requests", self.log.getvalue())
        self.assertFalse(self.run_dir.exists())
        self.assertEqual(self.simulate("0"), 1)
        self.transport.assert_not_called()

    def test_save_pilot_offline_and_protect_the_selected_questions(self):
        selection = self.input.parent / "preview" / "pilot.jsonl"
        args = ["plan", "--input", str(self.input), "--save-inputs", str(selection)]
        self.assertEqual(tutor.main(args), 0)
        self.assertEqual(records.select(selection, 1, 42), [seed()])
        records.write_lines(self.input, [seed(question="Changed question")])
        self.assertEqual(tutor.main(args), 1)
        self.assertEqual(records.select(selection, 1, 42), [seed()])
        self.transport.assert_not_called()

    def test_old_sampling_flags_cannot_launch_a_run(self):
        self.env["OPENAI_API_KEY"] = "unit-test"
        for flag in ("--samples", "--max-pairs"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit):
                tutor.main(self.args + [flag, "30", "--allow-paid", "--budget-usd", "2"])
        self.transport.assert_not_called()
        self.assertFalse(self.run_dir.exists())

    def test_demo_cannot_export_or_mix_with_api_outputs(self):
        self.assertEqual(tutor.main(["demo", "--run-dir", str(self.run_dir)]), 0)
        self.assertTrue((self.run_dir / "review.html").exists())
        self.assertEqual(tutor.main(self.export_args), 1)
        self.assertIn("demo cannot be exported", self.err.getvalue())
        self.assertEqual(self.simulate(), 1)
        self.assertFalse((self.run_dir / "ledger.sqlite3").exists())
        self.transport.assert_not_called()

    def test_selection_keeps_repeated_training_questions_and_skips_holdouts(self):
        rows = [seed(), seed(2), seed(3, split="validation"), seed(4, split="test")]
        records.write_lines(self.input, rows)
        chosen = records.select(self.input, 2, 42)
        self.assertEqual({row["split"] for row in chosen}, {"train"})
        self.assertEqual({row["id"] for row in chosen}, {"test-1", "test-2"})
        with self.assertRaises(ValueError):
            records.select(self.input, 3, 42)

    def test_selection_uses_a_repeatable_random_sample(self):
        training = [seed(i) for i in range(20)]
        records.write_lines(self.input, training)
        for selection_seed in (42, 7):
            expected = random.Random(selection_seed).sample(training, 10)
            self.assertEqual(records.select(self.input, 10, selection_seed), expected)

    def test_preview_rejects_an_empty_pilot(self):
        self.assertEqual(tutor.main(["plan", "--input", str(self.input), "--limit", "0"]), 1)
        self.assertIn("at least one", self.err.getvalue())

    def test_bad_custom_input_stops_before_first_request(self):
        self.args.extend(["--limit", "2"])
        for invalid in (
            {"split": "test"},
            {"question": "  "},
            {"correct_solution": ""},
            {"correct_answer": "unknown"},
        ):
            with self.subTest(invalid=invalid):
                records.write_lines(self.input, [seed(), seed(2, **invalid)])
                self.assertEqual(tutor.main(["plan", "--input", str(self.input), "--limit", "2"]), 1)
                self.assertEqual(self.simulate(), 1)
                self.assertFalse(self.run_dir.exists())
        self.transport.assert_not_called()

    def test_cap_stops_then_resumes_with_same_ledger(self):
        # Allow all writer calls but stop before sending the larger verification request.
        self.assertEqual(self.simulate("0.14"), 1)
        self.assertIn("Cap $0.140000", self.err.getvalue())
        self.assertEqual(self.counts, DIRECT_CALLS - Counter(verify=1))
        self.assertEqual((self.run_dir / "candidates.jsonl").read_text(), "")
        self.assertEqual(self.simulate(), 0, self.err.getvalue())
        self.assertEqual(self.counts, DIRECT_CALLS)
        self.assertEqual(self.simulate(), 0)
        self.assertEqual(self.transport.call_count, 12)

    def test_resume_rejects_changed_prompt_version_and_problem(self):
        self.assertEqual(self.simulate(), 0, self.err.getvalue())
        original = (self.run_dir / "candidates.jsonl").read_bytes()
        with patch.object(prompts, "VERSION", "changed"):
            self.assertEqual(self.simulate(), 1)
        for changes in (dict(question="different question"), dict(correct_solution="revised solution")):
            with self.subTest(changes=changes):
                records.write_lines(self.input, [seed(**changes)])
                self.assertEqual(self.simulate(), 1)
        self.assertEqual(self.transport.call_count, 12)
        self.assertEqual((self.run_dir / "candidates.jsonl").read_bytes(), original)

    def test_export_only_includes_approved_groups(self):
        records.write_lines(self.input, [seed(1), seed(2), seed(3)])
        self.args.extend(["--limit", "3"])
        self.assertEqual(self.simulate(), 0, self.err.getvalue())
        approved, rejected, pending = records.read_lines(self.run_dir / "candidates.jsonl")
        decisions = [
            dict(group_id=approved["group_id"], fingerprint=approved["fingerprint"],
                 decision="approve", notes=""),
            dict(group_id=rejected["group_id"], fingerprint=rejected["fingerprint"],
                 decision="reject", notes="Unclear hint"),
        ]
        records.save(self.decisions, decisions)
        self.assertEqual(tutor.main(self.export_args), 0, self.err.getvalue())
        self.assertEqual(list(records.read_lines(self.output / "sft.jsonl")), approved["rows"])
        provenance, = records.read_lines(self.output / "provenance.jsonl")
        self.assertEqual(provenance["decision"], decisions[0])

    def test_review_fingerprints_and_exact_export(self):
        self.assertEqual(self.simulate(), 0, self.err.getvalue())
        path = self.run_dir / "candidates.jsonl"
        group, = records.read_lines(path)
        yes = dict(group_id=group["group_id"], fingerprint=group["fingerprint"],
                   decision="approve", notes="")
        invalid_reviews = [
            [],
            [dict(yes, decision="reject", notes="Unsuitable")],
            [dict(yes, group_id="missing")],
            [yes, yes],
            [dict(yes, fingerprint="stale")],
            [dict(yes, decision="pending")],
            [dict(yes, notes=None)],
        ]
        for invalid in invalid_reviews:
            records.save(self.decisions, invalid)
            self.assertEqual(tutor.main(self.export_args), 1)
            self.assertFalse(self.output.exists())

        records.save(self.decisions, [yes])
        records.write_lines(path, [dict(group, question="Changed after review")])
        self.assertEqual(tutor.main(self.export_args), 1)
        records.write_lines(path, [group])
        self.assertEqual(tutor.main(self.export_args), 0, self.err.getvalue())
        data = list(records.read_lines(self.output / "sft.jsonl"))
        self.assertEqual(len(data), 4)
        for row in data:
            self.assertEqual(tuple(row), pipeline.FIELDS)
        provenance, = records.read_lines(self.output / "provenance.jsonl")
        self.assertEqual(provenance["decision"], yes)
        self.assertEqual(provenance["method"], "direct")
        self.assertEqual(provenance["split"], "train")
        self.assertEqual(provenance["problem_hash"], pipeline.fingerprint(seed()))
        self.assertTrue(provenance["synthetic"])
        self.assertEqual({row["group_id"] for row in data}, {provenance["group_id"]})
        self.assertNotIn("sample_indices", provenance)
        self.assertEqual(tutor.main(self.export_args), 1)  # existing folder is preserved
        self.assertEqual(self.transport.call_count, 12)
