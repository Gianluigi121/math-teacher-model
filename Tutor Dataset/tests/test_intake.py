"""Offline tests with invented GSM8K training and official test rows."""

from collections import Counter
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import intake


def toy_sources(*questions, test=()):
    def rows(items):
        return [{"question": q, "answer": "work\n#### 4"} for q in items]

    return {"gsm8k_train": rows(questions), "gsm8k_test": rows(test)}


class IntakeTests(unittest.TestCase):
    def test_incomplete_rows_fail_during_preparation(self):
        for invalid in (
            {"question": "  "},
            {"question": None},
            {"answer": None},
            {"answer": "work\n#### unknown"},
            {"answer": "\n#### 4"},
        ):
            with self.subTest(invalid=invalid):
                raw = toy_sources("How many?")
                raw["gsm8k_train"][0].update(invalid)
                with self.assertRaises(ValueError):
                    intake.prepare(raw)

    def test_repeated_questions_keep_distinct_source_ids_and_answers(self):
        raw = toy_sources("How many?", "How many?", "HOW MANY?")
        raw["gsm8k_train"][1]["answer"] = "Different source solution\n#### 7"
        rows, audit = intake.prepare(raw)
        self.assertEqual([p["id"] for p in rows], ["gsm8k-1", "gsm8k-2", "gsm8k-3"])
        self.assertEqual([p["correct_answer"] for p in rows], ["4", "7", "4"])
        self.assertEqual(audit["problems"], 3)

    def test_official_split_sizes_and_unique_source_ids(self):
        raw = toy_sources(*(["How many?"] * 7473), test=["How many?"] * 1319)
        rows, audit = intake.prepare(raw)
        self.assertEqual(len(rows), 8792)
        self.assertEqual(len({p["id"] for p in rows}), 8792)
        self.assertEqual(rows[7472]["id"], "gsm8k-7473")
        self.assertEqual(rows[7473]["id"], "gsm8k-test-1")
        self.assertEqual(rows[-1]["id"], "gsm8k-test-1319")
        self.assertTrue(all(p["split"] != "test" for p in rows[:7473]))
        self.assertTrue(all(p["split"] == "test" for p in rows[7473:]))
        self.assertEqual(Counter(p["split"] for p in rows),
                         {"train": 6726, "validation": 747, "test": 1319})
        self.assertEqual(audit["problems"], len(rows))

    def test_split_counts_match_audit_including_rounding(self):
        raw = toy_sources(*(f"Question {i}" for i in range(23)), test=["Official"])
        rows, audit = intake.prepare(raw, seed=17)
        self.assertEqual(audit["seed"], 17)
        self.assertEqual(audit["splits"], {"train": 21, "validation": 2, "test": 1})
        self.assertEqual(audit["splits"], Counter(p["split"] for p in rows))

    def test_seed_changes_train_validation_only_and_preserves_source_order(self):
        questions = [f"Question {i}" for i in range(100)]
        official = ["Test one", "Test two"]
        raw = toy_sources(*questions, test=official)
        rows, _ = intake.prepare(raw)
        self.assertEqual(intake.prepare(raw, seed=42)[0], rows)
        other, _ = intake.prepare(raw, seed=43)
        self.assertEqual([p["question"] for p in rows], questions + official)
        self.assertEqual([p["question"] for p in other], questions + official)
        self.assertEqual(rows[len(questions):], other[len(questions):])
        self.assertEqual([p["question"] for p in other if p["split"] == "test"], official)
        self.assertNotEqual([p["split"] for p in rows], [p["split"] for p in other])

    def test_numeric_key(self):
        self.assertEqual(intake.answer("a step\n#### -1,002.50"), "-1002.50")
        for invalid in ("4", "####", "#### 1,0", "#### 4 metres"):
            with self.assertRaises(ValueError):
                intake.answer(invalid)

    def test_clean_solution_keeps_answer_separate(self):
        raw = toy_sources("What is the sum?", test=["What is the product?"])
        original = "I add 2 + 2 = <<2+2=4>>4.\n#### 4"
        raw["gsm8k_train"][0]["answer"] = original
        raw["gsm8k_test"][0]["answer"] = "I multiply 2 × 3 = <<2*3=6>>6.\n#### 6"
        problems, _ = intake.prepare(raw)
        self.assertEqual(problems, [{
            "id": "gsm8k-1", "question": "What is the sum?",
            "correct_solution": "I add 2 + 2 = 4.", "correct_answer": "4", "split": "train",
        }, {
            "id": "gsm8k-test-1", "question": "What is the product?",
            "correct_solution": "I multiply 2 × 3 = 6.", "correct_answer": "6", "split": "test",
        }])
        self.assertEqual(raw["gsm8k_train"][0]["answer"], original)
        with self.assertRaises(ValueError):
            intake.solution_text("<<bad\n#### 4")

    def test_cli_download_is_opt_in_and_rebuild_is_offline(self):
        raw = toy_sources("Two plus two?", test=["Three plus one?"])
        files = {name: (json.dumps(rows[0]) + "\n").encode() for name, rows in raw.items()}
        data = {intake.TRAIN_URL: files["gsm8k_train"], intake.TEST_URL: files["gsm8k_test"]}

        def download(url, **kwargs):
            return BytesIO(data[url])

        with (TemporaryDirectory() as root, patch.object(intake, "TRAIN_SIZE", 1),
              patch.object(intake, "TEST_SIZE", 1), patch.object(intake, "urlopen", side_effect=download) as fetch,
              redirect_stdout(StringIO())):
            argv = ["intake.py", "--data-dir", root]
            with patch("sys.argv", argv), self.assertRaises(FileNotFoundError):
                intake.main()
            fetch.assert_not_called()
            with patch("sys.argv", argv + ["--download"]):
                intake.main()
            self.assertCountEqual([call.args[0] for call in fetch.call_args_list], data)
            for name, contents in files.items():
                self.assertEqual((Path(root) / "raw" / f"{name}.jsonl").read_bytes(), contents)
            output = Path(root) / "problems.jsonl"
            before = output.read_bytes()
            self.assertEqual([json.loads(row)["split"] for row in before.splitlines()], ["train", "test"])
            audit = json.loads((Path(root) / "intake_audit.json").read_bytes())
            self.assertEqual(audit["problems"], 2)
            self.assertEqual(set(audit["files"]), set(raw))
            with patch("sys.argv", argv):
                intake.main()
            self.assertEqual(before, output.read_bytes())
            self.assertEqual(fetch.call_count, 2)

    def test_missing_or_invalid_cache_fails_without_download(self):
        with (TemporaryDirectory() as root, patch.object(intake, "TRAIN_SIZE", 1),
              patch.object(intake, "TEST_SIZE", 1), patch.object(intake, "urlopen") as fetch):
            cache = Path(root) / "raw"
            cache.mkdir()
            row = toy_sources("How many?")["gsm8k_train"][0]
            train = cache / "gsm8k_train.jsonl"
            train.write_text(json.dumps(row) + "\n")
            official = cache / "gsm8k_test.jsonl"
            with self.assertRaises(FileNotFoundError):
                intake.sources(Path(root), False)
            official.write_bytes(b"deliberately unreadable as JSON")
            with self.assertRaises(ValueError):
                intake.sources(Path(root), False)
            self.assertEqual(official.read_bytes(), b"deliberately unreadable as JSON")
            official.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "expected 1"):
                intake.sources(Path(root), False)
            official.write_bytes(train.read_bytes())
            train.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "expected 1"):
                intake.sources(Path(root), False)
            fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
