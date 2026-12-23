"""Build the math question bank. Student mistakes and tutor hints come later.

Input files
    data/raw/gsm8k_train.jsonl   7,473 questions with worked answers
    data/raw/gsm8k_test.jsonl    1,319 official test questions with worked answers

What happens to each question
    Keep every row, including repeats. Separate the final answer from the
    worked solution. Use seed 42 by default to split the training file 90/10
    into 6,726 training and 747 validation questions. All 1,319 official
    test questions stay in the test split.

Output files
    data/problems.jsonl       8,792 questions, one JSON object per line
        Each object has id, question, correct_answer, correct_solution and split.
    data/intake_audit.json    Source URLs, file hashes, seed and split counts

python3 intake.py --download      # download any missing GSM8K files
python3 intake.py                 # rebuild offline from data/raw/
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from urllib.request import urlopen


DATA = Path(__file__).resolve().parent / "data"
BASE_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    "3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data"
)
TRAIN_URL = f"{BASE_URL}/train.jsonl"
TEST_URL = f"{BASE_URL}/test.jsonl"
TRAIN_SIZE = 7473
TEST_SIZE = 1319
# Accepted final answers include 9, -3.5 and 1,200.
FINAL_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", re.ASCII)


def main():
    """Load the inputs, prepare the records and save both output files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download", action="store_true", help="Download missing GSM8K files")
    args = parser.parse_args()

    raw, files = sources(args.data_dir, args.download)
    problems, audit = prepare(raw, args.seed)
    audit["files"] = files

    # Save one question per line so later steps can read them individually.
    with (args.data_dir / "problems.jsonl").open("w", encoding="utf-8") as output:
        for problem in problems:
            print(json.dumps(problem), file=output)

    # Save the split counts and source file details in a separate report.
    audit_path = args.data_dir / "intake_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"{len(problems)} problems in {args.data_dir} by split: {audit['splits']}")


def prepare(raw, seed=42):
    """Turn raw GSM8K rows into a question bank and a summary.

    Inputs
        raw     A dictionary from sources(). raw["gsm8k_train"] and
                raw["gsm8k_test"] are lists of rows with "question" and "answer".
        seed    Controls which training rows become validation examples.
                Using the same seed and source files reproduces the same split.

    Returns (problems, audit)
        problems    A list of five-field records, one per input row.
                    The split field is "train", "validation" or "test".
        audit       A dictionary with the seed, source credit, split policy,
                    total question count and counts for each split.

    Both values stay in memory until main() writes them to disk.
    """
    train = raw["gsm8k_train"]

    # Step 1. Reserve 10% of the training file for validation. Shuffle only
    # the labels so each question keeps its original line number and ID.
    validation_size = len(train) // 10
    training_size = len(train) - validation_size
    splits = ["train"] * training_size + ["validation"] * validation_size
    random.Random(seed).shuffle(splits)

    problems = []
    for i, row in enumerate(train):
        problems.append(problem_record(row, f"gsm8k-{i + 1}", splits[i]))

    # Step 2. Keep the official test split and give it a separate ID prefix.
    for i, row in enumerate(raw["gsm8k_test"]):
        problems.append(problem_record(row, f"gsm8k-test-{i + 1}", "test"))

    # Step 3. Count the final assignments across both source files.
    audit = {
        "seed": seed,
        "credits": {"GSM8K": "OpenAI, Cobbe et al. (2021), MIT. https://github.com/openai/grade-school-math"},
        "split_policy": "Split GSM8K train 90/10 into training and validation. Use all of GSM8K test for testing.",
        "problems": len(problems),
        "splits": dict(Counter(p["split"] for p in problems)),
    }
    return problems, audit


def answer(solution):
    r"""Return the final number after #### as a string.

    >>> answer("Mia has 4 + 5 = <<4+5=9>>9 apples.\n#### 9")
    '9'
    """
    _, marker, final = solution.rpartition("####")
    final = final.strip()
    if not marker or not FINAL_NUMBER.fullmatch(final):
        raise ValueError(f"Invalid GSM8K answer marker or number: {final[-60:]!r}")
    return final.replace(",", "")


def solution_text(solution):
    r"""Keep the explanation and remove the <<...>> calculation and the #### line.

    >>> solution_text("Mia has 4 + 5 = <<4+5=9>>9 apples.\n#### 9")
    'Mia has 4 + 5 = 9 apples.'
    """
    steps, _, _ = solution.rpartition("####")
    text = re.sub(r"<<[^<>]*>>", "", steps).strip()
    if not text or "<<" in text or ">>" in text:
        raise ValueError("Missing explanation or malformed calculator annotation")
    return text


def problem_record(row, problem_id, split):
    """Build a complete row before main() writes any of the question bank."""
    question = row.get("question")
    solution = row.get("answer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Missing question for {problem_id}")
    if not isinstance(solution, str):
        raise ValueError(f"Missing worked answer for {problem_id}")

    # answer() checks the numeric key. solution_text() checks the explanation.
    return {
        "id": problem_id,
        "question": question,
        "correct_answer": answer(solution),
        "correct_solution": solution_text(solution),
        "split": split,
    }


def load_file(path, url, expected, download):
    """Read one cached file or download it once on request."""
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urlopen(url, timeout=180) as response:
            data = response.read()
    else:
        raise FileNotFoundError(f"Missing {path}. Run intake.py --download once.")

    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != expected:
        raise ValueError(f"{path.name}: expected {expected} records, found {len(rows)}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    info = {"url": url, "rows": len(rows), "sha256": hashlib.sha256(data).hexdigest()}
    return rows, info


def sources(directory, download):
    """Read both GSM8K files from the raw folder, downloading missing files if enabled.

    Return two dictionaries. 'raw' holds the question and answer rows for
    prepare(). 'files' holds each source URL, row count and hash for the audit.
    """
    cache = directory / "raw"
    train, train_info = load_file(cache / "gsm8k_train.jsonl", TRAIN_URL, TRAIN_SIZE, download)
    test, test_info = load_file(cache / "gsm8k_test.jsonl", TEST_URL, TEST_SIZE, download)
    raw = {"gsm8k_train": train, "gsm8k_test": test}
    files = {"gsm8k_train": train_info, "gsm8k_test": test_info}
    return raw, files


if __name__ == "__main__":
    main()
