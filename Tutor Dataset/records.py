"""Select training questions, save runs and export approved examples."""
from dataclasses import asdict
import json
import random

import pipeline
import prompts


def read_lines(path):
    """Read one JSON object at a time from a JSONL file."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def select(path, limit, seed):
    """Sample training questions without replacement from problems.jsonl."""
    training = []
    for problem in read_lines(path):
        if problem["split"] == "train":
            training.append(problem)

    rng = random.Random(seed)
    return rng.sample(training, limit)


def check_custom_input(problems):
    """Check the selected rows of a custom --input file before the first request."""
    for problem in problems:
        question = problem.get("question")
        solution = problem.get("correct_solution")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Missing question for {problem['id']}")
        if pipeline.number(problem.get("correct_answer")) is None:
            raise ValueError(f"Missing numeric key for {problem['id']}")
        if not isinstance(solution, str) or not solution.strip():
            raise ValueError(f"Missing reference solution for {problem['id']}")


def write_lines(path, records, *, overwrite=True):
    """Save one JSON object per line. Mode 'x' protects an existing pilot file."""
    mode = "w" if overwrite else "x"
    with path.open(mode, encoding="utf-8") as stream:
        for item in records:
            print(json.dumps(item, ensure_ascii=False, allow_nan=False), file=stream)


def save(path, item):
    """Save a single readable JSON document, such as a run summary."""
    text = json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def begin(directory, kind, problems, settings):
    """Create a run or check that it can resume with the same questions and prompts."""
    tasks = {name: asdict(task) for name, task in prompts.TASKS.items()}
    manifest = {
        "kind": kind,
        "method": prompts.METHOD,
        "version": prompts.VERSION,
        "settings": asdict(settings),
        "prompt_hash": pipeline.fingerprint([prompts.REQUEST, prompts.COMMON, tasks]),
        "problems": {problem["id"]: pipeline.fingerprint(problem) for problem in problems},
        "order": [problem["id"] for problem in problems],
    }

    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("Settings, source, mode or prompts changed. This run cannot resume.")
        if kind == "openai" and not (directory / "ledger.sqlite3").is_file():
            raise ValueError("Run ledger missing. Restore it before continuing.")
    else:
        if any(directory.iterdir()):
            raise ValueError("Choose an empty directory for a new run.")
        with path.open("x", encoding="utf-8") as output:
            print(pipeline.canonical(manifest), file=output)
    (directory / "audit").mkdir(exist_ok=True)


def export(directory, decisions_path, destination):
    """Match human decisions to candidates and export four rows per approval."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["kind"] != "openai":
        raise ValueError("The scripted demo cannot be exported as SFT data.")
    if manifest.get("method") != prompts.METHOD or manifest.get("version") != prompts.VERSION:
        raise ValueError("Incompatible generation method or version. Keep the original run intact.")

    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    if not isinstance(decisions, list):
        raise ValueError("Expected a JSON list downloaded from review.html")
    candidates = read_candidates(directory / "candidates.jsonl", manifest["problems"])

    training_rows = []
    provenance = []
    for decision in decisions:
        group_id = decision["group_id"]
        # Remove each reviewed group once. A second decision for it is invalid.
        group = candidates.pop(group_id, None)
        if group is None or decision["fingerprint"] != group["fingerprint"]:
            raise ValueError(f"Stale, duplicate or unknown decision for {group_id}")
        if not isinstance(decision["notes"], str):
            raise ValueError(f"Invalid review notes for {group_id}")
        if decision["decision"] == "reject":
            if not decision["notes"].strip():
                raise ValueError(f"Missing rejection reason for {group_id}")
            continue
        if decision["decision"] != "approve":
            raise ValueError(f"Invalid decision for {group_id}")

        check_approved_group(group)
        training_rows.extend(group["rows"])
        provenance.append({
            "group_id": group_id,
            "split": group["split"],
            "method": group["method"],
            "synthetic": True,
            "decision": decision,
            "problem_hash": manifest["problems"][group_id],
        })

    # Wait until every decision passes before creating any files.
    if not provenance:
        raise ValueError("No approved groups. No SFT file was written.")
    destination.mkdir(parents=True, exist_ok=False)
    write_lines(destination / "sft.jsonl", training_rows)
    write_lines(destination / "provenance.jsonl", provenance)
    save(destination / "manifest.json", manifest)
    return len(provenance)


def read_candidates(path, problem_hashes):
    """Index groups by ID and verify that their contents still match the review page."""
    groups = {}
    for group in read_lines(path):
        group_id = group["group_id"]
        if group_id in groups or group_id not in problem_hashes:
            raise ValueError(f"Duplicate or unknown group {group_id}")
        if group.get("method") != prompts.METHOD or group["split"] != "train":
            raise ValueError(f"Unexpected generation method or split for {group_id}")

        content = {key: value for key, value in group.items() if key != "fingerprint"}
        if pipeline.fingerprint(content) != group["fingerprint"]:
            raise ValueError(f"Altered group {group_id}")
        groups[group_id] = group
    return groups


def check_approved_group(group):
    """Recheck the math and the row format before including an approved group."""
    rows = group["rows"]
    correct = pipeline.number(group["correct_answer"])
    pipeline.review_rows(rows, correct)

    # review_rows has checked that all four rows share these fields.
    first = rows[0]
    if first["group_id"] != group["group_id"] or first["question"] != group["question"]:
        raise ValueError(f"Inconsistent metadata for {group['group_id']}")
    wrong = pipeline.number(first["student_wrong_answer"])
    pipeline.check_verification(group["verification"], correct, wrong)
