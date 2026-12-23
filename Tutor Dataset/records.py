"""Local inputs, reproducibility records and the human approval boundary."""
from dataclasses import asdict
import json

import prompts
from pipeline import canonical, check_verification, fingerprint, number, pair_input, review_rows


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_lines(path, records, *, overwrite=True):
    with path.open("w" if overwrite else "x", encoding="utf-8") as stream:
        for item in records:
            print(json.dumps(item, ensure_ascii=False, allow_nan=False), file=stream)


def save(path, item):
    path.write_text(json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def select(path, limit, seed):
    """Choose training rows in a repeatable order, including repeated questions."""
    ids = set()
    eligible = []
    for problem in read_lines(path):
        ident, split = problem["id"], problem["split"]
        # Each ID identifies one source row and its four future tutoring examples.
        if not ident or ident in ids:
            raise ValueError(f"Missing or duplicate problem ID {ident!r}")
        ids.add(ident)
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Invalid split for {ident}")
        if split == "train":
            eligible.append(problem)
    if not 1 <= limit <= len(eligible):
        raise ValueError(f"Requested {limit} training questions, found {len(eligible)} eligible")
    eligible.sort(key=lambda p: fingerprint([seed, p["id"]]))
    chosen = eligible[:limit]
    for problem in chosen:
        pair_input(problem)  # Check all selected references before the first paid request.
    return chosen


def begin(directory, kind, problems, settings):
    """Pin the exact problems and configuration for safe resumption."""
    manifest = {
        "kind": kind, "method": prompts.METHOD, "version": prompts.VERSION,
        "settings": asdict(settings),
        "prompt_hash": fingerprint([prompts.REQUEST, prompts.COMMON,
                                    {k: asdict(t) for k, t in prompts.TASKS.items()}]),
        "problems": {p["id"]: fingerprint(p) for p in problems},
        "order": [p["id"] for p in problems],
    }
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Settings, source, mode or prompts changed. This run cannot resume.")
        if kind == "openai" and not (directory / "ledger.sqlite3").is_file():
            raise ValueError("Run ledger missing. Restore it before continuing.")
    else:
        if any(directory.iterdir()):
            raise ValueError("Choose an empty directory for a new run.")
        with path.open("x", encoding="utf-8") as output:
            print(canonical(manifest), file=output)
    (directory / "audit").mkdir(exist_ok=True)


def export(directory, decisions_path, destination):
    """Only complete, unmodified, machine-checked and explicitly approved quartets."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["kind"] != "openai":
        raise ValueError("The scripted demo cannot be exported as SFT data.")
    if manifest.get("method") != prompts.METHOD or manifest.get("version") != prompts.VERSION:
        raise ValueError("Incompatible generation method or version. Keep the original run intact.")
    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    if not isinstance(decisions, list):
        raise ValueError("Expected a JSON list downloaded from review.html")
    groups = {}
    for group in read_lines(directory / "candidates.jsonl"):
        ident = group["group_id"]
        digest = fingerprint({k: v for k, v in group.items() if k != "fingerprint"})
        if (ident in groups or ident not in manifest["problems"]
                or group.get("method") != prompts.METHOD
                or digest != group["fingerprint"] or group["split"] != "train"):
            raise ValueError(f"Duplicate, unrecognized or altered group {ident}")
        groups[ident] = group

    approved, seen = [], set()
    for decision in decisions:
        ident = decision["group_id"]
        if (ident in seen or ident not in groups or decision["decision"] not in ("reject", "approve")
                or decision["fingerprint"] != groups[ident]["fingerprint"]
                or not isinstance(decision["notes"], str)
                or (decision["decision"] == "reject" and not decision["notes"].strip())):
            raise ValueError(f"Stale, duplicate or invalid decision for {ident}")
        seen.add(ident)
        if decision["decision"] == "reject":
            continue
        g = groups[ident]
        correct = number(g["correct_answer"])
        review_rows(g["rows"], correct)
        check_verification(g["verification"], correct, number(g["rows"][0]["student_wrong_answer"]))
        if g["rows"][0]["group_id"] != ident or g["rows"][0]["question"] != g["question"]:
            raise ValueError(f"Inconsistent metadata for {ident}")
        approved.append((g, decision))
    if not approved:
        raise ValueError("No approved groups. No SFT file was written.")

    # Validate everything before creating the output. Never overwrite an earlier export.
    destination.mkdir(parents=True, exist_ok=False)
    write_lines(destination / "sft.jsonl", (r for g, _ in approved for r in g["rows"]))
    write_lines(destination / "provenance.jsonl", (
        dict(group_id=g["group_id"],
             split=g["split"], method=g["method"], synthetic=True, decision=d,
             problem_hash=manifest["problems"][g["group_id"]]) for g, d in approved
    ))
    save(destination / "manifest.json", manifest)
    return len(approved)
