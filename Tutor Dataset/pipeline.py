"""Direct construction of a pair of mistakes, their paraphrases and tutoring targets.

All model access goes through the supplied client. The same code works offline
with a scripted test double. Only the final seven fields enter the SFT file.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import re
import unicodedata

import prompts

FIELDS = ("group_id", "variant", "question", "student_wrong_answer",
          "student_reasoning", "teacher_diagnosis", "teacher_response")
VARIANTS = ("A", "A′", "B", "B′")
_NUMBER = r"[+-]?(?:\d+/\d+|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
TOKENS = re.compile(r"(?<![\d.])" + _NUMBER + r"(?!\d|\.\d)")
OPERATORS = re.compile(r"[+*/×÷=<>−-]")


def number(text):
    """Exact comparisons for numeric answers. Never guess a unit or evaluate code."""
    if not isinstance(text, str) or len(text) > 100:
        return None
    text = text.strip().replace("−", "-")
    if not re.fullmatch(_NUMBER, text, re.ASCII):
        return None
    try:
        return Fraction(text.replace(",", ""))
    except (ZeroDivisionError, ValueError):
        return None


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(obj):
    return sha256(canonical(obj).encode("utf-8")).hexdigest()


def normalized_work(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", "", text).strip(".,!?\"'“”")


@dataclass(frozen=True)
class Settings:
    writer: str = "gpt-6.2-sol"
    reviewer: str = "gpt-6.2-astra"


def pair_input(problem):
    """Only the pair writer gets the private source solution and key."""
    if problem["split"] != "train":
        raise ValueError("Only train questions may enter this pilot")
    if not isinstance(problem.get("question"), str) or not problem["question"].strip():
        raise ValueError("Missing question for " + problem["id"])
    if number(problem["correct_answer"]) is None:
        raise ValueError("Missing numeric key for " + problem["id"])
    if not isinstance(problem.get("correct_solution"), str) or not problem["correct_solution"].strip():
        raise ValueError("Missing reference solution for " + problem["id"])
    return {k: problem[k] for k in ("question", "correct_answer", "correct_solution")}


def check_work(works):
    """Screen paraphrases before requesting diagnoses."""
    def symbols(text):
        # Ignore ordinary hyphens between words while keeping mathematical signs.
        return OPERATORS.findall(re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z]{2,}\b)", "", text))

    if len(set(map(normalized_work, works))) != len(works):
        raise ValueError("Duplicate reasoning")
    for original, prime in ((works[0], works[1]), (works[2], works[3])):
        if TOKENS.findall(original) != TOKENS.findall(prime):
            raise ValueError("Paraphrase changed numbers")
        if symbols(original) != symbols(prime):
            raise ValueError("Paraphrase changed mathematical symbols")


def check_hint(hint, correct):
    hint = hint.strip()
    if len(hint) < 2 or hint.count("?") != 1 or not hint.endswith("?"):
        raise ValueError("Expected one question")
    if any(number(token) == correct for token in TOKENS.findall(hint.replace("−", "-"))):
        raise ValueError("Possible answer disclosure")


def review_rows(rows, correct):
    """Deterministic screens. Meaning, equivalent disclosures and quality need review."""
    if len(rows) != 4 or tuple(r["variant"] for r in rows) != VARIANTS:
        raise ValueError("Incomplete quartet or variant order")
    for row in rows:
        if set(row) != set(FIELDS) or not all(isinstance(v, str) and v.strip()
                                              for v in row.values()):
            raise ValueError("Incorrect seven-field schema")
    for field in ("group_id", "question", "student_wrong_answer"):
        if len({r[field] for r in rows}) != 1:
            raise ValueError("Mismatched " + field)
    wrong = number(rows[0]["student_wrong_answer"])
    if wrong is None or correct is None or wrong == correct:
        raise ValueError("Expected a common, incorrect numeric answer")
    check_work([r["student_reasoning"] for r in rows])
    for row in rows:
        check_hint(row["teacher_response"], correct)
    for field in ("teacher_diagnosis", "teacher_response"):
        a = {normalized_work(r[field]) for r in rows[:2]}
        b = {normalized_work(r[field]) for r in rows[2:]}
        if a & b:
            raise ValueError(f"Identical {field} for different mistakes")


def check_verification(verification, correct, wrong):
    """Repeat the same acceptance checks when exporting approved groups."""
    if number(verification["correct_answer"]) != correct:
        raise ValueError("Reviewer disagrees with the source key")
    for field in ("a_answer", "a_prime_answer", "b_answer", "b_prime_answer"):
        if number(verification[field]) != wrong:
            raise ValueError(f"Reviewer could not reconstruct {field}")
    failed = [k for k in prompts.VERIFY.checks if verification[k] is not True]
    if failed:
        raise ValueError("Reviewer rejected " + ", ".join(failed))


def generate(problem, settings, client):
    """One question produces at most one four-row candidate for human review."""
    source = pair_input(problem)
    question = source["question"]
    correct = number(source["correct_answer"])
    group_id = problem["id"]
    stats = Counter()
    report = dict(problem=problem, method=prompts.METHOD, stages=[], stats=stats,
                  rejection=None, candidate=None)

    def ask(stage, slot, **payload):
        # Labels and IDs in the local key never enter the writer's messages.
        model = settings.reviewer if stage == "verify" else settings.writer
        task = prompts.TASKS[stage]
        result = client(key=f"{group_id}:{stage}:{slot}",
                        **task.request(stage, model, payload))
        if (not isinstance(result, dict) or set(result) != set(task.strings + task.checks)
                or any(not isinstance(result[k], str) for k in task.strings)
                or any(type(result[k]) is not bool for k in task.checks)):
            raise RuntimeError(f"Invalid {stage} response for {group_id}")
        result = {k: v.strip() if isinstance(v, str) else v for k, v in result.items()}
        if stage != "pair" and any(not result[k] for k in task.strings):
            raise RuntimeError(f"Empty {stage} response for {group_id}")
        report["stages"].append(dict(stage=stage, slot=slot, output=result))
        stats[stage] += 1
        return result

    def reject(stage, reason):
        report["rejection"] = dict(stage=stage, reason=str(reason))
        stats["rejected_" + stage] = 1
        return report

    # 1. Directly request two plausible mistakes with one shared wrong answer.
    pair = ask("pair", "AB", **source)
    if pair["status"] == "rejected":
        return reject("pair", pair["reason"] or "No plausible pair")
    if pair["status"] != "accepted" or pair["reason"]:
        return reject("pair", "Invalid pair status or conflicting reason")
    answer = pair["student_wrong_answer"]
    wrong = number(answer)
    if wrong is None or wrong == correct:
        return reject("pair", "Expected an incorrect numeric answer")
    a, b = pair["a_work"], pair["b_work"]
    if not normalized_work(a) or not normalized_work(b) or normalized_work(a) == normalized_work(b):
        return reject("pair", "Empty or duplicated original work")

    # 2. One original at a time. Keep the answer and help request fixed.
    works = []
    for label, work in (("A", a), ("B", b)):
        prime = ask("paraphrase", label, question=question, student_reasoning=work)
        works.extend((work, prime["student_reasoning"]))
    try:
        check_work(works)
    except ValueError as error:
        return reject("paraphrase", error)

    # 3. Each diagnosis must stand on the evidence in just one attempt.
    rows = []
    for variant, work in zip(VARIANTS, works):
        inputs = dict(question=question, student_wrong_answer=answer, student_reasoning=work)
        finding = ask("diagnose", variant, **inputs, request=prompts.REQUEST)
        if not finding["supported"]:
            return reject("diagnose", finding["teacher_diagnosis"])
        rows.append(dict(group_id=group_id, variant=variant, **inputs,
                         teacher_diagnosis=finding["teacher_diagnosis"]))

    # 4. Write the public hint from the private diagnosis for this student.
    for row in rows:
        inputs = {k: row[k] for k in ("question", "student_wrong_answer",
                                      "student_reasoning", "teacher_diagnosis")}
        hint = ask("hint", row["variant"], **inputs, request=prompts.REQUEST)
        row["teacher_response"] = hint["teacher_response"]
        try:
            check_hint(row["teacher_response"], correct)
        except ValueError as error:
            return reject("hint", error)
    try:
        review_rows(rows, correct)
    except ValueError as error:
        return reject("hint", error)

    # 5. Withhold the key and submitted answers. Check the reconstructed values locally.
    attempts = [{k: r[k] for k in ("variant", "student_reasoning", "teacher_diagnosis",
                                    "teacher_response")} for r in rows]
    audit = ask("verify", "all", question=question, attempts=attempts, request=prompts.REQUEST)
    try:
        check_verification(audit, correct, wrong)
    except ValueError as error:
        return reject("verify", error)

    group = dict(group_id=group_id, question=question, split=problem["split"],
                 correct_answer=source["correct_answer"], method=prompts.METHOD,
                 rows=rows, verification=audit)
    group["fingerprint"] = fingerprint(group)
    report["candidate"] = group
    stats["ready_for_review"] = 1
    return report
