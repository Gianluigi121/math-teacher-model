"""Turn one math problem into four tutoring examples for human review."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import re
import unicodedata

import prompts


@dataclass(frozen=True)
class Settings:
    writer: str = "gpt-6.2-sol"
    reviewer: str = "gpt-6.2-astra"


VARIANTS = ("A", "A′", "B", "B′")
FIELDS = (
    "group_id", "variant", "question", "student_wrong_answer",
    "student_reasoning", "teacher_diagnosis", "teacher_response",
)


class RejectedGroup(ValueError):
    """This question failed a quality check. The run can continue with the next one."""


def generate(problem, settings, client):
    """Process one prepared training row and record its replies and outcome."""
    group_id = problem["id"]
    stages = []
    stats = Counter()
    report = {
        "problem": problem,
        "method": prompts.METHOD,
        "stages": stages,
        "stats": stats,
        "rejection": None,
        "candidate": None,
    }

    def ask(stage, slot, **payload):
        """Run one prompt and return its reply as a dictionary."""
        key = f"{group_id}:{stage}:{slot}"
        model = settings.reviewer if stage == "verify" else settings.writer

        task = prompts.TASKS[stage]
        request = task.request(stage, model, payload)
        reply = client(key=key, **request)
        result = task.parse_reply(reply, stage, group_id)

        stages.append({"stage": stage, "slot": slot, "output": result})
        stats[stage] += 1
        return result

    # A failed quality check skips this question. API and budget errors stop the run.
    try:
        report["candidate"] = build_group(problem, ask)
        stats["ready_for_review"] = 1
    except RejectedGroup as error:
        stage = stages[-1]["stage"]
        report["rejection"] = {"stage": stage, "reason": str(error)}
        stats["rejected_" + stage] = 1
    return report


def build_group(problem, ask):
    """Build A, A′, B and B′ from one question."""

    # 1. Generate two different mistakes with the same wrong answer.
    question = problem["question"]
    correct = number(problem["correct_answer"])
    pair = ask(
        "pair", "AB",
        question=question,
        correct_answer=problem["correct_answer"],
        correct_solution=problem["correct_solution"],
    )
    check_pair(pair, correct)
    wrong_answer = pair["student_wrong_answer"]

    # 2. Paraphrase each attempt, keeping the order A, A′, B, B′.
    reasoning = []
    for variant, original in (("A", pair["a_work"]), ("B", pair["b_work"])):
        reply = ask("paraphrase", variant, question=question, student_reasoning=original)
        reasoning.extend([original, reply["student_reasoning"]])
    check_work(reasoning)

    # 3. Diagnose each attempt independently.
    rows = []
    for variant, work in zip(VARIANTS, reasoning):
        student = {
            "question": question,
            "student_wrong_answer": wrong_answer,
            "student_reasoning": work,
        }
        diagnosis = ask("diagnose", variant, **student, request=prompts.REQUEST)
        if not diagnosis["supported"]:
            raise RejectedGroup(diagnosis["teacher_diagnosis"])
        rows.append({
            "group_id": problem["id"],
            "variant": variant,
            **student,
            "teacher_diagnosis": diagnosis["teacher_diagnosis"],
        })

    # 4. Turn each diagnosis into one guiding question.
    for row in rows:
        hint = ask(
            "hint", row["variant"],
            question=question,
            student_wrong_answer=wrong_answer,
            student_reasoning=row["student_reasoning"],
            teacher_diagnosis=row["teacher_diagnosis"],
            request=prompts.REQUEST,
        )
        row["teacher_response"] = hint["teacher_response"]
        check_hint(row["teacher_response"], correct)
    check_group(rows, correct)

    # 5. Verify all four attempts without showing the answers.
    visible_fields = ("variant", "student_reasoning", "teacher_diagnosis", "teacher_response")
    attempts = [{field: row[field] for field in visible_fields} for row in rows]
    verification = ask("verify", "all", question=question, attempts=attempts, request=prompts.REQUEST)
    check_verification(verification, correct, number(wrong_answer))

    group = {
        "group_id": problem["id"],
        "question": question,
        "split": problem["split"],
        "correct_answer": problem["correct_answer"],
        "method": prompts.METHOD,
        "rows": rows,
        "verification": verification,
    }
    group["fingerprint"] = fingerprint(group)
    return group


def check_pair(pair, correct):
    if pair["status"] == "rejected":
        raise RejectedGroup(pair["reason"] or "No plausible pair")
    if pair["status"] != "accepted" or pair["reason"]:
        raise RejectedGroup("Invalid pair status or conflicting reason")

    wrong = number(pair["student_wrong_answer"])
    if wrong is None or wrong == correct:
        raise RejectedGroup("Expected an incorrect numeric answer")
    a = normalized_work(pair["a_work"])
    b = normalized_work(pair["b_work"])
    if not a or not b or a == b:
        raise RejectedGroup("Empty or duplicated original work")


def check_work(works):
    """Allow different wording but preserve the numbers and operations in each pair."""
    if len({normalized_work(work) for work in works}) != len(works):
        raise RejectedGroup("Duplicate reasoning")

    a, a_prime, b, b_prime = works
    for original, paraphrase in ((a, a_prime), (b, b_prime)):
        if TOKENS.findall(original) != TOKENS.findall(paraphrase):
            raise RejectedGroup("Paraphrase changed numbers")
        if math_symbols(original) != math_symbols(paraphrase):
            raise RejectedGroup("Paraphrase changed mathematical symbols")


def check_hint(hint, correct):
    hint = hint.strip()
    if len(hint) < 2 or hint.count("?") != 1 or not hint.endswith("?"):
        raise RejectedGroup("Expected one question")
    for token in TOKENS.findall(hint.replace("−", "-")):
        if number(token) == correct:
            raise RejectedGroup("Possible answer disclosure")


def check_group(rows, correct):
    """Check what the four rows must share and where their feedback must differ."""
    if len(rows) != 4 or tuple(row["variant"] for row in rows) != VARIANTS:
        raise RejectedGroup("Incomplete quartet or variant order")
    for row in rows:
        if set(row) != set(FIELDS):
            raise RejectedGroup("Incorrect seven-field schema")
        for value in row.values():
            if not isinstance(value, str) or not value.strip():
                raise RejectedGroup("Incorrect seven-field schema")

    for field in ("group_id", "question", "student_wrong_answer"):
        if len({row[field] for row in rows}) != 1:
            raise RejectedGroup("Mismatched " + field)
    wrong = number(rows[0]["student_wrong_answer"])
    if wrong is None or correct is None or wrong == correct:
        raise RejectedGroup("Expected a common, incorrect numeric answer")

    # A and A′ can share feedback. A and B must address different mistakes.
    for field in ("teacher_diagnosis", "teacher_response"):
        a = {normalized_work(row[field]) for row in rows[:2]}
        b = {normalized_work(row[field]) for row in rows[2:]}
        if a.intersection(b):
            raise RejectedGroup(f"Identical {field} for different mistakes")


def review_rows(rows, correct):
    """Recheck saved rows at export. Generation checks each step as it happens."""
    check_group(rows, correct)
    check_work([row["student_reasoning"] for row in rows])
    for row in rows:
        check_hint(row["teacher_response"], correct)


def check_verification(verification, correct, wrong):
    """Compare the reviewer's independent answers and require every quality check."""
    if number(verification["correct_answer"]) != correct:
        raise RejectedGroup("Reviewer disagrees with the source key")
    for field in ("a_answer", "a_prime_answer", "b_answer", "b_prime_answer"):
        if number(verification[field]) != wrong:
            raise RejectedGroup(f"Reviewer could not reconstruct {field}")
    failed = [field for field in prompts.VERIFY.checks if verification[field] is not True]
    if failed:
        raise RejectedGroup("Reviewer rejected " + ", ".join(failed))


_NUMBER = r"[+-]?(?:\d+/\d+|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
TOKENS = re.compile(r"(?<![\d.])" + _NUMBER + r"(?!\d|\.\d)")
OPERATORS = re.compile(r"[+*/×÷=<>−-]")


def number(text):
    """Compare integers, decimals and fractions exactly. Never evaluate an expression."""
    if not isinstance(text, str) or len(text) > 100:
        return None
    text = text.strip().replace("−", "-")
    if not re.fullmatch(_NUMBER, text, re.ASCII):
        return None
    try:
        return Fraction(text.replace(",", ""))
    except (ZeroDivisionError, ValueError):
        return None


def math_symbols(text):
    # Ignore ordinary hyphens between words while keeping mathematical signs.
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z]{2,}\b)", "", text)
    return OPERATORS.findall(text)


def normalized_work(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", "", text).strip(".,!?\"'“”")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def fingerprint(obj):
    """Identify the exact content of a problem, prompt set or reviewed group."""
    return sha256(canonical(obj).encode("utf-8")).hexdigest()
