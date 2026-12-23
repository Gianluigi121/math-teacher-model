"""Scripted offline walkthrough of the algebra example in the research plan.

Only for exercising the code. No model, credentials or dataset are involved.
"""
import prompts

PROBLEM = {
    "id": "walkthrough", "split": "train",
    "question": "Solve 2(x + 4) + 2 = 16 for x.", "correct_answer": "3",
    "correct_solution": "Subtract 2 from both sides to get 2(x + 4) = 14. "
                        "Divide by 2 to get x + 4 = 7, then subtract 4 to get x = 3.",
}

# The reported answer is stored separately. A reviewer can finish either method.
A = ("I expanded the brackets to get 2x + 4 + 2 = 16. I subtracted the extra "
     "numbers to get 2x = 10, then divided both sides by 2.")
B = ("I moved the last term to the right and got 2(x + 4) = 16 + 2. "
     "I divided both sides by 2 to get x + 4 = 9, then subtracted 4.")
PRIMES = {
    A: ("After multiplying out, I had 2x + 4 + 2 = 16. Taking away the numbers "
        "next to the x term left me with 2x = 10. I divided each side by 2."),
    B: ("Putting the last term on the other side gave me 2(x + 4) = 16 + 2. "
        "After dividing each side by 2, I had x + 4 = 9. I took away 4 to get x alone."),
}
ERROR_A = "When expanding the brackets, the student multiplied x by 2 but left the 4 unchanged."
ERROR_B = "The student removed 2 from the left side but added 2 on the right."
HINTS = {
    A: "Which terms inside the parentheses does the outside factor multiply?",
    PRIMES[A]: "When you expand the parentheses, what does the outside number multiply?",
    B: "What operation on both sides would undo the last addition on the left?",
    PRIMES[B]: "How could you remove the last term on the left while keeping the two sides equal?",
}


def scripted(*, key, stage, payload, **unused):
    if stage == "pair":
        return dict(status="accepted", reason="", student_wrong_answer="5", a_work=A, b_work=B)
    if stage == "paraphrase":
        return dict(student_reasoning=PRIMES[payload["student_reasoning"]])
    if stage in ("diagnose", "hint"):
        work = payload["student_reasoning"]
        diagnosis = ERROR_A if work in (A, PRIMES[A]) else ERROR_B
        if stage == "diagnose":
            return dict(teacher_diagnosis=diagnosis, supported=True)
        if payload["teacher_diagnosis"] != diagnosis:
            raise ValueError("The diagnosis does not match this student's work.")
        return dict(teacher_response=HINTS[work])
    if stage == "verify":
        return dict(correct_answer="3", a_answer="5", a_prime_answer="5",
                    b_answer="5", b_prime_answer="5",
                    notes="Scripted check. A and A′ reach 2x = 10 by distributing only to x. "
                          "B and B′ reach x + 4 = 9 by changing the two sides differently. "
                          "Each method gives 5. The hints address distribution and balance respectively.",
                    **dict.fromkeys(prompts.VERIFY.checks, True))
    raise ValueError("Unexpected stage")
