"""Check conditional reward arithmetic and within-input normalization.

Run with python3 -B verify.py. Only the later synthetic training test needs NumPy.
"""
import sys
from itertools import product
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from conditional_reward import advantages, score


def check_math():
    # Try every combination of grades, validity flags and student outcomes.
    grades = product(range(4), repeat=3)
    validity = product((False, True), repeat=2)
    retries = product((None, False, True), (False, True))
    checks = 0
    for ratings, flags, retry in product(grades, validity, retries):
        grade, peer_grade, agreement = ratings
        valid, peer_valid = flags
        partners = [(peer_grade, agreement, peer_valid)]
        strict = score(grade, partners, [retry], valid=valid)
        full = score(grade, partners, [retry], valid=valid, gate_consistency=False)

        # Retention can restore at most the agreement term, worth 1/4.
        withheld = 0
        if valid and peer_valid and min(grade, peer_grade) < 3:
            withheld = (agreement / 3) / 4
        assert isclose(full, strict + withheld)
        for retention in (0, 0.2, 0.5, 1):
            reward = score(grade, partners, [retry], valid=valid, retention=retention)
            assert isclose(reward, strict + retention * withheld)
            checks += 1
    print(f"Scoring checks: {checks} passed, including invalid hints and unknown repairs.")

    # A common shift or positive rescaling preserves standardized advantages.
    base = [0.25, 0.5, 0.75, 0.75]
    expected = advantages(base)
    assert advantages([value + 0.125 for value in base]) == expected
    for scale in (0.1, 0.2, 0.5, 1.0):
        scaled = advantages([scale * value for value in base])
        assert all(isclose(x, y) for x, y in zip(scaled, expected))

    # Four candidates share a partner graded 2/3. Only the first candidate
    # agrees with it, so increasing retention can move it ahead of the second.
    rows = [(2, 3, [(True, False), (False, False)]),
            (3, 0, [(True, False), (False, False)]),
            (1, 0, [(False, False), (False, False)]),
            (3, 0, [(True, True), (False, False)])]
    for retention in (0.2, 0.5):
        rewards = [score(grade, [(2, agreement, True)], attempts, retention=retention)
                   for grade, agreement, attempts in rows]
        assert (rewards[0] > rewards[1]) == (retention == 0.5)
        print(f"Mixed group, lambda {retention}: rewards {[round(x, 4) for x in rewards]}, "
              f"advantages {[round(x, 4) for x in advantages(rewards)]}")


if __name__ == "__main__":
    check_math()
