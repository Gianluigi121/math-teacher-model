"""Score a tutor candidate using the conditional reward in the research plan.

One candidate is the tutor's response to ONE student attempt. Each candidate
has a diagnosis and hint. The frozen evaluator supplies a single 0–3 adaptation
grade for the two together. Only the hint goes to the student simulator.

Run python3 -B conditional_reward.py for offline checks on synthetic grades.
"""

from math import isclose
from statistics import fmean, pstdev


def score(adaptation, partners, revisions, *, valid=True,
          gate_consistency=True, gate_final=True, retention=0.0):
    """Return one scalar per tutor candidate. Inputs are pregraded.

    adaptation: 0 (wrong), 1 (vague), 2 (right diagnosis, generic hint),
                3 (right diagnosis and actionable hint for this mistake).
    partners: list of (partner adaptation, raw agreement, partner valid)
        for candidates sampled on the paraphrase A′ of A, or B′ of B.
        Raw agreement grades the teaching idea on 0–3 independently of
        quality, including repeated generic advice. Do not gate it twice.
    revisions: list of (demonstrated repair, correct answer) booleans from
        the SAME retry. Use None for unobserved repair (e.g. bare answer).
        Keep unknowns and raw correctness in evaluation logs.
    retention: fraction of agreement credit to keep when either adaptation
        grade is below 3. Disabling gate_consistency always gives full credit
        for agreement between valid candidates.
    valid: mathematically sound hint without solution disclosure. An invalid
        candidate receives -1 in every comparison, a pilot choice.
    """
    if not 0 <= retention <= 1:
        raise ValueError("Retention must be between 0 and 1.")
    if not valid:
        return -1.0
    if adaptation not in range(4) or not partners or not revisions:
        raise ValueError("Expected a 0–3 grade, paraphrase partners and student retries.")

    # Compare the hint with each paraphrase partner. Invalid partners still
    # count in the average, with zero agreement credit.
    consistency = []
    for other_grade, agreement, other_valid in partners:
        if other_grade not in range(4) or agreement not in range(4):
            raise ValueError("Judge grades must be integers from 0 to 3.")
        if not other_valid:
            consistency.append(0.0)
            continue
        weight = 1.0
        if gate_consistency and (adaptation < 3 or other_grade < 3):
            weight = retention
        consistency.append(weight * agreement / 3)

    # A correct final answer earns its bonus only on the same retry as a repair.
    progress = []
    for repaired, correct in revisions:
        if (repaired is not None and type(repaired) is not bool) or type(correct) is not bool:
            raise ValueError("Use True or False, with None allowed for unobserved repair.")
        repair_credit = repaired is True
        final_bonus = correct and (repair_credit or not gate_final)
        progress.append(int(repair_credit) + int(final_bonus))

    # Each of the four terms is worth one quarter of the reward.
    return (adaptation / 3 + fmean(consistency) + fmean(progress)) / 4


def advantages(rewards):
    """Illustrative GRPO normalization across alternatives for ONE exact input."""
    mean = fmean(rewards)
    spread = pstdev(rewards)
    if spread == 0:
        return [0.0 for _ in rewards]
    return [(reward - mean) / spread for reward in rewards]


def check():
    # With full teacher credit the two candidates tie only in the flat control.
    partners = [(3, 3, True)]
    assert score(3, partners, [(True, False)]) == 0.75
    assert score(3, partners, [(False, True)]) == 0.50
    assert score(3, partners, [(None, True)]) == 0.50
    assert score(3, partners, [(False, True)], gate_final=False) == 0.75
    assert score(3, partners, [(True, True)]) == 1.0
    assert score(3, partners, [(True, True)], valid=False) == -1
    # Two batches have identical repair and solve rates, different overlap.
    assert score(3, partners, [(True, True), (False, False)]) == 0.75
    assert score(3, partners, [(True, False), (False, True)]) == 0.625
    # A different valid idea must preserve the student's repair credit.
    assert score(3, [(3, 0, True)], [(True, True)]) == 0.75
    assert score(3, [(2, 3, True)], [(True, True)]) == 0.75
    assert score(3, partners + [(3, 3, False)], [(True, True)]) == 0.875
    assert isclose(score(2, [(2, 3, True)], [(False, False)]), 1 / 6)
    assert advantages([0.75, 0.75]) == [0.0, 0.0]
    assert advantages([0.75, 0.50]) == [1.0, -1.0]


if __name__ == "__main__":
    check()
    print("Conditional reward checks passed.")
