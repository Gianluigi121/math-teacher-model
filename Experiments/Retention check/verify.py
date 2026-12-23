"""Check conditional reward arithmetic and within-input normalization.

Run with python3 -B verify.py. Only the later synthetic training test needs NumPy.
"""
import sys
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from conditional_reward import advantages, score


def check_math():
    # Exhaust the single-pair, single-retry state space with discrete ratings.
    n = 0
    for grade in range(4):
        for peer in range(4):
            for agreement in range(4):
                for valid in (False, True):
                    for peer_valid in (False, True):
                        for repaired in (None, False, True):
                            for correct in (False, True):
                                retry = [(repaired, correct)]
                                row = [(peer, agreement, peer_valid)]
                                hard = score(grade, row, retry, valid=valid)
                                off = score(grade, row, retry, valid=valid, gate_consistency=False)
                                slope = agreement/12 if valid and peer_valid and min(grade, peer)<3 else 0
                                assert isclose(off, hard + slope)
                                for lam in (0, .2, .5, 1):
                                    r = score(grade, row, retry, retention=lam, valid=valid)
                                    assert isclose(r, hard + lam*slope)
                                    n += 1
    print(f"Scoring checks: {n} passed, including invalid hints and unknown repairs.")
    # A group's raw rewards can move without changing ANY standardized advantage.
    base, d = [.25, .5, .75, .75], [.125] * 4
    shifted = [v + u for v, u in zip(base, d)]
    assert advantages(shifted) == advantages(base)
    for lam in (.1, .2, .5, 1.):
        assert all(isclose(x, y) for x,y in zip(advantages([lam*x for x in base]), advantages(base)))
    # One eligible rank reversal with the actual score(), including a fixed peer.
    # Four candidates for one exact input. Same 2/3 peer and valid in every row.
    # Each candidate has two synthetic retries. Only the first pair agrees.
    rows = [(2, 3, [(True, False), (False, False)]),
            (3, 0, [(True, False), (False, False)]),
            (1, 0, [(False, False), (False, False)]),
            (3, 0, [(True, True), (False, False)])]
    for lam in (.2, .5):
        r = [score(g, [(2, c, True)], retries, retention=lam) for g, c, retries in rows]
        assert (r[0] > r[1]) == (lam == .5)
        print(f"Mixed group, lambda {lam}: rewards {[round(x,4) for x in r]}, "
              f"advantages {[round(x,4) for x in advantages(r)]}")


if __name__ == "__main__":
    check_math()
