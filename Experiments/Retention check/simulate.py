"""Synthetic stress test, not a language model or measured student data.

Run python3 -B simulate.py > results.json (requires NumPy). Each seed trains
four fixed-lambda policies and four short branches per block for the periodic
method. Exactly one branch continues per replicate. Both grid searches use
the same total training and validation budgets. No validation draw is reused
to score a training hint. Details and limitations are in README.md.
"""
import json
import numpy as np

GRID = np.array([0., .2, .5, 1.])
N, BLOCKS, STEPS, PROBLEMS, G, K = 128, 5, 8, 4, 4, 2
DEV = 256  # fresh, paired validation trials per branch per block
INIT = np.array([.55, .15, .15, .15])
# Case -> adaptation grades and probability of repairing after each of four
# hint strategies. The frequent strategy has partial adaptation unless stated.
CASES = {
    "all_full": ([3, 3, 3, 3], [.35, .75, .60, .45]),
    "uninformative": ([2, 3, 3, 2], [.55, .55, .55, .55]),
    "popular_helpful": ([2, 3, 3, 2], [.80, .55, .50, .40]),
    "popular_unhelpful": ([2, 3, 3, 2], [.35, .75, .60, .45]),
}
SCHEDULES = {case: [case] * BLOCKS for case in CASES}
# Two stress tests with the family changing after two blocks. The student
# model is fixed within each family. Evaluate the final policy on family 2.
for label, start, end in [
    ("helpful_then_unhelpful", "popular_helpful", "popular_unhelpful"),
    ("unhelpful_then_helpful", "popular_unhelpful", "popular_helpful"),
]:
    SCHEDULES[label] = [start] * 2 + [end] * (BLOCKS-2)


def probs(logits):
    x = np.exp(logits - logits.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def sample(p, draws):
    # Inverse CDF. Same uniform draws for each lambda, separate across seeds.
    return (draws[..., None] >= p.cumsum(-1)[..., :-1]).sum(-1)


def standardize(x):
    z = x - x.mean(-1, keepdims=True)
    sd = np.sqrt(np.mean(z*z, -1, keepdims=True))
    return np.divide(z, sd, out=np.zeros_like(z), where=sd > 1e-12)


def parts(actions, grades, repair, final):
    """Axes: seed, branch, problem, wording (A, A′, B, B′), alternative.
    Identical teaching strategy scores 3/3 agreement, different scores 0/3.
    All hints valid. Each exact prompt is its own group. No A vs B reward.
    """
    peer = actions[:, :, :, [1, 0, 3, 2], :]
    same = actions[..., :, None] == peer[..., None, :]
    full = (grades[actions][..., :, None] == 3) & (grades[peer][..., None, :] == 3)
    progress = (repair.astype(float) + (repair & final)).mean(-1)
    hard = (grades[actions]/3 + (same & full).mean(-1) + progress)/4
    withheld = (same & ~full).mean(-1)/4
    return hard, withheld


def update(logits, actions, adv):
    """One categorical action per hint. Two clipped GRPO passes, KL weight 0.
    The gradient of each active term is ratio * advantage * (onehot - p).
    """
    old = probs(logits)
    hot = np.eye(4)[actions]
    denom = (old[:, :, None, None, None, :] * hot).sum(-1)
    for _ in range(2):
        p = probs(logits)[:, :, None, None, None, :]
        ratio = (p * hot).sum(-1) / denom
        active = np.where(adv > 0, ratio < 1.2, ratio > .8)
        grad = ((ratio * adv * active)[..., None] * (hot - p)).mean((2, 3, 4))
        logits = logits + .25 * grad
    return logits


def train(logits, grades, success, rng):
    # Array axis 1 enumerates the four competing lambdas.
    sizes = (N, 1, PROBLEMS, 4, G)
    diagnostic = None
    for step in range(STEPS):
        a = sample(probs(logits)[:, :, None, None, None, :], rng.random(sizes))
        repaired = rng.random(sizes + (K,)) < success[a][..., None]
        correct = rng.random(sizes + (K,)) < .8  # counts only when repair is true
        hard, d = parts(a, grades, repaired, correct)
        r = hard + GRID[None, :, None, None, None] * d
        adv = standardize(r)
        if step == 0:
            # Only this one batch, before any branch training, is used below.
            changes = np.abs(adv[:, 0] - adv[:, -1]).max(-1) > 1e-9
            strict, loose = r[:, 0], r[:, -1]
            x = strict[..., :, None] - strict[..., None, :]
            y = loose[..., :, None] - loose[..., None, :]
            diagnostic = {
                "n_groups": int(changes.size),
                "raw_reward_moves": int((d[:, 0].max(-1) > 0).sum()),
                "advantages_move": int(changes.sum()),
                "strict_rank_reversal": int(((x*y) < -1e-12).any((-1,-2)).sum()),
            }
        logits = update(logits, a, adv)
    return logits, diagnostic


def validation(logits, success, rng, trials, paired):
    # One new sampled action and one new Bernoulli repair for each validation
    # trial. Common random numbers pair branch results. No training draws here.
    shape = (N, 1 if paired else len(GRID), trials)
    actions = sample(probs(logits)[:, :, None, :], rng.random(shape))
    return rng.random(shape) < success[actions]


def choose(votes, incumbent):
    """Keep incumbent on a tie or weak evidence. The 2.0 threshold is a
    conservative heuristic, not a simultaneous test or a significance claim.
    """
    idx = np.arange(N)
    counts = votes.sum(-1)
    winner = counts.argmax(-1)
    unique = (counts == counts.max(-1, keepdims=True)).sum(-1) == 1
    diff = votes[idx, winner].astype(float) - votes[idx, incumbent]
    se = diff.std(-1, ddof=1) / np.sqrt(diff.shape[-1])
    return np.where(unique & (diff.mean(-1) > 2*se), winner, incumbent)


def summarize(a):
    return {"mean_pct": round(100*a.mean(), 4), "sd_pct": round(100*a.std(ddof=1), 4)}


def run(case, paired=True, validate_on_final=False):
    # Distinct streams for training and held-out validation. Identical seed
    # schedule for all strategies. Rows are independent Monte Carlo replicates.
    idx = np.arange(N)
    fixed = np.broadcast_to(np.log(INIT), (N, len(GRID), 4)).copy()
    chosen = fixed[:, 1]
    selected = np.ones(N, dtype=int)  # lambda=.2 to break an initial tie
    trace = []
    probability = []
    switches = np.zeros(N, dtype=int)
    for block, family in enumerate(SCHEDULES[case]):
        grade, success = [np.array(x) for x in CASES[family]]
        seed = 5100 + block
        fixed, diag = train(fixed, grade, success, np.random.default_rng(seed))
        if block == 0:
            periodic = fixed
            first = diag
        else:
            fork = np.broadcast_to(chosen[:, None, :], fixed.shape)
            periodic, _ = train(fork, grade, success, np.random.default_rng(seed))
        dev_success = np.array(CASES[SCHEDULES[case][-1]][1]) if validate_on_final else success
        val = validation(periodic, dev_success, np.random.default_rng(6100+block), DEV, paired)
        pick = choose(val, selected)
        # Identical policies provide no evidence about retention.
        identical = np.all(np.isclose(periodic, periodic[:, :1], atol=1e-12, rtol=0), axis=(1,2))
        pick = np.where(identical, selected, pick)
        if block == 0:
            first_pick = pick.copy()
        else:
            switches += (pick != selected)
        trace.append(np.bincount(pick, minlength=len(GRID)).tolist())
        chosen = periodic[idx, pick]
        probability.append(round(probs(chosen)[:, 0].mean().item(), 5))
        selected = pick

    # Same number of validation draws as periodic search, spent at the end
    # selecting among the four full fixed-lambda runs. No test observations.
    val = validation(fixed, success, np.random.default_rng(7200), DEV*BLOCKS, paired)
    best_idx = choose(val, np.ones(N, dtype=int))
    if case == "all_full":
        assert np.allclose(fixed, fixed[:, :1])
        best_idx[:] = 1
    # Exact population expectation under the assumed model, no resampling.
    f = probs(fixed) @ success
    tuned = f[idx, best_idx]
    once = f[idx, first_pick]
    adaptive = probs(chosen) @ success
    assert np.allclose(once[switches==0], adaptive[switches==0])
    diff = adaptive - tuned
    if case == "all_full":
        assert np.allclose(f, f[:, :1]) and np.allclose(diff, 0)
        assert first["advantages_move"] == 0 and switches.sum() == 0
    if case == "uninformative":
        assert np.allclose(f, .55) and np.allclose(adaptive, .55)
    return {
        "first_batch_0_vs_1": first,
        "fixed": {str(g): summarize(f[:, j]) for j, g in enumerate(GRID)},
        "pick_after_first_block_then_freeze": summarize(once),
        "tuned_fixed": summarize(tuned), "periodic": summarize(adaptive),
        "periodic_minus_tuned_pp": round(100*diff.mean(), 4),
        "paired_monte_carlo_se_pp": round(100*diff.std(ddof=1)/np.sqrt(N), 4),
        "replicates_switching_after_block_one": int((switches>0).sum()),
        "block_counts_in_grid_order": trace,
        "initially_popular_strategy_probability_after_each_block": probability,
        "tuned_fixed_counts": np.bincount(best_idx, minlength=len(GRID)).tolist(),
    }


def check_implementation():
    # Verify vectorized rewards match the project's scalar function.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from conditional_reward import score, advantages
    rng = np.random.default_rng(1054)
    shape = (2, 1, 3, 4, G)
    a = rng.integers(4, size=shape)
    grade = np.arange(4)
    repairs = rng.random(shape+(K,)) < .5
    finals = rng.random(shape+(K,)) < .5
    h, d = parts(a, grade, repairs, finals)
    for idx in np.ndindex(shape):
        i, j, t, v, k = idx
        partners = [(int(grade[b]), int(3*(b == a[idx])), True) for b in a[i,j,t,v^1]]
        retried = list(zip(repairs[idx].tolist(), finals[idx].tolist()))
        for lam in GRID:
            value = score(int(grade[a[idx]]), partners, retried, retention=lam)
            assert np.isclose(h[idx] + lam * d[idx], value)
    for row in (h + .2*d).reshape(-1,G):
        assert np.allclose(standardize(row), advantages(row.tolist()))
    # Direction check on one group and an exact no-update check.
    logits = np.zeros((1,1,4))
    action = np.arange(4).reshape(1,1,1,1,4)
    adv = np.array([1., 0., 0., -1.]).reshape(action.shape)
    assert np.allclose(update(logits,action,adv*0), logits)
    out = probs(update(logits,action,adv))
    assert out[0,0,0] > .25 > out[0,0,-1]


if __name__ == "__main__":
    check_implementation()
    print(json.dumps({"replicates": N, "blocks": BLOCKS, "steps_per_block": STEPS,
                      "grid": GRID.tolist(), "validation_trials_per_branch_per_block": DEV,
                      "synthetic_only": True,
                      "cases": {case: run(case) for case in SCHEDULES},
                      "independent_validation": {case: run(case, False) for case in SCHEDULES},
                      "validate_on_final_family_from_start": {
                          case: run(case, validate_on_final=True)
                          for case in SCHEDULES if "_then_" in case}},
                     indent=2))
