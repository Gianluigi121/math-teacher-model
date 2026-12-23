"""Test fixed and periodically adjusted rewards with synthetic students.

Run python3 -B simulate.py > results.json (requires NumPy). Each seed trains
four fixed-lambda policies and four short branches per block for the periodic
method. Exactly one branch continues per replicate. Both grid searches use
the same total training and validation budgets. No validation draw is reused
to score a training hint. Details and limitations are in README.md.
"""
import json
import numpy as np

GRID = np.array([0.0, 0.2, 0.5, 1.0])  # competing retention values
REPLICATES = 128
BLOCKS = 5
STEPS = 8  # training batches per block
PROBLEMS = 4  # problems per batch
CANDIDATES = 4  # competing hints for each wording
RETRIES = 2  # student retries per hint
VALIDATION_TRIALS = 256  # per branch per block
INITIAL_POLICY = np.array([0.55, 0.15, 0.15, 0.15])
PARTNER = [1, 0, 3, 2]  # A ↔ A′ and B ↔ B′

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
    SCHEDULES[label] = [start] * 2 + [end] * (BLOCKS - 2)


def probs(logits):
    """Convert each policy's logits to probabilities over hint strategies."""
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def sample(p, draws):
    # Each draw picks the interval between two cumulative probabilities.
    boundaries = p.cumsum(axis=-1)[..., :-1]
    return (draws[..., None] >= boundaries).sum(axis=-1)


def standardize(x):
    """Compute advantages within each wording. Tied rewards give zero."""
    centered = x - x.mean(axis=-1, keepdims=True)
    spread = np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True))
    return np.divide(centered, spread, out=np.zeros_like(centered), where=spread > 1e-12)


def parts(actions, grades, repair, final):
    """Axes: seed, branch, problem, wording (A, A′, B, B′), alternative.
    Identical teaching strategy scores 3/3 agreement, different scores 0/3.
    All hints valid. Each exact prompt is its own group. No A vs B reward.
    """
    # Compare each hint against every candidate for the paired wording.
    peers = actions[..., PARTNER, :]
    agree = actions[..., :, None] == peers[..., None, :]
    adaptation = grades[actions]
    both_targeted = (adaptation[..., :, None] == 3) & (grades[peers][..., None, :] == 3)

    progress = (repair.astype(float) + (repair & final)).mean(axis=-1)
    consistency = (agree & both_targeted).mean(axis=-1)
    strict = (adaptation / 3 + consistency + progress) / 4
    withheld = (agree & ~both_targeted).mean(axis=-1) / 4
    return strict, withheld


def update(logits, actions, adv):
    """One categorical action per hint. Two clipped GRPO passes, KL weight 0.
    The gradient of each active term is ratio * advantage * (onehot - p).
    """
    one_hot = np.eye(4)[actions]
    original = probs(logits)[:, :, None, None, None, :]
    old_probability = (original * one_hot).sum(axis=-1)
    for _ in range(2):
        current = probs(logits)[:, :, None, None, None, :]
        ratio = (current * one_hot).sum(axis=-1) / old_probability
        active = np.where(adv > 0, ratio < 1.2, ratio > 0.8)
        weight = ratio * adv * active
        gradient = (weight[..., None] * (one_hot - current)).mean(axis=(2, 3, 4))
        logits = logits + 0.25 * gradient
    return logits


def train(logits, grades, success, rng):
    """Train one block. Branches share random draws for a fair comparison."""
    # The size-1 branch axis lets NumPy reuse each draw across the grid.
    shape = (REPLICATES, 1, PROBLEMS, len(PARTNER), CANDIDATES)
    retention = GRID[None, :, None, None, None]
    diagnostic = None
    for step in range(STEPS):
        policy = probs(logits)[:, :, None, None, None, :]
        actions = sample(policy, rng.random(shape))
        repaired = rng.random(shape + (RETRIES,)) < success[actions][..., None]
        correct = rng.random(shape + (RETRIES,)) < 0.8  # credited only after repair
        strict, withheld = parts(actions, grades, repaired, correct)
        rewards = strict + retention * withheld
        advantages = standardize(rewards)
        if step == 0:
            # Compare candidate rankings at the two ends of the grid.
            changes = np.abs(advantages[:, 0] - advantages[:, -1]).max(axis=-1) > 1e-9
            low, high = rewards[:, 0], rewards[:, -1]
            low_gap = low[..., :, None] - low[..., None, :]
            high_gap = high[..., :, None] - high[..., None, :]
            reversal = low_gap * high_gap < -1e-12
            diagnostic = {
                "n_groups": int(changes.size),
                "raw_reward_moves": int((withheld[:, 0].max(axis=-1) > 0).sum()),
                "advantages_move": int(changes.sum()),
                "strict_rank_reversal": int(reversal.any(axis=(-1, -2)).sum()),
            }
        logits = update(logits, actions, advantages)
    return logits, diagnostic


def validation(logits, success, rng, trials, paired):
    # One new sampled action and one new Bernoulli repair for each validation
    # trial. Common random numbers pair branch results. No training draws here.
    shape = (REPLICATES, 1 if paired else len(GRID), trials)
    actions = sample(probs(logits)[:, :, None, :], rng.random(shape))
    return rng.random(shape) < success[actions]


def choose(votes, incumbent):
    """Keep incumbent on a tie or weak evidence. The 2.0 threshold is a
    conservative heuristic, not a simultaneous test or a significance claim.
    """
    rows = np.arange(REPLICATES)
    counts = votes.sum(axis=-1)
    winner = counts.argmax(axis=-1)
    tied_for_best = counts == counts.max(axis=-1, keepdims=True)
    unique = tied_for_best.sum(axis=-1) == 1
    gain = votes[rows, winner].astype(float) - votes[rows, incumbent]
    standard_error = gain.std(axis=-1, ddof=1) / np.sqrt(gain.shape[-1])
    switch = unique & (gain.mean(axis=-1) > 2 * standard_error)
    return np.where(switch, winner, incumbent)


def summarize(a):
    return {"mean_pct": round(100 * a.mean(), 4), "sd_pct": round(100 * a.std(ddof=1), 4)}


def run(case, paired=True, validate_on_final=False):
    """Compare fixed retention, a single early choice and periodic selection."""
    schedule = SCHEDULES[case]
    final_success = np.array(CASES[schedule[-1]][1])
    rows = np.arange(REPLICATES)
    fixed = np.broadcast_to(np.log(INITIAL_POLICY), (REPLICATES, len(GRID), 4)).copy()
    initial_choice = np.ones(REPLICATES, dtype=int)  # grid index 1 means retention 0.2
    selected = initial_choice
    selection_counts = []
    popular_probability = []
    switches = np.zeros(REPLICATES, dtype=int)

    for block, family in enumerate(schedule):
        grades, success = map(np.array, CASES[family])
        # Fixed policies train continuously. The periodic branches restart
        # from the previous winner with matching draws for this block.
        seed = 5100 + block
        fixed, diagnostic = train(fixed, grades, success, np.random.default_rng(seed))
        if block == 0:
            periodic = fixed
            first_batch = diagnostic
        else:
            branches = np.broadcast_to(chosen[:, None, :], fixed.shape)
            periodic, _ = train(branches, grades, success, np.random.default_rng(seed))

        validation_success = final_success if validate_on_final else success
        validation_rng = np.random.default_rng(6100 + block)
        votes = validation(periodic, validation_success, validation_rng, VALIDATION_TRIALS, paired)
        pick = choose(votes, selected)
        # Identical policies provide no evidence about retention.
        identical = np.all(np.isclose(periodic, periodic[:, :1], atol=1e-12, rtol=0), axis=(1, 2))
        pick = np.where(identical, selected, pick)
        if block == 0:
            first_pick = pick
        else:
            switches += pick != selected
        selection_counts.append(np.bincount(pick, minlength=len(GRID)).tolist())
        chosen = periodic[rows, pick]
        popular_probability.append(round(probs(chosen)[:, 0].mean().item(), 5))
        selected = pick

    # The fixed search spends the same total validation budget at the end.
    votes = validation(fixed, final_success, np.random.default_rng(7200),
                       VALIDATION_TRIALS * BLOCKS, paired)
    best_fixed = choose(votes, initial_choice)
    if case == "all_full":
        assert np.allclose(fixed, fixed[:, :1])
        best_fixed = initial_choice

    # Compute exact expected repair probabilities on the final family.
    fixed_rates = probs(fixed) @ final_success
    tuned = fixed_rates[rows, best_fixed]
    once = fixed_rates[rows, first_pick]
    adaptive = probs(chosen) @ final_success
    difference = adaptive - tuned
    assert np.allclose(once[switches == 0], adaptive[switches == 0])
    if case == "all_full":
        assert np.allclose(fixed_rates, fixed_rates[:, :1]) and np.allclose(difference, 0)
        assert first_batch["advantages_move"] == 0 and switches.sum() == 0
    if case == "uninformative":
        assert np.allclose(fixed_rates, 0.55) and np.allclose(adaptive, 0.55)
    return {
        "first_batch_0_vs_1": first_batch,
        "fixed": {str(value): summarize(fixed_rates[:, i]) for i, value in enumerate(GRID)},
        "pick_after_first_block_then_freeze": summarize(once),
        "tuned_fixed": summarize(tuned), "periodic": summarize(adaptive),
        "periodic_minus_tuned_pp": round(100 * difference.mean(), 4),
        "paired_monte_carlo_se_pp": round(100 * difference.std(ddof=1) / np.sqrt(REPLICATES), 4),
        "replicates_switching_after_block_one": int((switches > 0).sum()),
        "block_counts_in_grid_order": selection_counts,
        "initially_popular_strategy_probability_after_each_block": popular_probability,
        "tuned_fixed_counts": np.bincount(best_fixed, minlength=len(GRID)).tolist(),
    }


def check_implementation():
    # Verify vectorized rewards match the project's scalar function.
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from conditional_reward import score, advantages
    rng = np.random.default_rng(1054)
    shape = (2, 1, 3, len(PARTNER), CANDIDATES)
    actions = rng.integers(4, size=shape)
    grades = np.arange(4)
    repairs = rng.random(shape + (RETRIES,)) < 0.5
    finals = rng.random(shape + (RETRIES,)) < 0.5
    strict, withheld = parts(actions, grades, repairs, finals)
    for index in np.ndindex(shape):
        replicate, branch, problem, wording, _ = index
        action = actions[index]
        peers = actions[replicate, branch, problem, PARTNER[wording]]
        partners = [(int(grades[peer]), 3 if peer == action else 0, True) for peer in peers]
        retries = list(zip(repairs[index].tolist(), finals[index].tolist()))
        for retention in GRID:
            expected = score(int(grades[action]), partners, retries, retention=retention)
            assert np.isclose(strict[index] + retention * withheld[index], expected)
    for row in (strict + 0.2 * withheld).reshape(-1, CANDIDATES):
        assert np.allclose(standardize(row), advantages(row.tolist()))
    # Direction check on one group and an exact no-update check.
    logits = np.zeros((1, 1, 4))
    actions = np.arange(4).reshape(1, 1, 1, 1, 4)
    adv = np.array([1.0, 0.0, 0.0, -1.0]).reshape(actions.shape)
    assert np.allclose(update(logits, actions, adv * 0), logits)
    updated = probs(update(logits, actions, adv))
    assert updated[0, 0, 0] > 0.25 > updated[0, 0, -1]


if __name__ == "__main__":
    check_implementation()
    results = {
        "replicates": REPLICATES,
        "blocks": BLOCKS,
        "steps_per_block": STEPS,
        "grid": GRID.tolist(),
        "validation_trials_per_branch_per_block": VALIDATION_TRIALS,
        "synthetic_only": True,
        "cases": {case: run(case) for case in SCHEDULES},
        "independent_validation": {case: run(case, paired=False) for case in SCHEDULES},
        "validate_on_final_family_from_start": {
            case: run(case, validate_on_final=True) for case in SCHEDULES if "_then_" in case
        },
    }
    print(json.dumps(results, indent=2))
