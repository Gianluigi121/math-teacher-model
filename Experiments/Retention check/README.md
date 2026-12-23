# Should we change the consistency bonus during GRPO?

**Feasibility check · December 22, 2026**

**Recommendation.** Keep SFT → GRPO as the main training path. Compare a strict condition, a tuned fixed retention ratio and full consistency credit first. Treat periodic adjustment as an experiment. The small policy test below found no convincing benefit from repeatedly changing the ratio, even though the ratio itself could matter.

## What runs when?

1. **SFT** teaches the tutor to write a short diagnosis and one hint from a single student attempt. Only the hint is shown to the student. Keep a copy of the SFT checkpoint.
2. **GRPO** samples several responses to one exact input, scores them, and updates the tutor. The judge and student stay frozen. A and A′ supply consistency information for each other. They have separate groups of competing hints. B and B′ work the same way.
3. **Optional check during GRPO** asks which ratio to use for a block of updates. Select using fresh student attempts on separate development problems. A scheduled check may leave the ratio unchanged. All training batches still need rewards.

The optimizer learning rate determines the size of parameter updates. Here λ determines how much agreement credit survives when one or both hints fall short of full Adaptation. The student still must demonstrate repair in the same retry to earn the final-answer bonus.

The [scorer](../conditional_reward.py) combines four reward terms. This check tests one global ratio per block selected by simulated repair outcomes.

## What was verified?

- [Arithmetic tests](verify.py) passed 6,144 scoring checks, including unknown repairs, invalid hints, and all discrete grade combinations. In one constructed four-hint group, moving λ from 0.2 to 0.5 reversed the order of two candidates. A common additive shift or positive rescaling of the entire reward group left standardized advantages unchanged.
- [The training simulation](simulate.py) actually updated four policy logits. No LLM was fine-tuned. It tested the control logic with artificial student behavior. No efficacy or transfer result follows for real tutoring.

## Training results

Values are mean **final expected repair percentages** under the specified synthetic student probabilities over 128 independent Monte Carlo replicates per case. The fixed search trains four complete runs and chooses one using validation results at the end. Periodic selection starts four branches from the same current policy every eight training batches, validates them, and continues one. Both searches spend the same abstract budget. The early choice column is a cheaper control that freezes the first selected λ.

| Scenario | Early choice | Tuned fixed | Periodic |
|---|---:|---:|---:|
| All hints fully adapted | 72.02 | 72.02 | 72.02 |
| All strategies equally helpful | 55.00 | 55.00 | 55.00 |
| Popular hint strategy helps | 78.58 | 78.77 | 78.72 |
| Popular hint strategy hurts | 73.41 | 73.42 | 73.41 |
| Helpful family, then unhelpful | 41.62 | 70.75 | 49.60 |
| Unhelpful family, then helpful | 55.28 | 56.11 | 55.28 |

In the helpful case, a hand-set 0.2 reached 76.79% and a fixed 1.0 reached 78.77%. A comparison only against 0.2 would make the periodic approach look more useful than it was. With equal student success rates, 1,659 of 2,048 first-batch groups changed standardized advantages between λ = 0 and λ = 1. Expected repair stayed at 55%. A changed training signal alone does not establish learning gains.

**Why the large gap under a shift?** This stress test deliberately switches problem families after two blocks. Each family has a fixed student response model. Periodic selection validates on the current family. The full fixed search validates at the end on the final family, which is also the evaluation target. Under the helpful-to-unhelpful shift, the periodic policy had already assigned 87% probability to its initial favorite by the switch. It still assigned 55% at the end. Earlier training choices persist.

The validation target also matters. Giving periodic selection access to the final family from the start reduced that gap from 21.15 to 1.15 percentage points. Under the reverse shift, this version scored 56.21% versus 56.11% tuned fixed. No replicate changed λ after block one in that comparison. Neither shift estimates the effect size to expect on a real dataset.

**Noise check.** The main comparison pairs random draws across branches, which forces identical student outcomes in the equal-helpfulness case. When validation draws were independent across branches, **38/128** replicates changed λ after the first block in that same case, even though every strategy had exactly 55% expected repair. The selection threshold is a heuristic. It does not control repeated testing errors.

## Decision before an LLM training run

1. Review the [training questions](../../Tutor%20Dataset/README.md#prepare-gsm8k-and-preview-ten-training-questions) and confirm family boundaries. Reserve separate development families for scoring and untouched families for the final evaluation.
2. Sample four responses per exact student input from the intended checkpoint. Each reviewed development problem gives 16 candidates and 32 paraphrase comparisons. Count valid pairs with incomplete adaptation and positive agreement. If there are none, the ratio has no effect. Repeat this check if the policy changes.
3. At two retries per valid hint, each problem requires up to 32 student revisions. Cache grades, raw pair agreement and individual retry outcomes. Compare standardized advantages for the same candidates across ratios before spending on alternative training runs. Use fresh retries for any predictive check. Raw repair rates on training examples confound the changing policy, task difficulty and other hint qualities.
4. If the ratio affects enough groups to matter, compare no consistency bonus, strict λ = 0, tuned fixed λ, full λ = 1 and periodic selection from the same SFT checkpoint. Keep validity and the final-answer rule identical. Include SFT only and direct GRPO to isolate the value of SFT. Keep the validation family mix stable and representative of the intended use. Record total model calls, training tokens and tuning costs.
5. Decide using repair on untouched problem families, raw final accuracy, invalid or answer-revealing hints and masked transfer to new problems. Report uncertainty across families and variation across training seeds. A frozen simulator tests in-context transfer. Only promote periodic adjustment if it improves on tuned fixed at comparable cost without degrading safeguards.

## Reproduction and interpretation

From this directory, run the following commands with Python 3.11 and NumPy (tested with 2.3.4).

```sh
python3 -B verify.py
python3 -B simulate.py > reproduced.json
diff -u results.json reproduced.json
```

The [saved results](results.json) include per-block selection counts, paired Monte Carlo standard errors, single fixed runs and the sensitivity checks. Slight floating-point differences can occur across platforms.

**Scoring.** For a valid candidate, write the strict reward as H. Let D be the difference between full and strict consistency credit with all other rules held fixed. Then R = H + λD. In [the project scorer](../conditional_reward.py), D equals one quarter of the mean normalized agreement over paraphrase partners, with invalid or fully adapted pairs contributing zero to this difference. Invalid candidates always score −1. The final reward term is averaged over retries after checking each retry separately. The simulation checks vectorized rewards against the project scorer.

**Policy.** The tutor is a single shared four-action softmax with initial probabilities 0.55, 0.15, 0.15, 0.15. All actions are valid. Matching actions on a paraphrase receive full raw agreement, different actions receive zero. Every batch contains four synthetic problems with four wordings, four candidates per wording and two student retries per candidate. Final success given repair has probability 0.8. Each batch produces two clipped gradient passes on one-action responses with clip 0.2, optimizer step 0.25, zero KL penalty and within-input population-standardized advantages. These choices isolate the reward mechanism. The model cannot understand text or condition its policy on problem family.

**Search.** Each grid uses λ in {0, 0.2, 0.5, 1}. The incumbent starts at 0.2. At a selection point, a unique validation winner must exceed the incumbent by more than two paired standard errors. Otherwise retain the incumbent branch. The periodic and full fixed searches each use 160 branch batches and 5,120 student validation trials per replicate. A single prespecified λ needs only 40 batches. Early choice needs 64 batches and 1,024 validation trials. Training randomness is paired across branches, with fresh draws for validation. The simulation evaluates the exact final expected success probability under the stipulated family. It contains no actual held-out text problems.

**Prior work.** [DeepSeekMath §4.1.2](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS2) gives the normalization used here. [GEAR §3.3](https://aclanthology.org/2026.emnlp-main.1933.pdf#page=5) uses fixed retention by edge type and [its limitations](https://aclanthology.org/2026.emnlp-main.1933.pdf#page=10) discuss learning such factors. [PS-GRPO](https://arxiv.org/html/2510.04392#S2.SS2) already uses paraphrase agreement. [DYNAOPT](https://aclanthology.org/2024.lrec-main.483.pdf#page=4) periodically adjusts reward weights using validation data. [DERL](https://arxiv.org/html/2512.13399v3#S3) evaluates alternative reward programs by training separate policies. The research question here is whether conditioning agreement credit on adaptation improves mistake repair and transfer in matched tutoring examples. Periodic tuning alone is a weak novelty claim.
