# Building a math tutor dataset

This folder prepares training examples for a math tutor. You can try the demo and run every test offline. Only `tutor.py run` can send paid requests.

## Where to start reading

| Step | Start here | What comes out |
| --- | --- | --- |
| Prepare GSM8K | [intake.py](intake.py) → `prepare()` | One file of questions with train, validation and test labels |
| Choose questions | [tutor.py](tutor.py) → `main()` calls [records.py](records.py) → `select()` | A sample of training rows |
| Generate examples | [pipeline.py](pipeline.py) → `build_group()` | Four attempts with diagnoses and hints, or a reason to skip the question |
| Review | [review.py](review.py) → `write_review()` | A local page where you approve or reject each group |
| Export | [records.py](records.py) → `export()` | Four rows in `sft.jsonl` per approved group |

Run `intake.py` separately to build `data/problems.jsonl`. It checks every question, numeric answer and worked solution before writing the file. Both `plan` and `run` read that file. If you supply a different file with `--input`, they check the selected rows before making any requests. The demo uses one scripted question and skips preparation and sampling.

## Start with the offline walkthrough

Use Python 3.11 or newer. There are no packages to install. From this folder in Terminal, run

```sh
python3 tutor.py demo
open runs/demo/review.html
```

In the walkthrough, two students solve `2(x + 4) + 2 = 16` and both get 5. Look at their work before revealing the key. **What would you ask each student to check?** One student distributed a factor incorrectly. The other changed the balance of the equation.

Every reply in [example.py](example.py) is scripted. You can click through the human review page, but the export command refuses demo records. Open `runs/demo/audit/00001.json` to follow all 12 replies in order. The sample calculations leave the last arithmetic step to the reviewer.

To run the offline tests, use `python3 -B -m unittest discover -s tests -v`. They replace the network transport and use temporary files.

## Follow one real question through the code

Read the five numbered steps in `build_group()` alongside the [worked examples](PROMPTS.md). Each call to `ask()` uses a template from [prompts.py](prompts.py). The surrounding `generate()` function records each reply and the outcome. A rejected question stops at that step, and the run continues with the next question.

| Prompt | What happens | Requests per complete group |
| --- | --- | ---: |
| 1. Generate A and B | Give the writer a question, reference solution and correct answer. Ask for two distinct mistakes leading to one shared wrong answer. Accept an explicit rejection if the second mistake is implausible. | 1 |
| 2. Make A′ and B′ | Show one original at a time. Preserve its math and change the wording. | 2 |
| 3. Diagnose | Show each attempt in isolation, with its answer and the fixed help request. Require a supported private diagnosis. | 4 |
| 4. Write a hint | Use only that student's inputs and diagnosis to write one public guiding question. | 4 |
| 5. Verify | Withhold the answer fields. Ask a second model to solve the problem and reconstruct all four results, then check the math, diagnoses and hints. Compare all five numbers against the stored values locally. | 1 |

All seven reviewer checks must pass before human review. Getting 10 approved questions (40 demonstrations) may take more than 10 source questions.

For example, if the writer cannot produce a plausible pair, the pipeline stops after the first request. The audit records the reason. There is no random search for matching answers or automatic retry.

To change a prompt, edit [prompts.py](prompts.py). Use `python3 -B prompt_guide.py > PROMPTS.md` to refresh the review copy. A test checks that the guide matches the code. Start a fresh run directory when changing the prompts. Keep old runs and ledgers intact. Version 2 cannot resume or export legacy sampling runs.

## Prepare GSM8K and preview ten training questions

These steps are separate from model generation. Only the first command downloads public files from GitHub. The second reads local files and estimates the first prompt’s reservations.

```sh
python3 intake.py --download
python3 tutor.py plan --limit 10 --save-inputs data/pilot.jsonl
```

[intake.py](intake.py) reads both [GSM8K source files](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) from `data/raw/`. Once both files are cached, run `python3 intake.py` to rebuild offline. The preview saves ten training questions locally and refuses to overwrite an existing file. To reuse that selection, run `python3 tutor.py plan --input data/pilot.jsonl --limit 10`.

| Original file | Training | Validation | Test |
|---|---:|---:|---:|
| `gsm8k_train.jsonl` | 6,726 | 747 | 0 |
| `gsm8k_test.jsonl` | 0 | 0 | 1,319 |

- `data/problems.jsonl` contains all 8,792 records. Each has `id`, `question`, `correct_answer`, `correct_solution` and `split`. The first lines of the two files have distinct IDs, `gsm8k-1` and `gsm8k-test-1`.
- Seed 42 shuffles training and validation labels within the original training file. The entire official test file is reserved for final evaluation. All four variants of a question inherit its split.
- `data/intake_audit.json` records both file URLs and hashes, the seed and split counts. The `--seed` on `tutor.py plan` and `tutor.py run` controls selection within the training split.
- Intake keeps repeated questions and all reference answers. Review the selected questions for ambiguity and check for overlap across splits before reporting results.

`select()` keeps only training rows and uses Python's `random.sample()` to pick questions without replacement. Use the same input file, row order, limit and seed to repeat a selection. Sampling all ten rows from a saved pilot keeps the same ten questions but can change their order.

The preview reports the maximum request count and a conservative reservation estimate for generating the pairs alone. The other prompt lengths depend on the replies. A complete question takes 12 requests across the five templates.

## Later, enable a paid run deliberately

The [OpenAI client](live.py) sends HTTPS requests to the Responses API using [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs) with `store: false`. Before a live pilot, confirm that your account can access the models configured in [pipeline.py](pipeline.py) and check the estimates in [live.py](live.py) against [current pricing](https://developers.openai.com/api/docs/pricing). The models and output limits have only been exercised with simulated responses.

Keep the key in your local environment as `OPENAI_API_KEY`. Never put it in a source file or message. In macOS zsh, `read -s 'OPENAI_API_KEY?OpenAI key (hidden) '` followed by `export OPENAI_API_KEY` keeps the value out of command history. Use `unset OPENAI_API_KEY` when done.

**This command can spend money.** It requires a key, an explicitly chosen positive dollar cap and the full `--allow-paid` flag. There is no default budget. The example expects you to have set `PILOT_USD` locally.

```sh
python3 tutor.py run --run-dir runs/pilot --limit 1 \
  --budget-usd "$PILOT_USD" --allow-paid
```

The cap is a **local estimate for one run directory**. It cannot enforce a provider billing limit. The program reserves a conservative amount before each request using serialized byte length, a protocol allowance, output token limits and high cache-write rates. It updates the estimate from returned token counts. Price changes, surcharges and unusual overhead can affect actual billing.

Keep `ledger.sqlite3` with `manifest.json`. Repeating the same command in that directory reuses completed replies and counts earlier spending toward the cap. If the next request will exceed the remaining estimate, the program stops. If a request times out or returns an unexpected result, its reservation stays in place and the program refuses to retry automatically. Check the provider's usage records before resolving an uncertain request. A new directory starts a separate budget.

## Review and export

Read `summary.json` for the number of completed questions, requests by stage and rejections. Inspect `audit/` for the intermediate outputs and the first failure per problem. `candidates.jsonl` and `review.html` contain private reference data. Keep them local.

1. Open `runs/pilot/review.html`. Reconstruct the mistakes before revealing the targets. Check whether the two questions would actually help each student without giving away a step or the answer. Numeric screening alone cannot establish this.
2. Approve or reject each group. Download `decisions.json` before closing the page. Choices live in browser memory until downloaded.
3. Export only reviewed approvals with the command below. If the browser saved a different filename, use that path.

```sh
python3 tutor.py export --run-dir runs/pilot --decisions "$HOME/Downloads/decisions.json"
```

[records.py](records.py) checks each decision against the exact reviewed content. Pending and rejected groups stay out. Existing exports are preserved. Use `--out` with a new folder for a later review.

| File under `runs/pilot/export/` | Contents |
| --- | --- |
| `sft.jsonl` | Exactly seven fields per row, in groups of A, A′, B, B′ |
| `provenance.jsonl` | Source row ID, split, construction method, synthetic label, source fingerprint and human decision for each group |
| `manifest.json` | Model settings, prompt version, configuration and source fingerprints |

For future training, `group_id` and `variant` identify related examples. The input fields are `question`, `student_wrong_answer` and `student_reasoning`. The targets are `teacher_diagnosis` and `teacher_response`. Only the guiding question should reach the student. The correct answer and source solution stay outside the seven fields. The current design handles answer disclosure through prompting and review, with no extra training loss.
