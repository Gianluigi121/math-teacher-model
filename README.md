# Math Teacher Model

Can a math tutor tell why two students got the same wrong answer? This project builds examples for training a tutor to diagnose a student's mistake and ask one guiding question without giving away the answer.

## Same answer, different mistakes

In the [scripted demo](Tutor%20Dataset/example.py), two students solve `2(x + 4) + 2 = 16`. Both report `x = 5`.

| Student | First incorrect step | What the tutor asks |
| --- | --- | --- |
| A | `2x + 4 + 2 = 16` | Which terms inside the parentheses does the outside factor multiply? |
| B | `2(x + 4) = 16 + 2` | What operation on both sides would undo the last addition on the left? |

Each student also has a paraphrase, A′ or B′. These four attempts let us check whether the tutor changes its guidance when the mistake changes and stays consistent when only the wording changes. The diagnosis stays private. The student sees just the question.

## Try it offline

Run these commands from the repository root with Python 3.11 or newer. The demo and tests use the standard library and require no API key.

```sh
cd "Tutor Dataset"
python3 -B -m unittest discover -s tests -q
python3 -B tutor.py demo
```

Open `runs/demo/review.html` in a browser. Try diagnosing the attempts before revealing the suggested hints.

## Explore the code

- [Dataset pipeline](Tutor%20Dataset/README.md) explains how to prepare GSM8K, generate four related attempts per accepted question, review them and export approved examples for supervised fine-tuning.
- [Prompt guide](Tutor%20Dataset/PROMPTS.md) shows the five prompts and worked examples.
- [Reward experiments](Experiments/Retention%20check/README.md) test how much credit to give consistent hints when they only partly address a mistake. The simulation uses synthetic student behavior.

The repository contains the dataset tools and reward experiments. Model training is still planned. Source datasets, generated examples, review decisions and API keys stay local. Live generation requires a separate opt-in and a spending limit.
