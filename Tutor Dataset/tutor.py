"""Build math tutoring examples from the question bank created by intake.py.

plan previews a sample. run generates examples. export keeps human approvals.
demo runs the generation steps offline with one scripted algebra problem.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

import example
import live
import pipeline
import prompts
import records
import review

ROOT = Path(__file__).resolve().parent
REQUESTS_PER_GROUP = 12  # 1 pair, 2 paraphrases, 4 diagnoses, 4 hints, 1 verification


def main(argv=None):
    """Choose questions for plan and run. Demo and export use their own inputs."""
    args = parser().parse_args(argv)
    try:
        if args.command == "export":
            destination = args.out or args.run_dir / "export"
            count = records.export(args.run_dir, args.decisions, destination)
            row_count = count * len(pipeline.VARIANTS)
            print(f"Exported {count} approved groups ({row_count} demonstrations) to {destination}")
            return 0

        settings = pipeline.Settings()
        if args.command == "demo":
            print("Offline walkthrough. All model replies are scripted. Export is disabled.")
            problems = [example.PROBLEM]
            records.begin(args.run_dir, "demo", problems, settings)
            process(args.run_dir, problems, settings, example.scripted)
            return 0

        # Only plan and run sample questions from problems.jsonl.
        if args.limit < 1:
            raise ValueError("Choose at least one training question.")
        source = args.input or ROOT / "data" / "problems.jsonl"
        problems = records.select(source, args.limit, args.seed)
        if args.input:
            # An explicitly supplied file may have bypassed intake.py.
            records.check_custom_input(problems)
        if args.command == "plan":
            plan(problems, settings, args.save_inputs)
        elif args.command == "run":
            run(problems, settings, args)
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        print(f"Stopped. {error}", file=sys.stderr)
        return 1


def plan(problems, settings, save_inputs=None):
    """Preview questions offline. Later cost estimates depend on the replies."""
    estimate = 0
    for problem in problems:
        inputs = {
            "question": problem["question"],
            "correct_answer": problem["correct_answer"],
            "correct_solution": problem["correct_solution"],
        }
        request = prompts.PAIR.request("pair", settings.writer, inputs)
        estimate += live.estimate_usd(**request)

    ids = ", ".join(problem["id"] for problem in problems)
    max_requests = len(problems) * REQUESTS_PER_GROUP
    print(f"Training questions selected ({len(problems)})", ids)
    print(f"Offline preview. No requests sent. A full run would use at most {max_requests} requests.")
    print(f"Estimated reservation for the first stage only is USD {estimate:.6f}.")

    if save_inputs:
        save_inputs.parent.mkdir(parents=True, exist_ok=True)
        records.write_lines(save_inputs, problems, overwrite=False)
        print(f"Saved source questions and private answers in {save_inputs}")


def run(problems, settings, args):
    """Only this command can send paid requests."""
    # Check permission before creating the run directory or opening the ledger.
    options = {"budget_usd": args.budget_usd, "allow_paid": args.allow_paid}
    live.LiveClient.preflight(**options)
    records.begin(args.run_dir, "openai", problems, settings)
    client = live.LiveClient(args.run_dir, **options)
    process(args.run_dir, problems, settings, client)


def process(directory, problems, settings, client):
    """Generate one question at a time and put successful groups on the review page."""
    groups = []
    totals = Counter()
    completed = 0
    planned = len(problems)
    try:
        for index, problem in enumerate(problems, start=1):
            print(f"[{index}/{planned}] {problem['id']}", flush=True)
            report = pipeline.generate(problem, settings, client)
            records.save(directory / "audit" / f"{index:05d}.json", report)
            totals.update(report["stats"])
            completed += 1
            if report["candidate"] is not None:
                groups.append(report["candidate"])
    finally:
        # Save completed work even if the next question exceeds the budget.
        summary = {
            "planned": planned,
            "completed": completed,
            "groups_for_review": len(groups),
            "totals": dict(totals),
        }
        if isinstance(client, live.LiveClient):
            summary["estimated_charged_or_reserved_usd"] = client.spent_usd
        records.save(directory / "summary.json", summary)
        records.write_lines(directory / "candidates.jsonl", groups)
        review.write_review(directory / "review.html", groups)
        print(f"{len(groups)} groups for human review from {completed} completed questions.")
        print(directory / "review.html")


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Scripted algebra walkthrough, entirely offline")
    demo.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "demo")

    preview = commands.add_parser("plan", help="Preview selection and initial reservations offline")
    paid = commands.add_parser("run", help="Generate with the paid OpenAI API", allow_abbrev=False)
    for command in (preview, paid):
        command.add_argument("--input", type=Path, help="Use a different file from data/problems.jsonl")
        command.add_argument("--seed", type=int, default=42, help="Selection seed only")
        command.add_argument("--limit", type=int, default=1, help="Number of source questions")

    preview.add_argument("--save-inputs", type=Path, metavar="FILE",
                         help="Save these source problems as a new JSONL file for --input")

    paid.add_argument("--run-dir", type=Path, required=True, help="Directory for this pilot and budget")
    paid.add_argument("--budget-usd", required=True, help="Cumulative local cap in USD")
    paid.add_argument("--allow-paid", required=True, action="store_true",
                      help="Authorize OpenAI requests within the specified cap")

    out = commands.add_parser("export", help="Export manually approved groups offline")
    out.add_argument("--run-dir", type=Path, required=True)
    out.add_argument("--decisions", type=Path, required=True)
    out.add_argument("--out", type=Path, help="New directory, defaults to RUN_DIR/export")
    return cli


if __name__ == "__main__":
    sys.exit(main())
