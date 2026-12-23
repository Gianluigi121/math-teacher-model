"""Build and review matched math-tutoring demonstrations. Only 'run' can use OpenAI."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import example
import live
import prompts
import records
from pipeline import Settings, generate, pair_input
from review import write_review

ROOT = Path(__file__).resolve().parent


def plan(problems, settings):
    """Estimate only the first prompt. Later requests depend on the generated work."""
    estimates = [live.estimate_usd(**prompts.PAIR.request(
        "pair", settings.writer, pair_input(p))) for p in problems]
    print(f"Direct construction for {len(problems)} training question(s)")
    print("Each full group takes 1 pair + 2 paraphrases + 4 diagnoses + 4 hints + 1 review")
    print(f"At most {len(problems) * 12} requests including all follow-up stages")
    print(f"Initial pair reservations only  USD {sum(estimates):.6f}")
    print("Later-stage costs depend on generated text. Zero groups may qualify.")
    print("No requests sent. Selected IDs", ", ".join(p["id"] for p in problems))


def process(directory, problems, settings, client):
    """Write an audit for each finished problem, even when no match survives."""
    totals, groups = Counter(), []
    completed = 0
    try:
        for i, problem in enumerate(problems, 1):
            print(f"[{i}/{len(problems)}] {problem['id']}", flush=True)
            report = generate(problem, settings, client)
            records.save(directory / "audit" / f"{i:05d}.json", report)
            totals.update(report["stats"])
            if report["candidate"] is not None:
                groups.append(report["candidate"])
            completed += 1
    finally:
        # A budget stop leaves live requests cached, including those for a partial question.
        summary = dict(planned=len(problems), completed=completed,
                       groups_for_review=len(groups), totals=dict(totals))
        if isinstance(client, live.LiveClient):
            summary["estimated_charged_or_reserved_usd"] = client.spent_usd
        records.save(directory / "summary.json", summary)
        records.write_lines(directory / "candidates.jsonl", groups)
        write_review(directory / "review.html", groups)
        print(f"{len(groups)} groups for human review from {completed} completed questions.")
        print(directory / "review.html")


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = cli.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Scripted algebra walkthrough, entirely offline")
    demo.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "demo")
    preview = commands.add_parser("plan", help="Preview selection and initial reservations offline")
    preview.add_argument("--save-inputs", type=Path, metavar="FILE",
                         help="Save these source problems as a new JSONL file for --input")
    run = commands.add_parser("run", help="Generate with the paid OpenAI API", allow_abbrev=False)
    for cmd in (preview, run):
        cmd.add_argument("--input", type=Path, default=ROOT / "data" / "problems.jsonl")
        cmd.add_argument("--seed", type=int, default=42, help="Selection seed only")
        cmd.add_argument("--limit", type=int, default=1, help="Number of source questions")
    run.add_argument("--run-dir", type=Path, required=True, help="Directory for this pilot and budget")
    run.add_argument("--budget-usd", required=True, help="Cumulative local cap in USD")
    run.add_argument("--allow-paid", required=True, action="store_true",
                     help="Authorize OpenAI requests within the specified cap")
    out = commands.add_parser("export", help="Export manually approved groups offline")
    out.add_argument("--run-dir", type=Path, required=True)
    out.add_argument("--decisions", type=Path, required=True)
    out.add_argument("--out", type=Path, help="New directory, defaults to RUN_DIR/export")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "demo":
            settings = Settings()
            print("Offline walkthrough. All model replies are scripted. Export is disabled.")
            records.begin(args.run_dir, "demo", [example.PROBLEM], settings)
            process(args.run_dir, [example.PROBLEM], settings, example.scripted)
        elif args.command == "export":
            destination = args.out or args.run_dir / "export"
            n = records.export(args.run_dir, args.decisions, destination)
            print(f"Exported {n} approved groups ({n*4} demonstrations) to {destination}")
        else:
            if args.limit < 1:
                raise ValueError("Use a positive question limit.")
            settings = Settings()
            problems = records.select(args.input, args.limit, args.seed)
            if args.command == "plan":
                plan(problems, settings)
                if args.save_inputs:
                    args.save_inputs.parent.mkdir(parents=True, exist_ok=True)
                    records.write_lines(args.save_inputs, problems, overwrite=False)
                    print(f"Saved source questions and private answers in {args.save_inputs}")
            elif args.command == "run":
                options = dict(budget_usd=args.budget_usd, allow_paid=args.allow_paid)
                live.LiveClient.preflight(**options)
                records.begin(args.run_dir, "openai", problems, settings)
                client = live.LiveClient(args.run_dir, **options)
                process(args.run_dir, problems, settings, client)
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        print(f"Stopped. {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
