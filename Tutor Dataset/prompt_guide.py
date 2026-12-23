"""Render the review copy from the exact instructions and the offline example."""
import json

import example
import pipeline
import prompts

TITLES = {
    "pair": "Generate the two student mistakes",
    "paraphrase": "Paraphrase one attempt",
    "diagnose": "Identify the first mistake",
    "hint": "Write one guiding question",
    "verify": "Review all four attempts",
}


def guide():
    """Build PROMPTS.md from the first request and reply at each stage."""
    examples = {}

    def capture(**request):
        output = example.scripted(**request)
        stage = request["stage"]
        if stage not in examples:
            examples[stage] = (request, output)
        return output

    report = pipeline.generate(example.PROBLEM, pipeline.Settings(), capture)
    if not report["candidate"] or list(examples) != list(TITLES):
        raise ValueError("The scripted example failed to reach all five stages.")

    sections = [
        "# Five prompts for the math tutor dataset",
        f"**Draft {prompts.VERSION} for review** · [Python source](prompts.py) · [Workflow](README.md)",
        "One problem yields two different mistakes, A and B. Rewording each gives A′ and B′. "
        "Read the prompts in order to follow how the same student work becomes a training example.",
        "Each section shows the exact instructions, the JSON input for a worked example and a "
        "scripted reply. The JSON keys stay fixed as the values change. The Python client also "
        "enforces the output field names and types. These examples illustrate the format and "
        "are never sent as demonstrations.",
        "In the algebra example, both students report 5. Try to reconstruct that answer from "
        "each student's work before reading the diagnoses.",
    ]
    for index, stage in enumerate(TITLES, start=1):
        request, output = examples[stage]
        count = report["stats"][stage]
        sections.extend([
            f"## {index}. {TITLES[stage]}",
            f"`{stage}` · {count} {'request' if count == 1 else 'requests'} per complete group",
            "**System instructions**",
            "```text\n" + request["instructions"] + "\n```",
            "**Example input**",
            json_block(request["payload"]),
            "**Scripted reply**",
            json_block(output),
        ])
        if stage == "pair":
            sections.extend([
                "**When two natural mistakes are unavailable**",
                json_block({
                    "status": "rejected",
                    "reason": "The second method needs an extra slip.",
                    "student_wrong_answer": "",
                    "a_work": "",
                    "b_work": "",
                }),
            ])
    sections += [
        "## Approval",
        "The verifier must recover the correct result and all four wrong results. Every check "
        "must pass. A human reviewer still decides whether to approve the four rows together. "
        "The student sees only the guiding question.",
        "To revise the prompts, edit [prompts.py](prompts.py) and rebuild this page with "
        "`python3 -B prompt_guide.py > PROMPTS.md`. The command uses the offline example.",
    ]
    return "\n\n".join(sections) + "\n"


def json_block(obj):
    return "```json\n" + json.dumps(obj, indent=2, ensure_ascii=False) + "\n```"


if __name__ == "__main__":
    print(guide(), end="")
