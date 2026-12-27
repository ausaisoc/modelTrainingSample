"""Render numeric evaluation summaries for one training run. No network access."""

import argparse
import json
import math
from pathlib import Path

GROUPS = ("general", "domain", "history", "reference", "technical")


def integer(value, lower=1, upper=10**12):
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError("Invalid count")
    return value


def loss(value):
    if type(value) not in (int, float) or not 0 < value < 40:
        raise ValueError("Invalid cross-entropy")
    return value


def v15_progress(metrics):
    step = integer(metrics["step"])
    ce = loss(metrics["validation_ce"])
    return f"""# V1.5 benchmarks

The 350M model is in pretraining. These figures describe a saved checkpoint.
The base and chat evaluations are still pending.

| Update | Validation cross-entropy | Perplexity |
|---:|---:|---:|
| {step:,} | {ce:.6f} | {math.exp(ce):.2f} |

Perplexity is the exponential of the mean token cross-entropy. Lower is better.
Compare checkpoints only on the same validation stream with the same tokenizer.
"""


def choice_result(pair):
    if type(pair) is not list or len(pair) != 2:
        raise ValueError("Expected a correct count and sample size")
    total = integer(pair[1])
    correct = integer(pair[0], 0, total)
    return f"{correct}/{total} ({correct / total:.2%})"


def v15_final(base, chat):
    rows = []
    fields = ("sampled_targets_per_stream", "assistant_tokens", "conversations")
    counts = [integer(base[k]) for k in fields]
    if counts != [integer(chat[k]) for k in fields]:
        raise ValueError("Different validation sets")
    for label, result in (("Base", base), ("Chat", chat)):
        text = math.exp(loss(result["text_ce"]))
        reply = math.exp(loss(result["assistant_ce"]))
        rows.append(f"| {label} | {text:.2f} | {reply:.2f} |")
    n, targets, conversations = counts
    report = (
        f"""# V1.5 benchmarks

The 350M checkpoints used the same validation samples. Lower perplexity is better.
The text test covered {n:,} targets. The reply test covered {targets:,} assistant
targets across {conversations:,} conversations.

| Checkpoint | Text perplexity | Reply perplexity |
|---|---:|---:|
"""
        + "\n".join(rows)
        + "\n"
    )
    if "subsets" in base or "subsets" in chat:
        a, b = base["subsets"], chat["subsets"]
        report += """
## Multiple-choice validation

The scorer uses each checkpoint's prompt format and ranks answers by mean
log probability per token. These samples differ from the full V1 benchmark.

| Task | Base | Chat |
|---|---:|---:|
"""
        for key, label in (("arc", "ARC-Easy"), ("piqa", "PIQA")):
            x, y = choice_result(a[key]), choice_result(b[key])
            if a[key][1] != b[key][1]:
                raise ValueError("Different choice counts")
            report += f"| {label} | {x} | {y} |\n"
    return report


def v2_report(metrics):
    step = integer(metrics["step"], 1, 512)
    targets = integer(metrics["validation_targets"])
    if tuple(metrics["groups"]) != GROUPS:
        raise ValueError("Unexpected evaluation groups")
    before, after = metrics["before_ce"], metrics["after_ce"]
    if len(before) != len(GROUPS) or len(after) != len(GROUPS):
        raise ValueError("Incomplete comparison")
    phase = "Final pilot evaluation" if step == 512 else "Interim evaluation"
    report = f"""# V2 benchmarks

{phase} at update {step} of 512. The pilot adapts a frozen model with
low-rank updates. We measured mean cross-entropy on the same {targets:,}
held-out token targets before and after adaptation.

Lower values are better. These losses measure next-token prediction within
this run. They cannot be compared directly with multiple-choice accuracy.

| Group | Before | Update {step} | Change |
|---|---:|---:|---:|
"""
    for name, a, b in zip(GROUPS, before, after, strict=True):
        delta = loss(b) - loss(a)
        report += f"| {name.title()} | {a:.4f} | {b:.4f} | {delta:+.4f} |\n"
    return report


def render(version, data):
    if version == "v1.5":
        if "base" in data or "chat" in data:
            return v15_final(data["base"], data["chat"])
        return v15_progress(data)
    if version == "v2":
        return v2_report(data)
    raise ValueError("Unsupported run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("v1.5", "v2"))
    parser.add_argument("metrics", type=Path)
    parser.add_argument(
        "--write", action="store_true", help="Replace the report for this run"
    )
    args = parser.parse_args()
    source = json.loads(args.metrics.read_text(encoding="utf-8"))
    report = render(args.run, source)
    if args.write:
        dest = Path(__file__).resolve().with_name(args.run + ".md")
        dest.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
