"""Compare the adaptive path against a fixed graph using the same weights."""

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import time
from pathlib import Path

from night import sha

PROMPTS = [
    "the river flows through",
    "the capital of australia is",
    "in the early morning",
    "a small group of people",
    "the next day",
    "one of the most",
]
TIMING = re.compile(
    r"prompt_tokens=(\d+) generated=(\d+) prefill_ms=([\d.]+) decode_tok_s=([\d.]+)"
)


def measure(engine, checkpoint, fixed, lines, tokens):
    command = [
        engine,
        "infer",
        "--size",
        "isolated",
        "--checkpoint",
        checkpoint,
        "--tokens",
        str(tokens),
    ]
    command.append("--" + fixed)
    start = time.perf_counter()
    result = subprocess.run(
        command, input="\n".join(lines) + "\n", text=True, capture_output=True, check=True
    )
    outputs = result.stdout.splitlines()
    times = TIMING.findall(result.stderr)
    if len(outputs) != len(lines) or len(times) != len(lines):
        raise ValueError("lost benchmark requests")
    return dict(
        fixed=fixed,
        seconds=time.perf_counter() - start,
        timings=times,
        rendered=[hashlib.sha256(s.encode()).hexdigest() for s in outputs],
    )


def compare(engine, checkpoint, out, pairs):
    data = dict(model=sha(checkpoint), engine=sha(engine), workloads={})
    for label, prompts, n in [
        ("short", PROMPTS, 24),
        ("mixed", ["the river " * k + "flows" for k in [1, 15, 31, 63, 127, 239]], 16),
    ]:
        runs = []
        for i in range(pairs):
            for fixed in [
                ("fixed-context", "adaptive-context", "chunk-cache"),
                ("chunk-cache", "adaptive-context", "fixed-context"),
            ][i % 2]:
                sample = measure(engine, checkpoint, fixed, prompts[:2] + prompts, n)
                if runs and (
                    sample["rendered"] != runs[0]["rendered"]
                    or [r[:2] for r in sample["timings"]] != [r[:2] for r in runs[0]["timings"]]
                ):
                    raise ValueError("rendering or token counts changed")
                runs.append(sample)
        medians = {}
        for fixed in ["fixed-context", "adaptive-context", "chunk-cache"]:
            valid = [
                float(r[-1])
                for x in runs
                if x["fixed"] == fixed
                for r in x["timings"][2:]
                if int(r[1]) > 1
            ]
            medians[fixed] = statistics.median(valid) if valid else None
        data["workloads"][label] = dict(runs=runs, decode_medians=medians)
        print(label, medians, flush=True)
    with out.open("x") as f:
        json.dump(data, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pairs", type=int, default=2)
    args = parser.parse_args()
    compare(args.engine.resolve(), args.checkpoint, args.out, args.pairs)
