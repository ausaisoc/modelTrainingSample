"""Compare the same diagnostic prompts across all three V1.1 policies."""

import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer


def data(pairs, tokenizer):
    tok = Tokenizer.from_file(str(tokenizer))

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    groups = []
    inputs = []
    for r in map(json.loads, pairs.read_text().splitlines()):
        if r["split"] != "dev":
            continue
        prompt = encode("reader: ") + encode(r["prompt"]) + encode(" tutor: ")
        a, b = encode(r["chosen"]), encode(r["rejected"])
        for ans in (a, b):
            inputs.append([len(prompt), prompt + ans + [2]])
        group = r["topic"]
        if group == "repetition":
            # Report genuine substitutions separately from the simple length cue.
            group = "repeat_shorter" if len(a) < len(b) else "repeat_other"
        elif group != "relevance":
            group = (
                "original_facts"
                if group
                in ("animal_taxonomy", "plant_taxonomy", "protected_areas", "school_history")
                else "added_facts"
            )
        groups.append(group)
    return groups, inputs


def score(engine, checkpoint, inputs):
    out = subprocess.check_output(
        [engine, "score-options", "--weights", checkpoint], input=json.dumps(inputs).encode()
    )
    sums = json.loads(out)
    if len(sums) != len(inputs) or not all(math.isfinite(v) and v >= 0 for v in sums):
        raise ValueError("invalid answer NLL")
    return [b - a for a, b in zip(sums[::2], sums[1::2], strict=True)]


def compare(groups, scores):
    buckets = defaultdict(list)
    for i, g in enumerate(groups):
        buckets[g].append(i)
        buckets["all"].append(i)
    summary = {}
    for k, indices in buckets.items():
        row = dict(n=len(indices))
        for name, values in scores.items():
            if len(values) != len(groups):
                raise ValueError("incomplete scores")
            gains = [0.1 * (values[i] - scores["sa"][i]) for i in indices]
            row[name] = dict(
                chosen=sum(values[i] > 0 for i in indices),
                improved=sum(values[i] > 0 and scores["sa"][i] <= 0 for i in indices),
                regressed=sum(values[i] <= 0 and scores["sa"][i] > 0 for i in indices),
                loss=sum(max(0.0, -m) + math.log1p(math.exp(-abs(m))) for m in gains)
                / len(indices),
            )
        summary[k] = row
    return summary


def report(engine, paths, pairs, metric):
    groups, inputs = data(pairs, Path("data/processed/v11/tokenizer/tokenizer.json"))
    summary = compare(groups, {name: score(engine, p, inputs) for name, p in paths.items()})
    overall = summary["all"]
    if overall["n"] != metric["pairs"] or abs(overall["expanded"]["loss"] - metric["loss"]) > 1e-3:
        raise ValueError("independent score mismatch")
    return summary
