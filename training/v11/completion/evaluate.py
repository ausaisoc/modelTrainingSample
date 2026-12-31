"""Private development probes. References and scoring criteria never enter inference."""

import argparse
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
import knowledge_probes as knowledge
from night import ENGINE, need, save, sha


def effects(values):
    a, b, c, d = (values[key] for key in ("c00", "c01", "c10", "c11"))
    return {
        "routing_given_memory": b - d,
        "memory_given_routing": c - d,
        "combined": a - d,
        "interaction": b + c - a - d,
        "routing_without_memory": a - c,
        "memory_without_routing": a - b,
    }


def interval(samples, seed=42):
    # Each sample is a whole source-group difference. Never split related prompts.
    need(len(samples) > 1, "insufficient groups")
    rng = np.random.default_rng(seed)
    x = np.array(samples, dtype=np.float64)
    means = np.concatenate([rng.choice(x, (100, len(x))).mean(axis=1) for _ in range(100)])
    return dict(groups=len(x), delta=float(x.mean()), ci95=np.quantile(means, [0.025, 0.975]).tolist())


def standard(text):
    return re.sub(r"\s+", " ", text.lower().strip()).rstrip(" .!?")


def payload(item):
    if "messages" in item:
        messages = item["messages"]
    else:
        messages = [dict(role="user", content=item.get("question", item.get("prompt")))]
    result = dict(messages=[dict(role=m["role"], content=m["content"]) for m in messages])
    if item.get("system") and item.get("mode") != "ordinary":
        result["system"] = item["system"]
    return result


def evaluate(
    engine, model, source, out, size, limit=None, *, knowledge_only=False, full_knowledge=False
):
    out.mkdir(mode=0o700)
    snapshot = {"engine": sha(engine), "model": sha(model), "variant": size, "probes": {}}
    original = (
        ("australian", "australian_scale"),
        ("teaching", "aboriginal_knowledge"),
        ("voice", "processed/elder_voice_v2"),
        ("dialogue", "processed/elder_dialogue_v2"),
        ("listening", "processed/elder_listening_v2"),
    )
    suites = []
    if not knowledge_only:
        for tag, folder in original:
            file = source / folder / "evaluation.jsonl"
            suites.append(
                (tag, file, [json.loads(r) for r in file.read_text().splitlines()][:limit], False)
            )
    paths = (source / "processed/merrigong_harness", Path("data/processed/merrigong_harness"))
    archive = next((path for path in paths if path.exists()), None)
    if archive is not None:
        count = limit if limit is not None or full_knowledge else knowledge.DEFAULT_ROWS
        for part, items in knowledge.load(archive, count).items():
            suites.append(("knowledge_" + part, archive / (part + ".jsonl"), items, True))
    else:
        need(not (knowledge_only or full_knowledge), "private probes not installed")
    for tag, file, items, paired in suites:
        requests = [knowledge.prompt(r, lower=True) if paired else payload(r) for r in items]
        prompts = "\n".join(map(json.dumps, requests)) + "\n"
        cmd = [
            engine,
            "infer",
            "--size",
            size,
            "--checkpoint",
            model,
            "--chat",
            "--dialogue",
            "--tokens",
            "64",
            "--temperature",
            "0",
        ]
        run = subprocess.run(cmd, input=prompts, text=True, check=True, capture_output=True)
        answers = run.stdout.splitlines()
        need(len(answers) == len(items), "missing output")
        groups = defaultdict(list)
        with (out / f"{tag}.jsonl").open("x") as f:
            for i, (r, a) in enumerate(zip(items, answers)):
                record = dict(id=r.get("id", r.get("fact", i)), reply=a)
                if "contrast" in r:
                    ok = standard(a) == standard(r["expected"])
                    groups[r["contrast"]].append(ok)
                    record.update(correct=ok, group=r["contrast"])
                else:
                    record["review"] = "pending"
                print(json.dumps(record), file=f)
        stats = dict(rows=len(items), source=sha(file), answers=sha(out / f"{tag}.jsonl"))
        if paired:
            stats.update(knowledge.score(items, answers))
        if groups and limit is None:
            need(all(len(v) == 2 for v in groups.values()), "unpaired groups")
            stats.update(
                pairs=len(groups),
                correct=sum(map(sum, groups.values())),
                both_correct=sum(map(all, groups.values())),
            )
        snapshot["probes"][tag] = stats
    save(out / "report.json", snapshot)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("source_data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--engine", type=Path, default=ENGINE)
    parser.add_argument("--size", default="isolated")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--knowledge-only", action="store_true")
    parser.add_argument("--full-knowledge", action="store_true", help="Include every private question")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.full_knowledge):
        parser.error("--limit must be positive and cannot accompany --full-knowledge")
    evaluate(
        args.engine.resolve(),
        args.model,
        args.source_data,
        args.out,
        args.size,
        args.limit,
        knowledge_only=args.knowledge_only,
        full_knowledge=args.full_knowledge,
    )
