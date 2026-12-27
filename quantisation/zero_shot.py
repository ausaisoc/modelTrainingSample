"""Prepare zero-shot multiple-choice items, with pinned public data and no dataset scripts."""

import hashlib
import math
import re
from pathlib import Path

DATA = {
    "arc_easy": [
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Easy/test-00000-of-00001.parquet",
        "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
        2376,
    ],
    "arc_challenge": [
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Challenge/test-00000-of-00001.parquet",
        "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
        1172,
    ],
    "piqa": [
        "baber/piqa",
        "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
        "piqa_validation.parquet",
        "2b17ee1215b1ceb2ddabf4c90a05c5a8b833bef9d207960f57d111c43a2080f3",
        1838,
    ],
    "hellaswag": [
        "Rowan/hellaswag",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "data/validation-00000-of-00001.parquet",
        "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
        10042,
    ],
}


def questions(folder=None):
    import pyarrow.parquet as pq

    for task, (repo, rev, name, sha, count) in DATA.items():
        if folder is None:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    repo, name, revision=rev, repo_type="dataset", token=False
                )
            )
        else:
            path = folder / (task + ".parquet")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("Dataset checksum mismatch: " + task)
        data = pq.read_table(path)
        if len(data) != count:
            raise ValueError("Row count mismatch")
        for doc in data.to_pylist():
            if task.startswith("arc_"):
                ctx = "Question: " + doc["question"] + "\nAnswer:"
                opts = doc["choices"]["text"]
                label = doc["choices"]["label"].index(doc["answerKey"])
            elif task == "piqa":
                ctx = "Question: " + doc["goal"] + "\nAnswer:"
                opts = [doc["sol1"], doc["sol2"]]
                label = int(doc["label"])
            else:

                def clean(x):
                    s = x.strip().replace(" [title]", ". ")
                    return re.sub(r"\[.*?\]", "", s).replace("  ", " ")

                ctx = clean(
                    doc["activity_label"]
                    + ": "
                    + doc["ctx_a"]
                    + " "
                    + doc["ctx_b"].capitalize()
                )
                opts = [clean(o) for o in doc["endings"]]
                label = int(doc["label"])
            if not 0 <= label < len(opts) or not all(opts):
                raise ValueError("Invalid options or answer")
            yield task, ctx, opts, label


def candidates(items, tok):
    inputs = []
    clipped = 0
    for task, ctx, opts, label in items:
        prefix = tok.encode(ctx.rstrip(), add_special_tokens=False).ids
        for o in opts:
            ids = tok.encode(ctx + " " + o, add_special_tokens=False).ids
            if not prefix or ids[: len(prefix)] != prefix or len(prefix) >= len(ids):
                raise ValueError("Invalid continuation token boundary for " + task)
            skip = max(0, len(ids) - 513)
            if skip >= len(prefix):
                raise ValueError("Answer too long")
            clipped += int(skip > 0)
            inputs.append((len(prefix) - skip, ids[skip:]))
    return inputs, clipped


def summarize(items, losses, clipped):
    measures = {}
    start = 0
    for task, ctx, opts, label in items:
        nll = losses[start : start + len(opts)]
        if len(nll) != len(opts) or not all(math.isfinite(v) and v >= 0 for v in nll):
            raise ValueError("Missing or invalid scores")
        start += len(opts)
        rec = measures.setdefault(task, {"total": 0, "correct": 0, "correct_norm": 0})
        rec["total"] += 1
        rec["correct"] += int(min(range(len(opts)), key=nll.__getitem__) == label)
        rec["correct_norm"] += int(
            min(range(len(opts)), key=lambda j: nll[j] / len(opts[j])) == label
        )
    if start != len(losses):
        raise ValueError("Wrong number of scores")
    for rec in measures.values():
        rec["acc"] = rec["correct"] / rec["total"]
        rec["acc_norm"] = rec["correct_norm"] / rec["total"]
    return {"tasks": measures, "options": start, "clipped_options": clipped}


def score(model, rows, batch):
    """Return the sum of negative log likelihoods per candidate in input order."""
    from collections import defaultdict

    import torch
    import torch.nn.functional as F

    groups = defaultdict(list)
    for j, (_, ids) in enumerate(rows):
        groups[((len(ids) - 2) // 32 + 1) * 32].append(j)
    losses = [None] * len(rows)
    with torch.inference_mode():
        for t, indices in sorted(groups.items()):
            for first in range(0, len(indices), batch):
                group = indices[first : first + batch]
                ids = []
                chosen = []
                target = []
                for b, j in enumerate(group):
                    p, r = rows[j]
                    ids.append(r[:-1] + [1] * (t + 1 - len(r)))
                    chosen.extend(range(b * t + p - 1, b * t + len(r) - 1))
                    target.extend(r[p:])
                h = model.hidden(ids).flatten(0, 1)[chosen]
                ce = torch.cat(
                    [
                        F.cross_entropy(
                            F.linear(part, model.w["embed"]), labels, reduction="none"
                        )
                        for part, labels in zip(
                            h.split(128), torch.tensor(target).split(128)
                        )
                    ]
                )
                offset = 0
                for j in group:
                    p, r = rows[j]
                    end = offset + len(r) - p
                    losses[j] = ce[offset:end].sum().item()
                    offset = end
    return losses


def score_native(executable, weights, rows, first_count):
    """Score the ARC/PIQA and HellaSwag batches separately, as in the V1 study."""
    import json
    import subprocess
    import tempfile

    from safetensors.torch import save_file

    losses = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.safetensors"
        save_file(weights, path)
        for group in (rows[:first_count], rows[first_count:]):
            if not group:
                continue
            result = subprocess.run(
                [str(executable.resolve()), "score-options", "--weights", str(path)],
                input=json.dumps(group),
                stdout=subprocess.PIPE,
                check=True,
                text=True,
            )
            scores = json.loads(result.stdout)
            if not isinstance(scores, list) or len(scores) != len(group):
                raise ValueError("Unexpected number of answer losses")
            losses.extend(scores)
    return losses


def main():
    import argparse
    import json

    import torch

    from escarpment import Model
    from v1_io import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="V1 base or chat directory or GGUF")
    parser.add_argument(
        "--data",
        type=Path,
        help="Use existing <task>.parquet files instead of downloading",
    )
    parser.add_argument("--batch", type=int, default=8, help="CPU batch size")
    parser.add_argument(
        "--mlx", type=Path, help="Local looped-mlx executable with score-options support"
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--limit", type=int, help="Quick check with the first N questions per task"
    )
    args = parser.parse_args()
    if (
        args.batch < 1
        or args.threads < 1
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Batch, thread and question counts must be positive")
    torch.set_num_threads(args.threads)
    stage, w, tok = load(args.model)
    items = []
    seen = dict.fromkeys(DATA, 0)
    for item in questions(args.data):
        if args.limit is None or seen[item[0]] < args.limit:
            items.append(item)
            seen[item[0]] += 1
    rows, clipped = candidates(items, tok)
    if args.mlx:
        split = sum(len(o) for task, _, o, _ in items if task != "hellaswag")
        losses = score_native(args.mlx, w, rows, split)
    else:
        losses = score(Model(w), rows, args.batch)
    print(
        json.dumps(
            {
                "variant": stage,
                "chat_template": False,
                **summarize(items, losses, clipped),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
