"""Score multiple-choice continuations by mean token log probability, with no few-shot examples.

Supply a local JSONL file with task, prompt, choices (strings) and answer (zero-based index).
No row text is included in the results.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

from escarpment import Model
from v1_io import CONTEXT, checksum, encode, load, require


@torch.inference_mode()
def evaluate(path, questions, batch=8):
    stage, weights, tok = load(path)
    model = Model(weights)
    chat = stage == "chat"
    rows = []
    batches = defaultdict(list)
    for line in questions.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        options = row["choices"]
        key = row["answer"]
        require(
            len(options) >= 2 and type(key) is int and 0 <= key < len(options),
            "Invalid answer",
        )
        text = row["prompt"] if chat else "Question: " + row["prompt"] + " Answer:"
        prefix = encode(tok, text, chat)
        losses = [None] * len(options)
        rows.append((row["task"], key, losses))
        for j, option in enumerate(options):
            answer = encode(tok, option if chat else " " + option, False)
            ids = prefix + answer
            require(len(ids) - 1 <= CONTEXT, "Candidate too long")
            length = ((len(ids) - 2) // 32 + 1) * 32
            batches[length].append(
                (
                    ids[:-1] + [1] * (length + 1 - len(ids)),
                    len(prefix) - 1,
                    answer,
                    losses,
                    j,
                )
            )

    for length, items in sorted(batches.items()):
        for i in range(0, len(items), batch):
            group = items[i : i + batch]
            h = model.hidden([x[0] for x in group])
            selected = torch.cat(
                [
                    h[r, start : start + len(target)]
                    for r, (_, start, target, _, _) in enumerate(group)
                ]
            )
            targets = torch.tensor([t for _, _, ids, _, _ in group for t in ids])
            loss = torch.cat(
                [
                    F.cross_entropy(F.linear(z, model.w["embed"]), y, reduction="none")
                    for z, y in zip(selected.split(128), targets.split(128))
                ]
            )
            require(bool(torch.isfinite(loss).all()), "Nonfinite scores")
            pos = 0
            for _, _, answer, scores, j in group:
                scores[j] = loss[pos : pos + len(answer)].mean().item()
                pos += len(answer)

    results = defaultdict(lambda: {"correct": 0, "total": 0})
    for task, key, scores in rows:
        entry = results[task]
        entry["correct"] += int(min(range(len(scores)), key=scores.__getitem__) == key)
        entry["total"] += 1
    for entry in results.values():
        entry["accuracy"] = entry["correct"] / entry["total"]
    return {
        "variant": stage,
        "model_sha256": checksum(path / "model.safetensors" if path.is_dir() else path),
        "questions_sha256": checksum(questions),
        "scoring": "mean conditional log probability",
        "tasks": dict(results),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("questions", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    opts = p.parse_args()
    require(opts.batch > 0 and opts.threads > 0, "Batch and threads must be positive")
    torch.set_num_threads(opts.threads)
    print(json.dumps(evaluate(opts.model, opts.questions, opts.batch), indent=2))
