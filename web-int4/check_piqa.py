"""Small paired accuracy check on the first 128 pinned PIQA validation questions."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from run import Engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantisation"))
import zero_shot as scorer


def loss(engine, start, ids):
    engine.reset()
    score = 0.0
    for i, token in enumerate(ids[:-1]):
        logits = engine.step(token, i + 1 >= start)
        if i + 1 >= start:
            x = logits.astype("d")
            x -= x.max()
            score += float(np.log(np.exp(x).sum()) - x[ids[i + 1]])
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", type=Path, help="Directory with the four pinned evaluation files"
    )
    p.add_argument("model", type=Path)
    p.add_argument(
        "--archive", type=Path, help="Optional full FP32 evaluation in option order"
    )
    a = p.parse_args()
    all_items = list(scorer.questions(a.data))
    first = next(i for i, x in enumerate(all_items) if x[0] == "piqa")
    items = all_items[first : first + 128]
    assert len(items) == 128 and all(x[0] == "piqa" for x in items)
    engine = Engine(a.model)
    rows, clipped = scorer.candidates(items, engine.tokenizer)
    values = [loss(engine, start, ids) for start, ids in rows]
    report = scorer.summarize(items, values, clipped)
    report["model_sha256"] = engine.config["sha256"]
    report["data_sha256"] = scorer.DATA["piqa"][3]
    if a.archive:
        data = a.archive.read_bytes()
        archive = json.loads(data)
        assert len(archive) == sum(len(x[2]) for x in all_items)
        off = sum(len(x[2]) for x in all_items[:first])
        fp = archive[off : off + len(values)]
        report["fp32_archive_sha256"] = hashlib.sha256(data).hexdigest()
        report["fp32_correct"] = scorer.summarize(items, fp, clipped)["tasks"]["piqa"][
            "correct"
        ]
        a1 = np.argmin(np.reshape(fp, (-1, 2)), axis=1)
        a2 = np.argmin(np.reshape(values, (-1, 2)), axis=1)
        report["same_choice"] = int(sum(a1 == a2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
