"""One request at a time. Reuse the same token streams in every speed test."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from run import Engine

# Authored probes for measuring conversion drift only. Never score model knowledge on these.
PROBES = [
    ("Where is Canberra?", "canberra is the capital of australia."),
    ("What do you need to make tea?", "a cup, hot water and some tea."),
    ("What is the opposite of cold?", "hot."),
    ("Who was David Unaipon?", "he was a ngarrindjeri writer and inventor."),
    ("How do you spell tree?", "t r e e."),
    ("Write a sentence about the ocean.", "the waves broke on the rocks."),
    ("What makes a bicycle move?", "the rider turns the pedals."),
    ("What is the first month of the year?", "january."),
    ("What do you see in the night sky?", "the moon and stars."),
    ("What comes after three?", "four."),
    ("How do I post a letter?", "put a stamp on the envelope."),
    ("What is an island?", "land surrounded by water."),
]
SPEED_TEXT = "what can you tell me about the sea and the rivers of australia? "


def distribution(x):
    x = x.astype("d")
    x -= x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def metrics(ref, candidate, targets):
    a, b = map(distribution, (ref, candidate))
    return {
        "points": len(a),
        "top1": float((a.argmax(1) == b.argmax(1)).mean()),
        "kl": float((np.exp(a) * (a - b)).sum(1).mean()),
        "target_ce": float(-b[np.arange(len(targets)), targets].mean()),
    }


def check(m):
    logits, targets = [], []
    for q, a in PROBES:
        m.reset()
        ids = m.prompt(q)
        for token in ids[:-1]:
            m.step(token, False)
        prev = ids[-1]
        for token in m.tokenizer.encode(a).ids + [2]:
            logits.append(m.step(prev))
            targets.append(token)
            prev = token
    return np.stack(logits), np.array(targets)


def speed(m, count=5):
    ids = m.prompt(SPEED_TEXT * 10)[:96]
    assert len(ids) == 96
    times = []
    for _ in range(count + 1):
        m.reset()
        start = time.perf_counter()
        for i, token in enumerate(ids):
            if i == 32:
                decode = time.perf_counter()
            m.step(token, i >= 31)
        elapsed = time.perf_counter() - decode
        times.append([1000 * (decode - start), 64 / elapsed])
    return {
        "median_prefill_ms": np.median(times[1:], axis=0)[0],
        "median_tokens_s": np.median(times[1:], axis=0)[1],
        "samples": times[1:],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument(
        "reference",
        type=Path,
        help="Logits NPZ. Create with --save from the FP32 export.",
    )
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    m = Engine(a.model)
    values, targets = check(m)
    if a.save:
        assert m.config["format"] == "fp32"
        np.savez(a.reference, values=values, targets=targets)
    d = np.load(a.reference)
    np.testing.assert_array_equal(d["targets"], targets)
    print(
        json.dumps(
            {
                "hash": m.config["sha256"],
                "bytes": m.config["bytes"],
                "speed": speed(m),
                "drift": metrics(d["values"], values, targets),
            },
            indent=2,
        )
    )
