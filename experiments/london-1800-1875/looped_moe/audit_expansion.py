"""Read back both English datasets and check split boundaries, sizes, and label masks."""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter

from english import english
from expand_books import DEST as PRETRAIN
from expand_books import V15_DEST, V15_LOCK
from expand_chat import DEST as CHAT
from instruct import EOS, IGNORE
from posttrain import read_split, tensors
from prepare import tokenizer
from train import load_data


def audit_pretrain(root=PRETRAIN):
    meta, train, val = load_data(root)
    if root == V15_DEST:
        assert len(train) > 2_000_000_000, "Training budget exceeds available targets"
        assert hashlib.sha256(V15_LOCK.read_bytes()).hexdigest() == meta["books_manifest_sha256"]
    offsets, counts = Counter(), Counter()
    seen = set()
    tok = tokenizer()
    rng = random.Random(42)
    samples = []
    with gzip.open(root / "documents.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            split = item["split"]
            stream = {"train": train, "val": val}[split]
            title = " ".join(item["title"].casefold().split())
            assert title not in seen
            seen.add(title)
            assert item["start"] == offsets[split] and item["tokens"] > 1
            offsets[split] += item["tokens"]
            assert stream[offsets[split] - 1] == EOS
            counts[split, item["source"]] += 1
            # Verify language after tokenization on a reproducible sample of stored passages.
            if item["source"] in ("original", "gutenberg") or rng.randrange(100) == 0:
                ids = stream[item["start"] : min(offsets[split] - 1, item["start"] + 2048)]
                first = tok.decode(ids.tolist()).split("\n\n", 1)[0]
                samples.append(first)
    assert samples and all(english(samples)), "Review language in decoded pretraining data"
    print(len(samples), "decoded opening passages passed English screening", flush=True)
    for split, stream in [("train", train), ("val", val)]:
        assert offsets[split] == len(stream)
        assert int(stream.max()) < 50000
        for source, stats in meta["sources"][split].items():
            assert stats["documents"] == counts[split, source]
        print(split, len(stream), "tokens", meta["sources"][split], flush=True)


def audit_chat():
    seen = set()
    for split in ("val", "train"):
        meta, rows = read_split(split, CHAT)
        queries = set()
        total = 0
        for row, ids, labels in rows:
            prompt = " ".join(row["messages"][0]["content"].casefold().split())
            assert prompt not in seen and prompt not in queries
            queries.add(prompt)
            assert len(ids) == len(labels) == row["tokens"] <= 512
            assert labels[-1] == EOS and labels[0] == IGNORE
            assert sum(y != IGNORE for y in labels) == row["target_tokens"]
            total += row["target_tokens"]
        sample = random.Random(42).sample(rows, min(len(rows), 1000))
        messages = [m["content"] for row, _, _ in sample for m in row["messages"]]
        assert all(english(messages)), "Review language in stored conversations"
        print(
            split,
            len(messages),
            "sampled chat messages passed English screening",
            flush=True,
        )
        seen.update(queries)
        assert total == meta[split]["target_tokens"]
        assert len(rows) == meta[split]["examples"]
        x, y = tensors(rows[:8], "cpu")
        assert x.shape == y.shape and x.shape[1] <= 512
        print(split, len(rows), "conversations", total, "target tokens", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v15", action="store_true")
    if parser.parse_args().v15:
        audit_pretrain(V15_DEST)
    else:
        audit_chat()
        audit_pretrain()
