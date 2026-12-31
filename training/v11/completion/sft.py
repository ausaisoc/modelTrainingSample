"""Derive general, matched question and second-stage reply schedules."""

import argparse
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from prepare import CHAT, MIX, TEXT, TOKEN, clean, dump, line, read, require, rows, sha


def link(src, dest):
    # Data roots are local to the private installation.
    dest.symlink_to(os.path.relpath(src.resolve(), dest.parent.resolve()))


def write_chat(out, name, stream, ordered, extra_val):
    path = out / name
    path.mkdir()
    meta = dict(format="v11", tokenizer=TOKEN, ordered=ordered, stage=name)
    for split, records in (("train", stream), ("val", extra_val)):
        file = path / f"{split}.jsonl"
        if records is None:
            link(CHAT / "val.jsonl", file)
            meta[split] = read(CHAT / "metadata.json")[split]
            continue
        counts = Counter()
        sources = Counter()
        with file.open("w") as f:
            for r in records:
                counts.update(examples=1, tokens=r["tokens"], target_tokens=r["target_tokens"])
                sources[r["source"]] += 1
                f.write(line(r))
        meta[split] = dict(counts, sha256=sha(file), sources=sources)
    dump(path / "metadata.json", meta)
    print(name, meta["train"]["examples"], meta["train"]["target_tokens"], flush=True)


def build(src, out):
    out.mkdir()
    mix = Path("au-next/mix.jsonl")
    require(sha(mix) == MIX, "unexpected mix")
    reference = read(CHAT / "metadata.json")
    for split in ("train", "val"):
        require(sha(CHAT / f"{split}.jsonl") == reference[split]["sha256"], "installed chat hash")
    require(
        reference["train"]["sha256"]
        == "e201ab1c4f0011c2d5be0bb38d014fb048cfed5fc94df6df7b1bb4c6116324cc",
        "unknown chat version",
    )
    teaching = list(rows(src / "teaching-train.jsonl"))
    targets = {
        (clean(pair[0]["content"]), clean(pair[1]["content"]))
        for r in rows(mix)
        for pair in r["qa"]
    }
    require(len(targets) == 32552, "AU duplicates")
    questions = {r["messages"][0]["content"] for r in teaching}
    seen = set()
    by_length = defaultdict(list)
    rng = random.Random(42)
    for split in ("val", "train"):
        for row in rows(CHAT / f"{split}.jsonl"):
            q = row["messages"][0]["content"]
            if q in questions:
                seen.add(q)
            if split == "train":
                targets.discard((q, row["messages"][1]["content"]))
                by_length[min(row["target_tokens"], 512)].append(row)
    require(not targets, f"missing installed answers {len(targets)}")
    require(not seen, f"teaching conflict {len(seen)}")
    require(
        len({r["messages"][0]["content"] for r in teaching}) == len(teaching), "teaching duplicates"
    )
    for pool in by_length.values():
        rng.shuffle(pool)

    def match(target, used):
        for key in sorted(by_length, key=lambda k: abs(k - target)):
            for r in by_length[key]:
                if r["id"] not in used:
                    used.add(r["id"])
                    return r
        raise ValueError("no control")

    from itertools import chain

    selected = set()
    write_chat(out, "general", chain(rows(CHAT / "train.jsonl"), teaching), False, None)
    write_chat(
        out,
        "substitute",
        chain(rows(CHAT / "train.jsonl"), (match(r["target_tokens"], selected) for r in teaching)),
        False,
        None,
    )
    all_val = []
    for kind in ("voice", "dialogue", "listening"):
        sample = list(rows(src / f"{kind}-val.jsonl"))
        all_val.extend(sample)
        write_chat(out, kind, rows(src / f"{kind}-train.jsonl"), False, sample)
    for kind, parts in (("D", ["voice", "dialogue"]), ("E", ["listening"])):
        trial = [row for part in parts for row in rows(src / f"{part}-train.jsonl")]
        rng.shuffle(trial)
        require(len({r["id"] for r in trial}) == len(trial), "duplicate trial ID")
        used = set()
        ordinary = [r for pool in by_length.values() for r in pool]
        rng.shuffle(ordinary)
        answers, control = [], []
        # Three full rehearsal batches precede each intervention, so a partial batch is last.
        for j in range(0, len(trial), 8):
            batch = []
            while len(batch) < 24:
                r = ordinary.pop()
                if r["id"] not in used:
                    batch.append(r)
                    used.add(r["id"])
            chosen = trial[j : j + 8]
            answers.extend(batch + chosen)
            control.extend(batch + [match(r["target_tokens"], used) for r in chosen])
        write_chat(out, kind + "1", answers, True, all_val)
        write_chat(out, kind + "0", control, True, all_val)
    # General replay excludes the legacy repeated facts at the end of the prose.
    text = read(TEXT / "metadata.json")
    path = out / "replay"
    path.mkdir()
    count = text["train"]["tokens"] - text["train"]["files"]["facts"]
    require(sha(TEXT / "train.bin") == text["train"]["sha256"], "prose mismatch")
    with (TEXT / "train.bin").open("rb") as fi, (path / "train.bin").open("wb") as fo:
        left = 2 * count
        while left:
            part = fi.read(min(left, 1 << 20))
            require(part, "short replay")
            fo.write(part)
            left -= len(part)
    text["train"] = {"tokens": count, "sha256": sha(path / "train.bin")}
    dump(path / "metadata.json", text)
    dump(
        out / "receipt.json",
        {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.input, args.out)
