"""Build the private V1.1 splits and fit the training-only BPE."""

import argparse
import json
import os
import tempfile
from collections import Counter
from itertools import islice
from pathlib import Path

import numpy as np
from prepare_text import CASE_TASK, PRINTABLE, SPLITS, clean, digest, key, require, write_line
from vocab import chunks, fit, load, records

BLOCK = 512
READER, TUTOR = "reader: ", " tutor: "


def facts(folder):
    """Only the text and question/answer fields enter the model."""
    data = {s: {"books": [], "chat": []} for s in SPLITS}
    seen = set()
    skipped = Counter()
    hashes = {}
    references = json.loads((folder / "sources.json").read_bytes())
    groups = {}
    require(isinstance(references, dict) and references, "Missing references")
    for path in sorted(folder.glob("*.jsonl")):
        require(not path.is_symlink(), "Expected local fact files")
        hashes[path.name] = digest(path)
        for row in records(path):
            if not isinstance(row, dict) or not {"text", "qa"}.issubset(row):
                skipped["other_record"] += 1
                continue
            split = row.get("split")
            if split in ("test", "eval", "holdout"):
                skipped["test"] += 1
                continue
            require(
                split in SPLITS and row.get("id") and row.get("sources"), "Unverified fact record"
            )
            require(set(row["sources"]) <= references.keys(), "Unknown reference")
            group = row["group"]
            require(group and groups.setdefault(group, split) == split, "Fact group spans splits")
            identifier = key(str(row["id"]).encode("utf-8").hex())[:24]
            require(identifier not in seen, "Repeated fact ID")
            seen.add(identifier)
            text = clean(row["text"])
            if not text:
                skipped["text"] += 1
            else:
                data[split]["books"].append(("facts", identifier, text))
            for i, pair in enumerate(row["qa"]):
                require(isinstance(pair, list) and len(pair) == 2, "Expected question-answer pairs")
                q, a = map(clean, pair)
                if not q or not a or CASE_TASK.search(q):
                    skipped["pair"] += 1
                    continue
                data[split]["chat"].append(("facts", f"{identifier}-{i}", [q, a]))
    for part in ("books", "chat"):
        seen = set()
        for split in SPLITS:
            rows = []
            for r in data[split][part]:
                k = r[2] if part == "books" else r[2][0]
                if k not in seen:
                    rows.append(r)
                    seen.add(k)
                else:
                    skipped["duplicate_" + part] += 1
            data[split][part] = rows
            require(rows, f"Missing fact {part} for {split}")
    return data, {"files": hashes, "skipped": dict(skipped)}


def streams(cache, extra, part, split):
    # The pre-screened corpus reserves validation first. Apply the same rule across sources.
    def identity(row):
        return row[2] if part == "books" else row[2][0]

    reserved = {identity(r) for r in extra["val"][part]}
    if split == "train":
        reserved.update(identity(r) for r in extra["train"][part])
    for item in records(cache / f"{part}-{split}.jsonl"):
        if identity(item) not in reserved:
            yield item
    copies = (8 if part == "books" else 3) if split == "train" else 1
    for _ in range(copies):
        yield from extra[split][part]


def training_text(cache, extra):
    for _, _, doc in streams(cache, extra, "books", "train"):
        yield from chunks(doc)
    for _, _, turns in streams(cache, extra, "chat", "train"):
        yield from turns


def batches(iterator, limit):
    while batch := list(islice(iterator, limit)):
        yield batch


def encoded(tok, texts):
    require(all(PRINTABLE.fullmatch(s) for s in texts), "Noncanonical input")
    items = tok.encode_batch(texts, add_special_tokens=False)
    result = [item.ids for item in items]
    require(all(ids and min(ids) >= 5 for ids in result), "Control ID in text")
    require(tok.decode_batch(result, skip_special_tokens=False) == texts, "BPE round-trip failed")
    return result


def prose(tok, stream, out, split):
    totals = Counter()
    docs = Counter()
    path = out / f"{split}.bin"
    with path.open("xb") as f, (out / f"{split}.index.jsonl").open("xb") as index:
        pending = []
        size = 0

        def flush():
            it = iter(encoded(tok, [part for _, _, parts in pending for part in parts]))
            for name, ref, parts in pending:
                start = f.tell() // 2
                for _ in parts:
                    f.write(np.asarray(next(it), dtype="<u2").tobytes())
                f.write(b"\x02\x00")
                length = f.tell() // 2 - start
                totals[name] += length
                docs[name] += 1
                write_line(index, [name, ref, start, length])
            pending.clear()

        for name, ref, text in stream:
            pending.append((name, ref, list(chunks(text))))
            size += len(text)
            if size >= 512000 or len(pending) >= 256:
                flush()
                size = 0
        if pending:
            flush()
    require(totals["facts"] and sum(totals.values()) * 2 == path.stat().st_size, "Incomplete prose")
    return {
        "files": dict(totals),
        "documents": dict(docs),
        "tokens": sum(totals.values()),
        "sha256": digest(path),
    }


def conversation(parts, lengths, prefixes):
    n, targets = 0, 0
    for i in range(0, len(parts), 2):
        answer = lengths[i + 1] + 1
        length = sum(prefixes) + lengths[i] + answer
        if n + length > BLOCK:
            return i, n, targets
        n += length
        targets += answer
    return len(parts), n, targets


def chat(tok, stream, out, split):
    stats, counts = Counter(), Counter()
    tags = encoded(tok, [READER, TUTOR])
    prefixes = list(map(len, tags))
    path = out / f"{split}.jsonl"
    with path.open("xb") as out, path.with_suffix(".bin").open("xb") as packed:
        for batch in batches(stream, 256):
            it = iter(encoded(tok, [s for _, _, parts in batch for s in parts]))
            for name, ref, parts in batch:
                segments = [next(it) for _ in parts]
                end, n, targets = conversation(parts, list(map(len, segments)), prefixes)
                if not end:
                    stats["overlength"] += 1
                    continue
                if end < len(parts):
                    stats["trimmed"] += 1
                msgs = []
                ids = []
                for i, s in enumerate(parts[:end]):
                    msgs.append({"role": "assistant" if i % 2 else "user", "content": s})
                    ids.extend(tags[i % 2])
                    ids.extend(segments[i])
                    if i % 2:
                        ids.append(2)
                require(len(ids) == n and 0 < targets < n <= BLOCK, "Chat length mismatch")
                stats.update(examples=1, tokens=n, target_tokens=targets)
                counts[name] += 1
                write_line(
                    out,
                    dict(
                        id=f"{name}-{ref}-{stats['examples']}",
                        messages=msgs,
                        tokens=n,
                        target_tokens=targets,
                        source=name,
                    ),
                )
                # Exact masked-input sequence, delimited by a pad ID between examples.
                packed.write(np.asarray(ids[:-1] + [1], dtype="<u2").tobytes())
    require(counts["facts"] > 0, "Missing instruction supplement")
    return dict(
        stats,
        sources=dict(counts),
        sha256=digest(path),
        inputs_sha256=digest(path.with_suffix(".bin")),
    )


def build(cache, snapshot, dest):
    inputs = json.loads((cache / "complete.json").read_text())
    extra, report = facts(snapshot)
    # Existing holdouts also take precedence over matching training supplements.
    for name in ("books", "chat"):
        train = extra["train"][name]
        hold = {r[2] if name == "books" else r[2][0] for r in records(cache / f"{name}-val.jsonl")}
        train[:] = [r for r in train if (r[2] if name == "books" else r[2][0]) not in hold]
        require(train, "No training supplement after holdout filtering")
    report["unique"] = {s: {k: len(v) for k, v in extra[s].items()} for s in SPLITS}
    print("Fitting tokenizer", report["unique"], flush=True)
    tok = fit(training_text(cache, extra))
    path = dest / "tokenizer/tokenizer.json"
    path.parent.mkdir()
    path.write_text(tok.to_str(), encoding="utf-8")
    signature = digest(path)
    print("Fitted", signature, flush=True)
    tok = load(path, canonical=True)
    for name, part, encoder in (("english", "books", prose), ("instruct", "chat", chat)):
        out = dest / name
        out.mkdir()
        meta = {"tokenizer": signature, "format": "v11"}
        for split in SPLITS:
            meta[split] = encoder(tok, streams(cache, extra, part, split), out, split)
            print(name, split, meta[split]["tokens"], flush=True)
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (dest / "provenance.json").write_text(
        json.dumps({"v1": inputs, "supplement": report, "tokenizer": signature}, indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("facts", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    os.umask(0o077)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    require(not a.out.exists(), "Use a fresh output directory")
    with tempfile.TemporaryDirectory(dir=a.out.parent) as work:
        dest = Path(work) / "v11"
        dest.mkdir()
        build(a.cache, a.facts, dest)
        dest.rename(a.out)


if __name__ == "__main__":
    main()
