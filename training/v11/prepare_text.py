"""Recover V1 documents by index, screen and deduplicate canonical V1.1 text."""

import argparse
import gzip
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import ByteLevelBPETokenizer

SPLITS = ("val", "train")  # Reserve holdouts first when normalisation creates duplicates.
OLD = "3eaf8786d0e3de7a3f6f1cab4e431f97e3f48500c706110f17c2c55a0bb6a0ce"
PRINTABLE = re.compile(r"[\x20-\x40\x5b-\x7e]+")
CASE_TASK = re.compile(
    r"\b(?:upper[ -]?case|lower[ -]?case|capitalis(?:e|ation)|capitaliz(?:e|ation)|"
    r"capital letters?|all caps|title case|sentence case|camelcase|case[- ]sensitive)\b"
)
MAPPING = {
    "‘’‚‛": "'",
    "“”„‟«»": '"',
    "‐‑‒–−": "-",
    "—―": " - ",
    "…": "...",
    "•": "*",
    "§": " section ",
    "£": " gbp ",
    "€": " eur ",
    "°": " degrees ",
    "×": " x ",
    "÷": " / ",
    "≤": " <= ",
    "≥": " >= ",
    "≠": " != ",
    "½": " 1/2 ",
    "¼": " 1/4 ",
    "¾": " 3/4 ",
    "æÆ": "ae",
    "œŒ": "oe",
    "ßẞ": "ss",
    "øØ": "o",
    "łŁ": "l",
    "ðÐ": "d",
    "þÞ": "th",
    "đĐ": "d",
    "\u00ad": "",
}
TRANS = str.maketrans({c: dst for src, dst in MAPPING.items() for c in src})


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean(text):
    """Preserve punctuation. Reject a whole unit when characters cannot be converted."""
    if not text.isascii():
        text = unicodedata.normalize("NFKD", text.translate(TRANS))
        text = re.sub("[\u0300-\u036f]", "", text)
    text = " ".join(text.lower().split())
    return text if PRINTABLE.fullmatch(text) else ""


def key(text):
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def write_line(f, row):
    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("ascii") + b"\n")


def verified(root, ext):
    meta = json.loads((root / "metadata.json").read_bytes())
    require(meta["tokenizer"] == OLD, "Unexpected source tokenizer")
    for split in SPLITS:
        require(digest(root / f"{split}.{ext}") == meta[split]["sha256"], "Source hash mismatch")
    return meta


def documents(root, tok, dest):
    meta = verified(root, "bin")
    seen = set()
    results = {}
    for split in SPLITS:
        ids = np.memmap(root / f"{split}.bin", mode="r", dtype="<u2")
        counts = Counter()
        pos = 0
        pending = []
        with (dest / f"books-{split}.jsonl").open("xb") as out:

            def flush():
                batch = tok.decode_batch([v for _, v in pending], skip_special_tokens=False)
                for (source, _), raw in zip(pending, batch, strict=True):
                    parts = []
                    for part in raw.splitlines():
                        if not part:
                            continue
                        s = clean(part)
                        if s:
                            parts.append(s)
                        else:
                            counts["rejected_paragraphs"] += 1
                    text = " ".join(parts)
                    if len(text) < (7000 if source["source"] in ("gutenberg", "original") else 240):
                        counts["too_short"] += 1
                        continue
                    fingerprint = key(text)
                    if fingerprint in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(fingerprint)
                    counts["documents"] += 1
                    counts["characters"] += len(text)
                    write_line(out, [source["source"], source["start"], text])
                pending.clear()

            last = 0
            with gzip.open(root / "documents.jsonl.gz") as rows:
                for line in rows:
                    r = json.loads(line)
                    if r["split"] != split:
                        continue
                    end = pos + r["tokens"]
                    require(
                        r["start"] == pos and pos < end <= len(ids) and ids[end - 1] == 2,
                        "Source index is not aligned to EOS",
                    )
                    pending.append((r, ids[pos : end - 1].tolist()))
                    pos = end
                    if pos - last >= 256000 or len(pending) >= 512:
                        flush()
                        if pos // 25000000 > last // 25000000:
                            print("decoded", split, pos, "/", len(ids), flush=True)
                        last = pos
                flush()
        require(pos == len(ids) and counts["documents"] > 0, "Incomplete document stream")
        results[split] = dict(counts, input_tokens=pos, input_sha256=meta[split]["sha256"])
        print("prose", split, counts, flush=True)
    return results


def chats(root, dest):
    meta = verified(root, "jsonl")
    seen = set()
    results = {}
    for split in SPLITS:
        counts = Counter()
        with (
            (root / f"{split}.jsonl").open("rb") as rows,
            (dest / f"chat-{split}.jsonl").open("xb") as out,
        ):
            for i, line in enumerate(rows):
                counts["input"] += 1
                row = json.loads(line)
                turns = row["messages"]
                require(len(turns) > 0 and len(turns) % 2 == 0, "Expected complete pairs")
                parts = []
                for j, turn in enumerate(turns):
                    require(turn["role"] == ("assistant" if j % 2 else "user"), "Bad role")
                    s = clean(turn["content"])
                    if not s or (j % 2 == 0 and CASE_TASK.search(s)):
                        break
                    parts.append(s)
                if len(parts) != len(turns):
                    counts["unsupported_or_case_sensitive"] += 1
                    continue
                fingerprint = key(parts[0])
                if fingerprint in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(fingerprint)
                counts["examples"] += 1
                write_line(out, [row["source"].lower(), i, parts])
        require(
            counts["input"] == meta[split]["examples"] and counts["examples"] > 0,
            "Incomplete chat stream",
        )
        results[split] = dict(counts, input_sha256=meta[split]["sha256"])
        print("chat", split, counts, flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("processed", type=Path)
    p.add_argument("london", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    args.dest.mkdir(parents=True, exist_ok=False)
    vocab, merges = (args.london / s for s in ("vocab.json", "merges.txt"))
    require(
        hashlib.sha256(vocab.read_bytes() + merges.read_bytes()).hexdigest() == OLD,
        "Expected the pinned source vocabulary",
    )
    tok = ByteLevelBPETokenizer(str(vocab), str(merges))
    result = {
        "source_tokenizer": OLD,
        "chat": chats(args.processed / "instruct_expanded", args.dest),
        "books": documents(args.processed / "english_expanded", tok, args.dest),
    }
    (args.dest / "complete.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
