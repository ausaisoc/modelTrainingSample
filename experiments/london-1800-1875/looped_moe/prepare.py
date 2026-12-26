"""Encode one UTF-8 book at a time using the repository's London BPE."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from tokenizers import ByteLevelBPETokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BPE = HERE.parent / "v0.5/v0.5/tokenizer_london"
BOOKS = ROOT / "data/raw/gutenberg"
DATA = ROOT / "data/processed/looped_moe"


def tokenizer():
    tok = ByteLevelBPETokenizer(str(BPE / "vocab.json"), str(BPE / "merges.txt"))
    if tok.get_vocab_size() != 50000 or tok.token_to_id("</s>") != 2:
        raise ValueError("Expected London v0.5 vocabulary")
    return tok


def tokenizer_id():
    return sha256((BPE / "vocab.json").read_bytes() + (BPE / "merges.txt").read_bytes()).hexdigest()


def prepare(source, output):
    tok = tokenizer()
    output.mkdir(exist_ok=True, parents=True)
    if source.resolve() == BOOKS:
        with (ROOT / "data/manifests/gutenberg_london.csv").open(encoding="utf-8") as f:
            expected = {f"{row['split']}/{row['id']}.txt" for row in csv.DictReader(f)}
        if expected != {str(p.relative_to(source)) for p in source.glob("*/*.txt")}:
            raise ValueError("Expected the complete selection. Run scripts/fetch_gutenberg.py")
    meta = {"tokenizer": tokenizer_id()}
    seen = set()
    for split in ("train", "val"):
        counts = {}
        digest = sha256()
        with (output / f"{split}.tmp").open("wb") as f:
            for path in sorted((source / split).glob("*.txt")):
                text = path.read_text(encoding="utf-8").strip()
                key = sha256(text.encode()).digest()
                if not text or key in seen:
                    raise ValueError(f"Empty or duplicate book: {path}")
                seen.add(key)
                ids = np.asarray(tok.encode(text).ids + [2], dtype="<u2")
                digest.update(ids)
                ids.tofile(f)
                counts[path.name] = len(ids)
        if not counts:
            raise ValueError(f"No .txt books in {source / split}")
        meta[split] = {"files": counts, "sha256": digest.hexdigest()}
        print(f"{split}: {len(counts)} books, {sum(counts.values()):,} tokens")
    for split in ("train", "val"):
        (output / f"{split}.tmp").replace(output / f"{split}.bin")
    (output / "metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=BOOKS)
    parser.add_argument("--output", type=Path, default=DATA)
    args = parser.parse_args()
    prepare(args.source, args.output)
