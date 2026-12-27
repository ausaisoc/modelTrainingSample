"""Stream English Wikipedia and Gutenberg into the existing uint16 trainer format."""

import argparse
import csv
import gzip
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import chain

import numpy as np

from english import HOLDOUT, english
from prepare import BOOKS, tokenizer, tokenizer_id
from sources import LOCK, ROOT, WIKI, check_space, files, records

DEST = ROOT / "data/processed/english_expanded"
MARKERS = re.compile(
    r"(?im)^\*{3}\s*(?:START|END) OF (?:THE|THIS) PROJECT GUTENBERG [^\n]*?\*{3}\s*$"
)
NOTICE = re.compile(
    r"(?im)^\s*(?:references|external links|see also|other websites|further reading|bibliography)\s*$"
)
EXCLUDE = re.compile(r"(?i)^(?:list of |disambiguation|index of )|\(disambiguation\)$")


V15_LOCK = ROOT / "data/manifests/v15_books.json"
V15_DEST = ROOT / "data/processed/english_v15"


def book_docs(extra=()):
    with (ROOT / "data/manifests/gutenberg_london.csv").open(encoding="utf-8") as f:
        original = list(csv.DictReader(f))
    seen = {r["id"] for r in original}
    for row in original:
        if row["split"] == "train":
            key = row["id"]
            yield (
                "original",
                key,
                row["title"],
                (BOOKS / "train" / f"{key}.txt").read_text(encoding="utf-8"),
            )
    for path in chain(files("books"), extra):
        for item in records(path, 4):
            key = item["id"].split("-")[0]
            if not key.isdigit() or key in seen:
                continue
            parts = MARKERS.split(item["text"].replace("\r", ""))
            if len(parts) != 3:
                continue
            header, content, _ = parts
            title = re.search(r"(?im)^Title:[ \t]*(.+)", header)
            title = title[1].strip() if title else header.strip().split("\n")[0].strip()[:180]
            if re.search(r"(?im)^Language:\s*(?!English\s*$)\S+", header):
                continue
            if re.search(
                r"(?i)\bemma\b|\btale of two cities\b|bilingual|dictionary|parallel text", title
            ):
                continue
            if len(content) < 10000 or HOLDOUT.search(content):
                continue
            seen.add(key)
            yield "gutenberg", key, title, content


def wiki_docs():
    with zipfile.ZipFile(WIKI) as z:
        expected = [x for x in json.loads(LOCK.read_text()) if x["source"] in {"english", "simple"}]
        if json.loads(z.read("sources.json")) != expected:
            raise ValueError("Rebuild the Wikipedia ZIP with sources.py")
        for name in z.namelist():
            if not name.endswith(".jsonl"):
                continue
            source = name.split("/")[0]
            with z.open(name) as stream:
                for line in stream:
                    row = json.loads(line)
                    if EXCLUDE.search(row["title"]) or HOLDOUT.search(row["title"]):
                        continue
                    text = NOTICE.split(row["text"], maxsplit=1)[0]
                    if len(text) >= 300 and not HOLDOUT.search(text):
                        yield source, row["url"], row["title"], text


def filter_prose(text, book):
    parts = []
    for paragraph in re.split(r"\n\s*\n" if book else r"\n+", text):
        p = " ".join(paragraph.split())
        if len(p) < 35 or "project gutenberg" in p.lower() or p.startswith("[Illustration"):
            continue
        if p.count("|") > 3 or sum(c.isalpha() for c in p) < 0.52 * len(p):
            continue
        # Bound classification windows even when line breaks have been lost.
        while len(p) > 900:
            cut = p.rfind(" ", 500, 900)
            if cut == -1:
                cut = 900
            parts.append(p[:cut])
            p = p[cut:].strip()
        if p:
            parts.append(p)
    keep = english(parts)
    result = "\n\n".join(p for p, ok in zip(parts, keep) if ok)
    if len(result) < (7000 if book else 240) or len(result) < len(text) * 0.45:
        return ""
    return result


def groups(text):
    # Keep the Rust tokeniser's memory bounded for long books.
    while len(text) > 48000:
        cut = text.rfind("\n", 40000, 48000) + 1
        cut = cut or 48000
        yield text[:cut]
        text = text[cut:]
    yield text


def build(dest=None, *, v15=False):
    if dest is None:
        dest = V15_DEST if v15 else DEST
    extra = files("books", V15_LOCK, ROOT / "data/raw/v15") if v15 else ()
    dest.mkdir(parents=True, exist_ok=True)
    check_space()
    tok = tokenizer()
    seen, titles = set(), set()
    totals = {s: defaultdict(Counter) for s in ("train", "val")}
    with ExitStack() as stack:
        outputs = {s: stack.enter_context((dest / f"{s}.tmp").open("wb")) for s in totals}
        index = stack.enter_context(gzip.open(dest / "documents.tmp", "wt", encoding="utf-8"))
        pending = []

        def flush():
            batch = [part for *_, parts in pending for part in parts]
            if not batch:
                return
            encoded = iter(tok.encode_batch(batch))
            for split, source, key, title, parts in pending:
                f = outputs[split]
                start = f.tell() // 2
                for _ in parts:
                    np.asarray(next(encoded).ids, dtype="<u2").tofile(f)
                f.write(b"\x02\x00")
                length = f.tell() // 2 - start
                totals[split][source].update(documents=1, tokens=length)
                url = (
                    key if key.startswith("https://") else f"https://www.gutenberg.org/ebooks/{key}"
                )
                index.write(
                    json.dumps(
                        {
                            "source": source,
                            "url": url,
                            "title": title,
                            "split": split,
                            "start": start,
                            "tokens": length,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            pending.clear()

        for book, docs in [(True, book_docs(extra)), (False, wiki_docs())]:
            for i, (source, key, title, text) in enumerate(docs):
                if i % (200 if book else 20000) == 0:
                    check_space()
                    print(source, i, outputs["train"].tell() // 2, flush=True)
                name = " ".join(title.casefold().split())
                if name in titles:
                    continue
                content = filter_prose(text, book)
                if not content:
                    continue
                fingerprint = hashlib.sha256(content.encode()).digest()
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                titles.add(name)
                sample = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
                split = "val" if source != "original" and sample % 100 == 0 else "train"
                pending.append((split, source, key, title, list(groups(content))))
                if book or len(pending) >= 32:
                    flush()
            flush()
    meta = {"tokenizer": tokenizer_id(), "sources": totals}
    for split, sources in totals.items():
        path = dest / f"{split}.tmp"
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        counts = {name: c["tokens"] for name, c in sources.items()}
        if not counts or sum(counts.values()) * 2 != path.stat().st_size:
            raise ValueError(f"Inconsistent {split} stream")
        meta[split] = {"files": counts, "sha256": digest}
    if v15:
        meta["books_manifest_sha256"] = hashlib.sha256(V15_LOCK.read_bytes()).hexdigest()
        if sum(meta["train"]["files"].values()) <= 2_000_000_000:
            raise ValueError("Insufficient training targets. Add more English shards.")
    for name in (*totals, "documents"):
        (dest / f"{name}.tmp").replace(
            dest / (name + ".bin" if name != "documents" else "documents.jsonl.gz")
        )
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v15", action="store_true")
    build(v15=parser.parse_args().v15)
