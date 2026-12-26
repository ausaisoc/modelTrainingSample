"""Fetch the curated selection from a Project Gutenberg mirror, caching originals."""

import csv
import hashlib
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/gutenberg_london.csv"
RAW = ROOT / "data/raw/gutenberg"
MIRROR = "https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg"


def body(raw):
    text = raw.decode("utf-8").lstrip("\ufeff").replace("\r\n", "\n")
    parts = re.split(
        r"(?im)^\*\*\* *(?:START|END) OF (?:THE|THIS) PROJECT GUTENBERG .*?\*\*\* *$", text
    )
    if len(parts) != 3 or len(parts[1]) < 10000:
        raise ValueError("Missing Gutenberg markers or incomplete text")
    return parts[1].strip() + "\n"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(encoding="utf-8") as f:
        books = list(csv.DictReader(f))
    failures = []
    for book in books:
        number = book["id"]
        url = f"{MIRROR}/{'/'.join(number[:-1])}/{number}/{number}-0.txt"
        path = RAW / f"{number}.txt"
        try:
            if path.exists():
                raw = path.read_bytes()
            else:
                time.sleep(2)
                response = requests.get(url, timeout=45)
                response.raise_for_status()
                raw = response.content
            clean = body(raw)
            digest = hashlib.sha256(raw).hexdigest()
            if book.get("sha256") and book["sha256"] != digest:
                raise ValueError("Edition changed. Review the source before updating the manifest.")
            # Line offsets refer to the checked, marker-free edition.
            clean = "\n".join(clean.splitlines()[int(book["start_line"]) - 1 :])
            clean = re.sub(r"\[(?:Illustration|_Transcriber's Note)[^\]]*\]", "", clean)
            clean = clean.split("CHISWICK PRESS:")[0].split("THE WALTER SCOTT PRESS,")[0]
            clean = re.sub(r"\n{3,}", "\n\n", clean.strip()) + "\n"
            if not path.exists():
                path.write_bytes(raw)
            out = RAW / book["split"]
            out.mkdir(exist_ok=True)
            (out / path.name).write_text(clean, encoding="utf-8")
            print(number, book["title"], len(clean), digest, flush=True)
        except (requests.RequestException, ValueError) as exc:
            print(number, exc, flush=True)
            failures.append(number)
    if failures:
        raise SystemExit(f"Failed books: {failures}")


if __name__ == "__main__":
    main()
