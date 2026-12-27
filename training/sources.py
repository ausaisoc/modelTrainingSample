"""Stream the exact Parquet sources listed in the expansion manifest."""

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/expanded"
LOCK = ROOT / "data/manifests/expanded_sources.json"
WIKI = RAW / "wikipedia-20231101.zip"


def check_space():
    if shutil.disk_usage(RAW).free < 6 * 1024**3:
        raise OSError("Less than 6 GiB free. Move data/raw or data/processed to a larger disk.")


def files(source, lock=LOCK, raw=RAW):
    for entry in json.loads(lock.read_text()):
        if entry["source"] != source:
            continue
        path = raw / source / Path(entry["file"]).name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError(f"Corrupt {path}")
        yield path


def records(path, size=256):
    for b in pq.ParquetFile(path).iter_batches(batch_size=size):
        yield from b.to_pylist()


def package_wikipedia():
    tmp = WIKI.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr(
            "README.txt",
            (
                "Wikipedia contributors, 2023-11-01, via https://huggingface.co/datasets/wikimedia/wikipedia\n"
                "CC BY-SA 3.0 https://creativecommons.org/licenses/by-sa/3.0/ and GFDL per dataset card.\n"
                "Article URLs and IDs are preserved. See each article history for contributors.\n"
                "Complete Simple English shard and selected English shards, converted to JSON Lines.\n"
            ),
        )
        entries = [
            row for row in json.loads(LOCK.read_text()) if row["source"] in ("english", "simple")
        ]
        archive.writestr("sources.json", json.dumps(entries, indent=2))
        for source in ("simple", "english"):
            for path in files(source):
                name = source + "/" + path.stem + ".jsonl"
                with archive.open(name, "w", force_zip64=True) as dest:
                    for i, row in enumerate(records(path), 1):
                        if i % 10000 == 1:
                            check_space()
                        dest.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
                print(name, i, flush=True)
    tmp.replace(WIKI)
    print(WIKI, WIKI.stat().st_size)


if __name__ == "__main__":
    package_wikipedia()
