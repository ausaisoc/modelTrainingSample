"""Fetch a pinned, integrity-checked selection of Hugging Face Parquet files."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "data/manifests/expanded_sources.json"
RAW = ROOT / "data/raw/expanded"


def check_space(path, size):
    if shutil.disk_usage(path).free < size + 6 * 1024**3:
        raise OSError("Insufficient space. Keep 6 GiB free or use another volume.")


def verify(path, row):
    if not path.is_file() or path.stat().st_size != row["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == row["sha256"]


def fetch(row, root=RAW):
    dest = root / row["source"] / Path(row["file"]).name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if verify(dest, row):
        return
    url = row.get("url")
    if not url:
        url = f"https://huggingface.co/datasets/{row['repo']}/resolve/{row['revision']}/{row['file']}"
    tmp = dest.with_suffix(".part")
    for attempt in range(4):
        try:
            start = tmp.stat().st_size if tmp.exists() else 0
            if start >= row["bytes"]:
                tmp.unlink()
                start = 0
            check_space(dest.parent, row["bytes"] - start)
            headers = {"Range": f"bytes={start}-"} if start else {}
            with requests.get(
                url, stream=True, headers=headers, timeout=(20, 120)
            ) as res:
                if res.status_code not in (200, 206):
                    raise ValueError(f"HTTP {res.status_code}")
                if res.status_code == 206 and not res.headers.get(
                    "Content-Range", ""
                ).startswith(f"bytes {start}-"):
                    raise ValueError("Wrong resume offset")
                with tmp.open("ab" if res.status_code == 206 else "wb") as f:
                    for block in res.iter_content(1024**2):
                        f.write(block)
            if not verify(tmp, row):
                raise ValueError("Length or checksum mismatch")
            tmp.replace(dest)
            print("Verified", dest.relative_to(ROOT), row["bytes"], flush=True)
            return
        except (requests.RequestException, ValueError) as exc:
            print(type(exc).__name__, str(exc)[:35], row["file"], flush=True)
            if attempt == 3:
                raise RuntimeError(f"Failed to fetch {row['file']}") from None
            time.sleep(2**attempt)


if __name__ == "__main__":
    for item in json.loads(LOCK.read_text()):
        fetch(item)
