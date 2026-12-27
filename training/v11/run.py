"""Run a private V1.1 job from a verified snapshot. Safe to restart after interruption."""

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

DATA = Path("data/processed/v11")
RUN = Path("outputs/v11")
ENGINE = RUN / "bin/looped-mlx"
PYTHON = Path(".venv/bin/python")
RESULT = Path("run-state.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def status(stage):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), stage, flush=True)
    save(RESULT, dict(stage=stage, updated=int(time.time())))


def command(*args, **kwargs):
    subprocess.run(list(map(str, args)), check=True, **kwargs)


def check_manifest(root):
    meta = json.loads((root / "inputs.json").read_text())
    for filename, expected in meta["sha256"].items():
        p = root / filename
        if not p.resolve().is_relative_to(root.resolve()) or p.is_symlink() or sha(p) != expected:
            raise ValueError("Input integrity check failed")
    return meta


def report(meta):
    def get(path):
        return json.loads((DATA / path).read_text())

    memory = get("ngrams/metadata.json")
    doc = get("english/metadata.json")
    chat = get("instruct/metadata.json")
    provenance = get("provenance.json")
    if not (
        doc["tokenizer"]
        == chat["tokenizer"]
        == memory["tokenizer"]
        == sha(DATA / "tokenizer/tokenizer.json")
    ):
        raise ValueError("V1.1 preparation mismatch")
    # Only numeric observations and fingerprints leave the run directory.
    counts = {}
    for s in ("train", "val"):
        counts[s] = {
            "prose_tokens": doc[s]["tokens"],
            "prose_sha256": doc[s]["sha256"],
            "fact_tokens": doc[s]["files"]["facts"],
            "conversations": chat[s]["examples"],
            "assistant_targets": chat[s]["target_tokens"],
            "chat_sha256": chat[s]["sha256"],
            "fact_conversations": chat[s]["sources"]["facts"],
            "distinct_fact_documents": provenance["supplement"]["unique"][s]["books"],
            "distinct_fact_pairs": provenance["supplement"]["unique"][s]["chat"],
        }
    save(
        Path("prepared.json"),
        {
            "snapshot_epoch": meta["snapshot_epoch"],
            "snapshot_sha256": meta["snapshot_sha256"],
            "parameters": 99980928,
            "vocabulary": 16384,
            "counts": counts,
            "ngrams": memory,
        },
    )


def run():
    if (RUN / "complete").is_file():
        return
    status("checking inputs")
    meta = check_manifest(Path.cwd())
    if int(time.time()) < meta["not_before"]:
        raise RuntimeError("Before the requested start time")
    if shutil.disk_usage(".").free < (12 if DATA.exists() else 24) * (1 << 30):
        raise RuntimeError("Insufficient space")
    if not DATA.exists():
        status("preparing environment")
        if not PYTHON.is_file():
            command("uv", "venv", "--python", "/opt/homebrew/bin/python3.11", ".venv")
        command(
            "uv",
            "pip",
            "install",
            "--only-binary",
            ":all:",
            "--python",
            PYTHON,
            "tokenizers==0.22.1",
            "numpy==2.4.1",
        )
        status("fitting tokenizer and encoding both splits")
        command(PYTHON, "-u", "training/v11/build.py", "cache", "facts", DATA)
    if not (DATA / "ngrams/metadata.json").exists():
        status("checking masks and counting training n-grams")
        command(ENGINE, "prepare-v11")
    report(meta)
    if not (RUN / "latest.safetensors").exists():
        status("checking Metal and writing the first ten pretraining updates")
        command(ENGINE, "train", "--size", "isolated", "--run", RUN, "--stop-after", "10")
    status("training")
    command("/bin/bash", "rust-mlx/pipeline.sh", RUN.resolve())
    status("complete")


if __name__ == "__main__":
    os.umask(0o077)
    with Path(".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(0)
        run()
