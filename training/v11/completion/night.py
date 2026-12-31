"""Idempotent, isolated V1.1 base continuation. launchd invokes this from the worker root."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent
ORIGINAL = Path("outputs/v11")
DATA = Path("data/processed/v11")
CHAIN = (
    ("A1", "B0", 832),
    ("F2", "A1", 224),
    ("L3", "F2", 96),
    ("R1", "B0", 832),
    ("R2", "A1", 224),
    ("R3", "F2", 96),
)
RUN = HOME / "runs"
ENGINE = HOME / "engine"
TOKEN = "bebc90556181be739fe0140eb3389a1c3b0003d4279ab12b7630e2685d3cbb82"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def status(phase, **fields):
    record = dict(time=datetime.now().astimezone().isoformat(), phase=phase, **fields)
    save(HOME / "status.json", record)
    print(json.dumps(record), flush=True)


def header(f):
    n = int.from_bytes(f.read(8), "little")
    need(2 <= n <= 16 * 1024 * 1024, "bad header")
    h = json.loads(f.read(n))
    meta = h.pop("__metadata__")
    return int(meta["step"]), json.loads(meta["recipe"]), h


def base_info(f):
    step, r, weights = header(f)
    need(
        r
        == dict(
            version=1,
            model="Isolated",
            batch=8,
            windows=8,
            seed=42,
            length=512,
            data=read(DATA / "english/metadata.json"),
            precision="fp32",
            balance=0.01,
            peak_lr=0.0003,
            steps=81494,
        )
        and 0 < step <= 81494,
        "wrong original run",
    )
    need(len(weights) == 510 and r["data"]["tokenizer"] == TOKEN, "wrong graph")
    return step


def check_file(path):
    with path.open("rb") as f:
        step, recipe, h = header(f)
        offset = f.tell()
        params = {k for k in h if not k.startswith(("adam_m.", "adam_v."))}
        need(sum(math.prod(h[k]["shape"]) for k in params) == 99980928, "parameter count")
        need(len(h) == 3 * len(params), "optimizer state")
        for k in params:
            for prefix in ("adam_m.", "adam_v."):
                need(h[prefix + k]["shape"] == h[k]["shape"], "optimizer shape")
        end = 0
        for item in sorted(h.values(), key=lambda v: v["data_offsets"][0]):
            a, b = item["data_offsets"]
            need(
                a == end and b - a == math.prod(item["shape"]) * 4 and item["dtype"] == "F32",
                "tensor layout",
            )
            end = b
        need(os.fstat(f.fileno()).st_size == offset + end, "truncated checkpoint")
        while block := f.read(8 << 20):
            need(np.isfinite(np.frombuffer(block, dtype="<f4")).all(), "nonfinite checkpoint")
    return step, recipe, sha(path)


def check_receipt(root):
    for name, digest in read(root / "receipt.json").items():
        need(sha(root / name) == digest, "integrity failure " + name)


def verify():
    for name, digest in read(HOME / "pins.json").items():
        need(sha(HOME / name) == digest, "changed " + name)
    need(sha(DATA / "tokenizer/tokenizer.json") == TOKEN, "tokenizer drift")
    need(
        sha(DATA / "english/metadata.json") == read(HOME / "environment.json")["english"],
        "base data drift",
    )
    check_receipt(HOME / "input")
    for name, _, steps in CHAIN:
        root = HOME / "input" / name
        m = read(root / "metadata.json")
        need(
            m["stage"] == name
            and m["steps"] == steps
            and m["ledger"] == sha(root / "ledger.jsonl")
            and m["train"]["sha256"] == sha(root / "train.bin")
            and m["val"] == read(DATA / "english/metadata.json")["val"]
            and m["val"]["sha256"] == sha(root / "val.bin")
            and m["tokenizer"] == TOKEN,
            "pack mismatch",
        )
        ids = np.fromfile(root / "train.bin", "<u2")
        need(
            len(ids) == steps * 4096 + 1
            and np.all(ids[::512] == 2)
            and np.all((ids == 2) | ((ids >= 5) & (ids < 16384))),
            "invalid stream",
        )
        offset = 1
        treated = 0
        with (root / "ledger.jsonl").open() as f:
            for row in map(json.loads, f):
                need(offset == row["offset"] and row["length"] > 0, "lost offset")
                offset += row["length"]
                need(ids[offset - 1] == 2, "missing EOS")
                if "id" in row and not m["matched_control"]:
                    treated += row["length"]
        need(offset == len(ids) and treated == m["intervention"], "target accounting")
    subprocess.run([ENGINE, "train", "--help"], check=True, stdout=subprocess.DEVNULL)


def snapshot(source, dest):
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(".partial")
        with source.open("rb") as f:
            need(base_info(f) == 81494, "early parent")
            f.seek(0)
            with tmp.open("wb") as g:
                shutil.copyfileobj(f, g, 8 << 20)
                g.flush()
                os.fsync(g.fileno())
            f.seek(0)
            need(hashlib.file_digest(f, "sha256").hexdigest() == sha(tmp), "snapshot mismatch")
        tmp.chmod(0o400)
        tmp.replace(dest)
    with dest.open("rb") as f:
        need(base_info(f) == 81494, "unexpected snapshot")
    step, _, digest = check_file(dest)
    need(sha(source) == digest, "parent changed")
    save(dest.parent / "verified.json", dict(step=step, sha256=digest))
    return digest


def child(name, parent, steps, digest):
    root = RUN / name
    root.mkdir(exist_ok=True)
    path = root / "latest.safetensors"
    inputs = HOME / "input" / name
    data = read(inputs / "metadata.json")
    cmd = [
        ENGINE,
        "train",
        "--size",
        "isolated",
        "--data",
        inputs,
        "--run",
        root,
        "--parent",
        RUN / parent / "latest.safetensors",
        "--parent-sha256",
        digest,
        "--interval",
        "50",
        "--seed",
        str(data["seed"]),
    ]
    if path.exists():
        cmd.append("--resume")
    save(root / "invocation.json", dict(argv=list(map(str, cmd)), engine=sha(ENGINE)))
    status("continuation", stage=name, parent=parent, updates=steps, resume=path.exists())
    subprocess.run(cmd, check=True)
    step, r, checksum = check_file(path)
    need(
        step == steps == r["steps"] and r["data"] == data and r["parent_sha256"] == digest,
        "wrong child",
    )
    probe = subprocess.run(
        [
            ENGINE,
            "infer",
            "--checkpoint",
            path,
            "--size",
            "isolated",
            "--tokens",
            "2",
            "--prompt",
            "the river flows through",
        ],
        capture_output=True,
        check=True,
    )
    need(b"prompt_tokens=" in probe.stderr, "reload failed")
    save(
        root / "verified.json",
        dict(
            step=step,
            sha256=checksum,
            parent=digest,
            intervention=data["intervention"],
            targets=steps * 4096,
            reload=True,
        ),
    )
    return checksum


def run():
    if (HOME / "complete.json").exists() or (HOME / "hold").exists():
        return
    original = ORIGINAL / "latest.safetensors"
    if not original.exists():
        status("waiting-for-first-save")
        return
    with original.open("rb") as f:
        step = base_info(f)
    if step != 81494:
        status("waiting-for-final-base", saved=step, required=81494)
        return
    # Both train and tune acquire the same lock. Never contend with either.
    # pipeline.sh writes this marker only after the base trainer has exited.
    marker = ORIGINAL / "status.txt"
    phases = (" Instruction tuning with natural text replay", " Evaluating", " Complete")
    if not (ORIGINAL / "complete").is_file() and not (
        marker.is_file() and marker.read_text().strip().endswith(phases)
    ):
        status("waiting-for-base-handover", saved=step)
        return
    verify()
    need(shutil.disk_usage(HOME).free > 16 * (1 << 30), "insufficient space")
    RUN.mkdir(exist_ok=True)
    hashes = {"B0": snapshot(original, RUN / "B0/latest.safetensors")}
    # Only read the reference. The stock tuning job owns its own lock and files.
    for name, parent, steps in CHAIN:
        if (HOME / "hold").exists():
            status("paused", next_stage=name)
            return
        need(shutil.disk_usage(HOME).free > 6 * (1 << 30), "low storage")
        hashes[name] = child(name, parent, steps, hashes[parent])
    save(HOME / "complete.json", hashes)
    status("pretraining-complete", steps=sum(s for _, _, s in CHAIN))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with (HOME / "night.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(0)
        if args.verify:
            verify()
            check_receipt(HOME / "sft")
            with (ORIGINAL / "latest.safetensors").open("rb") as f:
                print("verified, base saved at", base_info(f))
        else:
            try:
                run()
            except Exception as exc:
                status("error", reason=str(exc))
                raise
