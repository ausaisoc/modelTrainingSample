"""Exercise a two-worker MLX update and a one-worker restart on synthetic data."""

import csv
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open

BIN = Path(__file__).resolve().parent / "target/release/looped-mlx"
TOKENIZER = "3eaf8786d0e3de7a3f6f1cab4e431f97e3f48500c706110f17c2c55a0bb6a0ce"


def fixture(root):
    meta = {"tokenizer": TOKENIZER}
    for split in ("train", "val"):
        rng = np.random.default_rng(len(split))
        ids = rng.integers(4, 50000, size=16385, dtype="<u2")
        ids[::193] = 2
        (root / f"{split}.bin").write_bytes(ids.tobytes())
        meta[split] = {"sha256": hashlib.sha256(ids).hexdigest()}
    (root / "metadata.json").write_text(json.dumps(meta))


def ring(root, command):
    hosts = root / "ring.json"
    with socket.socket() as first, socket.socket() as second:
        addresses = []
        for sock in (first, second):
            sock.bind(("127.0.0.1", 0))
            addresses.append([f"127.0.0.1:{sock.getsockname()[1]}"])
        hosts.write_text(json.dumps(addresses))
    workers = []
    try:
        for rank in range(2):
            env = dict(os.environ, MLX_HOSTFILE=str(hosts), MLX_RANK=str(rank))
            workers.append(subprocess.Popen([*command, "--backend", "ring"], env=env))
        deadline = time.monotonic() + 300
        while any(p.poll() is None for p in workers):
            if time.monotonic() > deadline or any(
                p.poll() not in (0, None) for p in workers
            ):
                raise RuntimeError("A worker failed or timed out")
            time.sleep(0.2)
        if any(p.returncode for p in workers):
            raise RuntimeError("Worker failed")
    finally:
        for p in workers:
            if p.poll() is None:
                p.kill()
            p.wait()


def metrics(run):
    rows = []
    for path in sorted(run.glob("metrics-from-*.csv")):
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    return rows


def compare(local, resumed):
    left, right = metrics(local), metrics(resumed)
    assert [r["workers"] for r in right] == ["2", "1"]
    assert [r["context"] for r in right] == ["512", "1024"]
    assert [r["tokens"] for r in right] == ["2048", "3072"]
    for a, b in zip(left, right, strict=True):
        for key in ("train_ce", "grad_norm", "balance", "validation_ce"):
            assert math.isclose(float(a[key]), float(b[key]), rel_tol=0.005), (
                key,
                a,
                b,
            )
    with (
        safe_open(local / "latest.safetensors", framework="numpy") as x,
        safe_open(resumed / "latest.safetensors", framework="numpy") as y,
    ):
        assert x.metadata() == y.metadata() and x.metadata()["step"] == "2"
        keys = x.keys()
        assert keys == y.keys()
        for prefix in ("", "adam_m.", "adam_v."):
            error = 0.0
            count = 0
            for name in keys:
                if not name.startswith(prefix) or (
                    not prefix and name.startswith("adam_")
                ):
                    continue
                delta = x.get_tensor(name) - y.get_tensor(name)
                error += np.square(delta).sum(dtype=np.float64)
                count += delta.size
            assert count == 349_682_592
            rms = math.sqrt(error / count)
            print(prefix or "weights", "RMS difference", rms)
            assert rms < 1e-5


def main():
    with tempfile.TemporaryDirectory(prefix="v15-smoke-") as work:
        root = Path(work)
        if shutil.disk_usage(root).free < 16 * 1024**3:
            raise RuntimeError("Use a temporary volume with 16 GiB free")
        fixture(root)
        local, resumed = root / "local", root / "resumed"
        args = [
            BIN,
            "train",
            "--size",
            "v15",
            "--data",
            root,
            "--tokens",
            "3072",
            "--global-tokens",
            "2048",
            "--batch",
            "2",
            "--run",
        ]
        subprocess.run([*args, local], check=True, timeout=300)
        ring(root, [*args, resumed, "--stop-after", "1"])
        # An incomplete write must not shadow the committed state.
        (resumed / "writing.safetensors").write_bytes(b"incomplete")
        subprocess.run([*args, resumed, "--resume"], check=True, timeout=300)
        compare(local, resumed)
        bad = subprocess.run(
            [*args, resumed, "--resume", "--fp32"],
            check=False,
            capture_output=True,
            timeout=60,
        )
        assert bad.returncode and b"recipe mismatch" in bad.stderr


if __name__ == "__main__":
    main()
