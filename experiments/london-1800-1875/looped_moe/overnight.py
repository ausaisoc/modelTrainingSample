"""One-shot local supervisor. Resume pretraining if its original process exits early."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "outputs/instruct-100m"
BASE = ROOT / "outputs/check-100m"


def status(message):
    text = datetime.now().isoformat(timespec="seconds") + " " + message
    print(text, flush=True)
    (RUN / "status.txt").write_text(text + "\n")


def active():
    listing = subprocess.check_output(["/bin/ps", "-ax", "-o", "command="], text=True)
    return any(
        "looped_moe/train.py" in line
        and "outputs/check-100m" in line
        and "--resume" in line
        and "python" in line
        for line in listing.splitlines()
    )


def run(script, *args):
    command = [sys.executable, "-u", str(HERE / script), *args]
    status("Running " + script)
    for attempt in range(2):
        if time.time() >= deadline:
            raise TimeoutError("Overnight window elapsed")
        result = subprocess.run(
            command, check=False, cwd=ROOT, timeout=max(1, deadline - time.time())
        )
        if result.returncode == 0:
            return
        if attempt == 0:
            status(f"Retrying {script} in 30 seconds after exit {result.returncode}")
            time.sleep(30)
    raise RuntimeError(f"{script} failed twice")


def pipeline():
    if (RUN / "report.md").exists():
        status("Benchmarks already complete")
        return
    status("Waiting for 100M base trainer to exit")
    while active():
        if time.time() >= deadline:
            raise TimeoutError("Overnight window elapsed")
        time.sleep(20)
    if not (BASE / "latest.pt").exists():
        raise FileNotFoundError("Base checkpoint missing")
    # Short-lived workers bound Metal graph-cache growth with variable expert loads.
    import torch

    while True:
        checkpoint = torch.load(
            BASE / "latest.pt", map_location="meta", weights_only=True, mmap=True
        )
        start = checkpoint["step"]
        end = checkpoint["settings"]["steps"]
        del checkpoint
        if start == end:
            break
        if not 0 <= start < end:
            raise ValueError("Invalid step in base checkpoint")
        target = min(start + 75, end)
        status(f"Resuming base from {start} to {target} of {end}")
        run(
            "train.py",
            "--run",
            str(BASE),
            "--resume",
            "--stop-after",
            str(target),
            "--interval",
            "75",
        )
    run("verify_architecture.py", str(BASE / "latest.pt"))
    run("posttrain.py")
    run("benchmark.py")
    report = json.loads((RUN / "scores.json").read_text())
    if not (RUN / "chat.pt").is_file() or not all(k in report for k in ("base", "chat")):
        raise RuntimeError("Missing outputs")
    status("Complete. See report.md and scores.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", type=float, required=True, help="Unix timestamp")
    deadline = parser.parse_args().deadline
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            pipeline()
        except Exception as exc:
            status(f"Stopped: {exc}")
            raise
