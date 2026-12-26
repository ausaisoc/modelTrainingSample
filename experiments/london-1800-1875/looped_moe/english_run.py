"""Resume the English experiment through base, instruction tuning, and evaluation."""

import fcntl
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "outputs/english-100m"
CHAT = ROOT / "outputs/english-chat"
DATA = ROOT / "data/processed/english_expanded"
SFT = ROOT / "data/processed/instruct_expanded"


def status(message):
    line = datetime.now().astimezone().isoformat(timespec="seconds") + " " + message
    print(line, flush=True)
    (CHAT / "status.txt").write_text(line + "\n")


def worker(script, *args):
    if shutil.disk_usage(ROOT).free < 6 * 1024**3:
        raise OSError("Less than 6 GiB free")
    subprocess.run([sys.executable, "-u", HERE / script, *args], cwd=ROOT, check=True)


def pipeline():
    base = BASE / "latest.pt"
    if (CHAT / "complete").exists():
        status("Already complete")
        return
    while True:
        step = 0
        if base.exists():
            saved = torch.load(base, map_location="meta", weights_only=True, mmap=True)
            step, end = saved["step"], saved["settings"]["steps"]
            del saved
            if step == end:
                break
            if not 0 < step < end:
                raise ValueError("Invalid checkpoint step")
        # Bound Metal graph cache growth and test resume early in a multi-day job.
        target = 10 if not step else min(step + 250, end)
        status(f"Pretraining from {step} to {target}")
        worker(
            "train.py",
            "--data",
            DATA,
            "--run",
            BASE,
            "--stop-after",
            str(target),
            "--interval",
            "1000",
            *(["--resume"] if step else []),
        )
    status("Checking architecture")
    worker("verify_architecture.py", base, "--data", DATA)
    status("Instruction tuning")
    worker(
        "posttrain.py",
        "--base",
        base,
        "--run",
        CHAT,
        "--data",
        SFT,
        "--interval",
        "500",
    )
    status("Benchmarking")
    worker("benchmark.py", "--english")
    for name in ["chat.pt", "scores.json", "report.md"]:
        if not (CHAT / name).stat().st_size:
            raise ValueError("Empty " + name)
    status("Complete")
    (CHAT / "complete").touch()


if __name__ == "__main__":
    CHAT.mkdir(parents=True, exist_ok=True)
    with (CHAT / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for attempt in range(3):
            try:
                pipeline()
                break
            except subprocess.CalledProcessError as exc:
                if attempt == 2:
                    status(f"Stopped after worker failure {exc}")
                    raise
                status(f"Worker failed with {exc.returncode}. Retrying in one minute")
                time.sleep(60)
            except Exception as exc:
                status(f"Stopped after {exc}")
                raise
