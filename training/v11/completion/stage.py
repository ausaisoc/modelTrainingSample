"""Build a new private deployment from a V1.1 worker tree. Does not register a job."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import sft
from night import save, sha

import prepare

HERE = Path(__file__).resolve().parent


def stage(folder, source, binary, library):
    os.umask(0o077)
    folder.mkdir(mode=0o700)
    for script in HERE.glob("*.py"):
        shutil.copyfile(script, folder / script.name)
    shutil.copyfile(HERE.parent / "prepare_text.py", folder / "prepare_text.py")
    shutil.copyfile(binary, folder / "engine")
    (folder / "engine").chmod(0o700)
    shutil.copyfile(library, folder / "mlx.metallib")
    prepare.build(source, folder / "input")
    sft.build(folder / "input", folder / "sft")
    save(folder / "environment.json", dict(english=sha(prepare.TEXT / "metadata.json")))
    files = [
        "engine",
        "mlx.metallib",
        "night.py",
        "environment.json",
        "input/receipt.json",
        "sft/receipt.json",
        "prepare.py",
        "prepare_text.py",
        "sft.py",
    ]
    save(folder / "pins.json", {name: sha(folder / name) for name in files})
    subprocess.run([sys.executable, "-B", folder / "night.py", "--verify"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("source_processed", type=Path)
    parser.add_argument("--engine", type=Path, default=Path("rust-mlx/target/release/looped-mlx"))
    parser.add_argument("--library", type=Path, default=Path(".build/install/lib/mlx.metallib"))
    args = parser.parse_args()
    stage(args.folder, args.source_processed, args.engine, args.library)
