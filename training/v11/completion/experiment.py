"""Run one selected study after overnight pretraining. No background dispatch."""

import argparse
import shutil
import subprocess

from night import (
    ENGINE,
    HOME,
    ORIGINAL,
    RUN,
    check_file,
    check_receipt,
    header,
    need,
    read,
    save,
    sha,
    verify,
)

# Each child has exactly one parent and one chat schedule.
POST = {
    "SA": ("A1", "general"),
    "SR": ("R1", "general"),
    "SQ": ("A1", "substitute"),
    "SR2": ("R2", "general"),
    "SF2": ("F2", "general"),
    "D00": ("SR2", "D0"),
    "D01": ("SR2", "D1"),
    "D10": ("SF2", "D0"),
    "D11": ("SF2", "D1"),
    "SR3": ("R3", "general"),
    "SL3": ("L3", "general"),
    "E00": ("SR3", "E0"),
    "E01": ("SR3", "E1"),
    "E10": ("SL3", "E0"),
    "E11": ("SL3", "E1"),
}


def model(root, stage):
    return root / stage / ("chat.safetensors" if stage in POST else "latest.safetensors")


def verified(root, stage):
    path = model(root, stage)
    receipt = read(path.parent / "verified.json")
    need(sha(path) == receipt["sha256"], "changed parent")
    return path


def inspect(path, size):
    if size == "isolated":
        return check_file(path)
    import math

    import numpy as np

    with path.open("rb") as f:
        step, recipe, tensors = header(f)
        expected = 99980928
        if size[1] == "0":
            expected -= 8 * (6 * 3 * 544 * 512 + 512 * 8)
        if size[2] == "0":
            expected -= 16912384
        count = sum(math.prod(v["shape"]) for v in tensors.values())
        need(
            count == 3 * expected and recipe.get("model", recipe.get("size")).lower() == size,
            "mismatched variant",
        )
        need(path.stat().st_size == f.tell() + count * 4, "truncated variant")
        while chunk := f.read(8 << 20):
            need(np.isfinite(np.frombuffer(chunk, dtype="<f4")).all(), "nonfinite variant")
    return step, recipe, sha(path)


def train(root, stage, size, seed, limit=None):
    dest = model(root, stage)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ENGINE,
        "tune" if stage in POST else "train",
        "--size",
        size,
        "--seed",
        str(seed),
        "--run",
        dest.parent,
    ]
    parent = None
    if stage in POST:
        prior, schedule = POST[stage]
        parent = verified(root, prior)
        cmd.extend(
            [
                "--base",
                parent,
                "--chat-root",
                HOME / "sft" / schedule,
                "--replay",
                "--replay-root",
                HOME / "sft/replay",
            ]
        )
        if prior in POST:
            cmd.append("--second-stage")
    elif stage == "A1":
        parent = verified(root, "B0")
        cmd.extend(
            [
                "--parent",
                parent,
                "--parent-sha256",
                sha(parent),
                "--interval",
                "50",
                "--data",
                HOME / "input/A1",
            ]
        )
    else:
        need(stage == "B0" and size != "isolated", "original baseline is immutable")
    if dest.exists():
        cmd.append("--resume")
    if limit is not None:
        cmd.extend(["--stop-after", str(limit)])
    need(shutil.disk_usage(HOME).free > 5 * (1 << 30), "insufficient space")
    save(dest.parent / "command.json", dict(argv=list(map(str, cmd)), engine=sha(ENGINE)))
    subprocess.run(cmd, check=True)
    step, recipe, digest = inspect(dest, size)
    need(step == (recipe["steps"] if limit is None else limit), "terminal step")
    if parent:
        need(
            recipe.get("base_sha256", recipe.get("parent_sha256")) == sha(parent), "parent mismatch"
        )
    subprocess.run(
        [
            ENGINE,
            "infer",
            "--size",
            size,
            "--checkpoint",
            dest,
            "--prompt",
            "the river flows",
            "--tokens",
            "2",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    save(
        dest.parent / ("verified.json" if step == recipe["steps"] else "screen.json"),
        dict(sha256=digest, step=step, seed=seed, variant=size, recipe=recipe),
    )


def score(path, size, output=None):
    output = output or path.parent / "development.json"
    temp = output.with_suffix(".new")
    with temp.open("w") as f:
        subprocess.run(
            [ENGINE, "score", "--size", size, "--checkpoint", path, "--full-text"],
            stdout=f,
            check=True,
        )
    report = read(temp)
    need(
        report["full_text"]["facts"]["targets"] == 956 and report["assistant_tokens"] == 2327782,
        "unexpected scoring sample",
    )
    save(output, dict(checkpoint=sha(path), engine=sha(ENGINE), scores=report))
    temp.unlink()


def run(study, seed):
    verify()
    check_receipt(HOME / "sft")
    need(
        (HOME / "complete.json").exists() and (ORIGINAL / "complete").exists(),
        "reference or extension pending",
    )
    if study == "reference":
        for stage in ("B0", "A1", "F2", "L3", "R1", "R2", "R3"):
            score(verified(RUN, stage), "isolated")
        score(ORIGINAL / "chat.safetensors", "isolated", HOME / "S0-development.json")
    elif study in POST:
        need(seed == 42, "use matched data-study seed")
        train(RUN, study, "isolated", seed)
        score(verified(RUN, study), "isolated")
    else:
        for size in ("c00", "c01", "c10", "c11"):
            root = HOME / "architecture" / size / str(seed)
            if study == "screen":
                train(root, "B0", size, seed, 2000)
                continue
            for stage in ("B0", "A1", "SA"):
                train(root, stage, size, seed)
                score(verified(root, stage), size)


if __name__ == "__main__":
    import fcntl
    import os

    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=["screen", "architecture", "reference", *POST])
    p.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    args = p.parse_args()
    with (HOME / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.study, args.seed)
