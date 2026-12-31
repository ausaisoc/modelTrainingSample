"""Private DPO child of SA. Poll only after the existing supervised schedule."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
from datetime import datetime

import dpo_pairs
import experiment
import post
from night import DATA, ENGINE, HOME, RUN, check_file, need, read, save, sha

PARENT = "SA"
PAIRS_SHA = "954a362eef894fd1d838d7cd1594989158b60641312960b303c3d963cbe268a6"


def status(phase, **details):
    path = HOME / "dpo-status.json"
    if path.exists() and read(path).get("phase") == phase and phase == "waiting":
        return
    record = dict(time=datetime.now().astimezone().isoformat(), phase=phase, **details)
    save(path, record)
    print(record, flush=True)


def command():
    return [
        HOME / "dpo-engine",
        "dpo",
        "--parent",
        RUN / PARENT / "chat.safetensors",
        "--pairs",
        HOME / "dpo-pairs.jsonl",
        "--run",
        RUN / "DPO-SA",
    ]


def preflight(register=False):
    post.preflight()
    lineage = post.parents()
    parent = RUN / PARENT
    receipt = read(parent / "post-done.json")
    verified = read(parent / "verified.json")
    need(
        receipt["checkpoint"] == verified["sha256"] == sha(parent / "chat.safetensors")
        and receipt["parent"] == lineage["A1"] == verified["recipe"]["base_sha256"]
        and verified["recipe"]["chat"] == read(HOME / "sft/general/metadata.json")
        and verified["step"] == receipt["updates"] == 34764,
        "wrong supervised parent",
    )
    for file, digest in receipt["reports"].items():
        need(sha(parent / file) == digest, "changed parent scores")
    pairs = HOME / "dpo-pairs.jsonl"
    if register:
        data = dpo_pairs.build(HOME)
        need(hashlib.sha256(data).hexdigest() == PAIRS_SHA, "unexpected preference data")
        if not pairs.exists():
            with pairs.open("xb") as f:
                f.write(data)
    need(sha(pairs) == PAIRS_SHA, "preference data changed")
    files = [
        "dpo.py",
        "dpo_pairs.py",
        "dpo-engine",
        "post-plan.json",
        "pins.json",
        "runs/SA/post-done.json",
    ]
    plan = HOME / "dpo-plan.json"
    digests = {k: sha(HOME / k) for k in files}
    if plan.exists():
        need(read(plan)["files"] == digests, "DPO dependencies changed")
    recipe = json.loads(subprocess.check_output([*command(), "--check"]))
    need(
        recipe["base_sha256"] == receipt["checkpoint"]
        and recipe["pairs_sha256"] == PAIRS_SHA
        and recipe["train_pairs"] == 1024
        and recipe["dev_pairs"] == 128
        and recipe["steps"] == 128,
        "incorrect DPO schedule",
    )
    spec = dict(parent=PARENT, files=digests, recipe=recipe)
    if register and not plan.exists():
        save(plan, spec)
    need(read(plan) == spec, "DPO plan changed")
    return spec


def finish(spec):
    root = RUN / "DPO-SA"
    model = root / "chat.safetensors"
    metric = root / "dpo.json"
    if not metric.exists():
        need(shutil.disk_usage(HOME).free > 6 * (1 << 30), "insufficient free space")
        status("training", resume=model.exists(), parent=PARENT)
        subprocess.run([*command(), *(["--resume"] if model.exists() else [])], check=True)
    step, recipe, digest = check_file(model)
    dpo = read(metric)
    need(
        recipe == dpo["recipe"] == spec["recipe"]
        and step == recipe["steps"]
        and digest == dpo["sha256"],
        "unexpected DPO checkpoint",
    )
    need(
        dpo["dev"]["pairs"] == recipe["dev_pairs"]
        and math.isfinite(dpo["dev"]["loss"])
        and math.isfinite(dpo["dev"]["mean_margin"]),
        "invalid preference scores",
    )
    status("scoring", checkpoint=digest)
    report = root / "development.json"
    if not report.exists():
        experiment.score(model, "isolated")
    engine = sha(ENGINE)
    saved = read(report)
    need(saved["checkpoint"] == digest and saved["engine"] == engine, "score mismatch")
    post.report_ok(saved["scores"], read(DATA / "instruct/metadata.json")["val"])
    need(saved["scores"]["full_text"]["facts"]["targets"] == 956, "fact coverage")
    reports = {p.name: sha(p) for p in (metric, report)}
    for family in ("voice", "dialogue", "listening"):
        target = root / (family + "-development.json")
        post.role_score(model, family, target, digest, engine)
        reports[target.name] = sha(target)
    need(sha(RUN / PARENT / "chat.safetensors") == recipe["base_sha256"], "changed reference")
    save(
        HOME / "dpo-complete.json",
        dict(
            checkpoint=digest,
            parent=recipe["base_sha256"],
            reports=reports,
            plan=sha(HOME / "dpo-plan.json"),
        ),
    )
    status("complete", checkpoint=digest)


def run():
    if (HOME / "dpo-complete.json").exists():
        return
    if any((HOME / f).exists() for f in ("hold", "post.hold", "dpo.hold")):
        status("paused")
        return
    if not (HOME / "post-complete.json").exists():
        status("waiting", prerequisite="post-complete.json", parent=PARENT)
        return
    with (HOME / "experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        completed = read(HOME / "post-complete.json")
        need(
            set(completed) == set(post.ORDER)
            and all(
                completed[stage] == read(RUN / stage / "post-done.json") for stage in post.ORDER
            ),
            "incomplete supervised receipts",
        )
        finish(preflight())


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify or args.register:
        print(preflight(args.register)["recipe"])
    else:
        try:
            run()
        except Exception as e:
            status("error", reason=str(e))
            raise
