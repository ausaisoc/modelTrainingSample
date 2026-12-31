"""Serial V1.1 supervised queue. Run once per poll from the worker root."""

import argparse
import fcntl
import math
import os
import shutil
import subprocess
from datetime import datetime

import experiment
from experiment import POST
from night import (
    CHAIN,
    DATA,
    ENGINE,
    HOME,
    ORIGINAL,
    RUN,
    check_receipt,
    header,
    need,
    read,
    save,
    sha,
    verify,
)

# Produce all three requested candidates before spending time on matched controls.
ORDER = (
    "SA",
    "SF2",
    "D11",
    "SL3",
    "E11",
    "D10",
    "E10",
    "SR",
    "SQ",
    "SR2",
    "D00",
    "D01",
    "SR3",
    "E00",
    "E01",
)
SEED = 42


def status(phase, **details):
    record = dict(time=datetime.now().astimezone().isoformat(), phase=phase, **details)
    save(HOME / "post-status.json", record)
    print(record, flush=True)


def schedule():
    ready = {stage for stage, _, _ in CHAIN}
    need(len(ORDER) == len(POST) and set(ORDER) == set(POST), "invalid queue")
    jobs = []
    for stage in ORDER:
        parent, dataset = POST[stage]
        need(parent in ready, "missing dependency for " + stage)
        meta = read(HOME / "sft" / dataset / "metadata.json")
        need(meta["stage"] == dataset and meta["ordered"] == (parent in POST), "wrong chat stage")
        train = meta["train"]
        batches = (train["examples"] + 7) // 8
        jobs.append(
            dict(
                stage=stage,
                parent=parent,
                dataset=dataset,
                rows=train["examples"],
                targets=train["target_tokens"],
                updates=batches + batches // 5,
            )
        )
        ready.add(stage)
    files = ["post.py", "experiment.py", "pins.json"]
    return dict(seed=SEED, files={name: sha(HOME / name) for name in files}, jobs=jobs)


def preflight(register=False):
    verify()
    check_receipt(HOME / "sft")
    spec = schedule()
    plan = HOME / "post-plan.json"
    if register and not plan.exists():
        save(plan, spec)
    need(read(plan) == spec, "post-training plan changed")
    for command, options in (
        ("tune", ["--second-stage", "--chat-root", "--resume", "--replay-root", "--seed"]),
        ("score", ["--full-text", "--chat-root"]),
    ):
        help_text = subprocess.check_output([ENGINE, command, "--help"], text=True)
        need(all(flag in help_text for flag in options), "incompatible engine")
    return spec


def parents():
    results = read(HOME / "complete.json")
    need(set(results) == {"B0", *(name for name, _, _ in CHAIN)}, "missing base runs")
    for name, prior, steps in CHAIN:
        record = read(RUN / name / "verified.json")
        need(
            record["step"] == steps
            and record["reload"]
            and record["parent"] == results[prior]
            and record["sha256"] == results[name],
            "unexpected parent " + name,
        )
    with (ORIGINAL / "chat.safetensors").open("rb") as f:
        step, recipe, _ = header(f)
    need(
        step == recipe["steps"] == 34725 and recipe["base_sha256"] == results["B0"],
        "reference checkpoint does not match the final base",
    )
    for label in ("base", "chat"):
        report = read(ORIGINAL / (label + ".json"))
        need(
            math.isfinite(report["assistant_ce"]) and report["assistant_tokens"] == 2327782,
            "incomplete reference scoring",
        )
    return results


def report_ok(report, expected):
    need(
        report["assistant_tokens"] == expected["target_tokens"]
        and report["conversations"] == expected["examples"]
        and math.isfinite(report["assistant_ce"])
        and math.isfinite(report["text_ce"]),
        "unusable development report",
    )


def role_score(path, dataset, target, digest, engine):
    # Preserve each held-out family separately, including for the ordinary controls.
    root = HOME / "sft" / dataset
    expected = read(root / "metadata.json")["val"]
    if not target.exists():
        raw = subprocess.check_output(
            [ENGINE, "score", "--size", "isolated", "--checkpoint", path, "--chat-root", root]
        )
        import json

        report = json.loads(raw)
        report_ok(report, expected)
        save(
            target,
            dict(checkpoint=digest, engine=engine, validation=expected["sha256"], scores=report),
        )
    saved = read(target)
    need(
        saved["checkpoint"] == digest
        and saved["engine"] == engine
        and saved["validation"] == expected["sha256"],
        "role score mismatch",
    )
    report_ok(saved["scores"], expected)


def finish(job, parent_hash):
    name = job["stage"]
    root = RUN / name
    receipt = root / "verified.json"
    if not receipt.exists():
        status("training", **job, resume=(root / "chat.safetensors").exists())
        experiment.train(RUN, name, "isolated", SEED)
    path = experiment.verified(RUN, name)
    r = read(receipt)
    recipe = r["recipe"]
    meta = read(HOME / "sft" / job["dataset"] / "metadata.json")
    need(
        r["step"] == recipe["steps"] == job["updates"]
        and recipe["base_sha256"] == parent_hash
        and recipe["seed"] == SEED
        and recipe["chat"] == meta
        and recipe["replay"] == read(HOME / "sft/replay/metadata.json"),
        "wrong supervised recipe",
    )
    status("scoring", **job)
    digest = r["sha256"]
    engine = sha(ENGINE)
    report = root / "development.json"
    if not report.exists():
        experiment.score(path, "isolated")
    saved = read(report)
    need(saved["checkpoint"] == digest and saved["engine"] == engine, "score mismatch")
    report_ok(saved["scores"], read(DATA / "instruct/metadata.json")["val"])
    need(saved["scores"]["full_text"]["facts"]["targets"] == 956, "fact coverage")
    reports = {report.name: sha(report)}
    for dataset in ("voice", "dialogue", "listening"):
        target = root / (dataset + "-development.json")
        role_score(path, dataset, target, digest, engine)
        reports[target.name] = sha(target)
    return dict(checkpoint=digest, parent=parent_hash, reports=reports, updates=job["updates"])


def run():
    if (HOME / "post-complete.json").is_file():
        return
    if any((HOME / name).exists() for name in ("hold", "post.hold")):
        status("paused")
        return
    reference = (ORIGINAL / "complete").is_file()
    extension = (HOME / "complete.json").is_file()
    if not (reference and extension):
        status(
            "waiting",
            reference_complete=reference,
            extension_complete=extension,
            next_stage=ORDER[0],
        )
        return
    spec = preflight()
    hashes = parents()
    done = {}
    for job in spec["jobs"]:
        name = job["stage"]
        parent_hash = hashes[job["parent"]]
        marker = RUN / name / "post-done.json"
        if not marker.exists():
            # At most one training job per invocation, even after a relaunch.
            need(shutil.disk_usage(HOME).free > 6 * (1 << 30), "insufficient disk space")
            parent = experiment.verified(RUN, job["parent"])
            need(sha(parent) == parent_hash, "parent changed")
            result = finish(job, parent_hash)
            save(marker, result)
            if name != ORDER[-1]:
                status(
                    "stage-complete",
                    stage=name,
                    completed=len(done) + 1,
                    next_stage=ORDER[len(done) + 1],
                )
                return
        result = read(marker)
        need(
            result["parent"] == parent_hash
            and result["updates"] == job["updates"]
            and result["checkpoint"] == read(marker.parent / "verified.json")["sha256"],
            "inconsistent completed stage",
        )
        for file, digest in result["reports"].items():
            need(sha(marker.parent / file) == digest, "report changed")
        hashes[name] = result["checkpoint"]
        done[name] = result
    for name, result in done.items():
        need(sha(experiment.model(RUN, name)) == result["checkpoint"], "final checkpoint changed")
    save(HOME / "post-complete.json", done)
    status("post-training-complete", completed=len(done))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    if args.verify or args.register:
        spec = preflight(args.register)
        print(len(spec["jobs"]), "stages,", sum(j["updates"] for j in spec["jobs"]), "updates")
    else:
        with (HOME / "experiment.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(0)
            try:
                run()
            except Exception as error:
                status("error", reason=str(error))
                raise
