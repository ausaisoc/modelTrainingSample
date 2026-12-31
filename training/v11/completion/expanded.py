"""Run the broader V1.1 DPO comparison after the frozen pilot, from the same SA."""

import argparse
import fcntl
import json
import os
import shutil
import subprocess
from datetime import datetime

import dpo
import dpo_expand
import experiment
import post
import preference_report
from night import DATA, ENGINE, HOME, RUN, check_file, need, read, save, sha

PAIR_SHA = "45a551851c2fc6b163be9bf6edd1898bc723d5376d97e6bef98c31cb0e201abf"


def status(phase, **fields):
    path = HOME / "expanded-status.json"
    if path.exists() and phase in {"waiting", "paused"} and read(path)["phase"] == phase:
        return
    record = dict(time=datetime.now().astimezone().isoformat(), phase=phase, **fields)
    save(path, record)
    print(record, flush=True)


def command():
    return [
        HOME / "dpo-engine",
        "dpo",
        "--parent",
        RUN / "SA/chat.safetensors",
        "--pairs",
        HOME / "expanded-pairs.jsonl",
        "--run",
        RUN / "DPO-expanded",
    ]


def preflight(register=False):
    pilot = dpo.preflight()
    need(pilot["recipe"]["base_sha256"] == dpo_expand.SA, "SA reference changed")
    files = [
        "expanded.py",
        "dpo_expand.py",
        "preference_report.py",
        "expanded-review.jsonl",
        "dpo-plan.json",
        "dpo-engine",
    ]
    plan = HOME / "expanded-plan.json"
    pins = {name: sha(HOME / name) for name in files}
    if plan.exists():
        need(read(plan)["files"] == pins, "expansion dependencies changed")
    pairs = HOME / "expanded-pairs.jsonl"
    if register:
        content = dpo_expand.build(HOME)
        if not pairs.exists():
            tmp = pairs.with_suffix(".new")
            tmp.write_bytes(content)
            need(sha(tmp) == PAIR_SHA, "unexpected rebuilt pairs")
            tmp.replace(pairs)
        else:
            need(pairs.read_bytes() == content, "different pair set already exists")
    need(sha(pairs) == PAIR_SHA, "preference file changed")
    recipe = json.loads(subprocess.check_output([*command(), "--check"]))
    expected = dict(
        pilot["recipe"], pairs_sha256=PAIR_SHA, train_pairs=4120, dev_pairs=512, steps=515
    )
    need(recipe == expected, "unexpected training contract")
    spec = dict(parent="SA", wait_for="dpo-complete.json", files=pins, recipe=recipe)
    if register and not plan.exists():
        save(plan, spec)
    need(read(plan) == spec, "plan drift")
    return spec


def prerequisite():
    prior = read(HOME / "dpo-complete.json")
    root = RUN / "DPO-SA"
    need(
        prior["parent"] == dpo_expand.SA
        and prior["plan"] == sha(HOME / "dpo-plan.json")
        and prior["checkpoint"] == sha(root / "chat.safetensors"),
        "pilot lineage changed",
    )
    required = {
        "dpo.json",
        "development.json",
        "dialogue-development.json",
        "voice-development.json",
        "listening-development.json",
    }
    need(
        set(prior["reports"]) == required
        and all(sha(root / f) == v for f, v in prior["reports"].items()),
        "incomplete pilot",
    )
    return prior["checkpoint"]


def finish(spec, baseline):
    root = RUN / "DPO-expanded"
    model = root / "chat.safetensors"
    metric = root / "dpo.json"
    if not metric.exists():
        need(shutil.disk_usage(HOME).free > 6 * (1 << 30), "insufficient space")
        status("training", resume=model.exists(), parent="SA")
        subprocess.run([*command(), *(["--resume"] if model.exists() else [])], check=True)
    step, recipe, digest = check_file(model)
    scores = read(metric)
    need(
        recipe == spec["recipe"] == scores["recipe"]
        and step == recipe["steps"]
        and digest == scores["sha256"]
        and scores["dev"]["pairs"] == 512,
        "wrong DPO checkpoint",
    )
    status("scoring", checkpoint=digest)
    comparison = root / "comparison.json"
    paths = {
        "sa": RUN / "SA/chat.safetensors",
        "pilot": RUN / "DPO-SA/chat.safetensors",
        "expanded": model,
    }
    hashes = dict(sa=dpo_expand.SA, pilot=baseline, expanded=digest)
    if not comparison.exists():
        results = preference_report.report(
            HOME / "dpo-engine", paths, HOME / "expanded-pairs.jsonl", scores["dev"]
        )
        save(comparison, dict(checkpoints=hashes, scores=results))
    need(
        read(comparison)["checkpoints"] == hashes and read(comparison)["scores"]["all"]["n"] == 512,
        "wrong diagnostic set",
    )
    report = root / "development.json"
    if not report.exists():
        experiment.score(model, "isolated")
    engine = sha(ENGINE)
    saved = read(report)
    need(saved["checkpoint"] == digest and saved["engine"] == engine, "score mismatch")
    post.report_ok(saved["scores"], read(DATA / "instruct/metadata.json")["val"])
    need(saved["scores"]["full_text"]["facts"]["targets"] == 956, "fact coverage")
    reports = {p.name: sha(p) for p in (metric, report, comparison)}
    for family in ("voice", "dialogue", "listening"):
        path = root / (family + "-development.json")
        post.role_score(model, family, path, digest, engine)
        reports[path.name] = sha(path)
    need(
        all(sha(path) == hashes[k] for k, path in paths.items()),
        "weights changed during evaluation",
    )
    save(
        HOME / "expanded-complete.json",
        dict(checkpoints=hashes, reports=reports, plan=sha(HOME / "expanded-plan.json")),
    )
    status("complete", checkpoint=digest)


def run():
    if (HOME / "expanded-complete.json").exists():
        return
    if any((HOME / p).exists() for p in ("hold", "post.hold", "dpo.hold", "expanded.hold")):
        status("paused")
        return
    if not (HOME / "dpo-complete.json").is_file():
        status("waiting", prerequisite="dpo-complete.json", parent="SA")
        return
    with (HOME / "experiment.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        finish(preflight(), prerequisite())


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
