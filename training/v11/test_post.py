"""Exercise the production queue with small synthetic receipts and a mock trainer."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "completion"))
import experiment
import post
from night import read, save, sha


class PostQueue(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.home = root
        self.runs = root / "runs"
        self.original = root / "original"
        self.original.mkdir()
        for module in (post, experiment):
            self.enterContext(
                patch.multiple(
                    module, HOME=root, RUN=self.runs, ORIGINAL=self.original, ENGINE=root / "engine"
                )
            )
        self.enterContext(patch.object(post, "DATA", root / "data"))
        self.enterContext(patch.object(post, "status"))
        self.enterContext(patch.object(post.shutil, "disk_usage")).return_value.free = 70 << 30
        for name in ("engine", "post.py", "experiment.py", "pins.json"):
            (root / name).write_text(name)
        (root / "data/instruct").mkdir(parents=True)
        val = dict(examples=10677, target_tokens=2327782, sha256="val")
        save(root / "data/instruct/metadata.json", dict(val=val))
        for name in (
            "general",
            "substitute",
            "D1",
            "D0",
            "E1",
            "E0",
            "voice",
            "dialogue",
            "listening",
            "replay",
        ):
            folder = root / "sft" / name
            folder.mkdir(parents=True)
            count = {"D": 11008, "E": 4090}.get(name[0], 231759)
            save(
                folder / "metadata.json",
                dict(
                    stage=name,
                    ordered=name[0] in "DE",
                    train=dict(examples=count, target_tokens=count),
                    val=val,
                ),
            )
        self.spec = post.schedule()
        self.enterContext(patch.object(post, "preflight", return_value=self.spec))
        hashes = {"B0": "first"}
        for name, prior, steps in post.CHAIN:
            folder = self.runs / name
            folder.mkdir(parents=True)
            file = folder / "latest.safetensors"
            file.write_text(name)
            hashes[name] = sha(file)
            save(
                folder / "verified.json",
                dict(sha256=hashes[name], parent=hashes[prior], step=steps, reload=True),
            )
        save(root / "complete.json", hashes)
        recipe = dict(steps=34725, base_sha256="first")
        info = json.dumps({"__metadata__": dict(step="34725", recipe=json.dumps(recipe))}).encode()
        (self.original / "chat.safetensors").write_bytes(len(info).to_bytes(8, "little") + info)
        (self.original / "complete").touch()
        self.scores = dict(
            assistant_ce=3.1,
            assistant_tokens=2327782,
            conversations=10677,
            text_ce=3.6,
            full_text=dict(facts=dict(targets=956)),
        )
        for label in ("base", "chat"):
            save(self.original / (label + ".json"), self.scores)
        self.train = self.enterContext(
            patch.object(experiment, "train", side_effect=self.fake_train)
        )
        self.score = self.enterContext(
            patch.object(experiment, "score", side_effect=self.fake_score)
        )
        self.enterContext(
            patch.object(post.subprocess, "check_output", return_value=json.dumps(self.scores))
        )

    def fake_train(self, root, name, size, seed):
        job = next(j for j in self.spec["jobs"] if j["stage"] == name)
        parent = experiment.verified(root, job["parent"])
        path = experiment.model(root, name)
        path.parent.mkdir(exist_ok=True)
        path.write_text(name)
        recipe = dict(
            base_sha256=sha(parent),
            steps=job["updates"],
            seed=seed,
            chat=read(self.home / "sft" / job["dataset"] / "metadata.json"),
            replay=read(self.home / "sft/replay/metadata.json"),
        )
        save(
            path.parent / "verified.json",
            dict(sha256=sha(path), step=job["updates"], recipe=recipe),
        )

    def fake_score(self, path, size):
        save(
            path.parent / "development.json",
            dict(engine=sha(post.ENGINE), checkpoint=sha(path), scores=self.scores),
        )

    def test_both_markers_and_hold(self):
        (self.original / "complete").unlink()
        post.run()
        (self.original / "complete").touch()
        (self.home / "post.hold").touch()
        post.run()
        (self.home / "post.hold").unlink()
        (self.home / "complete.json").unlink()
        post.run()
        self.train.assert_not_called()

    def test_serial_dependencies_and_duplicate_polls(self):
        self.assertEqual(sum(j["updates"] for j in self.spec["jobs"]), 252408)
        for i, name in enumerate(post.ORDER, 1):
            post.run()
            self.assertEqual(self.train.call_count, i)
            self.assertEqual(self.train.call_args.args[1], name)
        post.run()
        self.assertEqual(self.train.call_count, 15)
        self.assertEqual(len(read(self.home / "post-complete.json")), 15)

    def test_only_retry_scoring(self):
        self.score.side_effect = RuntimeError("interrupted")
        with self.assertRaises(RuntimeError):
            post.run()
        self.score.side_effect = self.fake_score
        post.run()
        self.train.assert_called_once()
        self.assertTrue((self.runs / "SA/post-done.json").is_file())

    def test_changed_parent(self):
        (self.runs / "A1/latest.safetensors").write_text("wrong")
        with self.assertRaisesRegex(ValueError, "changed parent"):
            post.run()
        self.train.assert_not_called()

    def test_refuse_bad_scores(self):
        self.scores["text_ce"] = float("nan")
        with self.assertRaisesRegex(ValueError, "unusable"):
            post.run()
        self.assertFalse((self.runs / "SA/post-done.json").exists())

    def test_reject_out_of_order_plan(self):
        with (
            patch.object(post, "ORDER", post.ORDER[::-1]),
            self.assertRaisesRegex(ValueError, "dependency"),
        ):
            post.schedule()
