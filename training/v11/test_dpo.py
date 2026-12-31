import fcntl
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "completion"))
import dpo
import dpo_pairs as pairs
from night import read, save, sha


class Pairs(unittest.TestCase):
    def test_evidence(self):
        doc = dict(
            id="one",
            group="family-a",
            locator="source",
            topic="animal_taxonomy",
            qa=[[dict(content="Which family does a belong to?"), dict(content="Beetleidae.")]],
            text="Species A is in the family Beetleidae and the class Insecta.",
        )
        self.assertEqual(pairs.eligibility(doc)["chosen"], "beetleidae.")
        self.assertIsNone(pairs.eligibility(dict(doc, text="No evidence.")))
        self.assertIsNone(pairs.eligibility(dict(doc, topic="voice")))
        self.assertIsNone(pairs.eligibility(dict(doc, locator=None)))

    def test_swaps(self):
        a = dict(
            id="one",
            prompt="first",
            chosen="1920.",
            split="train",
            group="a",
            topic="school_history",
        )
        b = dict(a, id="two", prompt="second", group="b", chosen="1950.")
        texts = {"one": "in 1920.", "two": "in 1950."}
        out = pairs.pair([a, b], texts, 2)
        self.assertEqual(len(out), 2)
        self.assertEqual(out, pairs.pair([b, a], texts, 2))
        self.assertEqual(out[0]["chosen"], out[1]["rejected"])
        self.assertEqual(out[0]["donor"], out[1]["id"])
        for change in [
            dict(split="dev"),
            dict(group="a"),
            dict(topic="other"),
            dict(prompt="in 1920?"),
        ]:
            self.assertEqual(pairs.pair([a, dict(b, **change)], texts, 2), [])
        self.assertEqual(pairs.pair([a, b], dict(texts, two="in 1920 and 1950."), 2), [])


class Queue(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runs = self.root / "runs"
        self.enterContext(
            patch.multiple(
                dpo,
                HOME=self.root,
                RUN=self.runs,
                ENGINE=self.root / "engine",
                DATA=self.root / "data",
            )
        )
        self.enterContext(patch.object(dpo.post, "ORDER", ("SA",)))
        self.receipt = {"checkpoint": "x"}
        (self.runs / "SA").mkdir(parents=True)
        save(self.runs / "SA/post-done.json", self.receipt)

    def test_wait_hold_busy_and_completed(self):
        with (
            patch.object(dpo, "finish") as finish,
            patch.object(dpo, "preflight", return_value={}) as check,
        ):
            dpo.run()
            self.assertEqual(read(self.root / "dpo-status.json")["phase"], "waiting")
            save(self.root / "post-complete.json", {"SA": self.receipt})
            (self.root / "dpo.hold").touch()
            dpo.run()
            self.assertEqual(read(self.root / "dpo-status.json")["phase"], "paused")
            (self.root / "dpo.hold").unlink()
            with (self.root / "experiment.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                dpo.run()
            check.assert_not_called()
            dpo.run()
            save(self.root / "dpo-complete.json", {})
            dpo.run()
            finish.assert_called_once_with({})

    def test_incomplete(self):
        save(self.root / "post-complete.json", {"SA": {"checkpoint": "changed"}})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            dpo.run()

    def test_resume_scoring(self):
        root = self.runs / "DPO-SA"
        root.mkdir()
        (self.root / "engine").write_bytes(b"engine")
        (self.root / "data/instruct").mkdir(parents=True)
        save(
            self.root / "data/instruct/metadata.json", dict(val=dict(examples=2, target_tokens=12))
        )
        save(self.root / "dpo-plan.json", {})
        parent = self.runs / "SA/chat.safetensors"
        parent.write_bytes(b"parent")
        recipe = dict(base_sha256=sha(parent), steps=128, dev_pairs=2)
        model = root / "chat.safetensors"
        model.write_bytes(b"new")
        save(
            root / "dpo.json",
            dict(recipe=recipe, sha256=sha(model), dev=dict(pairs=2, loss=0.68, mean_margin=0.01)),
        )
        scores = dict(
            full_text=dict(facts=dict(targets=956)),
            assistant_ce=2.0,
            text_ce=3.0,
            conversations=2,
            assistant_tokens=12,
        )
        save(
            root / "development.json",
            dict(checkpoint=sha(model), engine=sha(self.root / "engine"), scores=scores),
        )

        def score(path, family, target, *args):
            save(target, dict(family=family))

        with (
            patch.object(dpo, "check_file", return_value=(128, recipe, sha(model))),
            patch.object(dpo.post, "role_score", side_effect=score),
            patch.object(dpo.subprocess, "run") as call,
        ):
            dpo.finish(dict(recipe=recipe))
            call.assert_not_called()
            self.assertEqual(len(read(self.root / "dpo-complete.json")["reports"]), 5)


if __name__ == "__main__":
    unittest.main()
