import fcntl
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "completion"))
import dpo_expand as data
import expanded
import preference_report
from night import read, save, sha


class Expansion(unittest.TestCase):
    def test_postcodes(self):
        doc = dict(
            group="ga",
            locator="p",
            id="a",
            topic="localities",
            qa=[[{"content": "postcode for a?"}, {"content": "0123."}]],
        )
        for text in ("the postcode is 0123.", "uses postcode 0123."):
            self.assertEqual(data.field(dict(doc, text=text))[0]["chosen"], "0123.")
        for text in ("postcode 0124.", "postcode 0123. postcode 0124.", "0123"):
            self.assertIsNone(data.field(dict(doc, text=text)))

    def test_deterministic_groups(self):
        rows = list(data.scenarios())
        data.validate(rows)
        self.assertEqual(rows, list(data.scenarios()))
        self.assertEqual(
            Counter((r["topic"], r["split"]) for r in rows),
            {
                (t, s): n
                for t in ("relevance", "repetition")
                for s, n in [("train", 1024), ("dev", 128)]
            },
        )

    def test_reject_leakage(self):
        a, b = list(data.scenarios())[:2]
        with self.assertRaisesRegex(ValueError, "split leakage"):
            data.validate([a, dict(b, split="dev")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            data.validate([a, dict(b, prompt=a["prompt"] + "!")])
        with self.assertRaisesRegex(ValueError, "imbalance"):
            data.validate([a])
        with self.assertRaisesRegex(ValueError, "invalid comparison"):
            data.validate([dict(a, rejected=a["chosen"])])

    def test_review_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "review"
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed assistant"):
                data.extras(path)

    def test_margin_accounting(self):
        r = preference_report.compare(
            ["relevance", "original_facts"], {"sa": [-3, 1], "expanded": [1, -1]}
        )
        self.assertEqual(r["all"]["expanded"]["chosen"], 1)
        self.assertEqual(r["all"]["expanded"]["improved"], 1)
        self.assertEqual(r["all"]["expanded"]["regressed"], 1)
        self.assertLess(r["relevance"]["expanded"]["loss"], r["relevance"]["sa"]["loss"])


class AfterPilot(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.runs = self.home / "runs"
        self.enterContext(patch.multiple(expanded, HOME=self.home, RUN=self.runs))

    def test_wait_and_lock(self):
        with (
            patch.object(expanded, "preflight", return_value={}) as check,
            patch.object(expanded, "prerequisite", return_value="p"),
            patch.object(expanded, "finish") as finish,
        ):
            save(self.home / "post-complete.json", {})
            expanded.run()
            self.assertEqual(read(self.home / "expanded-status.json")["phase"], "waiting")
            save(self.home / "dpo-complete.json", {})
            (self.home / "expanded.hold").touch()
            expanded.run()
            self.assertEqual(read(self.home / "expanded-status.json")["phase"], "paused")
            (self.home / "expanded.hold").unlink()
            with (self.home / "experiment.lock").open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                expanded.run()
            check.assert_not_called()
            expanded.run()
            save(self.home / "expanded-complete.json", {})
            expanded.run()
            finish.assert_called_once_with({}, "p")

    def test_invalid_pilot(self):
        root = self.runs / "DPO-SA"
        root.mkdir(parents=True)
        save(self.home / "dpo-plan.json", {})
        (root / "chat.safetensors").write_bytes(b"example")
        save(
            self.home / "dpo-complete.json",
            dict(
                parent=data.SA,
                plan=sha(self.home / "dpo-plan.json"),
                checkpoint=sha(root / "chat.safetensors"),
                reports={},
            ),
        )
        with self.assertRaisesRegex(ValueError, "incomplete pilot"):
            expanded.prerequisite()

    def test_child_is_independent(self):
        cmd = expanded.command()
        self.assertEqual(cmd[cmd.index("--parent") + 1], self.runs / "SA/chat.safetensors")
        self.assertEqual(cmd[cmd.index("--run") + 1], self.runs / "DPO-expanded")
