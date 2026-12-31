"""Small deterministic fixtures for the V1.1 continuation and its review gates."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "completion"))
import evaluate
import night
from vocab import fit

import prepare


class Completion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = fit(["a lowercase answer about something."] * 50, size=82)

    def test_reply_only(self):
        row = {
            "id": "story",
            "system": "fiction",
            "target_turn": 3,
            "messages": [
                {"role": r, "content": v}
                for r, v in zip(
                    ["user", "assistant"] * 2, ["hello", "an earlier answer", "next", "yes"]
                )
            ],
        }
        example = prepare.conversation(self.tok, row, "trial")
        self.assertEqual(example["target_tokens"], len(prepare.tokens(self.tok, "yes")) + 1)
        self.assertEqual(example["target_start"] + example["target_tokens"], example["tokens"])
        row["target_turn"] = 1
        with self.assertRaises(ValueError):
            prepare.conversation(self.tok, row, "trial")

    def test_matched_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "val.bin").write_bytes(b"sample")
            g = np.full(1024 * 48, 9, dtype="<u2")
            g[1023::1024] = 2
            records = [
                dict(id=f"i{i}", text=f"a story {i}", topic="a", group=i, sources=["r"])
                for i in range(5)
            ]
            with patch.object(prepare, "TEXT", root):
                prepare.pack(
                    root,
                    "trial",
                    "replay",
                    2,
                    records,
                    self.tok,
                    g,
                    list(range(1024, len(g) + 1, 1024)),
                    42,
                    {},
                )
            a, b = [np.fromfile(root / k / "train.bin", dtype="<u2") for k in ("trial", "replay")]
            self.assertEqual(len(a), 8193)
            self.assertTrue(np.array_equal(a == 2, b == 2))
            self.assertTrue(np.all(a[::512] == 2))
            ledger = list(prepare.rows(root / "trial/ledger.jsonl"))
            self.assertEqual(
                sorted(r["id"] for r in ledger if "id" in r), [r["id"] for r in records]
            )
            self.assertEqual(sum(r["length"] for r in ledger), 8192)
            for row in ledger:
                if "replay" in row:
                    start = row["offset"]
                    self.assertTrue(
                        np.array_equal(
                            a[start : start + row["length"]], b[start : start + row["length"]]
                        )
                    )

    def test_no_reference_in_prompt(self):
        sample = {
            "id": "x",
            "question": "hi",
            "criterion": "private",
            "expected": "secret",
            "system": "role",
            "mode": "ordinary",
        }
        self.assertEqual(
            evaluate.payload(sample), {"messages": [{"role": "user", "content": "hi"}]}
        )

    def test_effect_sign(self):
        result = evaluate.effects(dict(c00=4, c01=3.97, c10=3.95, c11=3.90))
        self.assertAlmostEqual(result["combined"], 0.10)
        self.assertAlmostEqual(result["interaction"], 0.02)
        self.assertAlmostEqual(evaluate.interval([0, 0, 0])["delta"], 0)

    def test_receipt_detects_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f = d / "row"
            f.write_bytes(b"yes")
            night.save(d / "receipt.json", {"row": night.sha(f)})
            night.check_receipt(d)
            f.write_bytes(b"no")
            with self.assertRaises(ValueError):
                night.check_receipt(d)

    def test_wait_for_final_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "latest.safetensors").touch()
            with (
                patch.object(night, "ORIGINAL", root),
                patch.object(night, "HOME", root),
                patch.object(night, "base_info", return_value=81493),
                patch.object(night, "child") as child,
            ):
                night.run()
                child.assert_not_called()
                self.assertEqual(
                    json.loads((root / "status.json").read_bytes())["phase"],
                    "waiting-for-final-base",
                )

    def test_handover_while_tuner_owns_shared_lock_path(self):
        import fcntl

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "latest.safetensors").touch()
            marker = d / "status.txt"
            marker.write_text("time Pretraining\n")
            with (
                (d / "train.lock").open("a") as lock,
                patch.object(night, "HOME", d),
                patch.object(night, "RUN", d / "runs"),
                patch.object(night, "ORIGINAL", d),
                patch.object(night, "base_info", return_value=81494),
                patch.object(night, "snapshot", return_value="base"),
                patch.object(night, "verify"),
                patch.object(night.shutil, "disk_usage") as disk,
                patch.object(night, "child", return_value="checksum") as child,
            ):
                disk.return_value.free = 32 << 30
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                night.run()
                child.assert_not_called()
                marker.write_text("time Instruction tuning with natural text replay\n")
                night.run()
                night.run()
                self.assertEqual(child.call_count, 6)
                self.assertTrue((d / "complete.json").exists())

    def test_partial_save(self):
        import io

        with self.assertRaises(ValueError):
            night.header(io.BytesIO(b"\xff" * 8))
