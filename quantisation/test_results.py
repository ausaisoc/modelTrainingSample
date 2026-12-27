"""Offline regression checks for the V1 accuracy and perplexity tables."""

import csv
import json
import unittest
from pathlib import Path

from zero_shot import summarize

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "trainingNotes"
RESULTS = ROOT / "benchmarks" / "v1-quantisation.json"


class Scoring(unittest.TestCase):
    def test_raw_and_normalised_scores_can_differ(self):
        items = [("toy", "A", ["x", "word"], 1)]
        scores = summarize(items, [1.0, 2.0], 0)["tasks"]["toy"]
        self.assertEqual((scores["correct"], scores["correct_norm"]), (0, 1))
        for losses in ([0.1], [0.1, float("nan")], [-1.0, 0.1], [1.0, 2.0, 3.0]):
            with self.assertRaises(ValueError):
                summarize(items, losses, 0)


class PublishedResults(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(RESULTS.read_text())
        self.stages = self.report["checkpoints"]
        self.assertEqual(set(self.stages), {"base", "chat"})

    def test_accuracy_tables(self):
        with (NOTES / "quantisation-accuracy.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 8)
        readme = (ROOT / "README.md").read_text()
        tasks = ["arc_easy", "arc_challenge", "piqa", "hellaswag"]
        for stage, results in self.stages.items():
            scores = results["zero_shot"]
            report = [r for r in rows if r["stage"] == stage]
            self.assertEqual([r["task"] for r in report], tasks)
            self.assertEqual(sum(int(r["questions"]) for r in report), 15428)
            cells = [stage.title()]
            for row in report:
                task = row["task"]
                n = int(row["questions"])
                key = "correct" if task in ("arc_easy", "piqa") else "correct_norm"
                self.assertEqual(self.report["zero_shot_primary_counts"][task], key)
                for name in ("fp32", "mixed"):
                    observed = scores[name][task]
                    self.assertEqual(n, observed["total"])
                    self.assertEqual(int(row[name + "_correct"]), observed[key])
                    self.assertEqual(row[name + "_percent"], f"{100 * observed[key] / n:.4f}")
                base = scores["fp32"][task][key]
                mixed = scores["mixed"][task][key]
                delta = (mixed - base) * 100 / n
                self.assertEqual(row["delta_pp"], f"{delta:+.4f}")
                pp = f"{delta:.2f}".replace("-", "−")
                cells.append(f"{mixed * 100 / n:.2f}% ({pp})")
            self.assertIn("| " + " | ".join(cells) + " |", readme)

    def test_text_table_and_published_weights(self):
        hashes = json.loads((ROOT / "quantisation" / "checksums.json").read_text())
        with (NOTES / "quantisation-text.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 12)
        for row in rows:
            stage, profile = row["stage"], row["profile"]
            stats = self.stages[stage]["profiles"][profile]
            self.assertEqual(int(row["weight_bytes"]), stats["bytes"])
            self.assertEqual(int(row["targets"]), self.report["text_targets"])
            self.assertEqual(int(row["same_top_token_count"]), stats["top1_equal"])
            self.assertAlmostEqual(float(row["perplexity"]), stats["perplexity"], delta=5e-7)
            self.assertAlmostEqual(float(row["kl_nats"]), stats["kl_nats"], delta=5e-9)
            paths = {
                "mixed": f"kquant-mixed/{stage}/model.safetensors",
                "fp32": f"{stage}/model.safetensors",
                "Q8_0": f"gguf/EscarpmentLLM-100M-{stage}-Q8_0.gguf",
            }
            if profile in paths:
                self.assertEqual(stats["sha256"], hashes[paths[profile]])


if __name__ == "__main__":
    unittest.main()
