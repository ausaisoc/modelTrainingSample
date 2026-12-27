import unittest

from render import GROUPS, render


class ReportTests(unittest.TestCase):
    def test_interim(self):
        text = render("v1.5", {"step": 500, "validation_ce": 3.5, "note": "discard"})
        self.assertIn("| 500 | 3.500000 | 33.12 |", text)
        self.assertNotIn("discard", text)
        for value in [0, -1, True, float("nan"), float("inf"), "3.1"]:
            with self.assertRaises(ValueError):
                render("v1.5", {"step": 1, "validation_ce": value})

    def test_paired_counts(self):
        stage = dict(
            sampled_targets_per_stream=8192,
            assistant_tokens=300,
            conversations=20,
            text_ce=3.2,
            assistant_ce=2.2,
            subsets={"arc": [4, 10], "piqa": [3, 10]},
        )
        data = {"base": stage, "chat": dict(stage)}
        self.assertIn("4/10 (40.00%)", render("v1.5", data))
        for bad in (dict(conversations=10), dict(subsets={"arc": [13, 10]})):
            with self.assertRaises(ValueError):
                render("v1.5", dict(data, chat=dict(stage, **bad)))

    def test_frozen_baseline(self):
        data = dict(
            step=32,
            validation_targets=500,
            groups=list(GROUPS),
            before_ce=[3.0] * 5,
            after_ce=[2.5] * 5,
        )
        self.assertIn("Interim", render("v2", data))
        self.assertIn("-0.5000", render("v2", data))
        self.assertIn("Final", render("v2", dict(data, step=512)))
        for bad in (
            dict(groups=["unexpected"] * 5),
            dict(after_ce=[1.0]),
            dict(step=513),
        ):
            with self.assertRaises(ValueError):
                render("v2", dict(data, **bad))
