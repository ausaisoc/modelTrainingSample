"""Exercise the release gate without network access or real weights."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

if not find_spec("safetensors") or not find_spec("huggingface_hub"):
    raise unittest.SkipTest("Install requirements-release.txt for release tests")

from release import Config, asdict, check, tokenizer_id


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        corpus = {"tokenizer": tokenizer_id()}
        instruct = {
            "tokenizer": tokenizer_id(),
            "train": {"examples": 208473},
            "val": {"target_tokens": 2574056},
        }
        settings = {"steps": 84756, "config": asdict(Config()), "data": corpus}
        self.base = {"settings": settings, "step": 84756}
        self.chat = {
            **self.base,
            "update": 52120,
            "recipe": {
                "updates": 52120,
                "base_sha256": "sample",
                "data": instruct,
                "epochs": 2,
                "batch": 8,
            },
        }
        self.scores = {"validation": instruct["val"], "sha256": {"base": "sample"}}
        for name in ("base", "chat"):
            self.scores[name] = {
                "assistant_tokens": 2574056,
                "book_ppl": 2.0,
                "assistant_ppl": 3.0,
                "exact": {"restore": [0, 4]},
            }

    def verify(self):
        meta = [self.base["settings"]["data"], self.chat["recipe"]["data"]]
        with patch("release.read", side_effect=meta):
            check(self.base, self.chat, self.scores)

    def test_completed_pair(self):
        self.verify()

    def test_interrupted_tuning(self):
        self.chat["update"] -= 1
        with self.assertRaises(ValueError):
            self.verify()

    def test_wrong_checkpoint(self):
        self.scores["sha256"]["base"] = "unrelated"
        with self.assertRaises(ValueError):
            self.verify()

    def test_nonfinite_benchmark(self):
        self.scores["chat"]["book_ppl"] = float("nan")
        with self.assertRaises(ValueError):
            self.verify()
