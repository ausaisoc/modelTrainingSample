"""Tests for expansion scripts. Install requirements-data.txt before running."""

import json
import unittest
from importlib.util import find_spec

if not find_spec("fasttext") or not find_spec("pyarrow"):
    raise unittest.SkipTest("Install requirements-data.txt for data expansion tests") from None

from english import english
from expand_books import MARKERS, V15_LOCK, filter_prose, groups
from expand_chat import accepted_language, fit_turns, normalize
from instruct import IGNORE, conversation, encode
from prepare import tokenizer
from sources import LOCK, RAW


class CorpusTests(unittest.TestCase):
    def test_v15_english_books(self):
        old = {r["file"] for r in json.loads(LOCK.read_text()) if r["source"] == "books"}
        extra = json.loads(V15_LOCK.read_text())
        self.assertEqual(len(extra), 36)
        self.assertEqual(len({r["sha256"] for r in extra}), len(extra))
        for row in extra:
            self.assertEqual(row["source"], "books")
            self.assertEqual(row["repo"], "manu/project_gutenberg")
            self.assertRegex(row["file"], r"^data/en-\d+-of-00052-[0-9a-f]+\.parquet$")
            self.assertNotIn(row["file"], old)
            self.assertRegex(row["sha256"], "^[0-9a-f]{64}$")
            self.assertGreater(row["bytes"], 0)

    def test_strip_boundaries_and_lossless_chunks(self):
        raw = "Front\n***START OF THE PROJECT GUTENBERG EBOOK BOOK***\nDetails\n*** END OF THIS PROJECT GUTENBERG EBOOK BOOK ***\nFooter"
        self.assertEqual(MARKERS.split(raw)[1].strip(), "Details")
        text = "A few words.\n" * 15000
        self.assertEqual("".join(groups(text)), text)

    def test_long_chat_stops_at_complete_reply(self):
        tok = tokenizer()
        messages = conversation(
            "What colour is the sky?",
            "Usually blue.",
            "And why?",
            "Sunlight scatters in air.",
            "Any more?",
            "More words. " * 700,
        )
        keep, length, targets = fit_turns(tok, messages)
        self.assertEqual(keep, messages[:4])
        ids, labels = encode(tok, keep)
        self.assertEqual(length, len(ids))
        self.assertEqual(targets, sum(y != IGNORE for y in labels))
        self.assertEqual(fit_turns(tok, messages[-2:]), ([], 0, 0))

    def test_format(self):
        rows = [
            {"role": "system", "content": "Answer in prose."},
            {"role": "user", "content": "Why?"},
            {"role": "assistant", "content": "Because."},
        ]
        fixed = normalize(rows)
        self.assertEqual(fixed[0]["content"], "Answer in prose.\n\nWhy?")
        self.assertEqual(fixed[1], rows[2])
        self.assertIsNone(normalize(rows[:-1]))
        self.assertIsNone(normalize(rows[2:]))

    @unittest.skipUnless((RAW / "language/lid.176.bin").exists(), "Fetch language detector")
    def test_english_only(self):
        sentence = "The river flows across the plain and into the sea."
        foreign = "La rivière traverse la plaine avant de se jeter dans la mer."
        self.assertEqual(english([sentence, foreign]), [True, False])
        self.assertFalse(accepted_language([sentence, foreign]))
        self.assertFalse(accepted_language(["Translate this into German.", sentence]))
        self.assertTrue(accepted_language(["What is a river?", sentence]))
        self.assertNotIn(foreign, filter_prose((sentence + "\n") * 10 + foreign, False))


if __name__ == "__main__":
    unittest.main()
