import json
import tempfile
import unittest
from pathlib import Path

from build import TUTOR, conversation, encoded, facts, streams
from prepare_text import PRINTABLE, clean
from vocab import ALPHABET, CONTROL, chunks, fit


class CanonicalText(unittest.TestCase):
    def test_exact_alphabet(self):
        self.assertEqual(len(ALPHABET), 69)
        for i in range(256):
            self.assertEqual(bool(PRINTABLE.fullmatch(chr(i))), chr(i) in ALPHABET)
        self.assertEqual(clean("  CAFÉ\t“don’t” —\n£2!  "), """cafe "don't" - gbp 2!""")
        self.assertEqual(clean("A\tB\nC"), "a b c")
        for s in ("a\x00b", "a\x7fb", "a😄b", "東京"):
            self.assertEqual(clean(s), "")
        self.assertEqual(clean(ALPHABET), ALPHABET.strip())

    def test_new_bpe_and_no_literal_controls(self):
        tok = fit(["a lowercase answer about something."] * 50, size=82)
        self.assertEqual(tok.encode("TEST\nTitle").ids, tok.encode("test title").ids)
        self.assertEqual(tok.decode(tok.encode("we’re at a CAFÉ").ids), "we're at a cafe")
        for ids in encoded(tok, [*CONTROL, ALPHABET, TUTOR]):
            self.assertGreaterEqual(min(ids), 5)
        for s in ["a\nb", "title A", "é", "\x01"]:
            with self.assertRaises(ValueError):
                encoded(tok, [s])

    def test_no_invented_chunk_boundaries(self):
        for s in ["word " * 2048, "a" * 100 + " b", "b" * 93]:
            self.assertEqual("".join(chunks(s, 15)), s)

    def test_full_turns_only(self):
        self.assertEqual(conversation(["a"] * 4, [1, 2, 300, 300], [2, 3]), (2, 9, 3))
        self.assertEqual(conversation(["a", "b"], [5, 501], [2, 3]), (2, 512, 502))
        self.assertEqual(conversation(["a", "b"], [6, 501], [2, 3]), (0, 0, 0))

    def test_fact_snapshot_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            path = source / "history.jsonl"
            (source / "sources.json").write_text('{"synthetic": {}}')
            rows = [
                dict(
                    id=s,
                    group=s,
                    split=s,
                    text=f"A {s} example.",
                    sources=["synthetic"],
                    qa=[[f"Question {s}?", "Sample reply."]],
                )
                for s in ("train", "val")
            ]
            rows.append(
                dict(rows[0], id="repeat", text="A VAL EXAMPLE.", qa=[["QUESTION VAL?", "X"]])
            )
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            group, _ = facts(source)
            self.assertEqual(len(group["train"]["chat"]), 1)
            self.assertEqual(len(group["train"]["books"]), 1)
            (root / "books-train.jsonl").write_text('["english",1,"a val example."]\n')
            self.assertEqual(
                [x[2] for x in streams(root, group, "books", "train")], ["a train example."] * 8
            )
            path.write_text("".join(json.dumps(dict(r, group="same")) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "spans splits"):
                facts(source)
            path.write_text(json.dumps(rows[0]) + "\n")
            with self.assertRaises(ValueError):
                facts(source)


if __name__ == "__main__":
    unittest.main()
