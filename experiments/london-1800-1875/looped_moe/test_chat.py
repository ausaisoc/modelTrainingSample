import unittest

import torch

from instruct import EOS, IGNORE, conversation, encode
from posttrain import tensors
from prepare import tokenizer


class ChatTests(unittest.TestCase):
    def test_turn_alignment(self):
        tok = tokenizer()
        msgs = conversation("Who?", "Jane.", "Where?", "At the gate.")
        tokens, labels = encode(tok, msgs)
        for i in (1, 3):
            prefix, _ = encode(tok, msgs[:i])
            self.assertEqual(prefix, tokens[: len(prefix)])
            correct = tok.encode(msgs[i]["content"]).ids + [EOS]
            self.assertEqual(labels[len(prefix) : len(prefix) + len(correct)], correct)
        self.assertEqual(
            [v for v in labels if v != IGNORE],
            tok.encode("Jane.").ids + [EOS] + tok.encode("At the gate.").ids + [EOS],
        )
        x, y = tensors([(None, tokens, labels)], "cpu")
        self.assertEqual(x[0, : len(tokens) - 1].tolist(), tokens[:-1])
        self.assertEqual(y[0, : len(labels) - 1].tolist(), labels[1:])
        self.assertTrue(torch.all(y[0, len(labels) - 1 :] == IGNORE))


if __name__ == "__main__":
    unittest.main()
