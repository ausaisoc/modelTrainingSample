import tempfile
import unittest
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import TINY, Config, LoopedLM, MoE, SparseAttention, delta_scan
from prepare import prepare, tokenizer, tokenizer_id
from train import batch, load_data
from train import train as run_training


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = replace(TINY, vocab=128)

    def test_v1_tokenizer_matches_checkpoint(self):
        self.assertEqual(
            tokenizer_id(), "3eaf8786d0e3de7a3f6f1cab4e431f97e3f48500c706110f17c2c55a0bb6a0ce"
        )

    def test_budget_and_shared_stack(self):
        with torch.device("meta"):
            self.assertTrue(99e6 <= LoopedLM(Config()).counts()[0] <= 101e6)
        model = LoopedLM(self.cfg)
        self.assertEqual(model.counts(), LoopedLM(replace(self.cfg, passes=1)).counts())
        calls = []
        for layer in model.layers:
            layer.register_forward_hook(lambda module, inputs, output: calls.append(module))
        model(torch.randint(128, (1, 8)))
        self.assertEqual(calls, list(model.layers) * 2)

    def test_delta_matches_recurrent_reference(self):
        shape = (2, 3, 39, 8)
        q, k = [F.normalize(torch.randn(shape), dim=-1) for _ in range(2)]
        v = torch.randn(shape, requires_grad=True)
        g, beta = [torch.rand(*shape[:-1], 1) for _ in range(2)]
        actual = delta_scan(q, k, v, -g, beta)
        state = torch.zeros(2, 3, 8, 8)
        outputs = []
        for i in range(shape[2]):
            key = k[:, :, i : i + 1]
            state = state * (-g[:, :, i : i + 1]).exp()
            correction = beta[:, :, i : i + 1] * (v[:, :, i : i + 1] - key @ state)
            state = state + key.transpose(-1, -2) @ correction
            outputs.append(q[:, :, i : i + 1] @ state)
        expected = torch.cat(outputs, 2)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), v)[0], torch.autograd.grad(expected.sum(), v)[0]
        )

    def test_prefix_and_gradients(self):
        model = LoopedLM(self.cfg)
        ids = torch.randint(128, (2, 46))
        logits, balance = model(ids)
        for length in (1, 3, 4, 23, 32, 35):
            prefix, _ = model(ids[:, :length], last_only=True)
            torch.testing.assert_close(prefix, logits[:, length - 1 : length], atol=2e-5, rtol=2e-5)
        (logits.square().mean() + 0.01 * balance).backward()
        for param in [
            model.layers[0].moe.router.weight,
            model.layers[-1].mix.index.weight,
            model.layers[0].mix.rates.weight,
            model.embed.weight,
        ]:
            self.assertTrue(param.grad.isfinite().all())
            self.assertGreater(param.grad.abs().sum(), 0)

    def test_sparse_budget(self):
        module = SparseAttention(self.cfg)
        pos = torch.arange(46)
        mask = module.mask(torch.randn(2, 46, self.cfg.width), pos)
        visible = mask.isfinite()
        self.assertFalse(visible.triu(1).any())
        counts = ((pos + 1) // 4).clamp(max=self.cfg.blocks) * 4 + (pos + 1) % 4
        torch.testing.assert_close(visible.sum(-1), counts.expand(2, 1, -1))

    def test_dispatch_matches_dense_reference(self):
        module = MoE(self.cfg)
        x = torch.randn(2, 17, self.cfg.width)
        y, _ = module(x)
        weights, ids = module.router(x).topk(self.cfg.top_k)
        gates = torch.zeros_like(module.router(x)).scatter(-1, ids, weights.softmax(-1))
        expected = module.shared_gate(x).sigmoid() * module.shared(x)
        for i, expert in enumerate(module.experts):
            expected = expected + gates[..., i : i + 1] * expert(x)
        torch.testing.assert_close(y, expected)

    def test_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val"):
                (root / split).mkdir()
                (root / split / "book.txt").write_text((split + " London in the morning. ") * 8)
            prepare(root, root / "data")
            args = Namespace(
                data=root / "data",
                preset="tiny",
                length=8,
                count=False,
                device="cpu",
                batch=1,
                accum=2,
                steps=2,
                interval=2,
                stop_after=1,
                run=root / "paused",
                resume=False,
                seed=11,
                lr=3e-4,
                aux=0.01,
            )
            run_training(args)
            args.resume, args.stop_after = True, None
            run_training(args)
            args.resume, args.run = False, root / "full"
            run_training(args)
            a, b = [
                torch.load(root / run / "latest.pt", weights_only=True)
                for run in ("paused", "full")
            ]
            self.assertEqual(a["step"], 2)
            torch.testing.assert_close(a["model"], b["model"])

    def test_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "val"):
                (root / split).mkdir()
                (root / split / "a.txt").write_text(split + " London in the morning.")
            prepare(root, root / "data")
            _, train, val = load_data(root / "data")
            self.assertEqual(train[-1], tokenizer().token_to_id("</s>"))
            self.assertFalse(np.array_equal(train, val))
            x, y = batch(train, np.array([0]), 3, "cpu")
            torch.testing.assert_close(x[:, 1:], y[:, :-1])
            (root / "val/a.txt").write_text((root / "train/a.txt").read_text())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                prepare(root, root / "data")


if __name__ == "__main__":
    unittest.main()
