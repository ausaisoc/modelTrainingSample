"""Independent full-prefix checks using the repository's PyTorch mixers and a V1.1 n-gram input."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from benchmark import SPEED_TEXT
from export import SHA, digest, pack
from run import Engine, slots

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantisation"))
import escarpment as esc


class Model(esc.Model):
    @torch.inference_mode()
    def run(self, seq):
        ids = torch.tensor(seq, dtype=torch.long).unsqueeze(0)
        ids = F.pad(ids, (0, (-len(seq)) % 32), value=1)
        ix = torch.tensor([slots(seq[: j + 1]) for j in range(len(seq))])
        mem = F.embedding(ix.clamp(min=0), self.w["ngrams.table"]) * (
            ix >= 0
        ).float().unsqueeze(-1)
        emb = F.embedding(ids, self.w["embed"])
        gate = F.linear(emb[:, : len(seq)], self.w["ngrams.gate"]).sigmoid()
        emb[:, : len(seq)] += F.linear(
            (mem * gate.unsqueeze(-1)).flatten(-2), self.w["ngrams.project"]
        )
        s = emb.unsqueeze(-2).expand(-1, -1, 4, -1)
        for _ in range(2):
            for i, (p, mix, moe) in enumerate(self.blocks):
                y = (esc.attention if i % 4 == 3 else esc.delta)(
                    self.read(s, p + "read1"), mix
                )
                s = self.write(s, y, p + "write1")
                s = self.write(
                    s, esc.feed_forward(self.read(s, p + "read2"), moe), p + "write2"
                )
        return F.linear(esc.rms(self.read(s, "read"), self.w["norm"]), self.w["embed"])[
            0
        ].numpy()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("bundle", type=Path)
    a.add_argument("fp32", type=Path)
    a.add_argument("web", type=Path)
    a.add_argument(
        "--parity",
        type=Path,
        help="Write cross-runtime reference values for test_browser.py",
    )
    args = a.parse_args()
    torch.set_num_threads(1)
    assert digest(args.bundle / "model.safetensors") == SHA
    assert slots([5, 6, 7]) == [
        17868,
        99534,
        142837,
        259029,
        281583,
        376037,
        451196,
        524097,
    ]
    assert slots([6, 2, 7]) == [-1] * 8
    assert slots([5, 6, 7])[:4] == slots([6, 7])[:4]
    negative = np.arange(-8, 8, dtype="f")
    codes, scales = pack(np.tile(negative, 2).reshape(1, -1))
    assert codes[0, 0, :2].tolist() == [16, 50] and scales[0, 0] == 1
    weights = load_file(str(args.bundle / "model.safetensors"))
    for folder in [args.fp32, args.web]:
        model = Engine(folder)
        fmt = model.config["format"]
        if fmt == "int4-embed8":
            # Reconstruct the portable graph's weights and use the independent sequence evaluator.
            for name, t in weights.items():
                if name == "embed.weight":
                    scale = t.abs().amax(1, keepdim=True).clamp(min=1e-10) / 127
                    weights[name] = (t / scale).round().clamp(-127, 127) * scale
                elif t.ndim >= 2 and t.shape[-2] >= 64:
                    codes, scale = pack(t.numpy().reshape(-1, 32))
                    u = np.stack([codes & 15, codes >> 4], axis=-1).reshape(-1, 32)
                    weights[name] = torch.from_numpy(
                        ((u.astype("f") - 8) * scale).reshape(t.shape)
                    )
        else:
            assert fmt == "fp32"
        seq = (
            model.prompt(SPEED_TEXT * 10)
            + model.prompt("Why is the sky blue?")
            + [2]
            + model.prompt("Tell me about water. " * 100)
        )
        seq = seq[:512]
        assert len(seq) == 512
        reference = Model(weights).run(seq)
        actual = np.stack([model.step(token) for token in seq])
        assert np.isfinite(actual).all()
        stats = [
            float(np.max(abs(actual - reference))),
            int((reference.argmax(1) == actual.argmax(1)).sum()),
        ]
        print(fmt, "max logit difference, matching argmax", stats, flush=True)
        np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=0.002)
        try:
            model.step(5)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted position 512")
        model.reset()
        for token in seq[:31]:
            model.step(token, False)
        np.testing.assert_allclose(model.step(seq[31]), actual[31], atol=1e-5)
        if fmt == "int4-embed8" and args.parity:
            import json

            args.parity.write_text(
                json.dumps(
                    {
                        "ids": model.prompt("Café — WHAT is an island? 😊"),
                        "choices": reference.argmax(1).tolist(),
                    }
                )
            )
        del model


if __name__ == "__main__":
    main()
