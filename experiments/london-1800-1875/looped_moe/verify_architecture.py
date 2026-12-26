"""Trace one held-out window through the 100M checkpoint on CPU."""

import argparse
from pathlib import Path

import numpy as np
import torch

from model import Config, GatedDeltaNet, LoopedLM, SparseAttention
from prepare import DATA
from train import load_data


@torch.inference_mode()
def verify(path, data):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    cfg = Config(**settings["config"])
    assert cfg == Config(), "Expected the 100M preset"
    meta, _, val = load_data(data)
    assert settings["data"] == meta, "Dataset mismatch"
    model = LoopedLM(cfg).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    print("Checkpoint step", checkpoint["step"], "of", settings["steps"])
    print("Unique and per-pass active parameters", model.counts())
    del checkpoint

    tokens = torch.from_numpy(val[: cfg.context].astype(np.int64)).unsqueeze(0)
    layers = list(model.layers)
    expected_mixers = ([GatedDeltaNet] * 3 + [SparseAttention]) * 2
    assert [type(layer.mix) for layer in layers] == expected_mixers
    calls, outputs, routed, shared, masks = [], [], [], [], []

    def enter(layer, inputs):
        if outputs:
            assert inputs[0] is outputs[-1], "Hidden state was reset between layers"
        assert inputs[0].shape == (1, cfg.context, 4, cfg.width)
        calls.append(layer)
        routed.append(0)
        shared.append(0)

    def leave(layer, inputs, result):
        outputs.append(result[0])

    def count_routed(expert, inputs):
        routed[-1] += inputs[0].size(0)

    def count_shared(expert, inputs):
        shared[-1] += inputs[0].size(1)

    def check_mask(attention, inputs):
        position = torch.arange(cfg.context)
        visible = attention.mask(inputs[0], position)[0, 0].isfinite()
        assert not visible.triu(1).any()
        expected = ((position + 1) // 4).clamp(max=cfg.blocks) * 4 + (position + 1) % 4
        torch.testing.assert_close(visible.sum(1), expected)
        masks.append(int(visible[-1].sum()))

    for layer in layers:
        layer.register_forward_pre_hook(enter)
        layer.register_forward_hook(leave)
        if isinstance(layer.mix, SparseAttention):
            layer.mix.register_forward_pre_hook(check_mask)
        for expert in layer.moe.experts:
            expert.register_forward_pre_hook(count_routed)
        layer.moe.shared.register_forward_pre_hook(count_shared)

    logits, balance = model(tokens, last_only=True)
    assert torch.isfinite(logits).all() and torch.isfinite(balance)
    assert calls == layers * 2 and len(set(calls)) == 8
    assert routed == [cfg.context * 2] * 16 and shared == [cfg.context] * 16
    assert len(masks) == 4
    print("Block identities in order", [layers.index(layer) + 1 for layer in calls])
    print("Verified state continuity across all calls and reuse of all eight blocks")
    print("Mixers per pass", [type(layer.mix).__name__ for layer in layers])
    print("Routed and shared expert rows per 512-token layer call", routed[0], shared[0])
    print("Visible keys at token 512 across sparse calls", masks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    verify(args.checkpoint, args.data)
