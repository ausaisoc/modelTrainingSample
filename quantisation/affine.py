"""Read EscarpmentLLM V1 affine MLX weights with a portable FP32 fallback."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from v1_io import STEPS, TOKENIZER_SHA, checksum, expected_shapes, require, validate

FORMAT = "escarpment-v1-affine-1"


def eligible(name, shape):
    return len(shape) > 1 and shape[-1] % 32 == 0 and ".router." not in name


def unpack(packed, scales, offsets, bits, group, shape):
    """MLX affine values occupy little-endian fields, low bits first."""
    words = packed.numpy()
    require(words.dtype == np.dtype("uint32"), "Expected uint32 codes")
    require(words.shape == (*shape[:-1], shape[-1] * bits // 32), "Wrong code shape")
    for part in (scales, offsets):
        require(
            part.dtype == torch.float16
            and tuple(part.shape) == (*shape[:-1], shape[-1] // group),
            "Bad scale or bias",
        )
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    out = np.empty(shape, dtype=np.float32)
    dest = out.reshape(-1, group)
    scale = scales.numpy().reshape(-1, 1)
    offset = offsets.numpy().reshape(-1, 1)
    src = words.reshape(len(dest), -1)
    for start in range(0, len(dest), 32768):
        sl = slice(start, start + 32768)
        values = (src[sl, :, None] >> shifts) & ((1 << bits) - 1)
        dest[sl] = values.reshape(-1, group).astype(np.float32) * scale[sl] + offset[sl]
    require(np.isfinite(out).all(), "Nonfinite matrix")
    return torch.from_numpy(out)


def read_pack(path):
    path = Path(path)
    meta = json.loads((path / "config.json").read_text())
    stage = meta["stage"]
    require(
        meta["format"] == FORMAT
        and stage in STEPS
        and meta["step"] == STEPS[stage]
        and meta["tokenizer_sha256"] == TOKENIZER_SHA,
        "Wrong model or tokenizer",
    )
    source = path / "model.safetensors"
    require(checksum(source) == meta["weights_sha256"], "Weights checksum mismatch")
    weights = {}
    expected = set()
    with safe_open(source, framework="pt", device="cpu") as f:
        for name, shape in expected_shapes().items():
            expected.add(name)
            if not eligible(name, shape):
                weights[name] = f.get_tensor(name)
                continue
            prefix = name.removesuffix(".weight")
            bits, group = meta["matrices"][prefix]
            require(
                bits in (4, 8) and group in (32, 64) and shape[-1] % group == 0,
                "Invalid packing",
            )
            keys = [name, prefix + ".scales", prefix + ".biases"]
            expected.update(keys)
            weights[name] = unpack(*(f.get_tensor(k) for k in keys), bits, group, shape)
        require(expected == set(f.keys()), "Unexpected tensors")
    validate(weights)
    return stage, weights
