"""Fit V1 MLX affine groups using real activation statistics. Run on Apple silicon."""

import argparse
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import torch
import torch.nn.functional as F

from affine import FORMAT, eligible, read_pack
from escarpment import Model
from v1_io import STEPS, TOKENIZER_SHA, checksum, load, require


@torch.inference_mode()
def importance(model, ids):
    sums = {}
    lookup = {}
    for name, w in model.w.items():
        if not eligible(name + ".weight", w.shape):
            continue
        sums[name] = torch.zeros((1 if w.ndim == 2 else w.shape[0], w.shape[-1]))
        for j, mat in enumerate(w if w.ndim == 3 else [w]):
            lookup[mat.data_ptr()] = sums[name][j]
    linear = F.linear

    def collect(x, w, bias=None):
        dest = lookup.get(w.data_ptr())
        if dest is not None:
            dest.add_(x.reshape(-1, x.shape[-1]).square().sum(0))
        return linear(x, w, bias)

    with patch.object(F, "linear", collect):
        for block in ids.split(2):
            hidden = model.hidden(block)
            sums["embed"][0] += hidden.square().sum((0, 1))
    for name, x in sums.items():
        mean = x.mean(1, keepdim=True)
        sums[name] = torch.where(
            mean > 0, 0.03 + 0.97 * x / mean.clamp(min=1e-18), torch.ones_like(x)
        )
    return sums


def fit_group(w, importance, bits, group, tune):
    """Use MLX affine packing and compare fits after rounding scale and bias to FP16."""
    shape = w.shape
    cols = shape[-1]
    codes, scale, bias = mx.quantize(w, group_size=group, bits=bits)
    scale = scale.astype(mx.float16)
    bias = bias.astype(mx.float16)
    if not tune:
        return codes, scale, bias
    x = w.reshape(*shape[:-1], cols // group, group)
    wt = importance.reshape(*shape[:-2], 1, cols // group, group)
    wt = wt / mx.sum(wt, -1, keepdims=True)

    def avg(v):
        return mx.sum(v * wt, -1, keepdims=True)

    limit = (1 << bits) - 1

    def half(a):
        return a.astype(mx.float16).astype(mx.float32)

    def project(a, b):
        return mx.clip(
            mx.round((x - b) / mx.where(mx.abs(a) < 1e-12, 1.0, a)), 0, limit
        )

    def decode(c):
        return mx.dequantize(
            c,
            mx.ones_like(scale, dtype=mx.float32),
            mx.zeros_like(bias, dtype=mx.float32),
            group_size=group,
            bits=bits,
        ).reshape(x.shape)

    best_q = decode(codes)
    best_a = scale[..., None].astype(mx.float32)
    best_b = bias[..., None].astype(mx.float32)
    best_error = avg(mx.square(x - (best_q * best_a + best_b)))
    mean = avg(x)
    lo = mx.min(x, -1, keepdims=True)
    hi = mx.max(x, -1, keepdims=True)
    for ratio in (1.0, 0.94, 0.87):
        a = half((hi - lo) * ratio / limit)
        b = half((lo + hi) / 2 - limit * a / 2)
        for _ in range(4):
            q = project(a, b)
            diff = x - (q * a + b)
            err = avg(diff * diff)
            improve = err < best_error
            best_a = mx.where(improve, a, best_a)
            best_b = mx.where(improve, b, best_b)
            best_q = mx.where(improve, q, best_q)
            best_error = mx.minimum(err, best_error)
            centered = q - avg(q)
            variance = avg(mx.square(centered))
            a = half(
                mx.where(
                    variance > 1e-10,
                    avg((x - mean) * centered) / mx.maximum(variance, 1e-10),
                    a,
                )
            )
            b = half(mean - a * avg(q))
        mx.eval(best_q, best_a, best_b, best_error)
    shifts = mx.arange(0, 32, bits, dtype=mx.uint32)
    packed = mx.sum(
        best_q.astype(mx.uint32).reshape(*shape[:-1], -1, 32 // bits) << shifts, axis=-1
    ).astype(mx.uint32)
    return packed, best_a[..., 0].astype(mx.float16), best_b[..., 0].astype(mx.float16)


def pack(source, model, stage, sums, out, profile):
    require(not out.exists(), "Use a new pack directory")
    out.mkdir(parents=True)
    config = {
        "format": FORMAT,
        "stage": stage,
        "step": STEPS[stage],
        "profile": profile,
        "tokenizer_sha256": TOKENIZER_SHA,
        "source_sha256": checksum(source / "model.safetensors"),
        "matrices": {},
    }
    arrays = {}
    for key, param in model.w.items():
        name = key + ".weight"
        w = mx.array(param.numpy())
        if not eligible(name, w.shape):
            arrays[name] = w
            continue
        group = 64 if w.shape[-1] % 64 == 0 else 32
        bits = 4
        if profile in ("mixed", "mixed-plain") and (
            key == "embed" or ".mix." in key or ".gates." in key
        ):
            bits = 8
        importance = mx.array(sums[key].numpy())
        chunks = []
        for start in range(0, w.shape[0], 4096):
            part = fit_group(
                w[start : start + 4096],
                importance,
                bits,
                group,
                profile not in ("plain", "mixed-plain"),
            )
            mx.eval(*part)
            chunks.append(part)
        q, s, b = (
            mx.concatenate(p, axis=0) if len(p) > 1 else p[0]
            for p in zip(*chunks, strict=True)
        )
        arrays[name] = q
        arrays[key + ".scales"] = s
        arrays[key + ".biases"] = b
        config["matrices"][key] = [bits, group]
    mx.eval(*arrays.values())
    dest = out / "model.safetensors"
    mx.save_safetensors(str(dest), arrays)
    config["weights_sha256"] = checksum(dest)
    (out / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n"
    )
    (out / "tokenizer").mkdir()
    for file in ("merges.txt", "vocab.json"):
        shutil.copyfile(source / "tokenizer" / file, out / "tokenizer" / file)
    _, weights = read_pack(out)
    for key, (bits, group) in config["matrices"].items():
        ref = mx.dequantize(
            arrays[key + ".weight"],
            arrays[key + ".scales"].astype(mx.float32),
            arrays[key + ".biases"].astype(mx.float32),
            group_size=group,
            bits=bits,
        )
        require(
            np.array_equal(np.array(ref), weights[key + ".weight"].numpy()),
            "MLX mismatch for " + key,
        )
    print(
        stage,
        profile,
        dest.stat().st_size,
        len(config["matrices"]),
        "matrices verified",
        flush=True,
    )


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "calibration", type=Path, help="Eight rows of 513 little-endian uint16 IDs"
    )
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--profiles",
        nargs="+",
        choices=("plain", "calibrated", "mixed", "mixed-plain"),
        default=["plain", "calibrated", "mixed"],
    )
    p.add_argument(
        "--full-stream",
        action="store_true",
        help="Select eight evenly spaced windows from the original V1 train.bin",
    )
    args = p.parse_args()
    torch.set_num_threads(3)
    mx.set_cache_limit(512 << 20)
    if args.full_stream:
        from compare_affine import windows

        data = windows(args.calibration, 8)
    else:
        data = np.fromfile(args.calibration, dtype="<u2").reshape(8, 513)
    ids = torch.from_numpy(data[:, :512].astype(np.int64))
    require(int(ids.max()) < 50000, "Calibration contains invalid token IDs")
    stage, w, _ = load(args.source)
    model = Model(w)
    sums = importance(model, ids)
    for profile in args.profiles:
        pack(args.source, model, stage, sums, args.dest / profile / stage, profile)


if __name__ == "__main__":
    run()
