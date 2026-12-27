"""MLX inference on the packed V1 affine matrices. No KV cache or model downloads."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch

from affine import FORMAT, eligible
from v1_io import (
    CONTEXT,
    STEPS,
    TOKENIZER_SHA,
    checksum,
    expected_shapes,
    require,
    tokenizer,
    vocabulary,
)


def silu(x):
    return x * mx.sigmoid(x)


def unit(x):
    return x * mx.rsqrt(mx.maximum(mx.sum(x * x, axis=-1, keepdims=True), 1e-24))


def rope(x, stride=1.0):
    return mx.fast.rope(
        x, x.shape[-1], traditional=False, base=10000.0, scale=stride, offset=0
    )


class Packed:
    def __init__(self, folder):
        folder = Path(folder)
        spec = json.loads((folder / "config.json").read_text())
        self.stage = spec["stage"]
        require(
            spec["format"] == FORMAT
            and self.stage in STEPS
            and spec["step"] == STEPS[self.stage]
            and spec["tokenizer_sha256"] == TOKENIZER_SHA,
            "Expected a V1 affine pack",
        )
        p = folder / "model.safetensors"
        require(checksum(p) == spec["weights_sha256"], "Weight digest mismatch")
        self.tok = tokenizer(*vocabulary(folder / "tokenizer"))
        self.formats = spec["matrices"]
        self.w = mx.load(str(p))
        slots = set()
        for name, shape in expected_shapes().items():
            param = self.w[name]
            slots.add(name)
            if not eligible(name, shape):
                require(
                    param.dtype == mx.float32 and param.shape == shape,
                    "Incorrect floating tensor",
                )
                continue
            key = name.removesuffix(".weight")
            bits, group = self.formats[key]
            require(
                bits in (4, 8) and group in (32, 64) and shape[-1] % group == 0,
                "Bad format",
            )
            require(
                param.dtype == mx.uint32
                and param.shape == (*shape[:-1], shape[-1] * bits // 32),
                "Bad codes",
            )
            for tag in (".scales", ".biases"):
                slots.add(key + tag)
                a = self.w[key + tag]
                require(
                    a.dtype == mx.float16
                    and a.shape == (*shape[:-1], shape[-1] // group),
                    "Bad scale or bias",
                )
                self.w[key + tag] = a.astype(mx.float32)
        require(set(self.w) == slots, "Unexpected parameters")
        mx.eval(*self.w.values())

    def args(self, p):
        return self.w[p + ".weight"], self.w[p + ".scales"], self.w[p + ".biases"]

    def linear(self, x, p):
        if p not in self.formats:
            return x @ self.w[p + ".weight"].T
        bits, group = self.formats[p]
        return mx.quantized_matmul(x, *self.args(p), bits=bits, group_size=group)

    def norm(self, x, p):
        return mx.fast.rms_norm(x, self.w[p + ".weight"], 1e-6)

    def read(self, s, p):
        z = self.norm(s, p + "norm")
        inner = self.linear(z.flatten(-2), p + "gates.0")
        gates = self.linear(inner, p + "gates.1").reshape(z.shape)
        return (z * mx.sigmoid(gates)).mean(-2)

    def write(self, s, y, p):
        return s + 2 * mx.sigmoid(self.linear(y, p))[..., None] * y[..., None, :]

    def delta(self, x, p):
        b, t, d = x.shape
        z = mx.pad(self.linear(x, p + "qkv"), [(0, 0), (3, 0), (0, 0)])
        taps = self.w[p + "conv.weight"][:, 0, :]
        qkv = silu(sum(z[:, j : j + t] * taps[:, j] for j in range(4)))

        def heads(a):
            return a.reshape(b, t, 8, 64).swapaxes(1, 2).reshape(b, 8, -1, 32, 64)

        q, k, v = map(heads, mx.split(qkv, 3, axis=-1))
        q, k = unit(q), unit(k)
        rates = self.linear(x, p + "rates").swapaxes(1, 2).reshape(b, 16, -1, 32, 1)
        decay, update = mx.split(rates, 2, axis=1)
        g = mx.cumsum(-mx.logaddexp(decay - 3.0, 0.0), axis=-2)
        beta = mx.sigmoid(update)
        kt = k.swapaxes(-1, -2)
        damp = mx.tril(mx.exp(mx.tril(g - g.swapaxes(-1, -2))))
        lower = -mx.tril(beta * (k @ kt) * damp, k=-1)
        inverse = mx.eye(32) + lower
        for _ in range(4):
            lower = lower @ lower
            inverse = inverse + lower @ inverse
        transition = inverse * beta.swapaxes(-1, -2)
        read = (q @ kt) * damp
        state = mx.zeros((b, 8, 64, 64))
        parts = []
        for j in range(t // 32):
            factor = mx.exp(g[:, :, j])
            change = transition[:, :, j] @ (v[:, :, j] - factor * (k[:, :, j] @ state))
            parts.append(factor * (q[:, :, j] @ state) + read[:, :, j] @ change)
            if j + 1 < t // 32:
                state = factor[:, :, -1:] * state + kt[:, :, j] @ (
                    damp[:, :, j, -1, :, None] * change
                )
        value = (
            self.norm(mx.concatenate(parts, axis=2), p + "norm")
            .swapaxes(1, 2)
            .reshape(b, t, d)
        )
        return self.linear(value * silu(self.linear(x, p + "gate")), p + "out")

    def attention(self, x, p):
        b, t, d = x.shape
        ix, iy, block = mx.split(self.linear(x, p + "index"), 3, axis=-1)
        keys = rope(unit(block.reshape(b, -1, 4, 64).mean(2)), 4.0).swapaxes(-1, -2)
        s = mx.maximum(rope(ix) @ keys, 0) + mx.maximum(rope(iy) @ keys, 0)
        pos = mx.arange(t)
        end = (pos[:, None] + 1) // 4
        s = mx.where(mx.arange(t // 4) < end, s, -mx.inf)
        if t > 128:
            rank = mx.argsort(mx.argsort(-s, axis=-1), axis=-1)
            s = mx.where(rank < 32, s, -mx.inf)
        bias = mx.where(pos // 4 >= end, 0.0, mx.repeat(s, 4, axis=-1))
        bias = mx.where(pos > pos[:, None], -mx.inf, bias)

        def heads(v):
            return v.reshape(b, t, -1, 64).swapaxes(1, 2)

        q = rope(self.norm(heads(self.linear(x, p + "q")), p + "qnorm"))
        k, v = mx.split(self.linear(x, p + "kv"), 2, axis=-1)
        k = rope(self.norm(heads(k), p + "knorm"))
        logits = q @ mx.repeat(k, 4, axis=1).swapaxes(-1, -2) / 8.0 + bias[:, None]
        y = mx.softmax(logits, axis=-1, precise=True) @ mx.repeat(heads(v), 4, axis=1)
        return self.linear(
            y.swapaxes(1, 2).reshape(b, t, d) * mx.sigmoid(self.linear(x, p + "gate")),
            p + "out",
        )

    def experts(self, x, p):
        flat = x.reshape(-1, x.shape[-1])
        scores = mx.softmax(self.linear(flat, p + "router"), axis=-1, precise=True)
        ids = mx.argsort(-scores, axis=-1)[:, :2]
        coeff = mx.take_along_axis(scores, ids, axis=-1)
        coeff = coeff / coeff.sum(-1, keepdims=True)

        def routed(a, name, lhs):
            key = p + "experts." + name
            bits, group = self.formats[key]
            return mx.gather_qmm(
                a,
                *self.args(key),
                lhs_indices=lhs,
                rhs_indices=ids.reshape(-1),
                group_size=group,
                bits=bits,
            )

        which = mx.repeat(mx.arange(flat.shape[0], dtype=mx.uint32), 2)
        gate, v = mx.split(routed(flat[:, None, :], "up", which), 2, axis=-1)
        outputs = routed(silu(gate) * v, "down", None).reshape(flat.shape[0], 2, -1)
        gate, v = mx.split(self.linear(flat, p + "shared.up"), 2, axis=-1)
        shared = self.linear(silu(gate) * v, p + "shared.down")
        return (
            (outputs * coeff[..., None]).sum(1)
            + shared * mx.sigmoid(self.linear(flat, p + "shared_gate"))
        ).reshape(x.shape)

    def logits(self, ids):
        require(
            0 < len(ids) <= CONTEXT and all(0 <= i < 50000 for i in ids),
            "Invalid V1 token sequence",
        )
        bits, group = self.formats["embed"]
        x = mx.array([ids + [1] * ((-len(ids)) % 32)])
        embedded = mx.dequantize(
            *(a[x] for a in self.args("embed")), group_size=group, bits=bits
        )
        streams = mx.repeat(embedded[:, :, None, :], 4, axis=2)
        for _ in range(2):
            for i in range(8):
                p = f"layers.{i}."
                mixer = self.attention if i % 4 == 3 else self.delta
                y = mixer(self.read(streams, p + "read1."), p + "mix.")
                streams = self.write(streams, y, p + "write1")
                y = self.experts(self.read(streams, p + "read2."), p + "moe.")
                streams = self.write(streams, y, p + "write2")
        h = self.norm(self.read(streams[:, len(ids) - 1 : len(ids)], "read."), "norm")
        out = self.linear(h[:, 0], "embed")
        return torch.from_numpy(np.array(out))
