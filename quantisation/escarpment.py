"""Inference-only V1 model. Each batch row is one independent document or chat."""

import torch
import torch.nn.functional as F

from v1_io import CONTEXT, require


def rotate(x, stride=1):
    half = x.shape[-1] // 2
    phase = torch.outer(
        torch.arange(x.size(-2), device=x.device) * stride,
        10000.0 ** (-torch.arange(half, device=x.device) / half),
    )
    a, b = x.chunk(2, -1)
    c, s = phase.cos(), phase.sin()
    return torch.cat((a * c - b * s, a * s + b * c), -1)


def rms(x, w):
    return F.rms_norm(x, (x.size(-1),), w, 1e-6)


def delta(x, w):
    """Four-tap convolution followed by a causal gated delta recurrence in blocks of 32."""
    batch, length, d = x.shape
    a = F.pad(F.linear(x, w["qkv"]), (0, 0, 3, 0))
    taps = w["conv"][:, 0, :]
    z = F.silu(sum(a[:, i : i + length] * taps[:, i] for i in range(4)))

    def heads(t):
        return (
            t.view(batch, length, 8, 64).transpose(1, 2).reshape(batch, 8, -1, 32, 64)
        )

    q, k, v = map(heads, z.chunk(3, -1))
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    rates = F.linear(x, w["rates"]).transpose(1, 2).reshape(batch, 16, -1, 32, 1)
    decay, write = rates.chunk(2, 1)
    g = (-F.softplus(decay - 3.0)).cumsum(-2)
    beta = write.sigmoid()
    damp = (g - g.mT).tril().exp().tril()
    lower = -(beta * (k @ k.mT) * damp).tril(-1)
    inverse = torch.eye(32, device=x.device) + lower
    for _ in range(4):
        lower = lower @ lower
        inverse = inverse + lower @ inverse
    update = inverse * beta.mT
    read = (q @ k.mT) * damp
    state = x.new_zeros(batch, 8, 64, 64)
    values = []
    for j in range(length // 32):
        factor = g[:, :, j].exp()
        keys = k[:, :, j]
        change = update[:, :, j] @ (v[:, :, j] - factor * (keys @ state))
        values.append(factor * (q[:, :, j] @ state) + read[:, :, j] @ change)
        if j + 1 < length // 32:
            state = factor[:, :, -1:] * state + keys.mT @ (
                damp[:, :, j, -1:, :].mT * change
            )
    mixed = (
        rms(torch.cat(values, dim=2), w["norm"])
        .transpose(1, 2)
        .reshape(batch, length, d)
    )
    return F.linear(mixed * F.silu(F.linear(x, w["gate"])), w["out"])


def attention(x, w):
    """Select completed four-token blocks, keeping the unfinished causal tail."""
    b, t, d = x.shape
    ix, iy, block = F.linear(x, w["index"]).chunk(3, -1)
    block = F.normalize(block.reshape(b, -1, 4, 64).mean(2), dim=-1)
    index_keys = rotate(block, 4).mT
    score = (rotate(ix) @ index_keys).relu() + (rotate(iy) @ index_keys).relu()
    pos = torch.arange(t, device=x.device)
    finished = (pos[:, None] + 1) // 4
    complete = torch.arange(t // 4, device=x.device) < finished
    score = score.masked_fill(~complete, -torch.inf)
    if t > 128:
        rank = (-score).argsort(dim=-1, stable=True).argsort(dim=-1)
        score = score.masked_fill(rank >= 32, -torch.inf)
    bias = score.repeat_interleave(4, dim=-1).masked_fill(pos // 4 >= finished, 0)
    bias = bias.masked_fill(pos > pos[:, None], -torch.inf)

    def heads(a):
        return a.reshape(b, t, -1, 64).transpose(1, 2)

    query = rotate(rms(heads(F.linear(x, w["q"])), w["qnorm"]))
    k, v = F.linear(x, w["kv"]).chunk(2, -1)
    keys = rotate(rms(heads(k), w["knorm"])).repeat_interleave(4, dim=1)
    scores = (query @ keys.mT) / 8.0 + bias[:, None]
    values = scores.softmax(-1) @ heads(v).repeat_interleave(4, dim=1)
    return F.linear(
        values.transpose(1, 2).reshape(b, t, d) * F.linear(x, w["gate"]).sigmoid(),
        w["out"],
    )


def feed_forward(x, w):
    def expert(a, up, down):
        gate, values = F.linear(a, up).chunk(2, -1)
        return F.linear(F.silu(gate) * values, down)

    flat = x.reshape(-1, x.shape[-1])
    probs = F.linear(flat, w["router"]).softmax(-1)
    ids = (-probs).argsort(dim=-1, stable=True)[:, :2]
    weight = probs.gather(1, ids)
    weight = weight / weight.sum(1, keepdim=True)
    routed = torch.empty(len(flat), 2, x.size(-1), device=x.device, dtype=x.dtype)
    for j in range(8):
        rows, slots = torch.where(ids == j)
        if len(rows):
            routed[rows, slots] = expert(
                flat[rows], w["experts.up"][j], w["experts.down"][j]
            )
    shared = expert(flat, w["shared.up"], w["shared.down"])
    out = (weight[:, :, None] * routed).sum(1) + F.linear(
        flat, w["shared_gate"]
    ).sigmoid() * shared
    return out.view_as(x)


class Model:
    def __init__(self, weights, device="cpu"):
        self.device = torch.device(device)
        self.w = {
            k.removesuffix(".weight"): v.to(self.device) for k, v in weights.items()
        }
        self.blocks = []
        for i in range(8):
            prefix = f"layers.{i}."

            def group(name, prefix=prefix):
                key = prefix + name + "."
                return {
                    k[len(key) :]: v for k, v in self.w.items() if k.startswith(key)
                }

            self.blocks.append((prefix, group("mix"), group("moe")))

    def read(self, s, p):
        z = rms(s, self.w[p + ".norm"])
        gate = F.linear(
            F.linear(z.flatten(-2), self.w[p + ".gates.0"]), self.w[p + ".gates.1"]
        )
        return (z * gate.reshape_as(z).sigmoid()).mean(-2)

    def write(self, s, y, p):
        scale = 2 * F.linear(y, self.w[p]).sigmoid()
        return s + scale[..., None] * y.unsqueeze(-2)

    @torch.inference_mode()
    def hidden(self, ids):
        """Use one sequence per row. Padding is on the right and never read by earlier positions."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        require(
            ids.ndim == 2 and 0 < ids.size(-1) <= CONTEXT,
            "Expected 1 to 512 tokens per row",
        )
        n = ids.size(-1)
        ids = F.pad(ids, (0, (-n) % 32), value=1)
        streams = F.embedding(ids, self.w["embed"]).unsqueeze(-2).expand(-1, -1, 4, -1)
        for _ in range(2):
            for i, (p, mix, moe) in enumerate(self.blocks):
                mixer = attention if i % 4 == 3 else delta
                y = mixer(self.read(streams, p + "read1"), mix)
                streams = self.write(streams, y, p + "write1")
                y = feed_forward(self.read(streams, p + "read2"), moe)
                streams = self.write(streams, y, p + "write2")
        return rms(self.read(streams[:, :n], "read"), self.w["norm"])

    @torch.inference_mode()
    def logits(self, ids):
        return F.linear(self.hidden(ids)[:, -1], self.w["embed"])
