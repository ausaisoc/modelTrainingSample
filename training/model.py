"""Small text-only hybrid decoder with fixed, full-stack depth sharing."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 50000
    width: int = 512
    layers: int = 8
    passes: int = 2
    heads: int = 8
    kv_heads: int = 2
    experts: int = 8
    top_k: int = 2
    hidden: int = 544
    context: int = 512
    blocks: int = 32  # number of completed four-token blocks to retrieve

    def __post_init__(self):
        if min(vars(self).values()) < 1 or self.layers % 4 or self.top_k > self.experts:
            raise ValueError("Use positive sizes, groups of four layers and top_k <= experts")
        if self.width % (2 * self.heads) or self.heads % self.kv_heads:
            raise ValueError("Need even head width and heads divisible by kv_heads")


TINY = Config(width=64, layers=4, heads=4, kv_heads=1, experts=4, hidden=64, context=64, blocks=4)


def linear(i, o):
    return nn.Linear(i, o, bias=False)


def delta_scan(q, k, v, log_decay, beta, chunk=32):
    """Chunked delta rule, inputs [batch, heads, time, features], gates end in 1."""
    state = k.new_zeros(*k.shape[:2], k.size(-1), v.size(-1))
    outputs = []
    for start in range(0, q.size(2), chunk):
        a, b, c, g, rate = (x[:, :, start : start + chunk] for x in (q, k, v, log_decay, beta))
        g = g.cumsum(2)
        decay = (g - g.transpose(-1, -2)).tril().exp().tril()
        # Each write corrects the prediction made by all previous writes.
        # Solve (I - L) writes = rhs for strictly lower triangular L.
        power = -(rate * (b @ b.transpose(-1, -2)) * decay).tril(-1)
        writes = rate * (c - g.exp() * (b @ state))
        # Finite geometric series by doubling, also works on Metal.
        stride = 1
        while stride < a.size(2):
            writes = writes + power @ writes
            stride *= 2
            if stride < a.size(2):
                power = power @ power
        local = ((a @ b.transpose(-1, -2)) * decay) @ writes
        outputs.append(g.exp() * (a @ state) + local)
        state = g[:, :, -1:].exp() * state + b.transpose(-1, -2) @ (
            decay[:, :, -1:, :].transpose(-1, -2) * writes
        )
    return torch.cat(outputs, dim=2)


class GatedDeltaNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.qkv = linear(d, 3 * d)
        self.conv = nn.Conv1d(3 * d, 3 * d, 4, padding=3, groups=3 * d, bias=False)
        self.rates = linear(d, 2 * cfg.heads)
        self.gate = linear(d, d)
        self.norm = nn.RMSNorm(d // cfg.heads, eps=1e-6)
        self.out = linear(d, d)

    def forward(self, x):
        batch, time, width = x.shape
        qkv = self.conv(self.qkv(x).transpose(1, 2))[:, :, :time].transpose(1, 2)
        q, k, v = (
            z.reshape(batch, time, self.heads, -1).transpose(1, 2) for z in F.silu(qkv).chunk(3, -1)
        )
        decay, beta = self.rates(x).transpose(1, 2).unsqueeze(-1).chunk(2, 1)
        y = delta_scan(
            F.normalize(q, dim=-1),
            F.normalize(k, dim=-1),
            v,
            -F.softplus(decay - 3),
            beta.sigmoid(),
        )
        y = self.norm(y).transpose(1, 2).reshape(batch, time, width)
        return self.out(y * F.silu(self.gate(x)))


def rope(x, positions):
    a, b = x.chunk(2, dim=-1)
    freq = 10000 ** (-torch.arange(a.size(-1), device=x.device).float() / a.size(-1))
    angle = positions[:, None] * freq
    cos, sin = angle.cos(), angle.sin()
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class SparseAttention(nn.Module):
    """QSA-style retrieval with a dense masked attention kernel for short contexts."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        h = cfg.width // cfg.heads
        self.q = linear(cfg.width, cfg.width)
        self.kv = linear(cfg.width, 2 * cfg.kv_heads * h)
        self.qnorm = nn.RMSNorm(h, eps=1e-6)
        self.knorm = nn.RMSNorm(h, eps=1e-6)
        self.index = linear(cfg.width, 3 * h)
        self.gate = linear(cfg.width, cfg.width)
        self.out = linear(cfg.width, cfg.width)

    def mask(self, x, pos):
        batch, time, _ = x.shape
        n = time // 4
        causal = pos[:, None] >= pos
        if n == 0:
            return causal
        # Two query heads and one pooled key per block. Incomplete blocks
        # cannot participate in selection, even during parallel training.
        q1, q2, k = self.index(x).chunk(3, -1)
        k = k[:, : 4 * n].reshape(batch, n, 4, -1).mean(2)
        keys = rope(F.normalize(k, dim=-1), pos[: 4 * n : 4]).transpose(1, 2)
        scores = sum(F.relu(rope(q, pos) @ keys) for q in (q1, q2))
        complete = pos[3::4] <= pos[:, None]
        scores = scores.masked_fill(~complete, -torch.inf)
        best = scores.argsort(descending=True, stable=True)[..., : self.cfg.blocks]
        # Retain a score bias so the language loss also trains the indexer.
        bias = torch.full_like(scores, -torch.inf).scatter(-1, best, scores.gather(-1, best))
        bias = F.pad(bias.repeat_interleave(4, -1), (0, time - 4 * n))
        tail = (pos // 4) >= ((pos[:, None] + 1) // 4)
        return bias.masked_fill(tail, 0).masked_fill(~causal, -torch.inf)[:, None]

    def forward(self, x):
        batch, time, _width = x.shape
        pos = torch.arange(time, device=x.device)
        cfg = self.cfg
        q = self.q(x).view(batch, time, cfg.heads, -1).transpose(1, 2)
        k, v = (
            z.reshape(batch, time, cfg.kv_heads, -1).transpose(1, 2)
            for z in self.kv(x).chunk(2, -1)
        )
        q, k = rope(self.qnorm(q), pos), rope(self.knorm(k), pos)
        copies = cfg.heads // cfg.kv_heads
        y = F.scaled_dot_product_attention(
            q, k.repeat_interleave(copies, 1), v.repeat_interleave(copies, 1), self.mask(x, pos)
        )
        return self.out(y.transpose(1, 2).reshape_as(x) * self.gate(x).sigmoid())


class Expert(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up = linear(cfg.width, 2 * cfg.hidden)
        self.down = linear(cfg.hidden, cfg.width)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * value)


class MoE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.k = cfg.top_k
        self.router = linear(cfg.width, cfg.experts)
        self.experts = nn.ModuleList(Expert(cfg) for _ in range(cfg.experts))
        self.shared = Expert(cfg)
        self.shared_gate = linear(cfg.width, 1)

    def forward(self, x):
        flat = x.flatten(0, 1)
        probs = self.router(flat).softmax(-1)
        weights, ids = probs.topk(self.k)
        weights = weights / weights.sum(-1, keepdim=True)
        counts = F.one_hot(ids, len(self.experts)).sum((0, 1))
        balance = len(self.experts) * (probs.mean(0) * (counts.float() / ids.numel())).sum()
        # Dispatch only selected rows. No capacity limits or dropped tokens.
        order = ids.flatten().argsort()
        groups = flat.index_select(0, order // self.k).split(counts.tolist())
        routed = torch.cat(
            [expert(rows) for expert, rows in zip(self.experts, groups) if len(rows)]
        )
        routed = routed.index_select(0, order.argsort()).view(len(flat), self.k, -1)
        mixed = (weights.unsqueeze(-1) * routed).sum(1)
        return mixed.view_as(x) + self.shared_gate(x).sigmoid() * self.shared(x), balance


class Read(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.gates = nn.Sequential(linear(4 * d, d // 8), linear(d // 8, 4 * d))

    def forward(self, streams):
        x = self.norm(streams)
        return (x * self.gates(x.flatten(-2)).view_as(x).sigmoid()).mean(-2)


class Block(nn.Module):
    def __init__(self, cfg, sparse):
        super().__init__()
        self.mix = SparseAttention(cfg) if sparse else GatedDeltaNet(cfg)
        self.moe = MoE(cfg)
        self.read1, self.read2 = Read(cfg.width), Read(cfg.width)
        self.write1, self.write2 = linear(cfg.width, 4), linear(cfg.width, 4)

    def forward(self, streams):
        y = self.mix(self.read1(streams))
        streams = streams + 2 * self.write1(y).sigmoid().unsqueeze(-1) * y.unsqueeze(-2)
        y, balance = self.moe(self.read2(streams))
        streams = streams + 2 * self.write2(y).sigmoid().unsqueeze(-1) * y.unsqueeze(-2)
        return streams, balance


class LoopedLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.width)
        self.layers = nn.ModuleList(Block(cfg, i % 4 == 3) for i in range(cfg.layers))
        self.read = Read(cfg.width)
        self.norm = nn.RMSNorm(cfg.width, eps=1e-6)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for layer in self.layers:
            for m in [layer.mix.out, layer.moe.shared.down, *(e.down for e in layer.moe.experts)]:
                nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * cfg.layers * cfg.passes))

    def forward(self, tokens, last_only=False):
        if not 0 < tokens.size(1) <= self.cfg.context:
            raise ValueError("Input length outside configured context")
        streams = self.embed(tokens).unsqueeze(-2).expand(-1, -1, 4, -1)
        losses = []
        for _ in range(self.cfg.passes):
            for layer in self.layers:
                streams, aux = layer(streams)
                losses.append(aux)
        x = self.norm(self.read(streams[:, -1:] if last_only else streams))
        return F.linear(x, self.embed.weight), torch.stack(losses).mean()

    def counts(self):
        total = sum(p.numel() for p in self.parameters())
        cfg = self.cfg
        inactive = cfg.layers * (cfg.experts - cfg.top_k) * 3 * cfg.width * cfg.hidden
        return total, total - inactive
