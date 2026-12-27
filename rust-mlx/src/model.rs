//! The London LoopedLM, using packed expert matrices. No token is dropped.
use crate::graph::{Graph, T};

pub const VOCAB: i32 = 50_000;
pub const CONTEXT: i32 = 512;
const HEADS: i32 = 8;
const KV: i32 = 2;
const EXPERTS: i32 = 8;
const CHUNK: i32 = 32;
const PASSES: i32 = 2;
const STD: f32 = 0.02;

#[derive(
    Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize, clap::ValueEnum,
)]
pub enum Size {
    Small,
    Full,
    /// Reset every sequence mixer at packed document boundaries.
    Isolated,
    /// Document isolation and full causal attention in the last block of each pass.
    Hybrid,
    /// Twelve shared blocks and document isolation for the 350M run.
    V15,
}
impl Size {
    pub fn context(self) -> i32 {
        if self == Self::V15 {
            1024
        } else {
            CONTEXT
        }
    }
    fn layers(self) -> i32 {
        if self == Self::V15 {
            12
        } else {
            8
        }
    }
    pub fn isolated(self) -> bool {
        matches!(self, Self::Isolated | Self::Hybrid | Self::V15)
    }
}
struct Boundaries<'g> {
    segments: T<'g>,
    taps: [T<'g>; 4],
    carry: T<'g>,
    local: T<'g>,
}
impl<'g> Boundaries<'g> {
    fn new(g: &'g Graph, b: i32, t: i32) -> Self {
        // EOS doubles as the first input for a new document. In chat the EOS
        // marks a turn within the same conversation and must preserve context.
        let eos = g.input().op(c"boundary", &[]);
        let segments = eos.op(c"cumsum", &[1]);
        let padded = g.zeros(&[b, 3]).cat(segments, 1);
        let taps = std::array::from_fn(|i| {
            segments
                .pair(c"eq", padded.slice(1, i as i32, t), &[])
                .view(&[b, t, 1])
        });
        let chunk = eos.view(&[b, 1, t / CHUNK, CHUNK, 1]).op(c"cumsum", &[-2]);
        Self {
            segments,
            taps,
            carry: chunk.pair(c"eq", g.constant(0.), &[]),
            local: chunk.pair(c"eq", chunk.t(), &[]),
        }
    }
}
pub struct Model<'g> {
    g: &'g Graph,
    b: i32,
    t: i32,
    d: i32,
    f: i32,
    h: i32,
    docs: Option<Boundaries<'g>>,
    hybrid: bool,
    layers: i32,
}
impl<'g> Model<'g> {
    pub fn new(g: &'g Graph, size: Size, b: i32, t: i32) -> Self {
        assert!(b > 0 && t > 0 && t <= size.context() && t % CHUNK == 0);
        let (d, f) = match size {
            Size::V15 => (768, 1056),
            Size::Small => (128, 96),
            Size::Full | Size::Isolated | Size::Hybrid => (512, 544),
        };
        Self {
            g,
            b,
            t,
            d,
            f,
            h: d / HEADS,
            docs: size.isolated().then(|| Boundaries::new(g, b, t)),
            layers: size.layers(),
            hybrid: matches!(size, Size::Hybrid),
        }
    }
    fn w(&self, name: &str, shape: &[i32]) -> T<'g> {
        let s = if shape.len() == 1 {
            0.
        } else if name.ends_with("mix.out") || name.ends_with("shared.down") {
            STD / ((2 * self.layers * PASSES) as f32).sqrt()
        } else {
            STD
        };
        self.g.weight(format!("{name}.weight"), shape, s)
    }
    fn read(&self, x: T<'g>, p: &str) -> T<'g> {
        let d = self.d;
        let z = x.rms(self.w(&format!("{p}.norm"), &[d]));
        let gates = z
            .view(&[self.b, self.t, 4 * d])
            .linear(self.w(&format!("{p}.gates.0"), &[d / 8, 4 * d]))
            .linear(self.w(&format!("{p}.gates.1"), &[4 * d, d / 8]));
        (z * gates.view(&[self.b, self.t, 4, d]).sigmoid()).mean(-2)
    }
    fn write(&self, s: T<'g>, y: T<'g>, p: &str) -> T<'g> {
        let gates = y.linear(self.w(p, &[4, self.d])).sigmoid().scale(2.);
        s + gates.view(&[self.b, self.t, 4, 1]) * y.view(&[self.b, self.t, 1, self.d])
    }
    fn delta(&self, x: T<'g>, p: &str) -> T<'g> {
        let (b, t, d, h, c) = (self.b, self.t, self.d, self.h, CHUNK);
        let n = t / c;
        let lin = |name: &str, out| x.linear(self.w(&format!("{p}.{name}"), &[out, d]));
        let a = lin("qkv", 3 * d);
        // Explicit depthwise four-tap causal convolution. Preserve PyTorch weight layout.
        let kernel = self.w(&format!("{p}.conv"), &[3 * d, 1, 4]);
        let padded = self.g.zeros(&[b, 3, 3 * d]).cat(a, 1);
        let qkv = (0..4)
            .map(|j| {
                let tap = padded.slice(1, j, t) * kernel.chunk(j, 1).view(&[3 * d]);
                self.docs
                    .as_ref()
                    .map_or(tap, |docs| tap * docs.taps[j as usize])
            })
            .reduce(|a, b| a + b)
            .unwrap()
            .silu();
        let head = |i| {
            qkv.chunk(i, d)
                .view(&[b, t, HEADS, h])
                .swap(1, 2)
                .view(&[b, HEADS, n, c, h])
        };
        let (q, k, v) = (head(0).normalized(), head(1).normalized(), head(2));
        let rates = lin("rates", 2 * HEADS).swap(1, 2);
        let rate = |i| rates.slice(1, i * HEADS, HEADS).view(&[b, HEADS, n, c, 1]);
        let g = (rate(0) - self.g.constant(3.))
            .op(c"neg_softplus", &[])
            .op(c"cumsum", &[-2]);
        let beta = rate(1).sigmoid();
        let decay = (g - g.t()).op(c"tril", &[0]).exp().op(c"tril", &[0]);
        let decay = self.docs.as_ref().map_or(decay, |docs| decay * docs.local);
        let mut power = (beta * k.mm(k.t()) * decay).op(c"tril", &[-1]).scale(-1.);
        // Solve all triangular systems in parallel. Only the cross-chunk state is serial.
        let mut inv = self.g.eye(c) + power;
        let mut span = 2;
        while span < c {
            power = power.mm(power);
            inv = inv + power.mm(inv);
            span *= 2;
        }
        let step = self
            .docs
            .as_ref()
            .map_or_else(|| g.exp(), |docs| g.exp() * docs.carry);
        let write = inv * beta.t();
        let read = q.mm(k.t()) * decay;
        let mut state = self.g.zeros(&[b, HEADS, 1, h, h]);
        let mut chunks = Vec::with_capacity(n as usize);
        for i in 0..n {
            let part = |a: T<'g>| a.slice(2, i, 1);
            let k_i = part(k);
            let e = part(step);
            let delta = part(write).mm(part(v) - e * k_i.mm(state));
            let y = e * part(q).mm(state) + part(read).mm(delta);
            chunks.push(y);
            if i + 1 < n {
                state = e.slice(-2, c - 1, 1) * state
                    + k_i.t().mm(part(decay).slice(-2, c - 1, 1).t() * delta);
            }
        }
        // Avoid copying the entire prefix at every recurrent step.
        while chunks.len() > 1 {
            chunks = chunks
                .chunks(2)
                .map(|pair| match pair {
                    [a, b] => a.cat(*b, 2),
                    _ => pair[0],
                })
                .collect();
        }
        let y = chunks[0]
            .rms(self.w(&format!("{p}.norm"), &[h]))
            .view(&[b, HEADS, t, h])
            .swap(1, 2)
            .view(&[b, t, d]);
        (y * lin("gate", d).silu()).linear(self.w(&format!("{p}.out"), &[d, d]))
    }
    fn attention(&self, x: T<'g>, p: &str, global: bool) -> T<'g> {
        let (b, t, d, h) = (self.b, self.t, self.d, self.h);
        let lin = |name: &str, out| x.linear(self.w(&format!("{p}.{name}"), &[out, d]));
        let index = lin("index", 3 * h);
        let keys = index
            .chunk(2, h)
            .view(&[b, t / 4, 4, h])
            .mean(2)
            .normalized()
            .rope(4)
            .t();
        let score = |i| index.chunk(i, h).rope(1).mm(keys).op(c"relu", &[]);
        let pos = self.g.range(t);
        let row = pos.view(&[t, 1]);
        let complete = row.ge(self.g.range(t / 4).op(c"block_end", &[]));
        let neg = self.g.constant(f32::NEG_INFINITY);
        let zero = self.g.constant(0.);
        let mut scores = complete.select(score(0) + score(1), neg);
        let same_start = self.docs.as_ref().map(|docs| {
            let starts = docs
                .segments
                .view(&[b, t / 4, 4])
                .slice(2, 0, 1)
                .view(&[b, 1, t / 4]);
            docs.segments.view(&[b, t, 1]).pair(c"same", starts, &[])
        });
        if let Some(same) = same_start {
            scores = same.select(scores, neg);
        }
        // In the final hybrid block the learned scores remain biases, but no
        // document-local completed block is discarded by the top-32 cutoff.
        let mut bias = if global {
            scores
        } else {
            let rank = scores.scale(-1.).order().order();
            self.g.constant(31.).ge(rank).select(scores, neg)
        };
        // A pooled block straddling EOS must never carry an earlier document
        // into this one. Its own in-document tokens remain visible without bias.
        if let Some(same) = same_start {
            bias = same.select(bias, zero);
        }
        let tail = pos.op(c"block", &[]).ge(row.op(c"done", &[]));
        let mut mask = row
            .ge(pos)
            .select(tail.select(zero, bias.op(c"repeat", &[4, -1])), neg);
        if let Some(doc) = &self.docs {
            let seg = doc.segments.view(&[b, t, 1]);
            mask = seg.pair(c"same", seg.t(), &[]).select(mask, neg);
        }
        let mask = mask.view(&[b, 1, t, t]);
        let q = lin("q", d)
            .view(&[b, t, HEADS, h])
            .swap(1, 2)
            .rms(self.w(&format!("{p}.qnorm"), &[h]))
            .rope(1);
        let kv = lin("kv", 2 * KV * h);
        let get = |i| kv.chunk(i, KV * h).view(&[b, t, KV, h]).swap(1, 2);
        let k = get(0).rms(self.w(&format!("{p}.knorm"), &[h])).rope(1);
        let rep = |a: T<'g>| a.op(c"repeat", &[HEADS / KV, 1]);
        let y = (q.mm(rep(k).t()).scale(1. / (h as f32).sqrt()) + mask)
            .softmax()
            .mm(rep(get(1)));
        (y.swap(1, 2).view(&[b, t, d]) * lin("gate", d).sigmoid())
            .linear(self.w(&format!("{p}.out"), &[d, d]))
    }
    fn moe(&self, x: T<'g>, p: &str) -> (T<'g>, T<'g>) {
        let (d, f, n) = (self.d, self.f, self.b * self.t);
        let flat = x.view(&[n, d]);
        let probs = flat
            .mm(self.w(&format!("{p}.router"), &[EXPERTS, d]).t())
            .softmax();
        let ids = probs.scale(-1.).order().slice(-1, 0, 2);
        let w = probs.pair(c"gather", ids, &[]);
        let weights = w / w.sum(1).view(&[n, 1]);
        let ids = ids.view(&[n * 2]);
        let counts = ids
            .view(&[2 * n, 1])
            .pair(c"eq", self.g.range(EXPERTS), &[])
            .mean(0);
        let balance = (probs.mean(0) * counts).sum(0).scale(EXPERTS as f32);
        let order = ids.order();
        let sorted = ids.take(order);
        let rows = flat.take(order.op(c"div2", &[])).view(&[2 * n, 1, d]);
        let glu = |a: T<'g>| a.chunk(0, f).silu() * a.chunk(1, f);
        let up = self.w(&format!("{p}.experts.up"), &[EXPERTS, 2 * f, d]);
        let down = self.w(&format!("{p}.experts.down"), &[EXPERTS, d, f]);
        let mix = glu(rows.routed(up, sorted))
            .routed(down, sorted)
            .take(order.op(c"inverse", &[]))
            .view(&[n, 2, d]);
        let routed = (mix * weights.view(&[n, 2, 1]))
            .sum(1)
            .view(&[self.b, self.t, d]);
        let shared = glu(x.linear(self.w(&format!("{p}.shared.up"), &[2 * f, d])))
            .linear(self.w(&format!("{p}.shared.down"), &[d, f]));
        let gate = x
            .linear(self.w(&format!("{p}.shared_gate"), &[1, d]))
            .sigmoid();
        (routed + gate * shared, balance)
    }
    pub fn build(&self, decode: bool) {
        let d = self.d;
        let emb = self.w("embed", &[VOCAB, d]);
        let mut s = emb
            .take(self.g.input())
            .view(&[self.b, self.t, 1, d])
            .op(c"repeat", &[4, 2]);
        let mut aux = self.g.constant(0.);
        for _ in 0..PASSES {
            for i in 0..self.layers {
                s.pair(c"begin_layer", aux, &[]);
                let prefix = format!("layers.{i}");
                let x = self.read(s, &format!("{prefix}.read1"));
                let mix = format!("{prefix}.mix");
                let y = if i % 4 == 3 {
                    self.attention(x, &mix, self.hybrid && i == self.layers - 1)
                } else {
                    self.delta(x, &mix)
                };
                s = self.write(s, y, &format!("{prefix}.write1"));
                let (y, loss) = self.moe(
                    self.read(s, &format!("{prefix}.read2")),
                    &format!("{prefix}.moe"),
                );
                aux = aux + loss;
                s = self.write(s, y, &format!("{prefix}.write2"));
                s.pair(c"end_layer", aux, &[]);
            }
        }
        let mut x = self.read(s, "read").rms(self.w("norm", &[d]));
        if decode {
            x = x.op(c"last", &[]);
        }
        let logits = x.linear(emb);
        logits.pair(
            c"output",
            aux.scale(1. / (self.layers * PASSES) as f32),
            &[],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    #[test]
    fn shared_parameters_and_decode_layout() {
        for (size, total) in [
            (Size::V15, 349_682_592),
            (Size::Small, 9_992_608),
            (Size::Full, 100_279_936),
            (Size::Isolated, 100_279_936),
            (Size::Hybrid, 100_279_936),
        ] {
            let a = Graph::default();
            Model::new(&a, size, 8, 512).build(false);
            let b = Graph::default();
            Model::new(&b, size, 1, 32).build(true);
            assert_eq!(a.count(), total);
            let params = a.weights.borrow();
            assert_eq!(*params, *b.weights.borrow());
            let names: HashSet<_> = params.iter().map(|(s, _, _)| s).collect();
            assert_eq!(names.len(), params.len());
            assert_eq!(
                names
                    .iter()
                    .filter(|s| s.ends_with("moe.router.weight"))
                    .count(),
                size.layers() as usize
            );
            assert_eq!(
                names
                    .iter()
                    .filter(|s| s.ends_with("mix.index.weight"))
                    .count(),
                size.layers() as usize / 4
            );
        }
    }
}
