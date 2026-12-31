//! The London LoopedLM, using FP32 and packed expert matrices. No token is dropped.
use crate::graph::{Graph, T};

pub const VOCAB: i32 = if cfg!(feature = "v11") {
    16_384
} else {
    50_000
};
pub const CONTEXT: i32 = 512;
const HEADS: i32 = 8;
const KV: i32 = 2;
const EXPERTS: i32 = 8;
const CHUNK: i32 = 32;
const LAYERS: i32 = 8;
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
    #[cfg(feature = "v11")]
    C00,
    #[cfg(feature = "v11")]
    C01,
    #[cfg(feature = "v11")]
    C10,
    #[cfg(feature = "v11")]
    C11,
}
impl Size {
    pub fn isolated(self) -> bool {
        !matches!(self, Self::Small | Self::Full)
    }
    pub fn memory(self) -> bool {
        #[cfg(feature = "v11")]
        {
            !matches!(self, Self::C00 | Self::C10)
        }
        #[cfg(not(feature = "v11"))]
        {
            false
        }
    }
    pub fn dense(self) -> bool {
        #[cfg(feature = "v11")]
        {
            matches!(self, Self::C00 | Self::C01)
        }
        #[cfg(not(feature = "v11"))]
        {
            false
        }
    }
    pub fn experiment(self) -> bool {
        self.isolated() && !matches!(self, Self::Isolated | Self::Hybrid)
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
    size: Size,
    // None on the reference path. Some(n) reuses n complete prefix positions.
    past: Option<i32>,
}
impl<'g> Model<'g> {
    pub fn new(g: &'g Graph, size: Size, b: i32, t: i32) -> Self {
        assert!(b > 0 && t > 0 && t <= CONTEXT && t % CHUNK == 0);
        let (d, f) = match size {
            Size::Small => (128, 96),
            _ => (512, 544),
        };
        Self {
            g,
            b,
            t,
            d,
            f,
            h: d / HEADS,
            docs: size.isolated().then(|| Boundaries::new(g, b, t)),
            size,
            past: None,
            hybrid: matches!(size, Size::Hybrid),
        }
    }
    pub fn streaming(g: &'g Graph, size: Size, t: i32, past: i32) -> Self {
        assert!(size.isolated() && past >= 0 && past % CHUNK == 0 && t + past <= CONTEXT);
        let mut m = Self::new(g, size, 1, t);
        // Public streaming callers supply one continuous document or one dialogue.
        m.docs = None;
        m.past = Some(past);
        m
    }
    fn previous(&self, slot: i32) -> T<'g> {
        self.g.input().op(c"prefix", &[slot])
    }
    fn extend(&self, value: T<'g>, slot: i32, axis: i32) -> T<'g> {
        if let Some(n) = self.past {
            let full = if n > 0 {
                self.previous(slot).cat(value, axis)
            } else {
                value
            };
            full.op(c"commit", &[slot])
        } else {
            value
        }
    }
    fn w(&self, name: &str, shape: &[i32]) -> T<'g> {
        let s = if shape.len() == 1 {
            0.
        } else if name.ends_with("mix.out") || name.ends_with("shared.down") {
            STD / ((2 * LAYERS * PASSES) as f32).sqrt()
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
    fn delta(&self, x: T<'g>, p: &str, slot: i32) -> T<'g> {
        let (b, t, d, h, c) = (self.b, self.t, self.d, self.h, CHUNK);
        let n = t / c;
        let lin = |name: &str, out| x.linear(self.w(&format!("{p}.{name}"), &[out, d]));
        let a = lin("qkv", 3 * d);
        // Explicit depthwise four-tap causal convolution. Preserve PyTorch weight layout.
        let kernel = self.w(&format!("{p}.conv"), &[3 * d, 1, 4]);
        let taps = if self.past.unwrap_or_default() > 0 {
            self.previous(slot)
        } else {
            self.g.zeros(&[b, 3, 3 * d])
        };
        let padded = taps.cat(a, 1);
        if self.past.is_some() {
            padded.slice(1, t, 3).op(c"commit", &[slot]);
        }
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
        let mut state = if self.past.unwrap_or_default() > 0 {
            self.previous(slot + 1)
        } else {
            self.g.zeros(&[b, HEADS, 1, h, h])
        };
        let mut result = None;
        for i in 0..n {
            let part = |a: T<'g>| a.slice(2, i, 1);
            let k_i = part(k);
            let e = part(step);
            let delta = part(write).mm(part(v) - e * k_i.mm(state));
            let y = e * part(q).mm(state) + part(read).mm(delta);
            result = Some(match result {
                Some(prev) => T::cat(prev, y, 2),
                None => y,
            });
            if i + 1 < n || self.past.is_some() {
                state = e.slice(-2, c - 1, 1) * state
                    + k_i.t().mm(part(decay).slice(-2, c - 1, 1).t() * delta);
            }
        }
        if self.past.is_some() {
            state.op(c"commit", &[slot + 1]);
        }
        let y = result
            .unwrap()
            .rms(self.w(&format!("{p}.norm"), &[h]))
            .view(&[b, HEADS, t, h])
            .swap(1, 2)
            .view(&[b, t, d]);
        (y * lin("gate", d).silu()).linear(self.w(&format!("{p}.out"), &[d, d]))
    }
    fn attention(&self, x: T<'g>, p: &str, global: bool, slot: i32) -> T<'g> {
        let (b, t, d, h) = (self.b, self.t, self.d, self.h);
        let lin = |name: &str, out| x.linear(self.w(&format!("{p}.{name}"), &[out, d]));
        let index = lin("index", 3 * h);
        let past = self.past.unwrap_or_default();
        let total = t + past;
        let keys = index
            .chunk(2, h)
            .view(&[b, t / 4, 4, h])
            .mean(2)
            .normalized()
            .op(c"rope", &[4, past / 4]);
        let keys = self.extend(keys, slot, 1).t();
        let score = |i| {
            index
                .chunk(i, h)
                .op(c"rope", &[1, past])
                .mm(keys)
                .op(c"relu", &[])
        };
        let pos = self.g.range(total);
        let row = pos.slice(0, past, t).view(&[t, 1]);
        let complete = row.ge(self.g.range(total / 4).op(c"block_end", &[]));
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
        let mask = mask.view(&[b, 1, t, total]);
        let q = lin("q", d)
            .view(&[b, t, HEADS, h])
            .swap(1, 2)
            .rms(self.w(&format!("{p}.qnorm"), &[h]))
            .op(c"rope", &[1, past]);
        let kv = lin("kv", 2 * KV * h);
        let get = |i| kv.chunk(i, KV * h).view(&[b, t, KV, h]).swap(1, 2);
        let k = get(0)
            .rms(self.w(&format!("{p}.knorm"), &[h]))
            .op(c"rope", &[1, past]);
        let k = self.extend(k, slot + 1, 2);
        let value = self.extend(get(1), slot + 2, 2);
        let rep = |a: T<'g>| a.op(c"repeat", &[HEADS / KV, 1]);
        let y = (q.mm(rep(k).t()).scale(1. / (h as f32).sqrt()) + mask)
            .softmax()
            .mm(rep(value));
        (y.swap(1, 2).view(&[b, t, d]) * lin("gate", d).sigmoid())
            .linear(self.w(&format!("{p}.out"), &[d, d]))
    }
    fn moe(&self, x: T<'g>, p: &str) -> (T<'g>, T<'g>) {
        let (d, f, n) = (self.d, self.f, self.b * self.t);
        let (routed, balance) = if self.size.dense() {
            let width = 2 * f;
            let a = x.linear(self.w(&format!("{p}.dense.up"), &[2 * width, d]));
            let y = (a.chunk(0, width).silu() * a.chunk(1, width))
                .linear(self.w(&format!("{p}.dense.down"), &[d, width]));
            (y, self.g.constant(0.))
        } else {
            let flat = x.view(&[n, d]);
            let probs = flat
                .linear(self.w(&format!("{p}.router"), &[EXPERTS, d]))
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
                .take(order.order())
                .view(&[n, 2, d]);
            let routed = (mix * weights.view(&[n, 2, 1]))
                .sum(1)
                .view(&[self.b, self.t, d]);
            (routed, balance)
        };
        let glu = |a: T<'g>| a.chunk(0, f).silu() * a.chunk(1, f);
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
        let token = emb.take(self.g.input());
        // Read once per input. Both depth passes share the same causal state.
        #[cfg(feature = "v11")]
        let token = if self.size.memory() {
            let memory = self.w("ngrams.table", &[8 * 65536, 32]).op(c"memory", &[]);
            let gate = token
                .linear(self.w("ngrams.gate", &[8, d]))
                .sigmoid()
                .view(&[self.b, self.t, 8, 1]);
            let update = (memory * gate)
                .view(&[self.b, self.t, 256])
                .linear(self.w("ngrams.project", &[d, 256]));
            token + update
        } else {
            token
        };
        let mut s = token.view(&[self.b, self.t, 1, d]).op(c"repeat", &[4, 2]);
        let mut aux = self.g.constant(0.);
        for pass in 0..PASSES {
            for i in 0..LAYERS {
                let slot = 3 * (pass * LAYERS + i) as i32;
                let prefix = format!("layers.{i}");
                let x = self.read(s, &format!("{prefix}.read1"));
                let mix = format!("{prefix}.mix");
                let y = if i % 4 == 3 {
                    self.attention(x, &mix, self.hybrid && i == LAYERS - 1, slot)
                } else {
                    self.delta(x, &mix, slot)
                };
                s = self.write(s, y, &format!("{prefix}.write1"));
                let (y, loss) = self.moe(
                    self.read(s, &format!("{prefix}.read2")),
                    &format!("{prefix}.moe"),
                );
                aux = aux + loss;
                s = self.write(s, y, &format!("{prefix}.write2"));
            }
        }
        let mut x = self.read(s, "read").rms(self.w("norm", &[d]));
        if decode {
            x = x.op(c"last", &[]);
        }
        let logits = x.linear(emb);
        logits.pair(c"output", aux.scale(1. / (LAYERS * PASSES) as f32), &[]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    #[test]
    #[cfg(feature = "v11")]
    fn variants() {
        for (s, n) in [
            (Size::C00, 83068544 - 8 * (6 * 3 * 544 * 512 + 512 * 8)),
            (Size::C01, 99980928 - 8 * (6 * 3 * 544 * 512 + 512 * 8)),
            (Size::C10, 83068544),
            (Size::C11, 99980928),
        ] {
            let g = Graph::default();
            Model::new(&g, s, 1, 32).build(false);
            assert_eq!(g.count(), n);
        }
    }
    #[test]
    fn shared_parameters_and_decode_layout() {
        for (size, total) in [
            (Size::Small, 9_992_608),
            (Size::Full, 100_279_936),
            (Size::Isolated, 100_279_936),
            (Size::Hybrid, 100_279_936),
        ] {
            let a = Graph::default();
            Model::new(&a, size, 8, 512).build(false);
            let b = Graph::default();
            Model::new(&b, size, 1, 32).build(true);
            let width = if size == Size::Small { 128 } else { 512 };
            let expected = if cfg!(feature = "v11") {
                total - (50_000 - 16_384) * width + 8 * 65536 * 32 + (256 + 8) * width
            } else {
                total
            };
            assert_eq!(a.count(), expected);
            let params = a.weights.borrow();
            assert_eq!(*params, *b.weights.borrow());
            let names: HashSet<_> = params.iter().map(|(s, _, _)| s).collect();
            assert_eq!(names.len(), params.len());
            assert_eq!(
                names
                    .iter()
                    .filter(|s| s.ends_with("moe.router.weight"))
                    .count(),
                8
            );
            assert_eq!(
                names
                    .iter()
                    .filter(|s| s.ends_with("mix.index.weight"))
                    .count(),
                2
            );
        }
    }
}
