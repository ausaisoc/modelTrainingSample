//! Safe boundary to MLX. All input buffers live through the synchronous native call.
use crate::{
    graph::{Graph, Op},
    model::{Model, Size, VOCAB},
};
use anyhow::{bail, ensure, Result};
use std::{
    ffi::{c_char, c_void, CStr, CString},
    ptr,
};

type Handle = *mut c_void;
type Error = *const c_char;
extern "C" {
    fn open_model(
        out: *mut Handle,
        seed: u64,
        path: *const c_char,
        recipe: *const c_char,
        step: *mut i32,
        decode: bool,
    ) -> Error;
    fn parameter(
        s: Handle,
        name: *const c_char,
        shape: *const i32,
        init: f32,
        init_seed: u64,
        paired: bool,
    ) -> Error;
    fn ready(s: Handle) -> Error;
    fn close_model(s: Handle);
    fn clear_prefix(s: Handle);
    fn save_weights(s: Handle, path: *const c_char, config: *const c_char) -> Error;
    fn save_state(s: Handle, path: *const c_char, recipe: *const c_char) -> Error;
    fn execute(
        s: Handle,
        ops: *const Op,
        n: usize,
        x: *const i32,
        y: *const i32,
        slots: *const i32,
        b: i32,
        t: i32,
        last: i32,
        scale: f32,
        masked: bool,
        per_row: bool,
        vocab: i32,
        dialogue: bool,
        balance: f32,
        ref_nll: *const f32,
        out: *mut f32,
    ) -> Error;
    fn update(s: Handle, lr: f32, protect_embedding: bool, out: *mut f32) -> Error;
}
fn check(error: Error) -> Result<()> {
    if !error.is_null() {
        bail!(
            "MLX: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        );
    }
    Ok(())
}
pub struct Engine {
    handle: Handle,
    program: Graph,
    size: Size,
    cached_past: Option<usize>,
    batch: i32,
    time: i32,
    decode: bool,
    pub step: usize,
    protect_embedding: bool,
}
impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { close_model(self.handle) }
    }
}
fn memory(ids: &[i32], time: i32) -> Option<Vec<i32>> {
    #[cfg(feature = "v11")]
    {
        Some(crate::ngrams::slots(ids, time as usize))
    }
    #[cfg(not(feature = "v11"))]
    {
        let _ = (ids, time);
        None
    }
}

impl Engine {
    pub fn new(
        size: Size,
        batch: i32,
        time: i32,
        seed: u64,
        decode: bool,
        path: &str,
        recipe: &str,
    ) -> Result<Self> {
        let graph = Graph::default();
        Model::new(&graph, size, batch, time).build(decode);
        let file = CString::new(path)?;
        let recipe = CString::new(recipe)?;
        let mut step = 0;
        let mut handle = ptr::null_mut();
        unsafe {
            check(open_model(
                &mut handle,
                seed,
                file.as_ptr(),
                recipe.as_ptr(),
                &mut step,
                decode,
            ))?;
        }
        let engine = Self {
            handle,
            program: graph,
            size,
            cached_past: None,
            protect_embedding: size.isolated(),
            batch,
            time,
            decode,
            step: step.try_into()?,
        };
        for (name, shape, std) in engine.program.weights.borrow().iter() {
            let mut axes = [0; 5];
            axes[..shape.len()].copy_from_slice(shape);
            let name = CString::new(name.as_str())?;
            unsafe {
                use sha2::{Digest, Sha256};
                let key = Sha256::new()
                    .chain_update(seed.to_le_bytes())
                    .chain_update(name.as_bytes())
                    .finalize();
                let init_seed = u64::from_le_bytes(key[..8].try_into()?);
                check(parameter(
                    handle,
                    name.as_ptr(),
                    axes.as_ptr(),
                    *std,
                    init_seed,
                    size.experiment(),
                ))?;
            }
        }
        unsafe {
            check(ready(handle))?;
        }
        Ok(engine)
    }
    pub fn save_weights(&self, path: &str, config: &str) -> Result<()> {
        let (p, c) = (CString::new(path)?, CString::new(config)?);
        unsafe { check(save_weights(self.handle, p.as_ptr(), c.as_ptr())) }
    }
    pub fn save(&self, path: &str, recipe: &str) -> Result<()> {
        ensure!(!self.decode, "cannot resume from an inference engine");
        let (p, r) = (CString::new(path)?, CString::new(recipe)?);
        unsafe { check(save_state(self.handle, p.as_ptr(), r.as_ptr())) }
    }
    pub fn loss(&mut self, x: &[i32], y: &[i32], scale: f32) -> Result<[f32; 2]> {
        self.objective(x, y, scale, y.contains(&-100))
    }
    pub fn objective(
        &mut self,
        x: &[i32],
        y: &[i32],
        scale: f32,
        dialogue: bool,
    ) -> Result<[f32; 2]> {
        ensure!(!self.decode && x.len() == (self.batch * self.time) as usize && x.len() == y.len());
        ensure!(
            x.iter().all(|&i| (0..VOCAB).contains(&i))
                && y.iter().all(|&i| i == -100 || (0..VOCAB).contains(&i))
                && y.iter().any(|&i| i >= 0),
            "invalid inputs or empty targets"
        );
        let ops = self.program.ops.borrow();
        let mut metrics = [0.; 2];
        let slots = if self.size.memory() {
            memory(x, self.time)
        } else {
            None
        };
        unsafe {
            check(execute(
                self.handle,
                ops.as_ptr(),
                ops.len(),
                x.as_ptr(),
                y.as_ptr(),
                slots.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                self.batch,
                self.time,
                -1,
                scale,
                y.contains(&-100),
                false,
                VOCAB,
                dialogue,
                if dialogue || self.size.dense() || scale == 0. {
                    0.
                } else {
                    0.01
                },
                ptr::null(),
                metrics.as_mut_ptr(),
            ))?;
        }
        ensure!(metrics.iter().all(|v| v.is_finite()), "nonfinite loss");
        Ok(metrics)
    }
    /// Evaluate one masked sum per candidate using the shared V1 weights.
    pub fn option_losses(
        &mut self,
        batch: i32,
        time: i32,
        x: &[i32],
        y: &[i32],
    ) -> Result<Vec<f32>> {
        self.answer_objective(batch, time, x, y, None)
    }
    #[cfg(feature = "v11")]
    pub fn dpo_gradient(
        &mut self,
        x: &[i32],
        y: &[i32],
        reference: &[f32],
        beta: f32,
    ) -> Result<[f32; 2]> {
        let batch = i32::try_from(reference.len())?;
        ensure!(batch > 0 && batch % 2 == 0);
        let time = i32::try_from(x.len() / reference.len())?;
        ensure!(
            beta.is_finite() && beta > 0. && reference.iter().all(|n| n.is_finite() && *n >= 0.)
        );
        let metrics = self.answer_objective(batch, time, x, y, Some((reference, beta)))?;
        Ok([metrics[0], metrics[1]])
    }
    fn answer_objective(
        &mut self,
        batch: i32,
        time: i32,
        x: &[i32],
        y: &[i32],
        dpo: Option<(&[f32], f32)>,
    ) -> Result<Vec<f32>> {
        ensure!(!self.decode && batch > 0 && (32..=512).contains(&time) && time % 32 == 0);
        ensure!(x.len() == batch as usize * time as usize && x.len() == y.len());
        ensure!(
            x.iter().all(|&id| (0..VOCAB).contains(&id))
                && y.iter().all(|&id| id == -100 || (0..VOCAB).contains(&id))
                && y.chunks_exact(time as usize)
                    .all(|row| row.iter().any(|&id| id >= 0)),
            "invalid answer inputs"
        );
        if self.batch != batch || self.time != time {
            let graph = Graph::default();
            Model::new(&graph, self.size, batch, time).build(false);
            ensure!(
                *graph.weights.borrow() == *self.program.weights.borrow(),
                "shape changed V1 weights"
            );
            self.program = graph;
            self.batch = batch;
            self.time = time;
        }
        let ops = self.program.ops.borrow();
        let mut sums = vec![0.; if dpo.is_some() { 2 } else { batch as usize }];
        let slots = if self.size.memory() {
            memory(x, time)
        } else {
            None
        };
        unsafe {
            check(execute(
                self.handle,
                ops.as_ptr(),
                ops.len(),
                x.as_ptr(),
                y.as_ptr(),
                slots.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                batch,
                time,
                -1,
                dpo.map_or(0., |(_, beta)| beta),
                true,
                dpo.is_none(),
                VOCAB,
                true,
                0.,
                dpo.map_or(ptr::null(), |(reference, _)| reference.as_ptr()),
                sums.as_mut_ptr(),
            ))?;
        }
        ensure!(
            sums.iter().all(|s| s.is_finite()) && (dpo.is_some() || sums.iter().all(|s| *s >= 0.)),
            "invalid answer loss"
        );
        Ok(sums)
    }
    pub fn update(&mut self, lr: f32) -> Result<[f32; 2]> {
        ensure!(!self.decode, "cannot update an inference engine");
        let mut stats = [0.; 2];
        unsafe {
            check(update(
                self.handle,
                lr,
                self.protect_embedding,
                stats.as_mut_ptr(),
            ))?;
        }
        self.step += 1;
        Ok(stats)
    }
    pub fn resize_decode(&mut self, time: i32) -> Result<()> {
        ensure!(self.decode && self.batch == 1 && (32..=512).contains(&time) && time % 32 == 0);
        if self.time != time || self.cached_past.is_some() {
            self.cached_past = None;
            unsafe { clear_prefix(self.handle) };
            let graph = Graph::default();
            Model::new(&graph, self.size, 1, time).build(true);
            ensure!(*graph.weights.borrow() == *self.program.weights.borrow());
            self.program = graph;
            self.time = time;
        }
        Ok(())
    }
    pub fn logits(&self, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefix_logits(ids, false)
    }
    pub fn prefix_logits(&self, ids: &[u32], dialogue: bool) -> Result<Vec<f32>> {
        ensure!(self.cached_past.is_none());
        self.forward(ids, dialogue, 0)
    }
    /// Start with an empty cache for every request. A partial chunk is recomputed
    /// until its last position is real. Only complete chunks change the state.
    pub fn cached_logits(&mut self, ids: &[u32], dialogue: bool, first: bool) -> Result<Vec<f32>> {
        ensure!(
            self.decode
                && self.size.isolated()
                && self.batch == 1
                && !ids.is_empty()
                && ids.len() <= 512
                && (dialogue || !ids.contains(&2))
        );
        if first {
            unsafe { clear_prefix(self.handle) };
            self.cached_past = None;
            let full = ids.len() / 32 * 32;
            if full > 0 {
                self.window(0, full)?;
                let logits = self.forward(&ids[..full], dialogue, 0)?;
                if full == ids.len() {
                    return Ok(logits);
                }
            }
        }
        let past = (ids.len() - 1) / 32 * 32;
        self.window(past, 32)?;
        self.forward(ids, dialogue, past)
    }
    fn window(&mut self, past: usize, time: usize) -> Result<()> {
        if self.cached_past != Some(past) || self.time != time as i32 {
            let graph = Graph::default();
            Model::streaming(&graph, self.size, time as i32, past as i32).build(true);
            ensure!(
                *graph.weights.borrow() == *self.program.weights.borrow(),
                "cache weights changed"
            );
            self.program = graph;
            self.cached_past = Some(past);
            self.time = time as i32;
        }
        Ok(())
    }
    fn forward(&self, all: &[u32], dialogue: bool, past: usize) -> Result<Vec<f32>> {
        let ids = &all[past..];
        ensure!(
            self.decode && self.batch == 1 && !ids.is_empty() && ids.len() <= self.time as usize
        );
        ensure!(ids.iter().all(|&id| id < VOCAB as u32));
        let mut padded = vec![1i32; self.time as usize];
        for (dst, &id) in padded.iter_mut().zip(ids) {
            *dst = id as i32;
        }
        let ops = self.program.ops.borrow();
        let mut out = vec![0.; VOCAB as usize];
        let slots = if self.size.memory() {
            if past == 0 {
                memory(&padded, self.time)
            } else {
                // Include the two preceding IDs for causal suffix lookups.
                let mut input = vec![all[past - 2] as i32, all[past - 1] as i32];
                input.extend_from_slice(&padded);
                memory(&input, self.time + 2).map(|v| v[16..].to_vec())
            }
        } else {
            None
        };
        unsafe {
            check(execute(
                self.handle,
                ops.as_ptr(),
                ops.len(),
                padded.as_ptr(),
                ptr::null(),
                slots.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
                1,
                self.time,
                ids.len() as i32 - 1,
                0.,
                false,
                false,
                VOCAB,
                dialogue,
                0.,
                ptr::null(),
                out.as_mut_ptr(),
            ))?;
        }
        ensure!(out.iter().all(|v| v.is_finite()), "nonfinite logits");
        Ok(out)
    }
}

#[cfg(all(test, feature = "v11"))]
mod tests {
    use super::*;
    #[test]
    fn chunk_cache_matches_reference() -> Result<()> {
        // Match main() even when a different test initialised MLX first.
        if std::env::var("MLX_ENABLE_TF32").as_deref() != Ok("0") {
            let status = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "engine::tests::chunk_cache_matches_reference",
                    "--nocapture",
                ])
                .env("MLX_ENABLE_TF32", "0")
                .status()?;
            ensure!(status.success());
            return Ok(());
        }
        let path = std::env::var("V11_TEST_CHECKPOINT").unwrap_or_default();
        let reference = Engine::new(Size::Isolated, 1, 512, 42, true, &path, "")?;
        let mut incremental = Engine::new(Size::Isolated, 1, 512, 42, true, &path, "")?;
        let mut worst = 0f32;
        let mut above = 0;
        let mut decisions = 0;
        for (start, end) in [
            (1, 5),
            (30, 35),
            (60, 66),
            (126, 133),
            (255, 258),
            (480, 512),
            (33, 36),
        ] {
            let mut ids: Vec<u32> = (0..end).map(|i| ((i + start) * 167) % 16000 + 5).collect();
            let dialogue = start == 60 || start == 33;
            if dialogue {
                ids[25] = 2;
            }
            for n in start..=end {
                let prefix = &ids[..n as usize];
                let a = reference.prefix_logits(prefix, dialogue)?;
                let b = incremental.cached_logits(prefix, dialogue, n == start)?;
                let argmax = |v: &Vec<f32>| {
                    v.iter()
                        .enumerate()
                        .max_by(|x, y| x.1.total_cmp(y.1))
                        .unwrap()
                        .0
                };
                assert_eq!(argmax(&a), argmax(&b), "token {n}");
                decisions += 1;
                for (&x, &y) in a.iter().zip(&b) {
                    let error = (x - y).abs();
                    worst = worst.max(error);
                    if error > 0.0001 + 0.0001 * x.abs() {
                        above += 1;
                    }
                }
            }
        }
        eprintln!("greedy matches {decisions}, largest absolute logit error {worst}, outside tolerance {above}");
        // Qualification is deliberately stricter than rendered-text equivalence.
        ensure!(
            above == 0,
            "cached backend did not meet the FP32 qualification limit"
        );
        Ok(())
    }
}
