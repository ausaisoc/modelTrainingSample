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
    fn parameter(s: Handle, name: *const c_char, shape: *const i32, init: f32) -> Error;
    fn ready(s: Handle) -> Error;
    fn close_model(s: Handle);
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
                check(parameter(handle, name.as_ptr(), axes.as_ptr(), *std))?;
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
        ensure!(!self.decode && x.len() == (self.batch * self.time) as usize && x.len() == y.len());
        ensure!(
            x.iter().all(|&i| (0..VOCAB).contains(&i))
                && y.iter().all(|&i| i == -100 || (0..VOCAB).contains(&i))
                && y.iter().any(|&i| i >= 0),
            "invalid inputs or empty targets"
        );
        let ops = self.program.ops.borrow();
        let mut metrics = [0.; 2];
        let slots = memory(x, self.time);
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
            Model::new(&graph, Size::Isolated, batch, time).build(false);
            ensure!(
                *graph.weights.borrow() == *self.program.weights.borrow(),
                "shape changed V1 weights"
            );
            self.program = graph;
            self.batch = batch;
            self.time = time;
        }
        let ops = self.program.ops.borrow();
        let mut sums = vec![0.; batch as usize];
        let slots = memory(x, time);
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
                0.,
                true,
                true,
                sums.as_mut_ptr(),
            ))?;
        }
        ensure!(
            sums.iter().all(|s| s.is_finite() && *s >= 0.),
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
    pub fn logits(&self, ids: &[u32]) -> Result<Vec<f32>> {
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
        let slots = memory(&padded, self.time);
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
                out.as_mut_ptr(),
            ))?;
        }
        ensure!(out.iter().all(|v| v.is_finite()), "nonfinite logits");
        Ok(out)
    }
}
