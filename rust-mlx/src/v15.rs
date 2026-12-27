//! Fixed token budget, independent of worker count and context length.
use crate::{
    engine::Engine,
    instruct::digest,
    model::{Size, CONTEXT},
    train::{self, Options, TOKENIZER},
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Write,
    os::unix::fs::MetadataExt,
    path::Path,
    time::Instant,
};

const SIZE: Size = Size::V15;
const LONG: usize = 1024;
const SHORT: usize = CONTEXT as usize;

#[derive(clap::ValueEnum, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Backend {
    #[default]
    Local,
    Jaccl,
    Ring,
}

#[derive(clap::Args, PartialEq, Eq, Default)]
pub struct Settings {
    /// V1.5 workers. Distributed backends require an MLX launcher.
    #[arg(long, value_enum, default_value = "local")]
    backend: Backend,
    /// V1.5 target count, in multiples of 1024 (default 2 billion).
    #[arg(long)]
    tokens: Option<usize>,
    /// V1.5 targets per global AdamW update (default 16384).
    #[arg(long)]
    global_tokens: Option<usize>,
    /// Use FP32 projections and experts for comparison.
    #[arg(long)]
    fp32: bool,
    /// Store layer activations instead of recomputing them on the backward pass.
    #[arg(long)]
    no_recompute: bool,
}

struct Plan {
    tokens: usize,
    global: usize,
    batch: usize,
    steps: usize,
    switch: usize,
}
impl Plan {
    fn new(tokens: usize, global: usize, batch: usize) -> Result<Self> {
        ensure!(
            tokens > 0 && tokens <= 2_000_000_000 && tokens.is_multiple_of(LONG),
            "tokens must be a positive multiple of 1024 up to 2B"
        );
        ensure!(
            (LONG..=1_048_576).contains(&global) && global.is_multiple_of(LONG),
            "global tokens must be a multiple of 1024 up to 1M"
        );
        ensure!((1..=64).contains(&batch), "batch must be in 1..=64");
        let steps = tokens.div_ceil(global);
        let switch = (tokens * 3)
            .div_ceil(4 * global)
            .min(steps.saturating_sub(1))
            .max(1);
        Ok(Self {
            tokens,
            global,
            batch,
            steps,
            switch,
        })
    }
    fn consumed(&self, step: usize) -> usize {
        (step * self.global).min(self.tokens)
    }
    // Shuffle 1024-token units once. Both halves stay together at short context.
    fn windows(&self, order: &[usize], step: usize) -> (usize, Vec<usize>) {
        let length = if step < self.switch { SHORT } else { LONG };
        let units = &order[self.consumed(step) / LONG..self.consumed(step + 1) / LONG];
        let ratio = LONG / length;
        let windows = units
            .iter()
            .flat_map(|u| u * ratio..(u + 1) * ratio)
            .collect();
        (length, windows)
    }
}

fn save_benchmark(checkpoint: &Path, step: usize, ce: f32) -> Result<()> {
    ensure!(step > 0 && ce.is_finite() && ce > 0.0, "invalid evaluation");
    let tmp = checkpoint.with_file_name("benchmarks.json.tmp");
    let score = json!({"step": step, "validation_ce": ce});
    fs::write(&tmp, serde_json::to_vec(&score)?)?;
    fs::rename(tmp, checkpoint.with_file_name("benchmarks.json"))?;
    Ok(())
}

fn save(model: &Engine, path: &Path, recipe: &str) -> Result<()> {
    let tmp = path.with_file_name("writing.safetensors");
    model.save(tmp.to_str().context("invalid checkpoint path")?, recipe)?;
    File::open(&tmp)?.sync_all()?;
    fs::rename(tmp, path)?;
    Ok(())
}

pub fn run(o: Options) -> Result<()> {
    let flags = &o.v15;
    let plan = Plan::new(
        flags.tokens.unwrap_or(2_000_000_000),
        flags.global_tokens.unwrap_or(16_384),
        o.batch.unwrap_or(4),
    )?;
    ensure!(o.interval > 0, "interval must be positive");
    let data = o
        .data
        .unwrap_or_else(|| "data/processed/english_v15".into());
    let meta: Value = serde_json::from_reader(File::open(data.join("metadata.json"))?)?;
    ensure!(meta["tokenizer"] == TOKENIZER, "unexpected tokenizer");
    let train = train::read(&data, "train", &meta)?;
    ensure!(
        train.len() > plan.tokens,
        "insufficient training data for {} targets",
        plan.tokens
    );
    let val = train::read(&data, "val", &meta)?;
    let order = train::shuffled((train.len() - 1) / LONG, o.seed);
    let recipe = json!({
        "version": 1, "model": "V15", "length": LONG, "initial_length": SHORT,
        "short_steps": plan.switch, "tokens": plan.tokens, "global_tokens": plan.global,
        "batch": plan.batch, "steps": plan.steps, "seed": o.seed, "data": meta,
        "precision": if flags.fp32 {"fp32"} else {"bf16"}, "recompute": !flags.no_recompute,
        "peak_lr": 0.0003, "balance": 0.01, "sampler": "shuffle-1024-v1"
    })
    .to_string();
    let path = o.run.join("latest.safetensors");
    ensure!(
        path.exists() == o.resume,
        "Use --resume with an existing checkpoint or choose a new run"
    );
    let opened = if o.resume {
        Some(File::open(&path)?)
    } else {
        None
    };
    let source = if o.resume {
        path.to_str().context("invalid checkpoint path")?
    } else {
        ""
    };
    let mut model = Engine::new(
        SIZE,
        plan.batch as i32,
        CONTEXT,
        o.seed,
        false,
        source,
        &recipe,
    )?;
    let backend = match flags.backend {
        Backend::Local => "",
        Backend::Jaccl => "jaccl",
        Backend::Ring => "ring",
    };
    let (rank, world) = model.configure(!flags.fp32, !flags.no_recompute, backend)?;
    let start = model.step;
    let end = o.stop_after.unwrap_or(plan.steps).min(plan.steps);
    ensure!(start <= end && end > 0, "invalid stopping step");
    let leader = rank == 0;
    let _lock = if leader {
        fs::create_dir_all(&o.run)?;
        let lock = File::create(o.run.join("train.lock"))?;
        lock.try_lock()?;
        ensure!(path.exists() == o.resume, "checkpoint changed before lock");
        Some(lock)
    } else {
        None
    };
    if let Some(file) = opened {
        ensure!(
            file.metadata()?.ino() == fs::metadata(&path)?.ino(),
            "checkpoint changed while loading, retry"
        );
    }
    let mut signature = Sha256::new();
    signature.update(&recipe);
    signature.update(format!("/{start}/{end}/{}", o.interval));
    if world > 1 && o.resume {
        signature.update(digest(&path)?);
    }
    model.agree(signature.finalize().into())?;
    if world > 1 && !o.resume {
        model.broadcast_initial()?;
    }
    println!("V1.5 worker {rank}/{world} {:?} steps {start}..{end}/{} | {} targets per update | batch {} | 1024 after step {} | bf16={} recompute={}", flags.backend,plan.steps,plan.global,plan.batch,plan.switch,!flags.fp32,!flags.no_recompute);
    if start == end {
        return Ok(());
    }
    let mut log = if leader {
        let mut file = File::create(o.run.join(format!("metrics-from-{start}.csv")))?;
        writeln!(file,"step,tokens,context,workers,train_ce,balance,grad_norm,lr,tokens_per_sec,peak_gib,validation_ce")?;
        Some(file)
    } else {
        None
    };
    let mut timer = Instant::now();
    let mut previous = start;
    for index in start..end {
        let (length, windows) = plan.windows(&order, index);
        let mut metrics = [0.; 2];
        // Assign whole microbatches to keep the routing loss independent of
        // topology. A worker can have no work on a short final update.
        for ix in windows.chunks(plan.batch).skip(rank).step_by(world) {
            let scale = (ix.len() * world) as f32 / windows.len() as f32;
            let (x, y) = train::batch_at(&train, ix, length);
            model.reshape(SIZE, ix.len() as i32, length as i32)?;
            let [ce, aux] = model.loss(&x, &y, scale)?;
            metrics[0] += ce * scale;
            metrics[1] += aux * scale;
        }
        let step = index + 1;
        let rate = train::lr(step, plan.steps);
        let [norm, peak] = model.update(rate)?;
        let saving = step == 1 || step == end || step.is_multiple_of(o.interval);
        if step == start + 1
            || step.is_multiple_of(10)
            || saving
            || step == plan.switch
            || index == plan.switch
        {
            let [ce, aux] = model.mean_metrics(metrics)?;
            let elapsed = timer.elapsed().as_secs_f64();
            let tokens = plan.consumed(step);
            let speed = (tokens - plan.consumed(previous)) as f64 / elapsed;
            if let Some(file) = &mut log {
                println!("step {step}/{} targets={tokens} context={length} ce={ce:.5} balance={aux:.4} grad={norm:.4} lr={rate:.7} tok/s={speed:.0} peak={peak:.2}GiB",plan.steps);
                let mut metric = String::new();
                if saving {
                    // Fixed validation windows allow comparison across the switch.
                    let b = match plan.batch {
                        1 => 1,
                        2 | 3 => 2,
                        _ => 4,
                    };
                    model.reshape(SIZE, b as i32, CONTEXT)?;
                    let valid = train::evaluate(&mut model, &val, b)?;
                    save(&model, &path, &recipe)?;
                    save_benchmark(&path, step, valid)?;
                    metric = valid.to_string();
                    println!("saved step {step} validation_ce={valid:.6}");
                }
                writeln!(file,"{step},{tokens},{length},{world},{ce},{aux},{norm},{rate},{speed},{peak},{metric}")?;
            }
            if saving {
                model.agree(Sha256::digest(step.to_le_bytes()).into())?;
            }
            timer = Instant::now();
            previous = step;
        }
    }
    Ok(())
}

#[derive(clap::Args)]
pub struct Probe {
    #[arg(long, default_value_t = 4)]
    batch: usize,
    #[arg(long, default_value_t = 512)]
    length: usize,
    #[arg(long, default_value_t = 3)]
    steps: usize,
    #[arg(long)]
    fp32: bool,
    #[arg(long)]
    no_recompute: bool,
}

/// Measure Metal on synthetic packed documents without opening a run directory.
pub fn probe(o: Probe) -> Result<()> {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    ensure!((1..=64).contains(&o.batch) && [SHORT, LONG].contains(&o.length) && o.steps > 0);
    let mut engine = Engine::new(SIZE, o.batch as i32, o.length as i32, 42, false, "", "")?;
    engine.configure(!o.fp32, !o.no_recompute, "")?;
    let mut rng = StdRng::seed_from_u64(42);
    let n = o.batch * o.length;
    let mut seconds = 0.;
    for i in 0..=o.steps {
        let ids: Vec<i32> = (0..=n)
            .map(|j| {
                if j % 193 == 0 {
                    2
                } else {
                    rng.gen_range(4..crate::model::VOCAB)
                }
            })
            .collect();
        let before = Instant::now();
        let [ce, aux] = engine.loss(&ids[..n], &ids[1..], 1.)?;
        let [norm, peak] = engine.update(1e-5)?;
        let elapsed = before.elapsed().as_secs_f64();
        if i > 0 {
            seconds += elapsed;
        }
        println!("probe step={i} ce={ce:.6} balance={aux:.6} grad={norm:.6} peak={peak:.2}GiB seconds={elapsed:.3}");
    }
    println!(
        "synthetic batch={} length={} bf16={} recompute={} steps={} tok/s={:.1} (warm-up excluded)",
        o.batch,
        o.length,
        !o.fp32,
        !o.no_recompute,
        o.steps,
        n as f64 * o.steps as f64 / seconds
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reports_only_saved_validation_metrics() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("v15-summary-{}", std::process::id()));
        fs::create_dir(&dir)?;
        let path = dir.join("latest.safetensors");
        save_benchmark(&path, 100, 4.5)?;
        ensure!(save_benchmark(&path, 101, f32::NAN).is_err());
        let report = dir.join("benchmarks.json");
        let data: Value = serde_json::from_slice(&fs::read(&report)?)?;
        assert_eq!(data, json!({"step": 100, "validation_ce": 4.5}));
        fs::remove_file(report)?;
        fs::remove_dir(dir)?;
        Ok(())
    }

    #[test]
    fn production_budget_and_partial_update() {
        let plan = Plan::new(2_000_000_000, 16384, 4).unwrap();
        assert_eq!((plan.steps, plan.switch), (122071, 91553));
        assert_eq!(plan.consumed(plan.steps), 2_000_000_000);
        assert_eq!(plan.tokens - plan.consumed(plan.steps - 1), 5120);
        assert!(Plan::new(1023, 1024, 4).is_err());
        assert!(Plan::new(1024, 0, 4).is_err());
    }
    #[test]
    fn switch_resume_and_unequal_workers() {
        let plan = Plan::new(29 * LONG, 4 * LONG, 3).unwrap();
        let order = train::shuffled(29, 42);
        let mut positions = vec![];
        for i in 0..plan.steps {
            let (t, windows) = plan.windows(&order, i);
            let world = if i < 3 { 4 } else { 1 };
            let mut weight = 0.;
            for rank in 0..world {
                for ix in windows.chunks(plan.batch).skip(rank).step_by(world) {
                    weight += (ix.len() * world) as f64 / windows.len() as f64;
                    for w in ix {
                        positions.extend(w * t..(w + 1) * t);
                    }
                }
            }
            assert!((weight / world as f64 - 1.).abs() < 1e-8);
        }
        positions.sort_unstable();
        assert_eq!(positions, (0..plan.tokens).collect::<Vec<_>>());
        assert_eq!(plan.windows(&order, plan.switch).0, LONG);
        assert_eq!(plan.windows(&order, plan.switch - 1).0, SHORT);
    }
}
