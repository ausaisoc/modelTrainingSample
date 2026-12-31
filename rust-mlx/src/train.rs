use crate::{
    engine::Engine,
    model::{Size, CONTEXT, VOCAB},
};
use anyhow::{ensure, Result};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

const LENGTH: usize = CONTEXT as usize;
const WINDOWS: usize = 8;
pub const TOKENIZER: &str = "3eaf8786d0e3de7a3f6f1cab4e431f97e3f48500c706110f17c2c55a0bb6a0ce";
pub const TEXT_ROOT: &str = if cfg!(feature = "v11") {
    "data/processed/v11/english"
} else {
    "data/processed/english_expanded"
};
pub const CHAT_ROOT: &str = if cfg!(feature = "v11") {
    "data/processed/v11/instruct"
} else {
    "data/processed/instruct_expanded"
};

pub fn verify_metadata(meta: &Value) -> Result<()> {
    if cfg!(feature = "v11") {
        let path = Path::new(crate::infer::DEFAULT_TOKENIZER).join("tokenizer.json");
        ensure!(
            meta["format"] == "v11" && meta["tokenizer"] == crate::instruct::digest(&path)?,
            "expected V1.1 data with its own tokenizer"
        );
    } else {
        ensure!(meta["tokenizer"] == TOKENIZER, "unexpected tokenizer");
    }
    Ok(())
}

#[derive(clap::Args)]
pub struct Options {
    #[arg(long, value_enum)]
    pub size: Size,
    #[arg(long, default_value = TEXT_ROOT)]
    data: PathBuf,
    #[arg(long)]
    run: PathBuf,
    #[arg(long, default_value_t = 8)]
    batch: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 500)]
    interval: usize,
    /// Absolute step to stop at without shortening the schedule.
    #[arg(long)]
    stop_after: Option<usize>,
    #[arg(long)]
    resume: bool,
    /// Start a new continuation with fresh Adam state, or resume its own checkpoint.
    #[arg(long, requires = "parent_sha256")]
    parent: Option<PathBuf>,
    #[arg(long, requires = "parent")]
    parent_sha256: Option<String>,
    #[arg(long, default_value_t = 0.00001, requires = "parent")]
    continuation_lr: f64,
}
pub fn read(path: &Path, split: &str, meta: &Value) -> Result<Vec<u16>> {
    let data = fs::read(path.join(format!("{split}.bin")))?;
    ensure!(
        data.len() % 2 == 0 && format!("{:x}", Sha256::digest(&data)) == meta[split]["sha256"],
        "corrupt {split} data"
    );
    let ids: Vec<_> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .collect();
    ensure!(
        ids.len() > LENGTH && ids.iter().all(|x| i32::from(*x) < VOCAB),
        "invalid {split} stream"
    );
    if cfg!(feature = "v11") {
        ensure!(
            ids.iter().all(|&n| n == 2 || n >= 5),
            "unexpected reserved token"
        );
    }
    Ok(ids)
}
pub fn batch(ids: &[u16], indices: &[usize]) -> (Vec<i32>, Vec<i32>) {
    let mut x = Vec::with_capacity(indices.len() * LENGTH);
    let mut y = Vec::with_capacity(indices.len() * LENGTH);
    for &i in indices {
        let j = i * LENGTH;
        x.extend(ids[j..j + LENGTH].iter().copied().map(i32::from));
        y.extend(ids[j + 1..=j + LENGTH].iter().copied().map(i32::from));
    }
    (x, y)
}
pub fn lr(step: usize, total: usize) -> f32 {
    let warmup = (total / 10).clamp(1, 100);
    if step <= warmup {
        return 3e-4 * step as f32 / warmup as f32;
    }
    let phase = (step - warmup) as f64 / (total - warmup) as f64;
    (3e-4 * (0.55 + 0.45 * (std::f64::consts::PI * phase).cos())) as f32
}
pub fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut indices: Vec<_> = (0..n).collect();
    indices.shuffle(&mut StdRng::seed_from_u64(seed));
    indices
}
pub fn evaluate(model: &mut Engine, data: &[u16], b: usize) -> Result<f32> {
    // Match the sixteen fixed PyTorch validation windows at default batch 2.
    let n = (data.len() - 1) / LENGTH;
    let positions: Vec<_> = (0..16).map(|i| i * (n - 1) / 15).collect();
    let mut ce = 0.;
    for ix in positions.chunks(b) {
        let (x, y) = batch(data, ix);
        ce += model.loss(&x, &y, 0.)?[0] * b as f32 / 16.;
    }
    Ok(ce)
}
fn continuation_lr(step: usize, total: usize, peak: f64) -> f32 {
    let warm = total.div_ceil(20);
    let factor = if step <= warm {
        step as f64 / warm as f64
    } else {
        let phase = (step - warm) as f64 / (total - warm) as f64;
        0.55 + 0.45 * (std::f64::consts::PI * phase).cos()
    };
    (peak * factor) as f32
}

pub fn run(o: Options) -> Result<()> {
    let b = o.batch;
    ensure!(
        b > 0 && WINDOWS.is_multiple_of(b) && o.interval > 0,
        "batch must divide 8 and interval must be positive"
    );
    fs::create_dir_all(&o.run)?;
    let lock = File::create(o.run.join("train.lock"))?;
    lock.try_lock()?;
    let path = o.run.join("latest.safetensors");
    ensure!(
        path.exists() == o.resume,
        "Use --resume with an existing checkpoint or choose a new run"
    );
    let meta: Value = serde_json::from_slice(&fs::read(o.data.join("metadata.json"))?)?;
    verify_metadata(&meta)?;
    let ids = read(&o.data, "train", &meta)?;
    let val = read(&o.data, "val", &meta)?;
    let n = (ids.len() - 1) / LENGTH;
    ensure!(n >= WINDOWS);
    let total = n.div_ceil(WINDOWS);
    let mut recipe = json!({"version":1,"model":format!("{:?}",o.size),"seed":o.seed,"windows":WINDOWS,
        "batch":b,"length":LENGTH,"steps":total,"data":meta,"precision":"fp32","peak_lr":0.0003,"balance":0.01});
    let mut source = "";
    if let Some(parent) = &o.parent {
        ensure!(cfg!(feature = "v11") && o.size.isolated() && total >= 2);
        ensure!(
            o.continuation_lr.is_finite() && o.continuation_lr > 0. && o.continuation_lr <= 0.00002
        );
        let sha = crate::instruct::digest(parent)?;
        ensure!(
            Some(&sha) == o.parent_sha256.as_ref(),
            "parent checksum mismatch"
        );
        let base = crate::bundle::checkpoint_config(parent)?;
        let header = crate::bundle::metadata(File::open(parent)?)?;
        let original: Value = serde_json::from_str(header["recipe"].as_str().unwrap())?;
        ensure!(
            !base.chat
                && base.size == o.size
                && base.tokenizer_sha256 == meta["tokenizer"]
                && original["steps"] == base.step,
            "expected complete matching base"
        );
        ensure!(
            ids.len() == total * WINDOWS * LENGTH + 1
                && meta["steps"] == total
                && meta["stage"].is_string(),
            "incomplete continuation stream"
        );
        recipe["parent_sha256"] = json!(sha);
        recipe["peak_lr"] = json!(o.continuation_lr);
        recipe["schedule"] = json!("ordered-cosine-5pct-v1");
        source = parent
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("parent path"))?;
    } else {
        ensure!(meta.get("stage").is_none(), "continuation requires parent");
    }
    let recipe = recipe.to_string();
    let mut model = Engine::new(
        o.size,
        b as i32,
        CONTEXT,
        o.seed,
        false,
        if o.resume {
            path.to_str().unwrap()
        } else {
            source
        },
        if o.resume { &recipe } else { "" },
    )?;
    let start = model.step;
    ensure!(o.resume || start == 0);
    let end = o.stop_after.unwrap_or(total).min(total);
    ensure!(start <= end && end > 0);
    let mut order = if o.parent.is_some() {
        (0..n).collect()
    } else {
        shuffled(n, o.seed)
    };
    // A full step may need a few windows from the next shuffle.
    if !n.is_multiple_of(WINDOWS) {
        order.extend_from_slice(&shuffled(n, o.seed.wrapping_add(1))[..WINDOWS - n % WINDOWS]);
    }
    println!("MLX Metal FP32 {:?} from {start} to {end} of {total} | {b} x {} x {LENGTH} | train={} validation={}",o.size,WINDOWS/b,ids.len(),val.len());
    if start == end {
        return Ok(());
    }
    let mut log = File::create(o.run.join(format!("metrics-from-{start}.csv")))?;
    writeln!(
        log,
        "step,train_ce,balance,grad_norm,lr,tokens_per_sec,peak_gib,validation_ce"
    )?;
    let mut timer = Instant::now();
    let mut previous = start;
    for i in start..end {
        let mut ce = 0.;
        let mut aux = 0.;
        let scale = b as f32 / WINDOWS as f32;
        for ix in order[i * WINDOWS..(i + 1) * WINDOWS].chunks(b) {
            let (x, y) = batch(&ids, ix);
            let [a, z] = model.loss(&x, &y, scale)?;
            ce += a * scale;
            aux += z * scale;
        }
        let step = i + 1;
        let rate = if o.parent.is_some() {
            continuation_lr(step, total, o.continuation_lr)
        } else {
            lr(step, total)
        };
        let [norm, peak] = model.update(rate)?;
        let save = step == end || step == 10 || step % o.interval == 0;
        if step == start + 1 || step % 10 == 0 || save {
            let elapsed = timer.elapsed().as_secs_f64();
            let throughput = ((step - previous) * WINDOWS * LENGTH) as f64 / elapsed;
            let eta = (total - step) as f64 * elapsed / (step - previous) as f64 / 3600.;
            println!("step {step}/{total} ce={ce:.5} balance={aux:.4} grad={norm:.4} lr={rate:.7} tok/s={throughput:.0} peak={peak:.2}GiB ETA={eta:.2}h");
            let mut metric = String::new();
            if save {
                let valid = evaluate(&mut model, &val, b)?;
                let tmp = o.run.join("writing.safetensors");
                model.save(tmp.to_str().unwrap(), &recipe)?;
                File::open(&tmp)?.sync_all()?;
                fs::rename(&tmp, &path)?;
                metric = valid.to_string();
                println!(
                    "saved step {step} validation_ce={valid:.6} perplexity={:.2}",
                    valid.exp()
                );
            }
            writeln!(
                log,
                "{step},{ce},{aux},{norm},{rate},{throughput},{peak},{metric}"
            )?;
            previous = step;
            timer = Instant::now();
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn child_schedule() {
        assert!((continuation_lr(42, 832, 1e-5) - 1e-5).abs() < 1e-10);
        assert!((continuation_lr(832, 832, 1e-5) - 1e-6).abs() < 1e-10);
    }
    #[test]
    fn windows_and_resume() {
        let data: Vec<u16> = (0..1025).collect();
        let (x, y) = batch(&data, &[1, 0]);
        assert_eq!((x[0], y[511], x[512], y[1023]), (512, 1024, 0, 512));
        let order = shuffled(1234, 42);
        assert_eq!(order[80..], shuffled(1234, 42)[80..]);
        assert!((lr(100, 84756) - 3e-4).abs() < 1e-8);
        assert!((lr(84756, 84756) - 3e-5).abs() < 1e-8);
    }
}
