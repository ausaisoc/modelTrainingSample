//! One pass of reference-relative preference training on V1.1 Reader/Tutor pairs.
use crate::{
    bundle,
    engine::Engine,
    infer,
    instruct::{digest, prompt},
    model::{Size, CONTEXT},
    train,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    path::{Path, PathBuf},
};
use tokenizers::Tokenizer;

const B: usize = 8;
const BETA: f32 = 0.1;
const RATE: f32 = 1e-6;
const SEED: u64 = 42;
#[derive(clap::Args)]
pub struct Options {
    #[arg(long)]
    parent: PathBuf,
    #[arg(long)]
    pairs: PathBuf,
    #[arg(long)]
    run: PathBuf,
    #[arg(long)]
    resume: bool,
    #[arg(long)]
    stop_after: Option<usize>,
    #[arg(long)]
    check: bool,
}
struct Pair {
    prefix: Vec<u32>,
    chosen: Vec<u32>,
    rejected: Vec<u32>,
}

fn load(tok: &Tokenizer, data: &str) -> Result<(Vec<Pair>, Vec<Pair>)> {
    let (mut train, mut dev) = (vec![], vec![]);
    let mut groups = HashMap::new();
    let mut ids = HashSet::new();
    let mut prompts = HashSet::new();
    for line in data.lines() {
        let r: Value = serde_json::from_str(line)?;
        let field = |k: &str| -> Result<&str> {
            let v = r[k].as_str().context("missing pair field")?;
            ensure!(
                !v.trim().is_empty() && v.trim() == v,
                "empty or untrimmed {k}"
            );
            Ok(v)
        };
        let split = field("split")?;
        ensure!(
            matches!(split, "train" | "dev") && ids.insert(field("id")?.to_owned()),
            "invalid split or duplicate id"
        );
        let group = field("group")?;
        ensure!(
            groups
                .entry(group.to_owned())
                .or_insert_with(|| split.to_owned())
                == split,
            "group leakage"
        );
        let q = field("prompt")?;
        let prefix = prompt(tok, &json!({"messages":[{"role":"user","content":q}]}))?;
        ensure!(prompts.insert(prefix.clone()), "duplicate tokenized prompt");
        let answer = |key| -> Result<Vec<u32>> {
            let mut a = infer::encode(tok, field(key)?, false)?;
            a.push(2);
            ensure!(
                prefix.len() + a.len() <= CONTEXT as usize,
                "overlength pair"
            );
            Ok(a)
        };
        let chosen = answer("chosen")?;
        let rejected = answer("rejected")?;
        ensure!(chosen != rejected, "equivalent answers");
        let row = Pair {
            prefix,
            chosen,
            rejected,
        };
        if split == "train" {
            train.push(row)
        } else {
            dev.push(row)
        }
    }
    ensure!(!train.is_empty() && !dev.is_empty(), "both splits required");
    Ok((train, dev))
}

// Both halves receive the same prefix. Shift once, leaving padding and the entire
// prompt masked. The last predicted token of every response is EOS.
fn batch(rows: &[&Pair]) -> (Vec<i32>, Vec<i32>, i32) {
    let t = rows
        .iter()
        .map(|p| p.prefix.len() + p.chosen.len().max(p.rejected.len()) - 1)
        .max()
        .unwrap()
        .next_multiple_of(32);
    let mut x = vec![1; 2 * rows.len() * t];
    let mut y = vec![-100; x.len()];
    for (i, p) in rows.iter().enumerate() {
        for (j, a) in [&p.chosen, &p.rejected].iter().enumerate() {
            let start = (j * rows.len() + i) * t;
            for (k, &tok) in p.prefix.iter().chain(a.iter()).enumerate() {
                if k >= p.prefix.len() {
                    y[start + k - 1] = tok as i32;
                }
                if k + 1 < p.prefix.len() + a.len() {
                    x[start + k] = tok as i32;
                }
            }
        }
    }
    (x, y, t as i32)
}
fn evaluate(reference: &mut Engine, policy: &mut Engine, dev: &[Pair]) -> Result<Value> {
    let (mut loss, mut margin, mut wins, mut before, mut after) = (0., 0., 0, 0, 0);
    for part in dev.chunks(B) {
        let n = part.len();
        let (x, y, t) = batch(&part.iter().collect::<Vec<_>>());
        let r = reference.option_losses(2 * n as i32, t, &x, &y)?;
        let p = policy.option_losses(2 * n as i32, t, &x, &y)?;
        for i in 0..n {
            let m = BETA as f64 * ((r[i] - p[i]) as f64 - (r[n + i] - p[n + i]) as f64);
            loss += (-m).max(0.) + (-m.abs()).exp().ln_1p();
            margin += m;
            wins += usize::from(m > 0.);
            before += usize::from(r[i] < r[n + i]);
            after += usize::from(p[i] < p[n + i]);
        }
    }
    let n = dev.len() as f64;
    Ok(
        json!({"pairs":dev.len(),"loss":loss/n,"mean_margin":margin/n,"positive_margins":wins,
        "reference_prefers_chosen":before,"policy_prefers_chosen":after}),
    )
}
fn path(p: &Path) -> Result<&str> {
    p.to_str().context("invalid path")
}
pub fn run(o: Options) -> Result<()> {
    let config = bundle::checkpoint_config(&o.parent)?;
    let header = bundle::metadata(File::open(&o.parent)?)?;
    let parent: Value = serde_json::from_str(header["recipe"].as_str().context("recipe")?)?;
    let tokenizer = Path::new(infer::DEFAULT_TOKENIZER);
    ensure!(
        config.chat
            && config.size == Size::Isolated
            && parent["steps"] == config.step
            && parent.get("method").is_none(),
        "expected completed supervised parent"
    );
    ensure!(
        digest(&tokenizer.join("tokenizer.json"))? == config.tokenizer_sha256,
        "tokenizer mismatch"
    );
    let (rows, dev) = load(
        &infer::tokenizer(tokenizer)?,
        &fs::read_to_string(&o.pairs)?,
    )?;
    let total = rows.len().div_ceil(B);
    let recipe =
        json!({"version":1,"method":"dpo","size":"Isolated","base_sha256":digest(&o.parent)?,
        "chat":{"format":"v11","stage":"dpo","tokenizer":config.tokenizer_sha256},
        "pairs_sha256":digest(&o.pairs)?,"train_pairs":rows.len(),"dev_pairs":dev.len(),
        "steps":total,"batch":B,"beta":BETA,"peak_lr":RATE,"seed":SEED,"epochs":1})
        .to_string();
    println!("{recipe}");
    if o.check {
        return Ok(());
    }
    fs::create_dir_all(&o.run)?;
    let lock = File::create(o.run.join("train.lock"))?;
    lock.try_lock()?;
    let dest = o.run.join("chat.safetensors");
    ensure!(
        dest.exists() == o.resume
            && (!o.resume || dest.canonicalize()? != o.parent.canonicalize()?),
        "choose a separate DPO run or resume it"
    );
    let open = |file: &Path, expected: &str| {
        Engine::new(
            config.size,
            2 * B as i32,
            64,
            SEED,
            false,
            path(file)?,
            expected,
        )
    };
    let mut reference = open(&o.parent, "")?;
    let mut policy = if o.resume {
        open(&dest, &recipe)?
    } else {
        open(&o.parent, "")?
    };
    let end = o.stop_after.unwrap_or(total);
    ensure!(end > 0 && end <= total && policy.step <= end);
    let order = train::shuffled(rows.len(), SEED);
    for (i, indices) in order.chunks(B).enumerate().take(end).skip(policy.step) {
        let chunk: Vec<_> = indices.iter().map(|&j| &rows[j]).collect();
        let (x, y, t) = batch(&chunk);
        let r = reference.option_losses(2 * chunk.len() as i32, t, &x, &y)?;
        let [loss, margin] = policy.dpo_gradient(&x, &y, &r, BETA)?;
        if i == 0 {
            ensure!(
                (loss - std::f32::consts::LN_2).abs() < 1e-5 && margin.abs() < 1e-5,
                "policy/reference mismatch"
            )
        }
        let step = i + 1;
        let stats = policy.update(train::lr(step, total) * (RATE / 3e-4))?;
        if step == 1 || step % 10 == 0 || step == end {
            println!(
                "DPO {step}/{total} loss={loss:.6} margin={margin:.6} grad={:.5}",
                stats[0]
            );
        }
        if step % 50 == 0 || step == end {
            let tmp = o.run.join("chat.tmp.safetensors");
            policy.save(path(&tmp)?, &recipe)?;
            File::open(&tmp)?.sync_all()?;
            fs::rename(tmp, &dest)?;
        }
    }
    if end == total {
        drop(policy);
        let mut saved = open(&dest, &recipe)?;
        ensure!(saved.step == total);
        let metrics = evaluate(&mut reference, &mut saved, &dev)?;
        let report = json!({"recipe":serde_json::from_str::<Value>(&recipe)?,"sha256":digest(&dest)?,"dev":metrics});
        println!("{metrics}");
        let tmp = o.run.join("dpo.tmp");
        fs::write(&tmp, serde_json::to_vec_pretty(&report)?)?;
        fs::rename(tmp, o.run.join("dpo.json"))?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masks_and_alignment() {
        let p = Pair {
            prefix: vec![7, 8, 9],
            chosen: vec![12, 2],
            rejected: vec![11, 10, 2],
        };
        let (x, y, t) = batch(&[&p]);
        assert_eq!(t, 32);
        assert_eq!(&x[..5], &[7, 8, 9, 12, 1]);
        assert_eq!(&y[..5], &[-100, -100, 12, 2, -100]);
        assert_eq!(&x[32..38], &[7, 8, 9, 11, 10, 1]);
        assert_eq!(&y[32..38], &[-100, -100, 11, 10, 2, -100]);
        assert_eq!(y.iter().filter(|&&n| n >= 0).count(), 5);
    }

    #[test]
    fn native_margin_loss_and_update_direction() -> Result<()> {
        let mut model = Engine::new(Size::Isolated, 2, 32, SEED, false, "", "")?;
        let p = Pair {
            prefix: vec![6, 7, 8],
            chosen: vec![10, 2],
            rejected: vec![11, 12, 2],
        };
        let (x, y, t) = batch(&[&p]);
        let before = model.option_losses(2, t, &x, &y)?;
        let mut reference = before.clone();
        reference[0] += 4.;
        let [loss, margin] = model.dpo_gradient(&x, &y, &reference, BETA)?;
        assert!((margin - 0.4).abs() < 1e-5);
        assert!((loss - (-0.4f32).exp().ln_1p()).abs() < 1e-5);
        assert!(model.update(RATE)?[0] > 0.);
        let after = model.option_losses(2, t, &x, &y)?;
        assert!(after[1] - after[0] > before[1] - before[0]);
        Ok(())
    }
}
