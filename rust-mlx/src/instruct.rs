//! Reader/Tutor supervision and comparable held-out scoring for both model sizes.
use crate::{
    engine::Engine,
    infer::{encode, tokenizer},
    model::{Size, CONTEXT},
    train,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};
use tokenizers::Tokenizer;

const B: usize = 8;
const T: usize = CONTEXT as usize;
#[derive(clap::Args)]
pub struct Tune {
    #[arg(long, value_enum)]
    size: Size,
    #[arg(long)]
    base: PathBuf,
    #[arg(long)]
    run: PathBuf,
    #[arg(long)]
    resume: bool,
    #[arg(long)]
    stop_after: Option<usize>,
}
#[derive(clap::Args)]
pub struct Score {
    #[arg(long, value_enum)]
    size: Size,
    #[arg(long)]
    checkpoint: PathBuf,
    /// Number of held-out conversations. Omit for the full validation set.
    #[arg(long)]
    limit: Option<usize>,
}
struct Example {
    ids: Vec<i32>,
    labels: Vec<i32>,
    targets: usize,
}
fn example(tok: &Tokenizer, r: &Value) -> Result<Example> {
    let mut ids = vec![];
    let mut labels = vec![];
    let messages = r["messages"].as_array().context("missing turns")?;
    ensure!(!messages.is_empty() && messages.len().is_multiple_of(2));
    for (i, m) in messages.iter().enumerate() {
        let answer = i % 2 == 1;
        ensure!(m["role"] == if answer { "assistant" } else { "user" });
        let role = if answer { "Tutor: " } else { "Reader: " };
        ids.extend(encode(tok, role, false)?.into_iter().map(|n| n as i32));
        labels.resize(ids.len(), -100);
        let content = m["content"].as_str().context("missing content")?;
        let mut part = encode(tok, content, false)?;
        if answer {
            part.push(2);
        } else {
            part.extend(encode(tok, "\n", false)?);
        }
        for n in part {
            ids.push(n as i32);
            labels.push(if answer { n as i32 } else { -100 });
        }
    }
    let targets = labels.iter().filter(|&&x| x >= 0).count();
    ensure!(
        ids.len() <= T && ids.len() == r["tokens"] && targets == r["target_tokens"] && targets > 0,
        "tokenization or mask mismatch on {}",
        r["id"]
    );
    Ok(Example {
        ids,
        labels,
        targets,
    })
}
fn batch(rows: &[&Example]) -> (Vec<i32>, Vec<i32>, usize) {
    let mut x = vec![1; B * T];
    let mut y = vec![-100; B * T];
    let mut targets = 0;
    for (i, row) in rows.iter().enumerate() {
        let n = row.ids.len() - 1;
        x[i * T..i * T + n].copy_from_slice(&row.ids[..n]);
        y[i * T..i * T + n].copy_from_slice(&row.labels[1..]);
        targets += row.targets;
    }
    (x, y, targets)
}
fn metadata(path: &Path) -> Result<Value> {
    let meta: Value = serde_json::from_slice(&fs::read(path.join("metadata.json"))?)?;
    ensure!(meta["tokenizer"] == train::TOKENIZER);
    Ok(meta)
}
fn chats(split: &str, limit: Option<usize>) -> Result<(Vec<Example>, Value)> {
    let root = Path::new("data/processed/instruct_expanded");
    let meta = metadata(root)?;
    let tok = tokenizer(Path::new(
        "experiments/london-1800-1875/v0.5/v0.5/tokenizer_london",
    ))?;
    let path = root.join(format!("{split}.jsonl"));
    let sig = digest(&path)?;
    ensure!(sig == meta[split]["sha256"], "wrong instruction data");
    let mut rows = vec![];
    for line in BufReader::new(File::open(path)?)
        .lines()
        .take(limit.unwrap_or(usize::MAX))
    {
        rows.push(example(&tok, &serde_json::from_str(&line?)?)?);
    }
    ensure!(!rows.is_empty());
    if limit.is_none() {
        ensure!(rows.len() == meta[split]["examples"]);
        ensure!(rows.iter().map(|r| r.targets).sum::<usize>() == meta[split]["target_tokens"]);
    }
    Ok((rows, meta))
}
fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}
pub fn score(o: Score) -> Result<()> {
    let root = Path::new("data/processed/english_expanded");
    let meta = metadata(root)?;
    let val = train::read(root, "val", &meta)?;
    let mut engine = Engine::new(
        o.size,
        B as i32,
        CONTEXT,
        42,
        false,
        o.checkpoint.to_str().context("invalid path")?,
        "",
    )?;
    let text_ce = train::evaluate(&mut engine, &val, B)?;
    let mut by_source = json!({});
    let mut offset = 0;
    for source in ["gutenberg", "simple", "english"] {
        let length = meta["val"]["files"][source]
            .as_u64()
            .context("missing source")? as usize;
        ensure!(length > T && offset + length <= val.len());
        let ce = train::evaluate(&mut engine, &val[offset..offset + length], B)?;
        by_source[source] = json!({"ce":ce,"perplexity":ce.exp()});
        offset += length;
    }
    ensure!(offset == val.len());
    let (rows, _) = chats("val", o.limit)?;
    let (mut total, mut n) = (0., 0);
    for examples in rows.chunks(B) {
        let (x, y, count) = batch(&examples.iter().collect::<Vec<_>>());
        total += engine.loss(&x, &y, 0.)?[0] as f64 * count as f64;
        n += count;
    }
    let ce = total / n as f64;
    println!(
        "{}",
        json!({"text_ce":text_ce,"text_ppl":text_ce.exp(),"by_source":by_source,
        "sampled_targets_per_stream":8192,"assistant_ce":ce,"assistant_ppl":ce.exp(),"assistant_tokens":n,"conversations":rows.len()})
    );
    Ok(())
}
pub fn tune(o: Tune) -> Result<()> {
    fs::create_dir_all(&o.run)?;
    let lock = File::create(o.run.join("train.lock"))?;
    lock.try_lock()?;
    let path = o.run.join("chat.safetensors");
    ensure!(
        path.exists() == o.resume,
        "use --resume with a saved chat state or choose a new run"
    );
    ensure!(path != o.base);
    let (rows, meta) = chats("train", None)?;
    let per = rows.len().div_ceil(B);
    let total = 2 * per;
    let recipe = json!({"version":1,"base_sha256":digest(&o.base)?,"chat":meta,"steps":total,
        "size":format!("{:?}",o.size),"batch":B,"seed":42,"epochs":2,"peak_lr":0.00002})
    .to_string();
    let source = if o.resume { &path } else { &o.base };
    let mut model = Engine::new(
        o.size,
        B as i32,
        CONTEXT,
        42,
        false,
        source.to_str().context("invalid path")?,
        if o.resume { &recipe } else { "" },
    )?;
    let end = o.stop_after.unwrap_or(total).min(total);
    ensure!(end > 0 && model.step <= end);
    println!(
        "MLX assistant-only SFT from {} to {end} of {total}",
        model.step
    );
    for epoch in 0..2 {
        let order = train::shuffled(rows.len(), 42 + epoch as u64);
        for (i, chunk) in order.chunks(B).enumerate() {
            let step = epoch * per + i + 1;
            if step <= model.step {
                continue;
            }
            if step > end {
                return Ok(());
            }
            let examples: Vec<_> = chunk.iter().map(|&i| &rows[i]).collect();
            let (x, y, _) = batch(&examples);
            let [loss, _] = model.loss(&x, &y, 1.)?;
            model.update(train::lr(step, total) / 15.)?;
            if step == 1 || step % 10 == 0 || step == end {
                println!("step {step}/{total} assistant_ce={loss:.5}");
            }
            if step % 500 == 0 || step == end {
                let tmp = o.run.join("chat.tmp.safetensors");
                model.save(tmp.to_str().unwrap(), &recipe)?;
                File::open(&tmp)?.sync_all()?;
                fs::rename(tmp, &path)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_shifted_assistant_targets_and_eos() {
        let row = Example {
            ids: vec![10, 11, 12, 13, 2],
            labels: vec![-100, -100, -100, 13, 2],
            targets: 2,
        };
        let (x, y, n) = batch(&[&row]);
        assert_eq!(n, 2);
        assert_eq!(&x[..5], &[10, 11, 12, 13, 1]);
        assert_eq!(&y[..5], &[-100, -100, 13, 2, -100]);
        assert!(y[4..].iter().all(|&v| v == -100));
    }
}
