//! Reader/Tutor supervision and comparable held-out scoring for both model sizes.
use crate::{
    engine::Engine,
    infer::{encode, tokenizer, DEFAULT_TOKENIZER, READER, TUTOR},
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
    /// Interleave one natural text batch after five chat batches for a single epoch.
    #[arg(long)]
    replay: bool,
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
    fact: bool,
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
        let role = if answer { TUTOR } else { READER };
        ids.extend(encode(tok, role, false)?.into_iter().map(|n| n as i32));
        labels.resize(ids.len(), -100);
        let content = m["content"].as_str().context("missing content")?;
        if cfg!(feature = "v11") {
            ensure!(
                !content.is_empty()
                    && content
                        .bytes()
                        .all(|c| (32..=126).contains(&c) && !c.is_ascii_uppercase()),
                "noncanonical chat body"
            );
        }
        let mut part = encode(tok, content, false)?;
        if answer {
            part.push(2);
        } else if !cfg!(feature = "v11") {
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
        fact: cfg!(feature = "v11") && r["source"] == "facts",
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
    train::verify_metadata(&meta)?;
    Ok(meta)
}
fn chats(split: &str, limit: Option<usize>) -> Result<(Vec<Example>, Value)> {
    let root = Path::new(train::CHAT_ROOT);
    let meta = metadata(root)?;
    let tok = tokenizer(Path::new(DEFAULT_TOKENIZER))?;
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
#[cfg(feature = "v11")]
pub fn validate_chat(split: &str) -> Result<Vec<u16>> {
    let (rows, meta) = chats(split, None)?;
    let p = Path::new(train::CHAT_ROOT).join(format!("{split}.bin"));
    ensure!(digest(&p)? == meta[split]["inputs_sha256"]);
    let raw = fs::read(p)?;
    let mut seen = Vec::with_capacity(raw.len() / 2);
    for row in rows {
        seen.extend(row.ids[..row.ids.len() - 1].iter().map(|&v| v as u16));
        seen.push(1);
    }
    ensure!(
        raw.len() == seen.len() * 2
            && raw
                .as_chunks::<2>()
                .0
                .iter()
                .zip(&seen)
                .all(|(a, &b)| u16::from_le_bytes(*a) == b),
        "chat encoders disagree"
    );
    Ok(seen)
}

pub(crate) fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}
pub fn score(o: Score) -> Result<()> {
    let root = Path::new(crate::train::TEXT_ROOT);
    let meta = metadata(root)?;
    if cfg!(feature = "v11") {
        let c = crate::bundle::checkpoint_config(&o.checkpoint)?;
        ensure!(c.size == o.size && meta["tokenizer"] == c.tokenizer_sha256);
    }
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
    let mut names = vec!["gutenberg", "simple", "english"];
    if cfg!(feature = "v11") {
        names.push("facts");
    }
    for source in names {
        let length = meta["val"]["files"][source]
            .as_u64()
            .context("missing source")? as usize;
        ensure!(offset + length <= val.len());
        if source == "facts" && length <= T {
            by_source[source] = json!({"tokens":length});
            offset += length;
            continue;
        }
        ensure!(length > T);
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
    let facts = rows.iter().filter(|row| row.fact).collect::<Vec<_>>();
    let mut fact_score = Value::Null;
    if !facts.is_empty() {
        let (mut sum, mut tokens) = (0.0, 0usize);
        for group in facts.chunks(B) {
            let (x, y, count) = batch(group);
            sum += engine.loss(&x, &y, 0.)?[0] as f64 * count as f64;
            tokens += count;
        }
        let loss = sum / tokens as f64;
        fact_score =
            json!({"conversations":facts.len(),"targets":tokens,"ce":loss,"perplexity":loss.exp()});
    }
    drop(engine);
    let sweep = recall(o.size, &o.checkpoint)?;
    let mut report = json!({"colour_recall_by_gap":sweep,"text_ce":text_ce,"text_ppl":text_ce.exp(),"by_source":by_source,
        "sampled_targets_per_stream":8192,"assistant_ce":ce,"assistant_ppl":ce.exp(),"assistant_tokens":n,"conversations":rows.len()});
    if cfg!(feature = "v11") {
        report["held_out_fact_replies"] = fact_score;
    }
    println!("{report}");
    Ok(())
}
fn replay_step(index: usize, replay: bool) -> bool {
    replay && index % 6 == 5
}
fn chat_index(index: usize, replay: bool) -> usize {
    if replay {
        index - index / 6
    } else {
        index
    }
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
    if cfg!(feature = "v11") {
        let base = crate::bundle::checkpoint_config(&o.base)?;
        ensure!(
            !base.chat && base.size == o.size && meta["tokenizer"] == base.tokenizer_sha256,
            "base checkpoint does not match chat tokenizer"
        );
    }
    let per = rows.len().div_ceil(B);
    let epochs = if o.replay { 1 } else { 2 };
    let text_root = Path::new(crate::train::TEXT_ROOT);
    let text_meta = if o.replay {
        metadata(text_root)?
    } else {
        Value::Null
    };
    let natural = if o.replay {
        train::read(text_root, "train", &text_meta)?
    } else {
        vec![]
    };
    let text_order = if o.replay {
        train::shuffled((natural.len() - 1) / T, 1337)
    } else {
        vec![]
    };
    let total = if o.replay {
        per + per / 5
    } else {
        epochs * per
    };
    ensure!(
        !o.replay || text_order.len() >= B * (per / 5),
        "insufficient replay data"
    );
    let recipe = json!({"version":1,"base_sha256":digest(&o.base)?,"chat":meta,"steps":total,
        "size":format!("{:?}",o.size),"batch":B,"seed":42,"epochs":epochs,"peak_lr":0.00002,"replay":text_meta})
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
        "MLX SFT from {} to {end} of {total} replay={}",
        model.step, o.replay
    );
    let mut order = vec![];
    for index in model.step..end {
        let (x, y, _, kind) = if replay_step(index, o.replay) {
            let offset = (index / 6) * B;
            let (x, y) = train::batch(&natural, &text_order[offset..offset + B]);
            (x, y, B * T, "replay")
        } else {
            let i = chat_index(index, o.replay);
            let epoch = i / per;
            let pos = i % per;
            if order.is_empty() || pos == 0 {
                order = train::shuffled(rows.len(), 42 + epoch as u64);
            }
            let slice = &order[pos * B..((pos + 1) * B).min(rows.len())];
            let examples: Vec<_> = slice.iter().map(|&j| &rows[j]).collect();
            let (x, y, count) = batch(&examples);
            (x, y, count, "assistant")
        };
        let step = index + 1;
        let [loss, _] = model.loss(&x, &y, 1.)?;
        model.update(train::lr(step, total) / 15.)?;
        if step <= 6 || step % 10 == 0 || step == end {
            println!("step {step}/{total} {kind}_ce={loss:.5}");
        }
        if step % 500 == 0 || step == end {
            let tmp = o.run.join("chat.tmp.safetensors");
            model.save(tmp.to_str().unwrap(), &recipe)?;
            File::open(&tmp)?.sync_all()?;
            fs::rename(tmp, &path)?;
        }
    }
    Ok(())
}

// Balanced forced choice. The filler is identical for every colour assignment.
// Each option is exactly one London token, including its leading space.
fn recall(size: Size, file: &Path) -> Result<Value> {
    let tok = tokenizer(Path::new(DEFAULT_TOKENIZER))?;
    let engine = Engine::new(
        size,
        1,
        CONTEXT,
        42,
        true,
        file.to_str().context("invalid path")?,
        "",
    )?;
    let colours = [" red", " blue", " green", " black"];
    let mut candidates = vec![];
    for word in colours {
        let ids = encode(&tok, word, false)?;
        if cfg!(feature = "v11") && ids.len() != 1 {
            return Ok(json!({"skipped":"colour is not a single token"}));
        }
        ensure!(ids.len() == 1);
        candidates.push(ids[0] as usize);
    }
    let filler=encode(&tok," The road runs past the houses and down to the harbour. A cart arrived at noon. The tide was turning.",false)?;
    let mut scores = json!({});
    for gap in [0, 64, 192, 384] {
        let mut correct = 0;
        for person in ["Mary", "Thomas", "Alice", "John"] {
            for (target, colour) in colours.iter().enumerate() {
                let mut prompt = encode(&tok, &format!("{person} owns a{colour} coat."), false)?;
                prompt.extend(filler.iter().copied().cycle().take(gap));
                prompt.extend(encode(
                    &tok,
                    &format!(" The colour of {person}'s coat is"),
                    false,
                )?);
                let logits = engine.logits(&prompt)?;
                let best = (0..4)
                    .max_by(|&i, &j| logits[candidates[i]].total_cmp(&logits[candidates[j]]))
                    .unwrap();
                correct += usize::from(best == target);
            }
        }
        scores[gap.to_string()] = json!({"correct":correct,"cases":16});
    }
    Ok(scores)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_shifted_assistant_targets_and_eos() {
        let row = Example {
            fact: false,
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

    #[test]
    fn replay_preserves_all_chats() {
        let order: Vec<_> = (0..31_272)
            .filter(|&i| !replay_step(i, true))
            .map(|i| chat_index(i, true))
            .collect();
        assert_eq!(order, (0..26_060).collect::<Vec<usize>>());
        assert_eq!(chat_index(6, true), 5);
        assert_eq!(chat_index(6, false), 6);
    }
}
