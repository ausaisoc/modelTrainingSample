//! Standalone prompt processing, seeded sampling and decode on the same MLX graph.
use crate::{
    engine::Engine,
    model::{Size, VOCAB},
    train::TOKENIZER,
};
use anyhow::{ensure, Context, Result};
use rand::{rngs::StdRng, Rng, SeedableRng};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, BufRead},
    path::{Path, PathBuf},
    time::Instant,
};
use tokenizers::{models::bpe::BPE, pre_tokenizers::byte_level::ByteLevel, Tokenizer};

pub const DEFAULT_TOKENIZER: &str = "experiments/london-1800-1875/v0.5/v0.5/tokenizer_london";

#[derive(clap::Args)]
pub struct Options {
    #[arg(long, value_enum, requires = "checkpoint")]
    size: Option<Size>,
    #[arg(long, requires = "size", required_unless_present = "bundle")]
    checkpoint: Option<PathBuf>,
    /// Directory created by export. Reads the stage and preset from config.json.
    #[arg(long, conflicts_with_all=["checkpoint","size","chat","tokenizer"])]
    bundle: Option<PathBuf>,
    /// If omitted, keep the model loaded and read one independent prompt per line.
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, default_value_t = 32)]
    tokens: usize,
    #[arg(long, default_value_t = 0.)]
    temperature: f32,
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    #[arg(long, default_value_t = 0.95)]
    top_p: f64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Match the Reader / Tutor convention used for instruction tuning.
    #[arg(long)]
    chat: bool,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
}

pub fn tokenizer(path: &Path) -> Result<Tokenizer> {
    let vocab = path.join("vocab.json");
    let merges = path.join("merges.txt");
    let mut digest = Sha256::new();
    digest.update(fs::read(&vocab)?);
    digest.update(fs::read(&merges)?);
    ensure!(
        format!("{:x}", digest.finalize()) == TOKENIZER,
        "wrong London tokenizer"
    );
    let bpe = BPE::from_file(
        vocab.to_str().context("invalid path")?,
        merges.to_str().context("invalid path")?,
    )
    .build()
    .map_err(anyhow::Error::from_boxed)?;
    let mut tok = Tokenizer::new(bpe);
    tok.with_pre_tokenizer(Some(ByteLevel::new(false, true, true)));
    tok.with_decoder(Some(ByteLevel::default()));
    ensure!(tok.token_to_id("</s>") == Some(2) && tok.get_vocab_size(true) == VOCAB as usize);
    Ok(tok)
}
pub fn encode(tok: &Tokenizer, text: &str, chat: bool) -> Result<Vec<u32>> {
    let parts = if chat {
        vec!["Reader: ", text, "\n", "Tutor: "]
    } else {
        vec![text]
    };
    let mut ids = vec![];
    for part in parts {
        let e = tok.encode(part, false).map_err(anyhow::Error::from_boxed)?;
        ids.extend_from_slice(e.get_ids());
    }
    Ok(ids)
}
fn sample(logits: &[f32], temperature: f32, k: usize, p: f64, rng: &mut StdRng) -> u32 {
    if temperature == 0. {
        return logits
            .iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &x)| {
                if x > best.1 {
                    (i, x)
                } else {
                    best
                }
            })
            .0 as u32;
    }
    let mut ids: Vec<_> = (0..logits.len()).collect();
    let cmp = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then(a.cmp(&b));
    if k < ids.len() {
        ids.select_nth_unstable_by(k, cmp);
        ids.truncate(k);
    }
    ids.sort_unstable_by(cmp);
    let mass: Vec<_> = ids
        .iter()
        .map(|&i| (((logits[i] - logits[ids[0]]) / temperature) as f64).exp())
        .collect();
    let cutoff = p * mass.iter().sum::<f64>();
    let mut sum = 0.;
    for &m in &mass {
        sum += m;
        if sum >= cutoff {
            break;
        }
    }
    let mut z = rng.gen::<f64>() * sum;
    for (&id, m) in ids.iter().zip(mass) {
        z -= m;
        if z < 0. {
            return id as u32;
        }
    }
    ids[0] as u32
}
fn generate(
    o: &Options,
    tok: &Tokenizer,
    engine: &Engine,
    text: &str,
    rng: &mut StdRng,
) -> Result<()> {
    let mut ids = encode(tok, text, o.chat)?;
    let n = ids.len();
    ensure!(
        n > 0 && n + o.tokens <= engine.context() as usize,
        "empty prompt or prompt and generation exceed the context"
    );
    let begin = Instant::now();
    let mut logits = engine.logits(&ids)?;
    let prefill = begin.elapsed();
    let start = Instant::now();
    for j in 0..o.tokens {
        let id = sample(&logits, o.temperature, o.top_k, o.top_p, rng);
        if id == 2 {
            break;
        }
        ids.push(id);
        if j + 1 < o.tokens {
            logits = engine.logits(&ids)?;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "{}",
        tok.decode(&ids[n..], false)
            .map_err(anyhow::Error::from_boxed)?
    );
    eprintln!(
        "prompt_tokens={n} generated={} prefill_ms={:.1} decode_tok_s={:.2}",
        ids.len() - n,
        prefill.as_secs_f64() * 1e3,
        (ids.len() - n).saturating_sub(1) as f64 / elapsed.max(1e-9)
    );
    Ok(())
}
pub fn run(mut o: Options) -> Result<()> {
    ensure!(
        o.tokens > 0
            && o.temperature.is_finite()
            && o.temperature >= 0.
            && o.top_k > 0
            && o.top_p > 0.
            && o.top_p <= 1.
    );
    let (size, checkpoint, tok) = if let Some(dir) = &o.bundle {
        let (config, path) = crate::bundle::load(dir)?;
        o.chat = config.chat;
        (config.size, path, tokenizer(&dir.join("tokenizer"))?)
    } else {
        (
            o.size.context("missing size")?,
            o.checkpoint.take().context("missing checkpoint")?,
            tokenizer(
                o.tokenizer
                    .as_deref()
                    .unwrap_or_else(|| Path::new(DEFAULT_TOKENIZER)),
            )?,
        )
    };
    let limit = size.context();
    ensure!(o.tokens < limit as usize, "generation exceeds context");
    let mut rng = StdRng::seed_from_u64(o.seed);
    let t = if let Some(s) = &o.prompt {
        let n = encode(&tok, s, o.chat)?.len();
        ensure!(
            n > 0 && n + o.tokens <= limit as usize,
            "prompt and reply must fit the context"
        );
        (n + o.tokens).next_multiple_of(32) as i32
    } else {
        limit
    };
    let model = Engine::new(
        size,
        1,
        t,
        o.seed,
        true,
        checkpoint.to_str().context("invalid checkpoint path")?,
        "",
    )?;
    if let Some(text) = &o.prompt {
        return generate(&o, &tok, &model, text, &mut rng);
    }
    for line in io::stdin().lock().lines() {
        let s = line?;
        if s == "/quit" {
            break;
        }
        if !s.is_empty() {
            generate(&o, &tok, &model, &s, &mut rng)?;
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sampling() {
        let mut rng = StdRng::seed_from_u64(42);
        let logits = [0., 2., 2., -1.];
        assert_eq!(sample(&logits, 0., 4, 1., &mut rng), 1);
        assert_eq!(sample(&logits, 1., 1, 1., &mut rng), 1);
        assert_eq!(sample(&logits, 1., 4, 0.01, &mut rng), 1);
    }
}
