//! Standalone prompt processing, seeded sampling and decode on the same MLX graph.
use crate::{
    engine::Engine,
    model::{Size, CONTEXT, VOCAB},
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

pub const DEFAULT_TOKENIZER: &str = if cfg!(feature = "v11") {
    "data/processed/v11/tokenizer"
} else {
    "data/tokenizers/london"
};
pub const READER: &str = if cfg!(feature = "v11") {
    "reader: "
} else {
    "Reader: "
};
pub const TUTOR: &str = if cfg!(feature = "v11") {
    " tutor: "
} else {
    "Tutor: "
};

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
    /// Force the full reference graph in persistent mode.
    #[arg(long)]
    fixed_context: bool,
    /// Experimental prompt-dependent graph capacity in persistent mode.
    #[arg(long,conflicts_with_all=["fixed_context","chunk_cache"])]
    adaptive_context: bool,
    /// Reuse completed 32-token blocks for one document or dialogue.
    #[arg(long, conflicts_with = "fixed_context")]
    chunk_cache: bool,
    /// Read JSON system and message histories ending with a reader turn.
    #[arg(long, requires = "chat")]
    dialogue: bool,
}

pub fn tokenizer(path: &Path) -> Result<Tokenizer> {
    if cfg!(feature = "v11") {
        let tok =
            Tokenizer::from_file(path.join("tokenizer.json")).map_err(anyhow::Error::from_boxed)?;
        ensure!(tok.get_vocab_size(true) == VOCAB as usize);
        let vocab = tok.get_vocab(true);
        ensure!(vocab.keys().all(|s| !s.is_empty()
            && s.bytes()
                .all(|c| (32..=126).contains(&c) && !c.is_ascii_uppercase())));
        for (i, special) in ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
            .iter()
            .enumerate()
        {
            ensure!(tok.token_to_id(special) == Some(i as u32));
        }
        ensure!(encode(&tok, "HELLO\nWORLD", false)? == encode(&tok, "hello world", false)?);
        return Ok(tok);
    }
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
        if cfg!(feature = "v11") {
            vec![READER, text, TUTOR]
        } else {
            vec![READER, text, "\n", TUTOR]
        }
    } else {
        vec![text]
    };
    let mut ids = vec![];
    for part in parts {
        let e = tok.encode(part, false).map_err(anyhow::Error::from_boxed)?;
        if cfg!(feature = "v11") {
            ensure!(
                !e.get_ids().is_empty() && e.get_ids().iter().all(|&n| n >= 5),
                "empty text or control token in body"
            );
        }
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
    engine: &mut Engine,
    text: &str,
    rng: &mut StdRng,
) -> Result<()> {
    let mut ids = if o.dialogue {
        crate::instruct::prompt(tok, &serde_json::from_str(text)?)?
    } else {
        encode(tok, text, o.chat)?
    };
    let n = ids.len();
    ensure!(
        n > 0 && n + o.tokens <= CONTEXT as usize,
        "empty prompt or prompt and generation exceed 512 tokens"
    );
    let begin = Instant::now();
    if o.adaptive_context {
        engine.resize_decode((n + o.tokens).next_multiple_of(32) as i32)?;
    }
    let mut logits = if o.chunk_cache {
        engine.cached_logits(&ids, o.dialogue, true)?
    } else {
        engine.prefix_logits(&ids, o.dialogue)?
    };
    let prefill = begin.elapsed();
    let start = Instant::now();
    for j in 0..o.tokens {
        if cfg!(feature = "v11") {
            for i in [0, 1, 3, 4] {
                logits[i] = f32::NEG_INFINITY;
            }
        }
        let id = sample(&logits, o.temperature, o.top_k, o.top_p, rng);
        if id == 2 {
            break;
        }
        ids.push(id);
        if j + 1 < o.tokens {
            logits = if o.chunk_cache {
                engine.cached_logits(&ids, o.dialogue, false)?
            } else {
                engine.prefix_logits(&ids, o.dialogue)?
            };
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
            && o.tokens < CONTEXT as usize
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
    if cfg!(feature = "v11") && o.bundle.is_none() {
        let c = crate::bundle::checkpoint_config(&checkpoint)?;
        let path = o
            .tokenizer
            .as_deref()
            .unwrap_or_else(|| Path::new(DEFAULT_TOKENIZER));
        ensure!(
            c.size == size
                && c.tokenizer_sha256 == crate::instruct::digest(&path.join("tokenizer.json"))?,
            "V1.1 checkpoint/tokenizer mismatch"
        );
    }
    ensure!(
        !o.chunk_cache || (cfg!(feature = "v11") && size.isolated()),
        "cache requires V1.1 isolated layout"
    );
    let mut rng = StdRng::seed_from_u64(o.seed);
    let t = if let Some(s) = o
        .prompt
        .as_ref()
        .filter(|_| !o.dialogue && !o.fixed_context)
    {
        let n = encode(&tok, s, o.chat)?.len();
        ensure!(
            n > 0 && n + o.tokens <= CONTEXT as usize,
            "prompt and reply must fit 512 tokens"
        );
        (n + o.tokens).next_multiple_of(32) as i32
    } else {
        CONTEXT
    };
    let mut model = Engine::new(
        size,
        1,
        t,
        o.seed,
        true,
        checkpoint.to_str().context("invalid checkpoint path")?,
        "",
    )?;
    if let Some(text) = &o.prompt {
        return generate(&o, &tok, &mut model, text, &mut rng);
    }
    for line in io::stdin().lock().lines() {
        let s = line?;
        if s == "/quit" {
            break;
        }
        if !s.is_empty() {
            if !o.dialogue && encode(&tok, &s, o.chat)?.len() + o.tokens > CONTEXT as usize {
                eprintln!("request exceeds 512 tokens");
                continue;
            }
            generate(&o, &tok, &mut model, &s, &mut rng)?;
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
