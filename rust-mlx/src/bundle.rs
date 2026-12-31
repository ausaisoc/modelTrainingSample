//! Portable inference weights and matching tokenizer.
use crate::{
    engine::Engine,
    infer,
    instruct::digest,
    model::{Size, CONTEXT, VOCAB},
    train::TOKENIZER,
};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    fs::{self, File},
    io::Read,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

const WEIGHTS: &str = "model.safetensors";
const MANIFEST: &str = "config.json";

#[derive(clap::Args)]
pub struct Export {
    #[arg(long)]
    checkpoint: PathBuf,
    /// A new directory. Existing exports are never overwritten.
    #[arg(long)]
    out: PathBuf,
    #[arg(long, default_value = infer::DEFAULT_TOKENIZER)]
    tokenizer: PathBuf,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    version: u32,
    pub size: Size,
    pub chat: bool,
    pub step: u64,
    context: i32,
    vocab_size: i32,
    pub tokenizer_sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    model: Config,
    weights_sha256: String,
}

// Read only the bounded SafeTensors header. MLX checks the tensor shapes and dtypes.
pub(crate) fn metadata(mut input: impl Read) -> Result<Value> {
    let mut len = [0; 8];
    input.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    ensure!(
        (2..=16 * 1024 * 1024).contains(&len),
        "invalid SafeTensors header length"
    );
    let mut bytes = vec![0; len as usize];
    input.read_exact(&mut bytes)?;
    let mut header: Value = serde_json::from_slice(&bytes)?;
    let meta = header
        .get_mut("__metadata__")
        .context("missing checkpoint metadata")?;
    Ok(meta.take())
}

pub fn checkpoint_config(path: &Path) -> Result<Config> {
    from_checkpoint(&metadata(File::open(path)?)?)
}

fn from_checkpoint(meta: &Value) -> Result<Config> {
    let recipe: Value = serde_json::from_str(
        meta["recipe"]
            .as_str()
            .context("expected a training checkpoint")?,
    )?;
    let step: u64 = meta["step"].as_str().context("missing step")?.parse()?;
    ensure!(
        recipe["version"] == 1 && step > 0 && step <= recipe["steps"].as_u64().unwrap_or(0),
        "invalid recipe version or step"
    );
    let chat = recipe.get("chat").is_some();
    let (size, data) = if chat {
        ensure!(recipe.get("model").is_none(), "ambiguous checkpoint stage");
        (&recipe["size"], &recipe["chat"])
    } else {
        ensure!(
            recipe["length"] == CONTEXT && recipe["precision"] == "fp32",
            "unsupported base recipe"
        );
        (&recipe["model"], &recipe["data"])
    };
    let sig = data["tokenizer"].as_str().context("missing tokenizer")?;
    if cfg!(feature = "v11") {
        ensure!(
            data["format"] == "v11"
                && sig.len() == 64
                && sig.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid V1.1 recipe"
        );
    } else {
        ensure!(sig == TOKENIZER, "unexpected checkpoint tokenizer");
    }
    Ok(Config {
        version: if cfg!(feature = "v11") { 11 } else { 1 },
        size: serde_json::from_value(size.clone())?,
        chat,
        step,
        context: CONTEXT,
        vocab_size: VOCAB,
        tokenizer_sha256: sig.into(),
    })
}

pub fn load(dir: &Path) -> Result<(Config, PathBuf)> {
    let manifest: Manifest = serde_json::from_reader(File::open(dir.join(MANIFEST))?)?;
    let c = manifest.model;
    ensure!(
        c.version == if cfg!(feature = "v11") { 11 } else { 1 }
            && c.step > 0
            && c.context == CONTEXT
            && c.vocab_size == VOCAB
            && c.tokenizer_sha256
                == if cfg!(feature = "v11") {
                    digest(&dir.join("tokenizer/tokenizer.json"))?
                } else {
                    TOKENIZER.to_owned()
                },
        "incompatible inference bundle"
    );
    let path = dir.join(WEIGHTS);
    let embedded: Config = serde_json::from_str(
        metadata(File::open(&path)?)?["config"]
            .as_str()
            .context("expected inference weights")?,
    )?;
    ensure!(embedded == c, "bundle configuration does not match weights");
    ensure!(
        digest(&path)? == manifest.weights_sha256,
        "bundle weight checksum mismatch"
    );
    Ok((c, path))
}

fn decoder(size: Size, path: &Path) -> Result<Engine> {
    Engine::new(
        size,
        1,
        32,
        42,
        true,
        path.to_str().context("invalid checkpoint path")?,
        "",
    )
}

fn write(o: &Export) -> Result<()> {
    let source = File::open(&o.checkpoint)?;
    let c = from_checkpoint(&metadata(&source)?)?;
    let tok_dir = o.out.join("tokenizer");
    fs::create_dir(&tok_dir)?;
    let files: &[&str] = if cfg!(feature = "v11") {
        &["tokenizer.json"]
    } else {
        &["vocab.json", "merges.txt"]
    };
    for name in files {
        fs::copy(o.tokenizer.join(name), tok_dir.join(name))?;
    }
    let tokenizer = infer::tokenizer(&tok_dir)?;
    let prompt = infer::encode(&tokenizer, "The river flows", c.chat)?;
    let weights = o.out.join(WEIGHTS);
    let model = decoder(c.size, &o.checkpoint)?;
    // The trainer atomically replaces its latest checkpoint while running.
    ensure!(
        source.metadata()?.ino() == fs::metadata(&o.checkpoint)?.ino(),
        "checkpoint changed during export, retry"
    );
    let expected = model.logits(&prompt)?;
    model.save_weights(
        weights.to_str().context("invalid export path")?,
        &serde_json::to_string(&c)?,
    )?;
    drop(model);
    let manifest = Manifest {
        model: c,
        weights_sha256: digest(&weights)?,
    };
    fs::write(o.out.join(MANIFEST), serde_json::to_vec_pretty(&manifest)?)?;
    let (config, path) = load(&o.out)?;
    let actual = decoder(config.size, &path)?.logits(&prompt)?;
    let error = expected
        .iter()
        .zip(actual)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    ensure!(error <= 1e-6, "export changed logits by {error}");
    println!(
        "size={:?} step={} chat={} logits={} max_abs_error={error} output={}",
        config.size,
        config.step,
        config.chat,
        VOCAB,
        o.out.display()
    );
    Ok(())
}

pub fn export(o: Export) -> Result<()> {
    if let Some(parent) = o.out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&o.out).context("export needs a new directory")?;
    let result = write(&o);
    if result.is_err() {
        // Remove only files from this attempt.
        for file in [
            MANIFEST,
            WEIGHTS,
            "tokenizer/vocab.json",
            "tokenizer/merges.txt",
            "tokenizer/tokenizer.json",
        ] {
            let _ = fs::remove_file(o.out.join(file));
        }
        let _ = fs::remove_dir(o.out.join("tokenizer"));
        let _ = fs::remove_dir(&o.out);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn base_and_instruct_recipes() {
        let base = json!({"version":1,"steps":100,"model":"Isolated","length":512,"precision":"fp32","data":{"tokenizer":TOKENIZER}});
        let chat =
            json!({"version":1,"steps":100,"size":"Isolated","chat":{"tokenizer":TOKENIZER}});
        for (recipe, chat_mode) in [(base, false), (chat, true)] {
            let mut recipe = recipe;
            if cfg!(feature = "v11") {
                recipe[if chat_mode { "chat" } else { "data" }]["format"] = json!("v11");
            }
            let mut meta = json!({"step":"12","recipe":recipe.to_string()});
            let c = from_checkpoint(&meta).unwrap();
            assert_eq!((c.size, c.chat, c.step), (Size::Isolated, chat_mode, 12));
            meta["step"] = json!("101");
            assert!(from_checkpoint(&meta).is_err());
        }
    }

    #[test]
    fn invalid_headers_and_recipes() {
        assert!(metadata(u64::MAX.to_le_bytes().as_slice()).is_err());
        assert!(metadata(100u64.to_le_bytes().as_slice()).is_err());
        let mut recipe =
            json!({"version":1,"steps":20,"size":"Unknown","chat":{"tokenizer":TOKENIZER}});
        let bad =
            |r: &Value| from_checkpoint(&json!({"step":"10","recipe":r.to_string()})).is_err();
        assert!(bad(&recipe));
        recipe["size"] = json!("Isolated");
        recipe["chat"]["tokenizer"] = json!("other");
        assert!(bad(&recipe));
    }
}
