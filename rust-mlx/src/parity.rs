use crate::{engine::Engine, model::Size};
use anyhow::{ensure, Result};
use std::{fs, path::Path};

pub fn check(size: Size, dir: &Path) -> Result<()> {
    let v: serde_json::Value = serde_json::from_slice(&fs::read(dir.join("reference.json"))?)?;
    let ids: Vec<u32> = serde_json::from_value(v["ids"].clone())?;
    let t = ids.len() - 1;
    let reference = fs::read(dir.join("logits.f32"))?;
    let file = dir.join("model.safetensors");
    let file = file.to_str().unwrap();
    let infer = Engine::new(size, 1, t as i32, 42, true, file, "")?;
    let actual = infer.logits(&ids[..t])?;
    ensure!(actual.len() * 4 == reference.len());
    let diff = actual
        .iter()
        .zip(reference.as_chunks::<4>().0)
        .map(|(a, b)| (a - f32::from_le_bytes(*b)).abs())
        .fold(0.0, f32::max);
    let padded = Engine::new(size, 1, t as i32 + 32, 42, true, file, "")?;
    let future = actual
        .iter()
        .zip(padded.logits(&ids[..t])?)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let mut train = Engine::new(size, 1, t as i32, 42, false, file, "")?;
    let tokens: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
    let [loss, aux] = train.loss(&tokens[..t], &tokens[1..], 1.)?;
    let [norm, _] = train.update(0.0001)?;
    println!(
        "max_logit_error={diff} padding_error={future} ce={loss} balance={aux} grad_norm={norm}"
    );
    ensure!(diff < 0.0001 && future < 0.0001, "logit mismatch");
    for (key, observed) in [("loss", loss), ("aux", aux), ("norm", norm)] {
        let expected = v[key].as_f64().unwrap() as f32;
        ensure!(
            (expected - observed).abs() < 0.0001 * expected.max(1.),
            "{key}: {expected} vs {observed}"
        );
    }
    Ok(())
}

/// Counterfactual packed documents. Only the unrelated prefix changes.
pub fn compare(file: &Path) -> Result<()> {
    use crate::train;
    let data = Path::new("data/processed/english_expanded");
    let meta = serde_json::from_slice(&fs::read(data.join("metadata.json"))?)?;
    let ids = train::read(data, "val", &meta)?;
    for size in [Size::Full, Size::Isolated, Size::Hybrid] {
        let path = file.to_str().unwrap();
        let infer = Engine::new(size, 1, 192, 42, true, path, "")?;
        let mut worst = 0f32;
        for split in [31, 32, 33, 127, 149] {
            let mut x: Vec<_> = (0..191).map(|i| 100 + i as u32).collect();
            x[split] = 2;
            let a = infer.logits(&x)?;
            x[..split].fill(999);
            let b = infer.logits(&x)?;
            for (m, n) in a.iter().zip(b) {
                worst = worst.max((m - n).abs());
            }
        }
        let mut model = Engine::new(size, 8, 512, 42, false, path, "")?;
        let ce = train::evaluate(&mut model, &ids, 8)?;
        println!("{size:?} max_cross_document_logit_delta={worst:.8} validation_ce={ce:.6}");
        ensure!(!size.isolated() || worst < 1e-4, "cross-document leakage");
    }
    Ok(())
}
