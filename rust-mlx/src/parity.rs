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
