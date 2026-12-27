//! Shared, causal V1.1 memory addresses for fitting, scoring and decoding.
const BANK: u32 = 65536;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct History(Option<u32>, Option<u32>);
impl History {
    // Consume the input at t once, then use these rows in both passes predicting t+1.
    pub fn consume(&mut self, id: u32, payload: bool) -> [Option<u32>; 8] {
        let mut rows = [None; 8];
        if !payload {
            *self = Self::default();
            return rows;
        }
        for (i, slot) in rows.iter_mut().enumerate() {
            let mut hash = (i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15);
            let tokens = [self.0, self.1, Some(id)];
            let suffix = &tokens[if i < 4 { 1 } else { 0 }..];
            if suffix.iter().any(Option::is_none) {
                continue;
            }
            for token in suffix.iter().flatten() {
                hash = (hash ^ *token as u64).wrapping_mul(0xbf58476d1ce4e5b9);
                hash ^= hash >> 31;
            }
            *slot = Some(i as u32 * BANK + (hash >> 48) as u32);
        }
        *self = Self(self.1, Some(id));
        rows
    }
}

pub fn slots(ids: &[i32], time: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(ids.len() * 8);
    for row in ids.chunks(time) {
        let mut state = History::default();
        for &id in row {
            out.extend(
                state
                    .consume(id as u32, id >= 5)
                    .map(|v| v.map_or(-1, |n| n as i32)),
            );
        }
    }
    out
}

#[test]
fn past_only_and_no_cross_row_memory() {
    let a = slots(&[5, 6, 7, 8, 9, 10], 3);
    let b = slots(&[5, 6, 11, 8, 9, 10], 3);
    assert_eq!(a[..16], b[..16]);
    assert_eq!(a[24..], b[24..]);
    assert_eq!(a[24..32], [-1; 8]);
    assert_eq!(slots(&[5, 6, 2, 7], 4)[16..], [-1; 16]);
}

#[test]
fn causal_windows_and_boundaries() {
    let mut h = History::default();
    assert_eq!(h.consume(1, true), [None; 8]);
    let two = h.consume(2, true);
    assert!(two[..4].iter().all(Option::is_some));
    assert!(two[4..].iter().all(Option::is_none));
    let three = h.consume(3, true);
    for (i, id) in three.iter().enumerate() {
        assert_eq!(id.unwrap() / BANK, i as u32);
    }
    let mut shorter = History::default();
    shorter.consume(2, true);
    assert_eq!(shorter.consume(3, true)[..4], three[..4]);
    assert_eq!(h.consume(0, false), [None; 8]);
    assert_eq!(h.consume(4, true), [None; 8]);
}

/// Count real causal inputs, with no history in padding or across a context reset.
fn summary(ids: &[u16], width: usize, dir: &std::path::Path) -> anyhow::Result<serde_json::Value> {
    use anyhow::ensure;
    use std::{
        fs::{self, File},
        io::{BufWriter, Write},
    };
    fs::create_dir_all(dir)?;
    let mut counts = vec![0u64; 8 * BANK as usize];
    for chunk in ids.chunks(width) {
        let mut state = History::default();
        for &id in chunk {
            for row in state.consume(id as u32, id >= 5).into_iter().flatten() {
                counts[row as usize] += 1;
            }
        }
    }
    let mut totals = Vec::new();
    let mut used = Vec::new();
    for bank in counts.as_chunks::<{ BANK as usize }>().0 {
        totals.push(bank.iter().sum::<u64>());
        used.push(bank.iter().filter(|&&n| n > 0).count());
    }
    let p = dir.join("bank_hits.u64");
    let mut buf = BufWriter::new(File::create(&p)?);
    for n in counts {
        buf.write_all(&n.to_le_bytes())?;
    }
    buf.flush()?;
    let mut result = serde_json::json!({"bank_hits_sha256": crate::instruct::digest(&p)?,
        "rows_used":used, "observations":totals});
    for n in 2..=3 {
        let mut keys = Vec::with_capacity(ids.len());
        for chunk in ids.chunks(width) {
            for gram in chunk.windows(n) {
                if gram.iter().all(|&x| x >= 5) {
                    keys.push(
                        gram.iter()
                            .fold(0u64, |acc, &id| (acc << 14) | u64::from(id)),
                    );
                }
            }
        }
        let observations = keys.len();
        let start = 4 * (n - 2);
        ensure!(
            observations > 0
                && totals[start..start + 4]
                    .iter()
                    .all(|&n| n == observations as u64),
            "exact and hashed n-gram counts disagree"
        );
        keys.sort_unstable();
        let file = dir.join(format!("order-{n}.bin"));
        let mut writer = BufWriter::new(File::create(&file)?);
        let mut first = 0;
        let mut unique = 0;
        while first < observations {
            let mut end = first + 1;
            while end < observations && keys[end] == keys[first] {
                end += 1;
            }
            writer.write_all(&keys[first].to_le_bytes())?;
            writer.write_all(&u32::try_from(end - first)?.to_le_bytes())?;
            unique += 1;
            first = end;
        }
        writer.flush()?;
        result[format!("order_{n}")] = serde_json::json!({"unique":unique,"occurrences":observations,
            "sha256":crate::instruct::digest(&file)?});
    }
    Ok(result)
}

pub fn prepare() -> anyhow::Result<()> {
    use crate::{instruct, train};
    use std::{fs, path::Path};
    let text = Path::new(train::TEXT_ROOT);
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(text.join("metadata.json"))?)?;
    train::verify_metadata(&meta)?;
    train::read(text, "val", &meta)?;
    let path = Path::new("data/processed/v11/ngrams");
    let ids = train::read(text, "train", &meta)?;
    let n = (ids.len() - 1) / 512;
    let base = summary(&ids[..n * 512], 512, &path.join("base"))?;
    drop(ids);
    instruct::validate_chat("val")?;
    let chats = instruct::validate_chat("train")?;
    let chat = summary(&chats, chats.len(), &path.join("chat"))?;
    let report = serde_json::json!({"tokenizer":meta["tokenizer"],"base":base,"chat":chat,
        "base_steps":n.div_ceil(8),"width":32,"banks":8,"rows_per_bank":BANK});
    fs::write(
        path.join("metadata.tmp"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    fs::rename(path.join("metadata.tmp"), path.join("metadata.json"))?;
    println!("{report}");
    Ok(())
}

#[test]
fn actual_gradient_and_lookahead() -> anyhow::Result<()> {
    use crate::{engine::Engine, model::Size};
    let mut model = Engine::new(Size::Isolated, 1, 32, 42, false, "", "")?;
    let x: Vec<_> = (5..37).collect();
    let mut y = x[1..].to_vec();
    y.push(2);
    let first = model.loss(&x, &y, 1.)?[0];
    let [norm, _] = model.update(1e-4)?;
    let later = model.loss(&x, &y, 0.)?[0];
    assert!(first.is_finite() && norm > 0. && later < first);
    Ok(())
}
