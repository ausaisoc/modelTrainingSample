//! Return one total negative log likelihood per answer, preserving input order.
use crate::{
    engine::Engine,
    model::{Size, CONTEXT, VOCAB},
};
use anyhow::{ensure, Result};
use std::{io, path::Path};

type OptionRow = (usize, Vec<i32>);

fn validate(rows: &[OptionRow]) -> Result<()> {
    ensure!(!rows.is_empty(), "missing answer options");
    for (prefix, ids) in rows {
        ensure!(
            *prefix > 0 && *prefix < ids.len() && ids.len() <= CONTEXT as usize + 1,
            "expected a nonempty prefix and answer within the V1 context"
        );
        ensure!(
            ids.iter().all(|&x| (0..VOCAB).contains(&x)),
            "token outside the V1 vocabulary"
        );
    }
    Ok(())
}

fn padded(rows: &[OptionRow], order: &[usize], time: usize) -> (Vec<i32>, Vec<i32>) {
    let mut x = vec![1; time * order.len()];
    let mut y = vec![-100; time * order.len()];
    for (b, &j) in order.iter().enumerate() {
        let (prefix, ids) = &rows[j];
        let start = b * time;
        let end = start + ids.len() - 1;
        x[start..end].copy_from_slice(&ids[..ids.len() - 1]);
        y[start + prefix - 1..end].copy_from_slice(&ids[*prefix..]);
    }
    (x, y)
}

pub fn run(weights: &Path) -> Result<()> {
    ensure!(weights.is_file(), "expected FP32 V1 weights");
    let rows: Vec<OptionRow> = serde_json::from_reader(io::stdin().lock())?;
    validate(&rows)?;
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by_key(|&j| rows[j].1.len());
    let mut scores = vec![0.; rows.len()];
    let path = weights
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("invalid weights path"))?;
    let mut engine = Engine::new(Size::Isolated, 1, 32, 42, false, path, "")?;
    let mut pos = 0;
    for time in (32..=CONTEXT as usize).step_by(32) {
        let first = pos;
        while pos < order.len() && rows[order[pos]].1.len() <= time + 1 {
            pos += 1;
        }
        for group in order[first..pos].chunks(3072 / time) {
            let (x, y) = padded(&rows, group, time);
            let losses = engine.option_losses(group.len() as i32, time as i32, &x, &y)?;
            for (&j, loss) in group.iter().zip(losses) {
                scores[j] = loss;
            }
        }
    }
    ensure!(pos == rows.len(), "incomplete scores");
    serde_json::to_writer(io::stdout().lock(), &scores)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_only_answer_positions_in_requested_order() {
        let rows = vec![(1, vec![30, 31]), (2, vec![40, 41, 42, 43])];
        validate(&rows).unwrap();
        let (x, y) = padded(&rows, &[1, 0], 4);
        assert_eq!(x, [40, 41, 42, 1, 30, 1, 1, 1]);
        assert_eq!(y, [-100, 42, 43, -100, 31, -100, -100, -100]);
    }

    #[test]
    fn reject_empty_out_of_range_and_truncated_answers() {
        assert!(validate(&[]).is_err());
        for bad in [
            (0, vec![4, 5]),
            (1, vec![4]),
            (1, vec![4, VOCAB]),
            (1, vec![4; 514]),
        ] {
            assert!(validate(&[bad]).is_err());
        }
        assert!(validate(&[(512, vec![4; 513])]).is_ok());
    }
}
