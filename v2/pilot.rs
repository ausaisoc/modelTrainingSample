use std::{
    env,
    ffi::CString,
    fs,
    io::{self, Write},
    path::Path,
    time::Instant,
};
extern "C" {
    fn setup(recipe: *const i8, resume: *const i8) -> i32;
    fn micro(ptr: *const u32, n: i32, train: bool) -> f32;
    fn update(lr: f32, norm: *mut f32) -> f32;
    fn persist(path: *const i8, full: bool) -> bool;
}
// Each validation stream has its own token count. Index 5 is training only.
fn summary(step: usize, val: &[Record], before: &[f64], after: &[f64]) -> String {
    assert_eq!((before.len(), after.len()), (6, 6));
    let mut targets = [0usize; 5];
    for (group, ids) in val {
        assert!(*group < 5 && ids.len() >= 2);
        targets[*group] += ids.len() - 1;
    }
    assert!(targets.iter().all(|n| *n > 0));
    assert!(before[..5]
        .iter()
        .chain(&after[..5])
        .all(|x| x.is_finite() && *x > 0.));
    format!(
        r#"{{"step":{step},"validation_targets":{},"groups":["general","domain","history","reference","technical"],"before_ce":{:?},"after_ce":{:?}}}"#,
        targets.iter().sum::<usize>(),
        &before[..5],
        &after[..5]
    )
}

#[test]
fn summary_counts_only_targets() {
    let val = (0..5).map(|i| (i, vec![0, 1, 2])).collect::<Vec<_>>();
    let text = summary(32, &val, &[3.; 6], &[2.; 6]);
    assert!(text.contains(r#""validation_targets":10"#));
    assert!(text.contains(r#""after_ce":[2.0, 2.0, 2.0, 2.0, 2.0]"#));
}

type Record = (usize, Vec<u32>);
fn data(path: &str) -> Vec<Record> {
    let raw = fs::read(path).unwrap();
    assert_eq!(raw.len() % 4, 0);
    let mask = fs::read("live.mask").unwrap();
    assert_eq!(mask.len(), 166144);
    let mut d = raw
        .chunks_exact(4)
        .map(|a| u32::from_le_bytes(a.try_into().unwrap()));
    let mut rows = Vec::new();
    while let Some(kind) = d.next() {
        let n = d.next().unwrap() as usize;
        assert!(kind < 6 && (1..=512).contains(&n));
        let ids: Vec<_> = d.by_ref().take(n + 1).collect();
        assert_eq!(ids.len(), n + 1);
        for (i, t) in ids.iter().enumerate() {
            assert!(
                (*t == 166101 && i == n)
                    || (*t == 166100 && i == 0)
                    || mask.get(*t as usize) == Some(&1)
            );
        }
        rows.push((kind as usize, ids));
    }
    assert!(!rows.is_empty());
    rows
}
fn eval(rows: &[Record]) -> [f64; 6] {
    let mut loss = [0.; 6];
    let mut sizes = [0; 6];
    for (k, x) in rows {
        let n = x.len() - 1;
        let v = unsafe { micro(x.as_ptr(), n as i32, false) };
        assert!(v.is_finite() && v > 0.0 && v < 40.0);
        loss[*k] += v as f64 * n as f64;
        sizes[*k] += n;
    }
    for i in 0..6 {
        loss[i] /= sizes[i].max(1) as f64;
    }
    loss
}
fn save(dest: &str, full: bool) {
    let part = format!("{dest}.partial.safetensors");
    let path = CString::new(part.as_str()).unwrap();
    assert!(unsafe { persist(path.as_ptr(), full) });
    fs::File::open(&part).unwrap().sync_all().unwrap();
    fs::rename(part, dest).unwrap();
}
fn state(s: &str) {
    fs::write("status.tmp", s).unwrap();
    fs::rename("status.tmp", "status").unwrap();
}
fn main() {
    let args: Vec<_> = env::args().collect();
    assert!(
        args.len() == 2,
        "usage: pilot-run check|probe|inspect|pilot"
    );
    let test = args[1] == "check";
    let probe = args[1] == "probe";
    let inspect = args[1] == "inspect";
    assert!(test || probe || inspect || args[1] == "pilot");
    let (rows, val, recipe, steps) = if test || probe {
        let sample: Vec<u32> = (1..=if test { 128 } else { 513 })
            .map(|i| {
                [
                    363, 65198, 8072, 269, 399, 65248, 983, 992, 76072, 152361, 323, 25153, 18237,
                    724, 269, 2083, 2517, 298, 269, 3470, 568, 17666, 152361, 363, 92262, 2400,
                    349, 269, 9299, 4014, 25385, 4040, 343, 114005, 152361,
                ][(i - 1) % 35]
            })
            .collect();
        (
            vec![(0, sample.clone()); 2],
            vec![(0, sample)],
            String::from("synthetic-v1"),
            2,
        )
    } else {
        let train = data("pilot/train.bin");
        let val = data("pilot/val.bin");
        let steps = 512;
        assert_eq!(
            train.iter().map(|r| r.1.len() - 1).sum::<usize>(),
            steps * 8192
        );
        let recipe = fs::read_to_string("recipe").unwrap().trim().to_owned();
        assert!(recipe.len() == 64 && recipe.bytes().all(|v| v.is_ascii_hexdigit()));
        (train, val, recipe, steps)
    };
    let recipe = CString::new(recipe).unwrap();
    let dest = if test {
        "synthetic127.safetensors"
    } else if probe {
        "synthetic512.safetensors"
    } else {
        "latest.safetensors"
    };
    assert!(
        !Path::new("hold").exists(),
        "review the validation hold before continuing"
    );
    let prior = if !inspect && Path::new(dest).is_file() {
        dest
    } else {
        ""
    };
    let step = unsafe { setup(recipe.as_ptr(), CString::new(prior).unwrap().as_ptr()) };
    assert!(step >= 0 && step <= steps as i32);
    let step = step as usize;
    let mut cursor = 0;
    let mut offset = 0;
    let per = if test || probe {
        val[0].1.len() - 1
    } else {
        8192
    };
    let mut skip = per * step;
    while skip > 0 {
        let n = rows[cursor].1.len() - 1;
        if skip < n {
            offset = skip;
            break;
        }
        skip -= n;
        cursor += 1;
    }
    let before = eval(&val);
    println!("start={step} validation={before:?}");
    if inspect {
        assert!(before[0] > 0.1 && before[1] > 0.1 && before[2] > 0.1 && before[4] > 0.1);
        return;
    }
    let expected_path = if test {
        "synthetic127.expected"
    } else {
        "synthetic512.expected"
    };
    if test || probe {
        if step == steps {
            return;
        }
        if step == 1 {
            let expected: f64 = fs::read_to_string(expected_path).unwrap().parse().unwrap();
            assert!((before[0] - expected).abs() < 0.001);
        }
    } else if step == 0 {
        fs::write(
            "baseline",
            before
                .iter()
                .map(|n| n.to_string())
                .collect::<Vec<_>>()
                .join(" "),
        )
        .unwrap();
    }
    let baseline: Vec<f64> = if test || probe {
        before.to_vec()
    } else {
        fs::read_to_string("baseline")
            .unwrap()
            .split_whitespace()
            .map(|n| n.parse().unwrap())
            .collect()
    };
    let mut best = fs::read_to_string("best.ce")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(f64::INFINITY);
    for i in step + 1..=steps {
        let now = Instant::now();
        let mut left = per;
        while left > 0 {
            let x = &rows[cursor].1;
            let n = left.min(x.len() - 1 - offset);
            let ce = unsafe { micro(x[offset..].as_ptr(), n as i32, true) };
            assert!(
                ce.is_finite() && ce >= 0.0 && ce < 80.0,
                "nonfinite or implausible loss"
            );
            left -= n;
            offset += n;
            if offset == x.len() - 1 {
                cursor += 1;
                offset = 0;
            }
        }
        let progress = (i as f32 - 16.0).max(0.0) / 496.0;
        let lr = if test || probe {
            2e-5
        } else {
            2e-5 * (i as f32 / 16.).min(1.)
                * (0.55 + 0.45 * (std::f32::consts::PI * progress).cos())
        };
        let mut gn = 0f32;
        let cost = unsafe { update(lr, &mut gn) };
        assert!(
            cost.is_finite() && cost > 0.0 && cost < 20.0 && gn > 0.0 && gn.is_finite() && gn < 1e5
        );
        let s = format!(
            "step {i}/{steps} targets={} loss={cost:.5} grad={gn:.4} lr={lr:.8} tok_s={:.1}",
            i * per,
            per as f64 / now.elapsed().as_secs_f64()
        );
        println!("{s}");
        io::stdout().flush().unwrap();
        if test || probe {
            save(dest, true);
            let v = eval(&val)[0];
            println!("check {v}");
            fs::write(expected_path, v.to_string()).unwrap();
            return;
        }
        state(&s);
        if i == 32 || i % 64 == 0 {
            let v = eval(&val);
            println!("validation step={i} loss={v:?}");
            for k in 0..5 {
                if baseline[k] > 0.0 && v[k] > baseline[k] * (if k == 0 { 1.05 } else { 1.15 }) {
                    fs::write("hold", "held-out loss exceeded limit").unwrap();
                    panic!("validation regression in stratum {k}");
                }
            }
            fs::write("benchmarks.json.tmp", summary(i, &val, &baseline, &v)).unwrap();
            fs::rename("benchmarks.json.tmp", "benchmarks.json").unwrap();
            let metric = v[1] + v[2] + v[3];
            if metric < best {
                save("best.safetensors", false);
                best = metric;
                fs::write("best.ce", metric.to_string()).unwrap();
            }
        }
        if i <= 4 || i % 8 == 0 || i == steps {
            save(dest, true);
        }
    }
    save("adapter.safetensors", false);
    state("pilot complete");
    fs::write("complete", "").unwrap();
}
