mod bundle;
mod choices;
#[cfg(feature = "v11")]
mod dpo;
mod engine;
mod graph;
mod infer;
mod instruct;
mod model;
#[cfg(feature = "v11")]
mod ngrams;
mod parity;
mod train;
use clap::{Parser, Subcommand};
use model::{Model, Size};
use std::path::PathBuf;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}
#[derive(Subcommand)]
enum Command {
    Count,
    #[cfg(feature = "v11")]
    PrepareV11,
    #[cfg(feature = "v11")]
    AuditChats {
        #[arg(long)]
        root: PathBuf,
    },
    /// Read [prefix length, token IDs] rows from stdin and return the answer losses.
    ScoreOptions {
        #[arg(long)]
        weights: PathBuf,
    },
    Compare {
        #[arg(long)]
        checkpoint: PathBuf,
    },
    #[cfg(feature = "v11")]
    /// Direct preference optimisation against a frozen supervised V1.1 checkpoint.
    Dpo(dpo::Options),
    Tune(instruct::Tune),
    Score(instruct::Score),
    /// Generate from a raw checkpoint or a portable bundle.
    Infer(infer::Options),
    /// Package base or chat weights with the tokenizer and verify the output.
    Export(bundle::Export),
    Train(train::Options),
    Verify {
        #[arg(long, value_enum)]
        size: Size,
        #[arg(long)]
        reference: PathBuf,
    },
}
fn main() -> anyhow::Result<()> {
    std::env::set_var("MLX_ENABLE_TF32", "0");
    match Cli::parse().cmd {
        Command::Compare { checkpoint } => parity::compare(&checkpoint),
        Command::ScoreOptions { weights } => choices::run(&weights),
        #[cfg(feature = "v11")]
        Command::PrepareV11 => ngrams::prepare(),
        #[cfg(feature = "v11")]
        Command::AuditChats { root } => instruct::audit(&root),
        Command::Count => {
            for size in [Size::Small, Size::Full] {
                let g = graph::Graph::default();
                Model::new(&g, size, 1, 32).build(false);
                println!("model {size:?} {}", g.count());
            }
            Ok(())
        }
        Command::Export(o) => bundle::export(o),
        Command::Infer(o) => infer::run(o),
        #[cfg(feature = "v11")]
        Command::Dpo(o) => dpo::run(o),
        Command::Tune(o) => instruct::tune(o),
        Command::Score(o) => instruct::score(o),
        Command::Train(o) => train::run(o),
        Command::Verify { size, reference } => parity::check(size, &reference),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inference_requires_one_unambiguous_source() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(
                ["looped-mlx", "infer"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .is_ok()
        };
        assert!(parse(&["--bundle", "model"]));
        assert!(parse(&[
            "--checkpoint",
            "latest.safetensors",
            "--size",
            "isolated"
        ]));
        assert!(!parse(&["--checkpoint", "latest.safetensors"]));
        assert!(!parse(&["--size", "full"]));
        assert!(!parse(&["--bundle", "model", "--chat"]));
        assert!(!parse(&["--bundle", "model", "--tokenizer", "other"]));
        assert!(!parse(&[
            "--bundle",
            "model",
            "--checkpoint",
            "latest.safetensors",
            "--size",
            "full"
        ]));
    }
}
