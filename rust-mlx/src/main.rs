mod engine;
mod graph;
mod infer;
mod instruct;
mod model;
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
    Compare {
        #[arg(long)]
        checkpoint: PathBuf,
    },
    Tune(instruct::Tune),
    Score(instruct::Score),
    Infer(infer::Options),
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
        Command::Count => {
            for size in [Size::Small, Size::Full] {
                let g = graph::Graph::default();
                Model::new(&g, size, 1, 32).build(false);
                println!("model {size:?} {}", g.count());
            }
            Ok(())
        }
        Command::Infer(o) => infer::run(o),
        Command::Tune(o) => instruct::tune(o),
        Command::Score(o) => instruct::score(o),
        Command::Train(o) => train::run(o),
        Command::Verify { size, reference } => parity::check(size, &reference),
    }
}
