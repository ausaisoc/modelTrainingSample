# Finding your way around modelTrainingSample

Start with the [quick run](../README.md). The full English run combines historical books with modern Wikipedia articles.

| Path | Purpose |
|---|---|
| [training](../training/) | PyTorch training and chat examples with tests |
| [rust-mlx](../rust-mlx/) | Train and evaluate on Apple silicon or export weights for inference |
| [Benchmarks](../benchmarks/README.md) | Completed V1 results and separate V1.5 and V2 runs |
| [English data guide](../training/ENGLISH_DATA.md) | Rebuild the English datasets, check splits and resume a run |
| [Source manifests](../data/manifests/) | Book IDs, archive lists, pinned revisions and file checksums |
| [Download scripts](../scripts/) | Download the starter books and larger collections |
| [London tokenizer](../data/tokenizers/london/) | Vocabulary and merge rules used by both presets |
| [Historical dataset citation](TimeCapsuleLLM.cff) | Original authorship and dataset links |

## Generated files

Run all commands from the repository root. Downloads go under `data/raw/`. Builders write `data/processed/`. The current model uses `english_expanded` and `instruct_expanded`. The London starter uses `looped_moe` and `looped_instruct`. Each pair has separate training and validation files.

Checkpoints and reports live under `outputs/`. To resume a run, use the same tokenizer and settings as the checkpoint. The PyTorch workflow writes a completion marker only when training, architecture verification, instruction tuning and evaluation have succeeded. Keep credentials and generated files out of Git.

## Historical material

The [London tokenizer](../data/tokenizers/london/), [original artwork](../assets/) and historical source lists came from [TimeCapsuleLLM](https://github.com/haykgrigo3/TimeCapsuleLLM). Its earlier model versions and training runs are available upstream.
