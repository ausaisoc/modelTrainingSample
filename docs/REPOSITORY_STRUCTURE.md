# Finding your way around modelTrainingSample

Start with the [quick run](../README.md). The historical folder name in the paths below reflects the origin of the tokenizer. The main experiment also uses modern English.

| Path | Purpose |
|---|---|
| [looped_moe](../experiments/london-1800-1875/looped_moe/) | PyTorch training and chat examples with tests |
| [rust-mlx](../rust-mlx/) | Train and evaluate on Apple silicon or export weights for inference |
| [English data guide](../experiments/london-1800-1875/looped_moe/ENGLISH_DATA.md) | Rebuild the English datasets, check splits and resume a run |
| [Source manifests](../data/manifests/) | Book IDs, archive lists, pinned revisions and file checksums |
| [Download scripts](../scripts/) | Download the starter books and larger collections |
| [London tokenizer](../experiments/london-1800-1875/v0.5/v0.5/tokenizer_london/) | Vocabulary and merge rules used by both presets |
| [Historical dataset citation](TimeCapsuleLLM.cff) | Original authorship and dataset links |

## Generated files

Run all commands from the repository root. Downloads go under `data/raw/`. Builders write `data/processed/`. The current model uses `english_expanded` and `instruct_expanded`. The London starter uses `looped_moe` and `looped_instruct`. Each pair has separate training and validation files.

Checkpoints and reports live under `outputs/`. To resume a run, use the same tokenizer and settings as the checkpoint. The PyTorch workflow writes a completion marker only when training, architecture verification, instruction tuning and evaluation have succeeded. Keep credentials and generated files out of Git.

## Historical material

The other version folders under [experiments](../experiments/), the original artwork in [assets](../assets/) and historical source lists came from [TimeCapsuleLLM](https://github.com/haykgrigo3/TimeCapsuleLLM). Version numbers there refer to that project. The proposed 1.2B model in the training reference has yet to be trained here.
