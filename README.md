# modelTrainingSample

Train a small English language model from scratch with the Australian AI Society. Start with 16 books, then add Wikipedia and more books for the full run. The full experiment uses **100,279,936 parameters**. A 3.57M-parameter preset lets you test the pipeline on a CPU.

On Apple silicon, follow the [Rust and MLX guide](rust-mlx/README.md) to train a model or run a checkpoint. The commands below use PyTorch.

## Where this project comes from

**Our predecessor is [TimeCapsuleLLM](https://github.com/haykgrigo3/TimeCapsuleLLM) by Hayk Grigorian.** Its historical London experiments, source lists and 50,000-token byte-level BPE tokenizer are preserved here. We credit Hayk Grigorian and Hamed Yaghoobian for the [historical dataset](docs/TimeCapsuleLLM.cff).

The Australian AI Society added the looped mixture-of-experts decoder, the expanded English corpus, chat fine-tuning and paired evaluation. The new model starts from random weights. Its English data includes modern texts, so its answers cannot be used to infer what someone in nineteenth-century London would have known.

## Try a short run

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run these commands from a fresh checkout.

```bash
git clone --branch port/rust-mlx-metal https://github.com/ausaisoc/modelTrainingSample.git
cd modelTrainingSample
EXP=experiments/london-1800-1875/looped_moe
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r "$EXP/requirements.txt"
python scripts/fetch_gutenberg.py
python "$EXP/prepare.py"
python -m unittest discover -s "$EXP"
python "$EXP/train.py" --preset tiny --device cpu --steps 5
python "$EXP/sample.py" outputs/looped-tiny/latest.pt --tokens 16
```

This exercise checks data preparation, gradient updates, checkpoint writing and sampling. Five updates are too few to learn coherent prose. The starter uses 14 training books and two held-out books. For the language-screened run, use the expanded pipeline below.

## Train the English model

Follow the [English data guide](experiments/london-1800-1875/looped_moe/ENGLISH_DATA.md) to fetch the pinned files, build the Wikipedia ZIP, screen the text and audit both splits. Once the audit passes, run the supervisor from the repository root.

```bash
python -u "$EXP/english_run.py"
```

| Stage | Inputs | Output |
|---|---|---|
| Pretraining | 347,159,367 tokens from 1,359 Gutenberg works and 367,147 Wikipedia articles | `outputs/english-100m/latest.pt` |
| Instruction tuning | 207,986 Smol-SmolTalk conversations and 487 locally generated examples | `outputs/english-chat/chat.pt` |
| Evaluation | A fixed sample of the held-out text and 11,176 held-out conversations | `outputs/english-chat/report.md` |

The supervisor resumes matching checkpoints. For interactive chat after tuning, run `python "$EXP/chat.py" --checkpoint outputs/english-chat/chat.pt`. The model has room for 512 tokens including the reply. Use short prompts.

## How the decoder works

The same eight blocks process the hidden state twice. This gives 16 block applications while storing one set of eight blocks. Each block routes a token to two of eight experts and runs a shared expert. Six blocks use gated delta updates and two use sparse attention. The model activates about 60.2 million parameters per token per pass.

The design draws on Sebastian Raschka’s [Qwen4 architecture notes](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/) and [looped depth sharing](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/). This independent text decoder uses its own checkpoint format. The [training reference includes a proposed 1.2B configuration](experiments/london-1800-1875/looped_moe/README.md).

## Interpret the results

The benchmark compares base and instruct weights on identical prompts. Lower reply perplexity means better prediction of held-out answers. It can also reflect learning a repeated template. Read sample outputs before drawing conclusions about accuracy. Language screening may miss foreign phrases, and the model can reproduce bias, invent facts or repeat training text.

## Code and data

The [repository guide](docs/REPOSITORY_STRUCTURE.md) separates the current experiment from historical files. The [MIT licence](LICENSE) covers the code. Data and model assets have separate provenance. See the [source manifest](data/manifests/expanded_sources.json) and the [data guide](experiments/london-1800-1875/looped_moe/ENGLISH_DATA.md) before redistribution. Cite this software using [CITATION.cff](CITATION.cff).
