# modelTrainingSample

## V2.1 results, 2 January 2027

[Speed, accuracy and matched Nanbeige comparison](benchmarks/v2.1-inference.md) · [Nanbeige reference scores](benchmarks/nanbeige.md)

V2.1 finished supervised fine-tuning and direct preference optimisation (DPO) on 1 January. On the full set of 15,428 questions, the supervised checkpoint answered 4,915 of 15,428 correctly and DPO answered 4,919 correctly. [See the paired comparison with January V1.1](benchmarks/v2.1.md). V2.1 weights and training data remain private.

## V1.1 supervised checkpoint, 1 January 2027

[V1.1 on Hugging Face](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M-v1.1) · [Run details and scores](benchmarks/v1.1.md) · [Aggregate results](benchmarks/benchmarks.json) · [Examples and corrections](benchmarks/v1.1-examples.md)

The January run finished 47,046 supervised updates on 313,635 conversations. It selected 4,791 correct answers on 15,428 multiple-choice questions, compared with 4,761 for V1 chat and 4,806 for December V1.1. Accuracy was 34.60% on ARC-Easy, 22.18% on ARC-Challenge, 54.57% on PIQA and 26.95% on HellaSwag. None of 39 generated factual replies matched the reference exactly. [Download the V1.1 weights](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M-v1.1/tree/main/chat) without signing in. The training data remain private.

### Try V1.1 in your browser

[Open the INT4 player](https://ausaisoc.github.io/modelTrainingSample/) · [Download the offline player and ONNX models](https://github.com/ausaisoc/modelTrainingSample/releases/tag/v1.1-int4) · [Source, speed tests and limitations](web-int4/)

The browser downloads about 82 MB on the first visit. Prompts and replies stay on your device. The player uses one CPU thread and a 512-token context. Quantisation can change answers. Check factual claims independently.

### Other training runs observed on 1 January 2027

- [V1.5](https://github.com/ausaisoc/modelTrainingSample/tree/port/rust-mlx-v1.5) continued mixed pretraining of the 350M model.
- V2.1 continued supervised training with five of eleven experts active. The [V2 branch](https://github.com/ausaisoc/modelTrainingSample/tree/port/rust-mlx-v2) documents the earlier dense pilot. V2.1 has no separate public branch.

See the [dated progress counts](benchmarks/README.md#training-status-on-1-january-2027). These are observations at the time of release.

## V1

The Australian AI Society trained [**EscarpmentLLM 100M**](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M) from scratch on English books and Wikipedia articles. This repository shows how to prepare text, train a looped mixture-of-experts model and tune it for short conversations. The full model has 100,279,936 parameters. A 3.57M version lets you test the pipeline on a CPU.

We trained and evaluated V1 with [Rust and MLX on Apple silicon](rust-mlx/README.md). The [CPU quick start](#try-a-short-run) uses PyTorch. Follow [V1.5 and V2](benchmarks/README.md) for the later runs and their results.

## V1 benchmarks

We tested all four checkpoints on the same 15,428 multiple-choice questions. Each model saw the question and possible answers without examples or a chat template.

| Checkpoint | ARC-Easy | ARC-Challenge | PIQA | HellaSwag |
|---|---:|---:|---:|---:|
| EscarpmentLLM 100M base | 33.38% | 22.53% | 55.01% | 26.57% |
| EscarpmentLLM 100M chat | 33.59% | 22.35% | 55.06% | 26.78% |
| SmolLM-135M | 61.62% | 28.67% | 68.61% | 42.60% |
| SmolLM2-135M | 64.44% | 29.61% | 68.44% | 43.12% |

ARC-Easy and PIQA use raw accuracy. For ARC-Challenge and HellaSwag, we divided each answer's log probability by its length in characters before choosing the highest score. The ARC test sets contain 2,376 Easy and 1,172 Challenge questions. The PIQA and HellaSwag validation sets contain 1,838 and 10,042 questions respectively.

Instruction tuning changed V1's accuracy by less than 0.3 percentage points on each of these measures. The larger change was in predicting replies on 11,176 held-out conversations. Reply perplexity fell from 42.12 to 10.58, while perplexity on 8,192 held-out prose tokens rose from 34.60 to 50.71. Lower perplexity means the model predicted the next token more reliably.

Both 135M models scored higher on all four tasks. The models differ in training data, training budget and tokenisation. We did not test for overlap between pretraining material and the benchmark questions.

Read the [training notes](trainingNotes/) for the learning curve, recovery timeline and evaluation counts. The [public model page](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M) includes the checkpoints, inference scripts and GGUF files.

### V1 quantisation benchmarks

Each [mixed pack](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M/tree/main/kquant-mixed) uses 78.0 MB for weights, down from 401.1 MB. We repeated the same questions with the same scoring rules. The figures in brackets show the change from FP32 in percentage points, calculated before rounding.

| Mixed checkpoint | ARC-Easy | ARC-Challenge | PIQA | HellaSwag |
|---|---:|---:|---:|---:|
| Base | 32.32% (−1.05) | 22.53% (0.00) | 54.73% (−0.27) | 26.51% (−0.06) |
| Chat | 33.42% (−0.17) | 22.01% (−0.34) | 55.06% (0.00) | 26.50% (−0.28) |

[Run the quantisation code](quantisation/) · [Compare accuracy and perplexity](trainingNotes/quantisation.md) · [Download the numerical results](benchmarks/v1-quantisation.json)

## Where this project comes from

**Our predecessor is [TimeCapsuleLLM](https://github.com/haykgrigo3/TimeCapsuleLLM) by Hayk Grigorian.** We use its historical source lists and [50,000-token London tokenizer](data/tokenizers/london/). We credit Hayk Grigorian and Hamed Yaghoobian for the [historical dataset](docs/TimeCapsuleLLM.cff).

The Australian AI Society added the looped mixture-of-experts decoder, the expanded English corpus, chat fine-tuning and paired evaluation. The new model starts from random weights. Its English data includes modern texts, so its answers cannot be used to infer what someone in nineteenth-century London would have known.

## Try a short run

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Run these commands from a fresh checkout.

```bash
git clone https://github.com/ausaisoc/modelTrainingSample.git
cd modelTrainingSample
EXP=training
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

Follow the [English data guide](training/ENGLISH_DATA.md) to fetch the pinned files, build the Wikipedia ZIP, screen the text and audit both splits. Once the audit passes, run the supervisor from the repository root.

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

The design draws on Sebastian Raschka’s [Qwen4 architecture notes](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/) and [looped depth sharing](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/). This independent text decoder uses its own checkpoint format. The [training reference includes a proposed 1.2B configuration](training/README.md).

## Limitations

V1 often gives incorrect factual answers. For example, the base model completed “The capital of Australia is” with “Sydney”. The training data can contain foreign phrases, bias and repeated passages. Check factual answers against an independent source.

## Code and data

The [repository guide](docs/REPOSITORY_STRUCTURE.md) explains where the code, tokenizer and data belong. The [MIT licence](LICENSE) covers the code. Data and model assets have separate provenance. See the [source manifest](data/manifests/expanded_sources.json) and the [data guide](training/ENGLISH_DATA.md) before redistribution. Cite this software using [CITATION.cff](CITATION.cff).
