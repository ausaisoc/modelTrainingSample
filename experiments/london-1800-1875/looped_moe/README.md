# modelTrainingSample training reference

Train a text decoder from scratch with the existing London v0.5 byte-level BPE. The default model has **100,279,936 unique parameters**. This experiment has its own checkpoint format and leaves the historical releases intact.

[TimeCapsuleLLM](https://github.com/haykgrigo3/TimeCapsuleLLM) by Hayk Grigorian supplied the historical experiments and tokenizer. The Australian AI Society added the looped decoder, English data pipeline and instruction tuning here.

Use the [English data guide](ENGLISH_DATA.md) for the main experiment. The scripts on this page default to the London starter. The scaling notes describe a possible 1.2B model.

## Run the historical starter experiment

Use Python 3.12. The code selects CUDA, Apple Metal (MPS), then CPU in that order. Pass `--device cpu` for a portable check.

```bash
EXP=experiments/london-1800-1875/looped_moe
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r "$EXP/requirements.txt"

python scripts/fetch_gutenberg.py
python "$EXP/prepare.py"
python -m unittest discover -s "$EXP"
python "$EXP/train.py" --count
```

With an existing environment and prepared data, start with the next section. The tiny preset uses 3.57M parameters, a 64-token context and the same training code.

```bash
python "$EXP/train.py" --preset tiny --steps 5
python "$EXP/sample.py" outputs/looped-tiny/latest.pt --tokens 16
```

### Train the 100M model

```bash
python "$EXP/train.py" --stop-after 10
python "$EXP/train.py" --resume
python "$EXP/sample.py" outputs/looped-100m/latest.pt --prompt "The streets of London" --tokens 80
```

The first command pauses after ten updates of the full schedule. Skip `--stop-after 10` for an uninterrupted run. Use `--run outputs/another-name` for a separate experiment. To resume, point the trainer at the same run directory and data. Keep the tokenizer and all training settings, including any explicit `--steps`. Each checkpoint replaces the previous one atomically after validation. Reserve about 2.5 GB of disk for the current and temporary 100M checkpoints.

- Defaults use FP32 AdamW, a peak learning rate of 0.0003, linear warmup, cosine decay, gradient clipping at 1.0 and router balancing weighted by 0.01.
- Each update uses two sequences of 512 tokens accumulated four times, or 4,096 prediction targets. Lower `--batch` to 1 and raise `--accum` to 8 for less activation memory. Use `--length 128` for a cheaper test.
- By default one shuffled sweep of full windows rounds up to a complete update, about 1,013 updates on the starter set. Specify `--steps` at the start to change the schedule. Each new sweep reshuffles the windows.
- Every 100 steps and at a planned stop, validation samples up to eight evenly distributed batches from the held-out stream. Reported cross-entropy and perplexity exclude the router loss. Compare runs using the same validation settings. Watch for divergence between training and validation loss before repeating this small dataset.
- Sampling recomputes the trailing training window for each new token. Use `--temperature 0` for greedy decoding. A few updates only verify the pipeline.

## Books and provenance

The [manifest](../../../data/manifests/gutenberg_london.csv) lists 16 Project Gutenberg IDs, authors, titles, split assignments, start lines and SHA-256 checksums. The [downloader](../../../scripts/fetch_gutenberg.py) builds individual URLs on the [University of Kent mirror](https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/), for example [Great Expectations](https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/1/4/0/1400/1400-0.txt) ([catalog record](https://www.gutenberg.org/ebooks/1400)). It caches originals in `data/raw/gutenberg/` and checks each edition before trimming it. If a checksum changes, inspect the new edition and update the start line and hash together. Start lines are one-based after removing Gutenberg markers and surrounding whitespace.

The 14 training books include Dickens, Thackeray, Collins, Austen, Charlotte and Emily Brontë, Eliot, Gaskell and Shelley. *Emma* and *A Tale of Two Cities* are reserved in full. The initial split gives 4,149,014 training and 417,435 validation tokens. The tokenizer was trained separately in the older project, so this split only guarantees separation for this pretraining run.

These are British novels from the target period, including settings outside London and transcriptions of later editions. The cleaner removes Gutenberg wrappers, front matter, common illustration labels and selected editorial material. Line wrapping and some editorial content may remain. This is a pilot corpus for checking training and overfitting. It is too small and narrow to establish historical fidelity or fully train a 100M language model.

For your own selection, put one UTF-8 text per file in `train/` and `val/` under a source directory. Split related editions together. Exact duplicate books are rejected. Preparation packs books with an EOS token between them into memory-mapped uint16 streams. Windows can cross book boundaries within a split.

```bash
python "$EXP/prepare.py" --source data/raw/my-books --output data/processed/my-books
python "$EXP/train.py" --data data/processed/my-books --run outputs/my-books
```

## How the decoder works

The design combines the [Qwen4 text decoder](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/) with [fixed depth sharing](https://sebastianraschka.com/llm-architecture-gallery/looped-depth-sharing/).

1. Embed tokens and open four residual streams. Each [gated read](https://sebastianraschka.com/llm-architecture-gallery/gated-residuals/) normalizes each stream and mixes channels. Learned scalar gates write updates back separately.
2. Run two distinct groups of three Gated DeltaNet layers and one grouped-query [sparse attention](https://sebastianraschka.com/llm-architecture-gallery/qwen-sparse-attention/) layer. The delta rule uses causal depthwise convolution and chunked recurrent updates. Attention has eight query heads, two KV heads, QK normalization, RoPE and output gating.
3. Every layer routes each token to two of eight SwiGLU experts plus a gated shared expert. Only selected rows go through each routed expert. A load-balancing loss discourages router collapse.
4. Feed the resulting streams through those **same eight layers** a second time. Each layer call starts its own sequence state. A final read and normalization feed the tied vocabulary projection.

The two passes give 16 layer applications. **60,171,904 parameters per token per pass** counts the full tied output matrix and all shared weights once, plus selected experts. Routing may change on pass two. More passes increase compute and training activation memory without adding weights.

This compact adaptation omits vision, extra n-gram tables and multi-token prediction. The learned indexer selects up to 32 complete four-token blocks plus the causal tail. Selected scores also bias attention so the indexer learns directly from the language loss. A dense masked kernel implements sparse visibility, so attention memory still grows quadratically. The reference expert dispatcher also synchronizes with the host for group sizes.

## Scaling notes for a future 1.2B run

[TimeCapsuleLLM v2](https://github.com/haykgrigo3/TimeCapsuleLLM) provides the size target. A new run would need its own weights. Keep the current preset as the baseline and compare validation loss, routing utilization, tokens per second and peak memory at matched token budgets.

| Setting | Current | Candidate |
|---|---:|---:|
| Width | 512 | 1,024 |
| Distinct layers × passes | 8 × 2 | 16 × 2 |
| Query / KV heads | 8 / 2 | 16 / 4 |
| Routed experts / selected | 8 / 2 | 16 / 2 |
| Shared experts per layer | 1 | 1 |
| Expert hidden width | 544 | 1,248 |
| Total parameters | 100,279,936 | 1,207,979,264 |
| Active per token per pass | 60,171,904 | 349,195,520 |

Recalculate the candidate on PyTorch's meta device without allocating the weights.

```bash
PYTHONPATH="$EXP" python - <<'PY'
import torch
from model import Config, LoopedLM
with torch.device("meta"):
    cfg = Config(width=1024, layers=16, heads=16, kv_heads=4, experts=16, hidden=1248)
    print(LoopedLM(cfg).counts())
PY
```

Set aside a validation sample before scaling. As you add texts, remove duplicates and check which places and periods they cover. Profile an intermediate width first. At 1.208B, FP32 parameters, gradients and two Adam moments alone require about 18 GiB before activations, logits, optimizer temporaries and allocator overhead. Budget about 13.5 GiB per full training checkpoint plus space for a temporary copy. Benchmark activation checkpointing and mixed precision with FP32 recurrent updates. For longer contexts, prioritize a sparse kernel, grouped expert dispatch and separate per-pass caches. Consider sharding optimizer state if memory is tight. Choose the learning rate and schedule with a short pilot on the expanded data.

## Instruction tuning and chat

The [instruction builder](instruct.py) uses the same book split as pretraining. It writes messages-style JSONL, source offsets and checksums under `data/processed/looped_instruct/`. Offsets index the whitespace-normalized cleaned book in Python characters. They identify the passage used for an example, including the inspiration for creative writing.

The first build has 711 training conversations, including 173 with a follow-up, and 106 validation conversations, including 26 with a follow-up. It combines three kinds of examples.

- Codex wrote 42 training conversations and six validation conversations in [readings.json](readings.json). These include passage interpretation, book questions and original writing. The writing samples are inventions.
- [glossary.json](glossary.json) provides short glosses for words found in the books. These are common meanings and can miss a sense in context.
- Rule-based prompts use speaker attributions, exchanges, word restoration and paragraph continuations. Their targets are substrings of the books. A pattern can still misidentify a speaker, and several continuations or missing words can be plausible.

External references were [LiteraryQA](https://huggingface.co/datasets/sapienzanlp/LiteraryQA) for narrative questions, [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) and [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) for message formatting and [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) for instruction variety. No external dataset rows were mixed into training. The instruction set introduces contemporary, synthetic text into the chat variant. Keep the base checkpoint for historical research.

### Running the stages manually

Run from the repository root after the 100M pretraining schedule finishes. The paths below assume the base run is in `outputs/check-100m`. Let any active overnight supervisor finish before starting another job.

```bash
EXP=experiments/london-1800-1875/looped_moe
source .venv/bin/activate
python "$EXP/verify_architecture.py" outputs/check-100m/latest.pt
python "$EXP/instruct.py"
python "$EXP/posttrain.py"
python "$EXP/benchmark.py"
python "$EXP/chat.py" --prompt "What is Pip’s full name in Great Expectations?"
python "$EXP/chat.py"
```

The trainer runs two epochs of eight conversations per batch with a peak learning rate of 0.00002. Only assistant tokens and their end-of-turn markers contribute to loss. Padding, reader messages and role prefixes are masked. The 512-token limit covers the entire exchange. The base checkpoint stays intact. Intermediate optimizer state is saved every 40 updates. A matching completed chat run is reused. In interactive chat use `/quit` to exit. Earlier turns drop out as context fills.

### Historical overnight job

The local [supervisor](overnight.py) runs under macOS launchd and caffeinate for this run only. It waits for the initial trainer to exit, resumes the original schedule in workers of up to 75 steps, checks architecture and completion, then runs tuning and benchmarks. It retries a failed subprocess once. The deadline uses local time and the job needs the Mac awake and logged in. No credentials or uploads are needed.

See `outputs/instruct-100m/status.txt` and `outputs/instruct-100m/overnight.log` for progress. The initial trainer's log is in `outputs/check-100m/training.log`. Steps above the last saved checkpoint in that first log may be replayed by the supervisor.

The final chat weights go to `outputs/instruct-100m/chat.pt`. The [benchmark](benchmark.py) writes `report.md` and `scores.json` alongside them. It compares both models on the same 8,192 held-out book targets and all held-out assistant responses, 24 speaker identifications, 12 missing words and six free-response examples. Shared templates and a small validation set make these diagnostic checks. Inspect the generated samples before drawing conclusions about conversational quality.
