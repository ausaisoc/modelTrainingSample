# EscarpmentLLM 100M training notes

[1 January 2027 research update](../benchmarks/v1.1.md) compares V1 chat with December and January V1.1. [V1.1 on Hugging Face](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M-v1.1) documents the January checkpoint. [Download the V1.1 weights](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M-v1.1/tree/main/chat) without signing in. The training data remain private.

**Research question.** How did instruction tuning change a small English model's predictions on conversational replies, continuous text and multiple-choice questions?

The largest measured change was on replies. Perplexity fell from 42.12 to 10.58. On continuous text it rose from 34.60 to 50.71. The four headline multiple-choice scores changed by less than 0.3 percentage points each. This is a paired observation from one training run. We cannot attribute the changes to any one part of the tuning recipe.

[Public checkpoints and inference instructions](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M) · [Evaluation data](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M/blob/d756edc28999ce9dd55578ed81c120d3dc6e4be8/evaluation.json) · [Training code](../rust-mlx/) · [Validation curve](validation.csv) · [Correct counts](accuracy.csv)

## What we trained

The 100,279,936-parameter decoder shares eight blocks across two passes. Six blocks use gated delta memory and two use sparse attention. Each token goes to two of eight routed experts and a gated shared expert. The 50,000-token byte-level BPE vocabulary and merge rules come from [TimeCapsuleLLM](https://github.com/haykgrigo3/TimeCapsuleLLM). The weights started from a random initialisation. The model has a 512-token context, including any prompt formatting and output.

We chose the `isolated` configuration after a [boundary test](../rust-mlx/EXPERIMENT.md#matched-checkpoint-comparison) with fixed weights. Changing earlier documents altered a later logit by as much as 0.93667 in the original configuration and 0.00000781 with isolation. The test measured leakage across packed documents. It did not establish which architecture would train to the lowest loss.

### Pretraining

We used 1,359 books, 134,072 Simple English Wikipedia articles and 233,075 English Wikipedia articles. The [data guide](../training/ENGLISH_DATA.md) describes the split and the [manifest](../data/manifests/expanded_sources.json) pins the source revisions. The training stream held 347,159,367 tokens. Each of 84,756 updates used eight 512-token windows. This gave 347,160,576 prediction targets. The loader used complete windows, then filled the last batch from another shuffle. That count includes repeated targets.

The Rust trainer used MLX and Metal on one M4 Max with 128 GiB of unified memory. The run used FP32, seed 42, an AdamW update with coefficients 0.9 and 0.95, epsilon 1e-8 and a global gradient norm limit of 1. Weight decay was 0.01 with an exemption for the tied embedding. The learning rate rose to 0.0003 over 100 updates, then followed a cosine schedule down to 0.00003. The router balancing loss had a coefficient of 0.01.

### Timing and recovery

| Interval | Elapsed time | What the clock covers |
|---|---:|---|
| Pretraining | 16 h 17 min 30 s | Continuation from the ten-step check through update 84,756, including an interruption |
| Instruction tuning | 6 h 09 min 06 s | Supervision, text replay and checkpoint writes |
| Initial evaluation | 7 min 14 s | Paired held-out scoring and colour recall |
| Recorded interval | 22 h 33 min 50 s | From the first continuation to the end of the initial evaluation |

The clock excludes data preparation, the first ten updates, earlier architecture trials and the later multiple-choice and export tests. The last recorded step before interruption was 76,440. The restart used the complete checkpoint at 76,000. At least 440 updates, or 1,802,240 target predictions, were repeated. The curve counts each retained step once.

The median of 8,479 retained throughput readings was 6,152 targets per second. That statistic describes logged intervals. Wall time also includes pauses. The largest logged MLX allocation was 13.76 GiB. System memory use includes other allocations.

### Validation during pretraining

Each checkpoint used the same 16 evenly spaced validation windows, with 8,192 targets in total. Cross-entropy is in natural log units per token. Perplexity is its exponential.

![Held-out cross-entropy for 171 retained validation points](validation.svg)

| Update | Retained targets | Cross-entropy | Perplexity |
|---:|---:|---:|---:|
| 500 | 2,048,000 | 5.5903 | 267.81 |
| 5,000 | 20,480,000 | 4.3267 | 75.69 |
| 20,000 | 81,920,000 | 3.9049 | 49.65 |
| 40,000 | 163,840,000 | 3.7583 | 42.88 |
| 60,000 | 245,760,000 | 3.6223 | 37.42 |
| 76,000 | 311,296,000 | 3.5595 | 35.14 |
| 84,756 | 347,160,576 | 3.5438 | 34.60 |

The lowest sampled loss was 3.5381 at step 83,500. We evaluated the scheduled final checkpoint. The difference is small and repeated use of these windows makes them unsuitable for an independent generalisation claim.

## Instruction tuning

We used one pass over 207,986 Smol-SmolTalk conversations and 487 locally prepared book exercises. The supervised loss covered 49,011,600 assistant targets, including end markers. After every five supervised updates we replayed one batch of pretraining text. This gave 26,060 supervised updates and 5,212 replay updates, or 31,272 in total. Replay contributed another 21,348,352 targets. The peak learning rate was 0.00002.

| Held-out measure | Base | Chat |
|---|---:|---:|
| Reply perplexity | 42.12 | 10.58 |
| Mixed text perplexity | 34.60 | 50.71 |
| Simple English Wikipedia perplexity | 21.93 | 32.82 |
| English Wikipedia perplexity | 37.60 | 56.07 |
| Book perplexity | 68.28 | 102.25 |
| First word correct on nine capital prompts | 0 | 1 |
| Four-way colour recall with no filler | 5/16 | 7/16 |
| Four-way colour recall with 384 filler tokens | 4/16 | 4/16 |

We scored 2,574,056 assistant targets over 11,176 held-out conversations. The three source-specific text samples each use 8,192 targets. The mixed row is a separate sample from the combined stream. Each stream has its own sampling positions. Reply prediction may reward familiar formatting. For example, the base model answered “Sydney” when asked to complete “The capital of Australia is”. Neither the nine prompts nor the colour checks provide precise estimates of factual knowledge or recall.

## Multiple-choice evaluation

The [headline table](../README.md#v1-benchmarks) uses raw accuracy on ARC-Easy and PIQA and character-normalised accuracy on ARC-Challenge and HellaSwag. The [counts](accuracy.csv) include both measures and all four models. We scored the same 58,032 answer options across 15,428 questions without demonstrations or a chat template. No option required truncation. V1 used Rust and MLX. Both comparison models used a separate MLX implementation. Each used its own tokenizer and FP32 arithmetic.

The largest raw gap was on ARC-Easy. V1 base got 793 of 2,376 questions right, compared with 1,531 for SmolLM2-135M. The chat checkpoint got 798 right. These totals alone cannot support a paired significance test. Training budgets and data differ, and we have not audited overlap between benchmark items and pretraining text.

## Export checks and next experiments

The [quantisation study](quantisation.md) compares four-bit, eight-bit and mixed weights with the same FP32 checkpoints.

The F32 GGUF matched the native engine's top token on 32 of 32 probes. The smaller Q8_0 files matched on 22. These are numerical checks on a small probe set. The separate 200-question validation subsets on the model card use different prompts and mean log probability per answer token. Do not mix those results with the full-split scores.

For a paper, retain per-question decisions to estimate paired uncertainty, repeat training across seeds, reserve fresh evaluation documents and compare replay against a matched run without replay. Hold the tokenizer, input windows, scoring rule and checkpoint fixed when testing quantisation. Report disk size, inference memory and throughput separately.

[V1.5 and V2](../benchmarks/README.md) have separate protocols. The V2 adapter pilot measures a change in cross-entropy over a frozen baseline. Its n-gram lookup experiment has no trained table in the reported results.
