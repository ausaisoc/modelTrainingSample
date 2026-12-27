# How much accuracy did the 78 MB weights cost?

The mixed pack cut each V1 weights file from 401.1 MB to 78.0 MB. The base model lost 25 correct answers on ARC-Easy, a drop of 1.05 percentage points. On the other seven comparisons across base and chat, the largest drop was 0.34 points. Readers who can spare another 30.5 MB per checkpoint can use Q8_0, which preserved more of the original model's next-token predictions in our prose test.

[Download the mixed packs](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M/tree/main/kquant-mixed) · [Accuracy counts](quantisation-accuracy.csv) · [Text measurements](quantisation-text.csv) · [Full results and weight hashes](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M/blob/main/quantisation.json)

## Accuracy on the same questions

We used the [V1 scoring rules](README.md) and the same 15,428 questions for each checkpoint. The Rust scorer ran the mixed weights after expansion to FP32. It scored all 58,032 answer options without truncation. Neither checkpoint received demonstrations or a chat template.

| Checkpoint | Task | FP32 correct | Mixed correct | FP32 | Mixed | Change in percentage points |
|---|---|---:|---:|---:|---:|---:|
| Base | ARC-Easy | 793/2,376 | 768/2,376 | 33.38% | 32.32% | −1.05 |
| Base | ARC-Challenge | 264/1,172 | 264/1,172 | 22.53% | 22.53% | 0.00 |
| Base | PIQA | 1,011/1,838 | 1,006/1,838 | 55.01% | 54.73% | −0.27 |
| Base | HellaSwag | 2,668/10,042 | 2,662/10,042 | 26.57% | 26.51% | −0.06 |
| Chat | ARC-Easy | 798/2,376 | 794/2,376 | 33.59% | 33.42% | −0.17 |
| Chat | ARC-Challenge | 262/1,172 | 258/1,172 | 22.35% | 22.01% | −0.34 |
| Chat | PIQA | 1,012/1,838 | 1,012/1,838 | 55.06% | 55.06% | 0.00 |
| Chat | HellaSwag | 2,689/10,042 | 2,661/10,042 | 26.78% | 26.50% | −0.28 |

For ARC-Easy and PIQA we chose the answer with the highest total log probability. For ARC-Challenge and HellaSwag we divided by the number of characters in each answer first. Changes use the original counts before rounding. Equal totals can conceal changes in which questions the model answered correctly. We did not test statistical significance or conversational quality.

## What changed in the next-token predictions?

We used 12 of the 16 fixed validation windows from [the training run](README.md). Four contained a document boundary inside the input. We left those out because the portable scorer treats a window as a single document. This gives 6,144 targets and explains why the FP32 figures differ from the earlier 8,192-target test.

Perplexity measures how well the model predicted the actual text. We also measured how much each predicted distribution differed from FP32 using mean forward KL divergence in nats per token. Lower values are better for both measures. The last two columns count how often the most likely token stayed the same.

| Weights | MB | Base perplexity | Chat perplexity | Base KL | Chat KL | Base agreement | Chat agreement |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 401.1 | 37.56 | 55.17 | 0 | 0 | 100% | 100% |
| Four-bit | 58.0 | 134.66 | 296.40 | 1.24978 | 1.66762 | 59.70% | 49.33% |
| Four-bit, calibrated | 58.0 | 75.92 | 137.83 | 0.72619 | 0.94655 | 63.64% | 58.06% |
| Mixed | 78.0 | 38.52 | 59.95 | 0.02391 | 0.08821 | 91.89% | 86.04% |
| **Mixed, calibrated** | **78.0** | **38.35** | **59.14** | **0.01943** | **0.07019** | **92.64%** | **87.29%** |
| Q8_0 GGUF | 108.5 | 37.87 | 58.40 | 0.01262 | 0.06036 | 94.89% | 90.17% |

At the same mixed file size, calibration reduced KL divergence by 18.8% for base and 20.4% for chat. Changing which matrices used eight bits made the larger difference. For example, chat perplexity fell from 137.83 to 59.14 when we moved from calibrated four-bit weights to calibrated mixed weights. The extra 20 MB brought the predictions much closer to FP32 on these windows. We released the calibrated mixed packs.

## How we fitted the weights

The [KQuant article](https://www.reddit.com/r/LocalLLaMA/comments/1xu9onk/kquant_new_quantization_technique_37_better/) describes fitting each group's scale and offset and spending extra bits on selected layers. Its headline result concerns prediction divergence on another model. We wrote an independent [MLX implementation](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M/blob/9f95bd6ce44bf4f3ae6a2b0c6bc8b56d7af5250c/fit_affine.py) and call these packs KQuant-inspired. They use the V1 affine format. A GGUF reader expecting Q4_K cannot load them.

1. We took eight evenly spaced 512-token inputs from the V1 training stream. The 4,096 calibration tokens came from training, separate from the validation windows and benchmark prompts.
2. We accumulated squared inputs for each channel across both passes, separately for each expert. For the tied output weights we used the final hidden states. To keep a small contribution from less active channels, we divided the channel totals by their mean, multiplied by 0.97 and added 0.03. Channels in an unused expert received equal weights.
3. Each group held 64 weights, or 32 when the row width was a multiple of 32 only. We kept the default MLX fit as a candidate. Starting at 100%, 94% and 87% of the range, we alternated rounding the codes and refitting the scale and offset by weighted least squares. We tested four rounds per starting range and kept the lowest weighted squared error after rounding scales and offsets to FP16.
4. We stored 60,198,912 weights at four bits and 40,001,536 at eight bits. The latter include the tied embedding, sequence mixers and gate projections. The remaining 79,488 parameters stayed in FP32. Including overhead, the file takes 6.22 bits per parameter. Sizes here use decimal MB and exclude the tokeniser.

## Repeat the tests

Follow the [model setup](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M#run-a-checkpoint) first. From the download directory, these commands run the portable scorer. Replace `base` with `chat` to test the other checkpoint. The first ten questions per task give a quick installation check. Remove `--limit 10` for the full splits.

```sh
python -m pip install pyarrow
hf download au-ai-soc/EscarpmentLLM-100M --include 'base/*' --include 'chat/*' --include 'kquant-mixed/*' --local-dir .
python zero_shot.py base --limit 10
python zero_shot.py kquant-mixed/base --limit 10
```

To repeat the calibration on Apple silicon, use the original token streams from the [V1 data preparation guide](../training/ENGLISH_DATA.md). Substitute their local paths and choose a fresh output directory.

```sh
python -m pip install mlx==0.33.0
python fit_affine.py base /path/to/train.bin rebuilt --full-stream --profiles plain calibrated mixed-plain mixed
python compare_affine.py base /path/to/val.bin rebuilt/plain/base rebuilt/calibrated/base rebuilt/mixed-plain/base rebuilt/mixed/base --out base-score.json
python run.py --stage base --format KQuant --metal --prompt "The river flows through" --tokens 24
```

The packed Metal runner and the expanded version of the same mixed weights chose the same top token on 32 of 32 probes across both checkpoints. These probes checked the implementation. The agreement columns above compare with the original FP32 checkpoint. Small numerical differences between runners can change close decisions. We have measured file size and prediction quality. Peak memory and sustained generation speed still need separate tests.
