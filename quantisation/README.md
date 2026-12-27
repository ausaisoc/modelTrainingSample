# Run and evaluate the V1 quantised models

Each [mixed pack](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M/tree/main/kquant-mixed) holds 78.0 MB of weights. On the four benchmarks, the largest drop from FP32 was 1.05 percentage points for base and 0.34 for chat. The [research notes](../trainingNotes/quantisation.md) give the task scores, calibration method and comparison with Q8_0 and four-bit weights. The [results file](../benchmarks/v1-quantisation.json) includes the counts and file hashes.

## Try a prompt

Start at the repository root with Python 3.12. The first run downloads the requested checkpoint and checks the files against [checksums.json](checksums.json). It needs no training data.

```sh
cd quantisation
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --stage chat --format KQuant --prompt "Why do rivers flood?" --tokens 24
```

On Apple silicon, the following command uses MLX to multiply the packed matrices directly. The CPU runner expands them in memory. Omit `--prompt` for an interactive session.

```sh
python -m pip install mlx==0.33.0
python run.py --stage base --format KQuant --metal --prompt "The river flows through" --tokens 24
```

The [KQuant article](https://www.reddit.com/r/LocalLLaMA/comments/1xu9onk/kquant_new_quantization_technique_37_better/) inspired this implementation. Our mixed files use MLX affine groups. Use the V1 runner to open them. For the original weights or the GGUF exports, change `--format` to `safetensors`, `F32` or `Q8_0` and omit `--metal`.

## Reproduce the accuracy table

Stay in this directory. Download the four checkpoints into the ignored output directory. The scorer verifies the question files against pinned hashes and prints aggregate results.

```sh
python -m pip install pyarrow
hf download au-ai-soc/EscarpmentLLM-100M --revision 9f95bd6ce44bf4f3ae6a2b0c6bc8b56d7af5250c --include 'base/*' --include 'chat/*' --include 'kquant-mixed/*' --local-dir ../outputs/v1
python zero_shot.py ../outputs/v1/kquant-mixed/base --limit 10
```

For the Rust scorer, [build the MLX executable](../rust-mlx/README.md#build-and-test) from this checkout first. Run the following commands from `quantisation/`. Each run covers 15,428 questions. The script expands the weights into a temporary FP32 file and asks the Rust engine for the total negative log probability of each answer. Omit `--mlx` and its argument for CPU scoring.

```sh
for stage in base chat
do
  python zero_shot.py "../outputs/v1/$stage" --mlx ../rust-mlx/target/release/looped-mlx
  python zero_shot.py "../outputs/v1/kquant-mixed/$stage" --mlx ../rust-mlx/target/release/looped-mlx
done
```

Use `acc` for ARC-Easy and PIQA and `acc_norm` for ARC-Challenge and HellaSwag. The smaller 400-question check uses different prompts and averages log probability per token. To repeat that check, run `python prepare_choices.py ../outputs/choices.jsonl` once, then `python benchmark.py ../outputs/v1/kquant-mixed/base ../outputs/choices.jsonl`.

## Fit a pack and test the codec

[fit_affine.py](fit_affine.py) uses the original training stream to fit scale and offset values. [compare_affine.py](compare_affine.py) measures next-token agreement, perplexity and forward KL divergence on validation text. Follow the [calibration instructions](../trainingNotes/quantisation.md#repeat-the-tests) with the paths to your local streams.

Run `python -m unittest discover -v` here for the offline tests. They check code packing, scoring and the published counts. The MLX calibration test runs only when MLX is installed.
