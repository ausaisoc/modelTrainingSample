# V2 adaptation pilot

[See the latest V2 measurements](../benchmarks/v2.md). This run adapts a frozen, two-pass decoder on Apple silicon. The base model uses 22 layers, width 3,072, 48 query heads, eight key/value heads and a 128-wide head. Each pass uses the same weights and adapters.

The trainer learns rank-16 updates to the query, value and output projections with a scale of two. It keeps the frozen weights in BF16 and the adapter weights and optimiser state in FP32. One update accumulates gradients over 8,192 targets. The pilot covers 4,194,304 targets over 512 updates.

## Build and test

Follow the [MLX build instructions](../rust-mlx/README.md#build-and-test) once. Then run these commands from the repository root.

```sh
bash v2/build.sh
rustc --edition=2021 --test v2/pilot.rs -o .build/v2/tests
.build/v2/tests
```

The test checks the evaluation summary without loading weights. The trainer is specific to the checkpoint layout described below. It never downloads a model.

## Prepare a local run

Use a fresh directory under `outputs/` for each run. Keep all inputs and checkpoints there. The repository includes the trainer and aggregate measurements. Supply your own compatible weights, tokenizer mask and encoded records.

| Local input | Required format |
|---|---|
| `base/model-00001-of-00002.safetensors` and `base/model-00002-of-00002.safetensors` | Two verified BF16 shards with 201 tensors in total and a separate language model head |
| `live.mask` | 166,144 bytes. A value of one allows the corresponding token ID. The loader also accepts 166100 at the start and 166101 at the end of a record. |
| `pilot/train.bin` and `pilot/val.bin` | Little-endian unsigned 32-bit integers. Each record contains a group index, a target count from 1 to 512 and one more token ID than the target count. |
| `recipe` | A 64-character hexadecimal digest identifying the weights, mask, data and settings. Use the same inputs when resuming. |

Use group indices 0 through 4 for general, domain, history, reference and technical validation. Represent every group in validation. Group 5 is reserved for training. Keep the validation records separate from training.

## Run and compare

```sh
bin="$PWD/.build/v2/pilot-run"
cd outputs/v2
"$bin" inspect
"$bin" pilot
cd ../..
python benchmarks/render.py v2 outputs/v2/benchmarks.json
```

The first evaluation establishes the baseline. The pilot checks validation loss at step 32 and every 64 updates thereafter. It stops for review if general loss rises more than 5% over baseline or another group rises more than 15%. Inspect any `hold` marker before resuming.

Run the same command in the same directory to resume from `latest.safetensors`. The final `adapter.safetensors` contains the learned updates. It requires the matching frozen weights for inference. Use the [report guide](../benchmarks/README.md) to update the V2 table.

## N-gram memory experiment

The [indexing code](ngrams.rs) computes four bigram and four trigram rows from the tokens seen so far. It resets on a document boundary or a disallowed token. Both passes would read the same indices. Run the standalone tests with `rustc --edition=2021 --test v2/ngrams.rs -o .build/v2/ngrams-test && .build/v2/ngrams-test`.

The current pilot trains only the low-rank adapters. The proposed eight banks of 65,536 rows with 32 BF16 features would add 16,777,216 parameters and 32 MiB of weights before projection. A future run needs to train the table, gate and projection together and compare held-out results with the adapter-only baseline. No reported score includes n-gram memory.
