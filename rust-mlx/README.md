# modelTrainingSample on Apple silicon

The Rust trainer reads the same [English data](../experiments/london-1800-1875/looped_moe/ENGLISH_DATA.md) as the PyTorch experiment. Rust builds the graph and selects each training batch. The scorer and decoder share the London tokenizer. [bridge.cpp](bridge.cpp) maps graph operations to the MLX C++ API, computes gradients and AdamW updates and reads and writes SafeTensors. Metal is required. The build compiles MLX and its Metal kernels locally with CUDA and Python bindings disabled.

For the 350M model and two billion training targets, see [V1.5 on Apple silicon](V15.md).

## Build and test

Start in the repository root on an Apple silicon Mac. Install Git and CMake, stable Rust 1.99 or later, and Xcode with the Metal toolchain. The first build downloads sources. If Xcode is missing its Metal compiler, install it with `xcodebuild -downloadComponent MetalToolchain`.

```bash
bash rust-mlx/build.sh
bin=rust-mlx/target/release/looped-mlx
"$bin" count
cargo test --manifest-path rust-mlx/Cargo.toml --locked --release
```

Keep the generated `mlx.metallib` alongside the executable. No prebuilt model or MLX binary is required. The [build script](build.sh) checks the MLX v0.33.0 source revision. Cargo.lock pins the Rust dependencies.

## Architecture and reference checks

The `full` model stores 100,279,936 parameters. The `small` diagnostic model stores 9,992,608 using width 128 and expert hidden size 96. Both have eight physical blocks, two full passes, four residual streams, six gated delta mixers, two sparse attention mixers, two selected experts out of eight, a shared expert and a tied 50k embedding. The input window is 512 tokens. Both configurations pack each layer's expert matrices along a leading expert dimension.

For the optional reference test, install `torch`, `tokenizers` and `safetensors` in your Python environment. It builds seeded PyTorch weights, compares all 50,000 final logits on a 160-token input, checks that additional right padding has no effect, and compares loss, routing balance and the global gradient norm. The test uses a disposable in-memory update. These checks cover the original architecture.

```bash
for size in small full; do
  python rust-mlx/parity.py --size "$size" --out ".build/$size"
  "$bin" verify --size "$size" --reference ".build/$size"
done
```

On the reference fixtures the maximum absolute logit differences were 0.00000096 for small and 0.00000567 for full. TF32 is disabled to avoid changing close router decisions. Fresh runs can diverge because the backends initialise weights and shuffle examples differently. The kernels can also sum values in a different order.

## Run the 100M base and instruct pipeline

After the [English datasets](../experiments/london-1800-1875/looped_moe/ENGLISH_DATA.md) have been built and audited, the macOS launcher starts one isolated 100M model under your logged-in user. Keep the Mac powered and logged in. Pretraining, instruction tuning with natural-text replay and paired evaluation run sequentially. See the [architecture review and controlled comparison](EXPERIMENT.md).

```bash
bash rust-mlx/launch.sh isolated
run=outputs/mlx-100m-isolated
tail -f "$run/training.log"
```

Check `status.txt` for the current stage. The log shows loss and gradient norm alongside throughput, estimated time remaining and peak memory. Re-run the launcher after an interruption to resume the matching checkpoint. It refuses a concurrent duplicate. When complete, the run directory contains `latest.safetensors`, `chat.safetensors`, `base.json`, `chat.json` and a `complete` marker. Checkpoints include optimizer moments. Keep these training artifacts outside Git. The experimental pipeline has no upload step.

For a manual run instead, execute these commands in order. For interrupted training, add `--resume` to the corresponding stage. For an early checkpoint test, use the base checkpoint with `infer` and omit `--chat`.

```bash
bin=rust-mlx/target/release/looped-mlx
run=outputs/mlx-100m-isolated
"$bin" train --size isolated --run "$run"
"$bin" tune --size isolated --run "$run" --base "$run/latest.safetensors" --replay
"$bin" score --size isolated --checkpoint "$run/latest.safetensors"
"$bin" score --size isolated --checkpoint "$run/chat.safetensors"
"$bin" infer --size isolated --checkpoint "$run/chat.safetensors" --chat \
  --prompt "What makes a river flow?" --tokens 40
```

## Run a model without the training data

Export a saved checkpoint into a new directory. The exporter copies the London tokenizer and writes the model weights without the Adam moments. It reloads the bundle and compares all 50,000 next-token logits on a test prompt before reporting success.

```bash
bin=rust-mlx/target/release/looped-mlx
run=outputs/mlx-100m-isolated
"$bin" export --checkpoint "$run/latest.safetensors" --out outputs/base-bundle
"$bin" infer --bundle outputs/base-bundle --prompt "The river flows" --tokens 32
```

After instruction tuning, export the chat checkpoint separately. The bundle records the model preset and training step. The decoder applies the Reader and Tutor prefixes automatically for a chat bundle.

```bash
"$bin" export --checkpoint "$run/chat.safetensors" --out outputs/chat-bundle
"$bin" infer --bundle outputs/chat-bundle --prompt "What makes a river flow?" --tokens 40
```

To run elsewhere, build the executable on the target Mac and copy the whole bundle directory. Keep `mlx.metallib` next to the executable. The loader checks the weights and tokenizer against their SHA-256 digests. Use the original checkpoint to resume training.

## Original training recipe

After preparing both English splits, use the following commands for a bounded run and resume. The checkpoint stores FP32 weights, both moments, global step and the full recipe including data checksums. Reuse the same batch size when resuming. A lock excludes simultaneous writers. Keep about 3 GB free per full run for atomic checkpoint replacement.

```bash
"$bin" train --size full --run outputs/mlx-100m --stop-after 10
"$bin" train --size full --run outputs/mlx-100m --resume
"$bin" score --size full --checkpoint outputs/mlx-100m/latest.safetensors --limit 16
"$bin" infer --size full --checkpoint outputs/mlx-100m/latest.safetensors \
  --prompt "The river flows" --tokens 24 --temperature 0.7 --top-k 40 --top-p 0.95
```

The first ten steps use the full 84,756-step schedule. Each update processes eight windows. Set `--batch 2` to accumulate four microbatches. Validation at step 10, every 500 steps and at the requested stop uses 8,192 fixed targets. The original pretraining job can also run under macOS launchd with `bash rust-mlx/launch.sh full`. The run directory holds the checkpoint alongside the log and CSV metrics.

Scoring reports language loss by source plus assistant-only loss. Omit `--limit` to score all held-out conversations. For decoding, omit `--prompt` to keep the model resident and send one independent prompt per line. Use `/quit` to end the session. Greedy decoding is the default. The engine recomputes the prefix with causal masking each step. It has no KV or recurrent-state cache.

## Design references

* [SparkTraining v1.1 50M](https://github.com/RustingStudio/SparkTraining/tree/67e680d94dfde5364a7b4da06e60f956ea9ef50a/models/spark-v1.1-50m) inspired separate packed train and validation streams, fixed positions per update, stage limits independent of the schedule, resumable optimizer state and per-source evaluation. Its optional middle-block repeats and n-gram tables would change our architecture. Both are omitted.
* [RustingStrata by Vasyl Trefilov](https://github.com/RustingStudio/RustingStrata/tree/b876e3354661acabd0f569c964ebaa4296e9e791/src/spark) informed how the decoder separates model loading from prompt handling and sampling. This independent implementation targets our MLX checkpoints and tokenizer. It contains no RustingStrata source, GGUF reader, CUDA or Vulkan runtime.
* [TimeCapsuleLLM](https://github.com/haykgrigo3/TimeCapsuleLLM) supplied the London tokenizer and historical starting point. See the [project overview](../README.md) for attribution.
