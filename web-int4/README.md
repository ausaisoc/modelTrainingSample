# EscarpmentLLM V1.1 for ONNX and the browser

The January supervised [V1.1 checkpoint](https://huggingface.co/au-ai-soc/EscarpmentLLM-100M-v1.1) has 99,980,928 parameters. This conversion uses the public weights and tokenizer. It requires no training examples or network service at inference time. The weights retain the original terms. The project MIT licence covers software.

## Run locally

In the prepared download, double-click `player/Play.command` on macOS or run `python3 player/launch.py`. A loopback server opens a browser tab. Stop it with Control-C. Use a recent browser with WebAssembly SIMD. The files can also be served as a static directory on HTTPS with the correct JavaScript and WASM MIME types. Opening the HTML as a file will not work.

Each prompt starts a fresh session. Input is lowercased and normalised to printable ASCII. The model uses greedy decoding and has 512 tokens for the chat markers, question and reply combined. The player works locally. It may repeat itself or invent factual information. See the [examples and corrections](https://github.com/ausaisoc/modelTrainingSample/blob/main/benchmarks/v1.1-examples.md) for limitations of the original model. Quantisation can change answers.

## Speed and fidelity

Apple M5 Max, one CPU thread, batch size one. No GPU. Each timing is a median of five runs after one warm-up, using the same 32 input tokens and 64 subsequent supplied tokens. The time for the first 32 tokens includes the first prediction. Decode speed measures a forward step at each fixed position. It excludes load time, sampling and UI paint. Browser measurements used headless Chromium 161.0.8219.4 on this machine. Short replies and other machines may differ.

| Export | ONNX size | Native CPU tokens/s | Chromium tokens/s | Chromium prefill |
|---|---:|---:|---:|---:|
| Web INT4, INT8 embedding | 66.74 MB | 284.6 | 156.8 | 186 ms |
| Native INT4, INT8 embedding | 66.73 MB | 430.0 | 15.0 | 2,113 ms |
| Compact INT4 including embedding | 63.52 MB | 438.9 | Untested | Untested |
| FP32 reference | 433.87 MB | 285.9 | 156.0 | 187 ms |

The source SafeTensors file is 399.94 MB. The FP32 ONNX graph stores both orientations of the tied embedding. In the browser, the optimised export was about 10.5 times faster than executing the packed native graph and about level with FP32. Browser session setup took about one second from localhost in the measured run. The native profile improved CPU throughput by about 50% over FP32 ONNX. Timings are comparisons of ONNX graphs on the same runtime within each column.

The compact graph agreed with FP32 on 51 of 86 next-token choices in 12 authored probes. Both mixed exports agreed on 69. This is why the 8-bit embedding is the default. On the first 128 pinned PIQA validation items, the web graph scored 72, native 74 and the archived January FP32 run 68. Each quantised graph chose the same answer as FP32 on 116 items. We used summed answer log probability, one candidate at a time. These are small diagnostic samples. They cannot establish a general quality gain or replace the original benchmark suite.

The browser matched the independent quantised PyTorch evaluator’s most likely token at all 512 positions on a single fixed sequence. The FP32 and portable quantised graphs each matched their corresponding PyTorch evaluator on all 512 positions when run on CPU. Maximum absolute logit differences were below 0.000054. This check compares implementations at the same precision. The [measurements](measurements.json) include hashes, timings and probe results.

## Implementation

- The standard opset 18 web graph stores two 4-bit codes per byte and an FP32 scale per 32 weights. Signed scales use three least-squares refinements. Tied vocabulary embeddings use INT8 per row by default. Routing, normalisation, convolution, small gates and cache state retain FP32.
- In the browser, constant folding expands the main projections into FP32 once per session. Allow substantially more RAM than the file size, including temporary storage during loading. Only the selected n-gram rows are expanded at each step. The native profile uses ONNX Runtime’s MatMulNBits and a dynamically quantised output projection. The two runtimes may disagree on close choices.
- Eight shared layers run twice with separate state for each pass. A step updates convolution history, gated delta matrices, pooled attention indexes, keys and values. The graph keeps two of eight routed experts and the shared expert. It skips the final vocabulary projection during prompt processing except on the last token.
- Transformers.js handles tokenisation and decoding. The Web Worker runs ONNX Runtime Web with one CPU thread. Two alternating sets of preallocated buffers keep state inside WebAssembly. The WASM bridge uses the 1.31.1 runtime interface. Keep the pinned loader and binary together. The Python runner similarly binds reusable buffers.
- This custom model needs the supplied driver. Inputs are a token ID, zero-based position, eight causal n-gram addresses, a prediction flag and the tensors named in decoder.json. Initialise these tensors to zero. Each output named out_NAME becomes input NAME for the next token. An address of -1 disables the slot. The driver resets n-gram history at control tokens. Positions 0 through 511 are valid.

## Reproduce from the V1.1 checkout

Run these commands from web-int4 with Python 3.12, the Hugging Face CLI and Node 24. The default output directory is ignored by Git. Keep the source bundle and other exports outside the checkout.

```sh
python3.12 -m venv ../.build/onnx-env
source ../.build/onnx-env/bin/activate
python -m pip install -r requirements.txt
hf download au-ai-soc/EscarpmentLLM-100M-v1.1 chat/config.json chat/model.safetensors chat/tokenizer/tokenizer.json --local-dir ../.build/source
src=../.build/source/chat
python export.py "$src" models --web
python export.py "$src" ../.build/native
python export.py "$src" ../.build/compact --pure
python run.py --model ../.build/native "What is an island?"
npm ci --ignore-scripts
npm run build
python launch.py
```

The public checkpoint and tokenizer are hash-pinned by the exporter. For interactive native use, omit the question argument. For the browser, serve only the generated dist directory. To repeat the tests, install the optional verification dependencies and keep the following jobs sequential.

```sh
python -m pip install torch playwright pyarrow
python -m playwright install chromium
python export.py "$src" ../.build/fp --fp32
python verify.py "$src" ../.build/fp models --parity ../.build/parity.json
python test_browser.py
python test_browser.py --bench models --parity ../.build/parity.json
python benchmark.py ../.build/fp ../.build/reference.npz --save
for variant in models ../.build/native ../.build/fp ../.build/compact
do
    python benchmark.py "$variant" ../.build/reference.npz
done
python test_browser.py --bench models
python test_browser.py --bench ../.build/native
python test_browser.py --bench ../.build/fp
```

For the optional PIQA comparison, run `python check_piqa.py DATA_DIRECTORY models` with the four original Parquet files and names described in ../quantisation/zero_shot.py. Supply `--archive PATH` to compare to a local JSON array of 58,032 FP32 option losses in that scorer’s order. The player contains no evaluation datasets or private training material.
