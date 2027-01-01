// ONNX Runtime Web 1.31.1 WASM C bridge. The worker owns a single session.
// Two preallocated state banks prevent aliasing and JS copies of 4 MB per token.
export async function openSession(bytes, states) {
  const moduleURL = new URL("ort-wasm-simd-threaded.mjs", self.location.href);
  const { default: factory } = await import(moduleURL.href);
  const w = await factory({ locateFile: (file) => new URL(file, moduleURL).href });
  if (w.PTR_SIZE !== 4) throw new Error("Expected the packaged wasm32 runtime");
  const reserve = (n) => {
    const addr = w._malloc(n);
    if (!addr) throw new Error("Not enough memory to run this model.");
    return addr;
  };
  const err = reserve(8);
  function check(ok, where) {
    if (ok) return;
    w._OrtGetLastError(err, err + 4);
    throw new Error(where + " " + w.UTF8ToString(w.getValue(err + 4, "*")));
  }
  function ints(a) {
    const ptr = reserve(a.length * 4);
    w.HEAP32.set(a, ptr / 4);
    return ptr;
  }
  function names(a) {
    return ints(
      a.map((x) => {
        const b = new TextEncoder().encode(x + "\0");
        const ptr = reserve(b.length);
        w.HEAPU8.set(b, ptr);
        return ptr;
      }),
    );
  }
  check(w._OrtInit(1, 3) === 0, "Initialising ONNX Runtime");
  const options = w._OrtCreateSessionOptions(99, true, true, 0, false, 0, 0, 3, 0, 0);
  check(options, "Session options");
  const model = reserve(bytes.length);
  w.HEAPU8.set(bytes, model);
  const session = await w._OrtCreateSession(model, bytes.length, options);
  w._free(model);
  w._OrtReleaseSessionOptions(options);
  check(session, "Loading the model");
  const runOptions = w._OrtCreateRunOptions(3, 0, false, 0);
  check(runOptions, "Run options");
  function tensor(shape, type = 1) {
    const size = shape.reduce((a, b) => a * b, 1) * (type === 9 ? 1 : 4);
    const ptr = reserve(size);
    const dims = shape.length ? ints(shape) : 0;
    const handle = w._OrtCreateTensor(type, ptr, size, dims, shape.length, 1);
    if (dims) w._free(dims);
    check(handle, "Allocating the cache");
    return { handle, ptr, size };
  }
  const keys = Object.keys(states);
  const input = names(["token", "position", "slots", "predict", ...keys]);
  const output = names(["logits", ...keys.map((k) => "out_" + k)]);
  const controls = [tensor([1], 6), tensor([1], 6), tensor([8], 6), tensor([], 9)];
  const logits = tensor([1, 16384]);
  const banks = [0, 1].map(() => keys.map((k) => tensor(states[k])));
  const inputs = banks.map((bank) => ints([...controls, ...bank].map((t) => t.handle)));
  const outputs = banks.map((bank) => ints([logits, ...bank].map((t) => t.handle)));
  return {
    reset() {
      for (const t of banks[0]) w.HEAPU8.fill(0, t.ptr, t.ptr + t.size);
    },
    async step(token, pos, slots, predict) {
      w.HEAP32[controls[0].ptr / 4] = token;
      w.HEAP32[controls[1].ptr / 4] = pos;
      w.HEAP32.set(slots, controls[2].ptr / 4);
      w.HEAPU8[controls[3].ptr] = Number(predict);
      const i = pos & 1;
      const code = await w._OrtRun(
        session,
        input,
        inputs[i],
        4 + keys.length,
        output,
        1 + keys.length,
        outputs[1 - i],
        runOptions,
      );
      check(code === 0, "Running V1.1");
      return new Float32Array(w.HEAPU8.buffer, logits.ptr, 16384);
    },
  };
}
