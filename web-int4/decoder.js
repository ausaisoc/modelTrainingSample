import { openSession } from "./wasm.js";
import { PreTrainedTokenizer } from "@huggingface/transformers";

const u64 = (n) => BigInt.asUintN(64, n);
export function slots(ids) {
  const result = new Int32Array(8).fill(-1);
  for (let i = 0; i < 8; i++) {
    const n = i < 4 ? 2 : 3;
    if (ids.length < n) continue;
    let h = u64(BigInt(i + 1) * 0x9e3779b97f4a7c15n);
    for (let j = ids.length - n; j < ids.length; j++) {
      if (ids[j] < 5) {
        h = null;
        break;
      }
      h = u64((h ^ BigInt(ids[j])) * 0xbf58476d1ce4e5b9n);
      h ^= h >> 31n;
    }
    if (h !== null) result[i] = 65536 * i + Number(h >> 48n);
  }
  return result;
}

async function checked(name, hash, progress) {
  const response = await fetch(name);
  if (!response.ok) throw new Error(name + " returned HTTP " + response.status);
  const stream = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { value, done } = await stream.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    if (progress) progress(received);
  }
  const bytes = new Uint8Array(received);
  let pos = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, pos);
    pos += chunk.length;
  }
  chunks.length = 0;
  const id = await crypto.subtle.digest("SHA-256", bytes);
  const actual = Array.from(new Uint8Array(id), (x) => x.toString(16).padStart(2, "0")).join("");
  if (actual !== hash) throw new Error("Checksum mismatch for " + name);
  return bytes;
}

// Let the worker handle stop messages between short runs of synchronous WASM.
const turn = new MessageChannel();
const yieldControl = () =>
  new Promise((resolve) => {
    turn.port1.onmessage = () => resolve();
    turn.port2.postMessage(0);
  });
export class Decoder {
  async init(progress) {
    if (!self.crypto?.subtle) throw new Error("Open the player on localhost or HTTPS.");
    const res = await fetch("decoder.json");
    if (!res.ok) throw new Error("Decoder description is missing.");
    this.config = await res.json();
    const config = this.config;
    const data = await checked("tokenizer.json", config.tokenizer_sha256);
    const spec = JSON.parse(new TextDecoder().decode(data));
    this.tok = new PreTrainedTokenizer(spec, { clean_up_tokenization_spaces: false });
    this.normalizers = spec.normalizer.normalizers.map((item) => {
      if (item.type === "Replace") {
        const re = new RegExp(item.pattern.Regex, "gu");
        return (str) => str.replace(re, item.content);
      }
      if (item.type === "Lowercase") return (str) => str.toLowerCase();
      if (item.type === "NFKD") return (str) => str.normalize("NFKD");
      throw new Error("Unknown tokenizer normalizer");
    });
    const bytes = await checked("model.onnx", config.sha256, (n) => progress(n, config.bytes));
    this.session = await openSession(bytes, config.states);
    this.reset();
  }
  reset() {
    this.session.reset();
    this.ids = [];
  }
  prompt(text) {
    const clean = this.normalizers.reduce((s, f) => f(s), text).trim();
    if (!clean) throw new Error("Enter a question containing printable text.");
    const ids = ["reader: ", clean, " tutor: "].flatMap((s) =>
      this.tok.encode(s, { add_special_tokens: false }),
    );
    if (ids.some((t) => t < 5)) throw new Error("Control tokens are not supported.");
    return { ids, clean };
  }
  async step(token, predict = true) {
    const pos = this.ids.length;
    if (pos >= 512 || !Number.isInteger(token) || token < 0 || token >= 16384)
      throw new Error("Invalid token or context limit.");
    this.ids.push(token);
    return this.session.step(token, pos, slots(this.ids), predict);
  }
  async generate(text, limit, onToken, cancelled) {
    const { ids, clean } = this.prompt(text);
    if (!Number.isInteger(limit) || limit < 1 || limit + ids.length > 512)
      throw new Error(
        "The prompt uses " +
          ids.length +
          " tokens. Shorten it or reduce the reply limit to fit 512.",
      );
    this.reset();
    const start = performance.now();
    let logits;
    for (let i = 0; i < ids.length; i++) {
      if (i && i % 4 === 0) await yieldControl();
      if (cancelled()) return;
      logits = await this.step(ids[i], i === ids.length - 1);
    }
    const first = performance.now();
    const reply = [];
    for (let i = 0; i < limit; i++) {
      if (i && i % 4 === 0) await yieldControl();
      if (cancelled()) return;
      let best = 2;
      for (let t = 5; t < logits.length; t++) if (logits[t] > logits[best]) best = t;
      if (best === 2) break;
      reply.push(best);
      const elapsed = performance.now() - first;
      onToken({
        text: this.tok.decode(reply, { clean_up_tokenization_spaces: false }),
        clean,
        count: reply.length,
        ms: first - start,
        prompt: ids.length,
        rate: i ? (1000 * i) / elapsed : null,
      });
      if (reply.length < limit) logits = await this.step(best);
    }
    return reply;
  }
}
