"""Single-stream reference runner for the exported V1.1 decoder."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MASK = (1 << 64) - 1


def slots(ids):
    rows = []
    for i in range(8):
        n = 2 if i < 4 else 3
        if len(ids) < n or min(ids[-n:]) < 5:
            rows.append(-1)
            continue
        h = ((i + 1) * 0x9E3779B97F4A7C15) & MASK
        for token in ids[-n:]:
            h = ((h ^ int(token)) * 0xBF58476D1CE4E5B9) & MASK
            h ^= h >> 31
        rows.append((i << 16) + (h >> 48))
    return rows


class Engine:
    def __init__(self, folder):
        folder = Path(folder)
        self.config = json.loads((folder / "decoder.json").read_text())
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(folder / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.controls = {
            "token": np.zeros(1, "i"),
            "position": np.zeros(1, "i"),
            "slots": np.zeros(8, "i"),
            "predict": np.array(False),
        }
        self.logits = np.empty((1, 16384), "f")
        self.banks = [
            {k: np.empty(shape, "f") for k, shape in self.config["states"].items()}
            for _ in range(2)
        ]
        self.bindings = []
        # ORT retains the pointers. Hold all buffers for the lifetime of the engine.
        for i in range(2):
            binding = self.session.io_binding()
            for name, buf in {**self.controls, **self.banks[i]}.items():
                binding.bind_cpu_input(name, buf)
            outputs = {"out_" + k: v for k, v in self.banks[1 - i].items()}
            for name, buf in dict(outputs, logits=self.logits).items():
                binding.bind_output(
                    name, "cpu", 0, np.float32, buf.shape, buf.ctypes.data
                )
            self.bindings.append(binding)
        self.reset()

    def reset(self):
        for buf in self.banks[0].values():
            buf.fill(0)
        self.ids = []

    def prompt(self, text):
        clean = self.tokenizer.normalizer.normalize_str(text).strip()
        if not clean:
            raise ValueError("Enter printable text.")
        ids = [
            i
            for part in ("reader: ", clean, " tutor: ")
            for i in self.tokenizer.encode(part).ids
        ]
        if any(i < 5 for i in ids):
            raise ValueError("Unexpected control token.")
        return ids

    def step(self, token, predict=True):
        if len(self.ids) >= 512 or not 0 <= token < 16384:
            raise ValueError("Invalid position or token")
        self.ids.append(int(token))
        pos = len(self.ids) - 1
        self.controls["token"][0] = int(token)
        self.controls["position"][0] = pos
        self.controls["slots"][:] = slots(self.ids)
        self.controls["predict"][...] = predict
        self.session.run_with_iobinding(self.bindings[pos % 2])
        return self.logits[0].copy()

    def chat(self, text, limit):
        self.reset()
        ids = self.prompt(text)
        if len(ids) + limit > 512 or not ids or limit <= 0:
            raise ValueError("Prompt and answer must fit in 512 tokens.")
        t = time.perf_counter()
        for i, token in enumerate(ids):
            logits = self.step(token, i == len(ids) - 1)
        start = time.perf_counter()
        result = []
        for _ in range(limit):
            logits[[0, 1, 3, 4]] = -np.inf
            token = int(logits.argmax())
            if token == 2:
                break
            result.append(token)
            if len(result) < limit:
                logits = self.step(token)
        elapsed = time.perf_counter() - start
        return {
            "text": self.tokenizer.decode(result),
            "prompt": len(ids),
            "ids": result,
            "prefill_ms": round((start - t) * 1000, 1),
            "tokens_s": round((len(self.ids) - len(ids)) / elapsed, 2),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompt", nargs="?")
    p.add_argument("--model", default="models")
    p.add_argument("--tokens", type=int, default=32)
    a = p.parse_args()
    engine = Engine(a.model)
    if a.prompt is not None:
        print(json.dumps(engine.chat(a.prompt, a.tokens)))
    else:
        print(
            "EscarpmentLLM V1.1 · local ONNX · each prompt starts a fresh session. /quit to exit."
        )
        while True:
            try:
                question = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question == "/quit":
                break
            if not question:
                continue
            try:
                result = engine.chat(question, a.tokens)
            except ValueError as error:
                print(error)
                continue
            print(result["text"])
            print(
                f"{result['prefill_ms']:.0f} ms prefill · {result['tokens_s']:.1f} tok/s"
            )
