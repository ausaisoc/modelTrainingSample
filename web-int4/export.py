"""Export the January V1.1 checkpoint as a stateful ONNX Runtime decoder."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as H
from onnx import numpy_helper as NH
from safetensors.numpy import load_file

SHA = "518810bf1dc5b21d207db078c246e9c97afd3d73eb7a0ecf970adc91e7416813"
TOK = "bebc90556181be739fe0140eb3389a1c3b0003d4279ab12b7630e2685d3cbb82"
GROUP = 32
NEG = -1e9
info = H.make_tensor_value_info


def pack(w):
    """Signed INT4, per-group signed scale, low nibble first. Fit scale by least squares."""
    a = w.reshape(len(w), -1, GROUP)
    lo, hi = a.min(-1, keepdims=True), a.max(-1, keepdims=True)
    s = np.where(-lo >= hi, lo, hi) / -8
    s[s == 0] = 1
    for _ in range(3):
        q = np.rint(a / s).clip(-8, 7)
        num = (a * q).sum(-1, keepdims=True)
        den = (q * q).sum(-1, keepdims=True)
        s = np.divide(num, den, out=s, where=den > 0)
    codes = (np.rint(a / s).clip(-8, 7) + 8).astype(np.uint8)
    return codes[..., ::2] | (codes[..., 1::2] << 4), s[..., 0]


class Decoder:
    def __init__(
        self, weights, fp32=False, dense=False, accuracy=4, pure=False, web=False
    ):
        self.web, self.pure = web, pure
        self.setup, self.expanded = [], {}
        self.w = {k.removesuffix(".weight"): v for k, v in weights.items()}
        self.fp32, self.dense, self.accuracy = fp32, dense, accuracy
        self.params, self.used, self.packed = {}, set(), {}
        self.nodes, self.inputs, self.outputs = [], [], []
        self.state = {}
        self.i = 0

    def name(self):
        self.i += 1
        return f"t{self.i}"

    def const(self, x, name=None):
        if isinstance(x, str):
            return x
        a = np.asarray(x)
        if a.dtype == np.float64:
            a = a.astype("f")
        if name is None:
            name = (
                "c"
                + hashlib.sha256(
                    (str(a.dtype) + str(a.shape)).encode() + a.tobytes()
                ).hexdigest()[:16]
            )
        if name not in self.params:
            self.params[name] = NH.from_array(a, name)
        return name

    def op(self, kind, *args, n=1, **kw):
        outputs = [self.name() for _ in range(n)]
        self.nodes.append(H.make_node(kind, list(map(self.const, args)), outputs, **kw))
        return outputs[0] if n == 1 else outputs

    def weight(self, key):
        self.used.add(key)
        return self.const(self.w[key], key)

    def quant(self, name, w):
        if name not in self.packed:
            data, scales = pack(w)
            self.packed[name] = (
                self.const(data, name + ".q4"),
                self.const(scales, name + ".scale"),
            )
        return self.packed[name]

    def web_linear(self, x, key, w):
        """Materialise one copy at session creation, shared by both passes and all If branches.

        WASM's generic MatMulNBits path repeatedly expands the matrix. Place constant
        work outside control flow so ORT can fold it before evaluating any tokens.
        """
        if key not in self.expanded:
            outer, self.nodes = self.nodes, self.setup
            op = self.op
            if key == "embed" and not self.pure:
                packed, scales = self.embedding()
                wt = op("Transpose", op("Cast", packed, to=T.FLOAT), perm=[1, 0])
                wt = op("Mul", wt, scales)
            else:
                rows, cols = w.shape
                packed, scales = self.quant(key, w)
                codes = np.arange(256)
                lut = np.stack([codes % 16 - 8, codes // 16 - 8], axis=1).astype("f")
                raw = op("Gather", lut, op("Cast", packed, to=T.INT32))
                q = self.view(raw, rows, cols // GROUP, GROUP)
                fp = op("Mul", q, op("Unsqueeze", scales, [-1]))
                wt = op("Transpose", self.view(fp, rows, cols), perm=[1, 0])
            self.expanded[key] = wt
            self.nodes = outer
        return self.op("MatMul", x, self.expanded[key])

    def linear(self, x, key, expert=None):
        self.used.add(key)
        w = self.w[key]
        if expert is not None:
            w = w[expert]
            key += "." + str(expert)
        rows, cols = w.shape
        if self.web and rows >= 64 and not self.fp32:
            return self.web_linear(x, key, w)
        if key == "embed" and not (self.pure or self.fp32):
            # Rowwise INT8 tied projection. Avoid separate copies for the head and input table.
            weight, scales = self.embedding()
            a, scale, zp = self.op("DynamicQuantizeLinear", x, n=3)
            dot = self.op(
                "MatMulInteger", a, self.op("Transpose", weight, perm=[1, 0]), zp
            )
            return self.op(
                "Mul", self.op("Cast", dot, to=T.FLOAT), self.op("Mul", scales, scale)
            )
        if self.fp32 or rows < 64:
            return self.op("MatMul", x, self.const(w.T, key + ".T"))
        return self.op(
            "MatMulNBits",
            x,
            *self.quant(key, w),
            domain="com.microsoft",
            K=cols,
            N=rows,
            bits=4,
            block_size=GROUP,
            accuracy_level=self.accuracy,
        )

    def embedding(self):
        if "embed.q8" not in self.params:
            w = self.w["embed"]
            scales = np.maximum(np.abs(w).max(1) / 127, 1e-12)
            self.const(
                np.rint(w / scales[:, None]).clip(-127, 127).astype(np.int8), "embed.q8"
            )
            self.const(scales, "embed.scale")
        return "embed.q8", "embed.scale"

    def lookup(self, name, ids):
        self.used.add(name)
        op = self.op
        if self.fp32:
            return op("Gather", self.weight(name), ids)
        if name == "embed" and not self.pure:
            data, scales = self.embedding()
            return op(
                "Mul",
                op("Cast", op("Gather", data, ids), to=T.FLOAT),
                op("Gather", scales, ids),
            )
        data, scales = self.quant(name, self.w[name])
        # Gather packed rows before expanding. Never expand the whole embedding table.
        x = op("Cast", op("Gather", data, ids), to=T.INT32)
        hi = op("Div", x, np.int32(16))
        lo = op("Mod", x, np.int32(16))
        q = op("Concat", self.view(lo, -1, 1), self.view(hi, -1, 1), axis=1)
        q = op("Sub", op("Cast", self.view(q, -1, GROUP), to=T.FLOAT), 8.0)
        out = op("Mul", q, self.view(op("Gather", scales, ids), -1, 1))
        return self.view(out, -1, self.w[name].shape[1])

    def view(self, x, *shape):
        return self.op("Reshape", x, list(shape))

    def rms(self, x, key=None):
        op = self.op
        power = op("Mul", x, x)
        if key:
            den = op("Add", op("ReduceMean", power, [-1]), 1e-6)
            return op("Mul", op("Div", x, op("Sqrt", den)), self.weight(key))
        return op("Div", x, op("Sqrt", op("Max", op("ReduceSum", power, [-1]), 1e-24)))

    def silu(self, x):
        return self.op("Mul", x, self.op("Sigmoid", x))

    def read(self, s, p):
        op = self.op
        z = self.rms(s, p + ".norm")
        a = self.linear(self.view(z, 1, 2048), p + ".gates.0")
        gates = self.view(self.linear(a, p + ".gates.1"), 4, 512)
        return op("ReduceMean", op("Mul", z, op("Sigmoid", gates)), [0])

    def write(self, s, x, p):
        gate = self.view(self.op("Sigmoid", self.linear(x, p)), 4, 1)
        return self.op("Add", s, self.op("Mul", self.op("Mul", gate, 2.0), x))

    def cache(self, key, shape):
        self.state[key] = shape
        self.inputs.append(info(key, T.FLOAT, shape))
        return key

    def save(self, key, x):
        self.nodes.append(H.make_node("Identity", [x], ["out_" + key]))
        self.outputs.append(info("out_" + key, T.FLOAT, self.state[key]))

    def delta(self, x, p, slot):
        op = self.op
        taps = self.cache("conv" + slot, [3, 1536])
        qkv = op("Concat", taps, self.linear(x, p + "qkv"), axis=0)
        self.save(taps, op("Slice", qkv, [1], [4], [0]))
        self.used.add(p + "conv")
        kernel = self.const(self.w[p + "conv"][:, 0, :].T, p + "taps")
        mixed = self.silu(op("ReduceSum", op("Mul", qkv, kernel), [0]))
        q, k, v = op("Split", self.view(mixed, 3, 8, 1, 64), axis=0, num_outputs=3, n=3)
        q, k, v = [self.view(t, 8, 1, 64) for t in (q, k, v)]
        q, k = self.rms(q), self.rms(k)
        rate, beta = op(
            "Split", self.linear(x, p + "rates"), axis=-1, num_outputs=2, n=2
        )
        # exp(-softplus(rate-3)) = sigmoid(3-rate).
        state = self.cache("delta" + slot, [8, 64, 64])
        carry = op(
            "Mul", state, self.view(op("Sigmoid", op("Sub", 3.0, rate)), 8, 1, 1)
        )
        err = op("Sub", v, op("MatMul", k, carry))
        change = op("Mul", self.view(op("Sigmoid", beta), 8, 1, 1), err)
        new = op("Add", carry, op("Mul", self.view(k, 8, 64, 1), change))
        self.save(state, new)
        y = self.view(self.rms(op("MatMul", q, new), p + "norm"), 1, 512)
        return self.linear(
            op("Mul", y, self.silu(self.linear(x, p + "gate"))), p + "out"
        )

    def rope(self, x, block=False):
        op = self.op
        c, s = self.block_phase if block else self.phase
        a, b = op("Split", x, axis=-1, num_outputs=2, n=2)
        return op(
            "Concat",
            op("Sub", op("Mul", a, c), op("Mul", b, s)),
            op("Add", op("Mul", b, c), op("Mul", a, s)),
            axis=-1,
        )

    def attention(self, x, p, slot):
        op = self.op
        ix, iy, block = op(
            "Split", self.linear(x, p + "index"), axis=-1, num_outputs=3, n=3
        )
        idx = self.cache("index" + slot, [128, 64])
        total = op("Add", block, op("Gather", idx, self.block))
        entry = op("Where", self.done, self.rope(self.rms(total), True), total)
        pooled = op(
            "ScatterND", idx, op("Cast", self.view(self.block, 1, 1), to=T.INT64), entry
        )
        self.save(idx, pooled)
        both = self.rope(op("Concat", ix, iy, axis=0))
        match = op("MatMul", both, op("Transpose", pooled, perm=[1, 0]))
        scores = op("Add", op("ReduceSum", op("Relu", match), [0]), self.complete_mask)
        vals, ids = op("TopK", scores, [32], n=2)
        bias = op("ScatterElements", np.full((1, 128), NEG, "f"), ids, vals, axis=1)
        bias = op("Where", self.tail, 0.0, bias)
        mask = op(
            "Add",
            self.view(op("Expand", self.view(bias, 128, 1), [128, 4]), 1, 512),
            self.causal,
        )
        query = self.rope(
            self.rms(self.view(self.linear(x, p + "q"), 8, 64), p + "qnorm")
        )
        k, v = op("Split", self.linear(x, p + "kv"), axis=-1, num_outputs=2, n=2)
        k = self.rope(self.rms(self.view(k, 2, 64), p + "knorm"))
        # Group queries by KV head so the two sets of keys are never tiled.
        kv = []
        for which, t in [("key", k), ("value", v)]:
            key = self.cache(which + slot, [512, 2, 64])
            out = op(
                "ScatterND",
                key,
                op("Cast", self.view("position", 1, 1), to=T.INT64),
                self.view(t, 1, 2, 64),
            )
            self.save(key, out)
            kv.append(out)
        dots = op(
            "MatMul", self.view(query, 2, 4, 64), op("Transpose", kv[0], perm=[1, 2, 0])
        )
        weights = op("Softmax", op("Add", op("Mul", dots, 0.125), mask), axis=-1)
        y = self.view(
            op("MatMul", weights, op("Transpose", kv[1], perm=[1, 0, 2])), 1, 512
        )
        return self.linear(
            op("Mul", y, op("Sigmoid", self.linear(x, p + "gate"))), p + "out"
        )

    def branch(self, fn, shape):
        outer, self.nodes = self.nodes, []
        y = fn()
        graph = H.make_graph(self.nodes, self.name(), [], [info(y, T.FLOAT, shape)])
        self.nodes = outer
        return graph

    def moe(self, x, p):
        op = self.op

        def expert(prefix, i=None):
            a, b = op(
                "Split",
                self.linear(x, p + prefix + ".up", i),
                axis=-1,
                num_outputs=2,
                n=2,
            )
            return self.linear(op("Mul", self.silu(a), b), p + prefix + ".down", i)

        scores, ids = op("TopK", self.linear(x, p + "router"), [2], n=2)
        weights = op(
            "ScatterElements",
            np.zeros((1, 8), "f"),
            ids,
            op("Softmax", scores, axis=-1),
            axis=1,
        )
        y = op(
            "Mul", expert("shared"), op("Sigmoid", self.linear(x, p + "shared_gate"))
        )
        for i in range(8):
            weight = op("Gather", weights, [i], axis=1)

            def add(i=i, weight=weight, y=y):
                return op("Add", y, op("Mul", weight, expert("experts", i)))

            if self.dense:
                y = add()
            else:
                cond = op("Greater", op("Squeeze", weight), 0.0)
                yes = self.branch(add, [1, 512])
                no = self.branch(lambda y=y: op("Identity", y), [1, 512])
                y = op("If", cond, then_branch=yes, else_branch=no)
        return y

    def build(self):
        op = self.op
        self.inputs += [
            info("token", T.INT32, [1]),
            info("position", T.INT32, [1]),
            info("slots", T.INT32, [8]),
            info("predict", T.BOOL, []),
        ]
        self.outputs.append(info("logits", T.FLOAT, [1, 16384]))
        pos = "position"
        self.block = op("Div", pos, np.int32(4))
        self.done = op("Equal", op("Mod", pos, np.int32(4)), np.int32(3))
        blocks = np.arange(128, dtype="i")
        end = op("Add", self.block, op("Cast", self.done, to=T.INT32))
        self.complete_mask = op("Where", op("Less", blocks, end), 0.0, NEG)
        self.tail = op("GreaterOrEqual", blocks, end)
        self.causal = op(
            "Where", op("Greater", np.arange(512, dtype="i"), pos), NEG, 0.0
        )
        phase = np.outer(np.arange(512), 10000.0 ** (-np.arange(32) / 32))
        self.phase = [op("Gather", f(phase).astype("f"), pos) for f in (np.cos, np.sin)]
        self.block_phase = [
            op("Gather", f(phase[::4]).astype("f"), self.block)
            for f in (np.cos, np.sin)
        ]
        token = self.lookup("embed", "token")
        table = self.lookup("ngrams.table", op("Max", "slots", np.int32(0)))
        gate = op("Sigmoid", self.linear(token, "ngrams.gate"))
        gate = op("Where", op("Less", "slots", np.int32(0)), 0.0, gate)
        mem = self.view(op("Mul", table, self.view(gate, 8, 1)), 1, 256)
        x = op("Add", token, self.linear(mem, "ngrams.project"))
        s = op("Expand", x, [4, 512])
        for i in range(16):
            p = f"layers.{i % 8}."
            x = self.read(s, p + "read1")
            mix = self.attention if i % 4 == 3 else self.delta
            s = self.write(s, mix(x, p + "mix.", str(i)), p + "write1")
            s = self.write(
                s, self.moe(self.read(s, p + "read2"), p + "moe."), p + "write2"
            )

        def head():
            return self.linear(self.rms(self.read(s, "read"), "norm"), "embed")

        out = op(
            "If",
            "predict",
            then_branch=self.branch(head, [1, 16384]),
            else_branch=self.branch(
                lambda: op("Identity", np.zeros((1, 16384), "f")), [1, 16384]
            ),
        )
        self.nodes.append(H.make_node("Identity", [out], ["logits"]))
        assert self.used == set(self.w), self.used ^ set(self.w)
        graph = H.make_graph(
            self.setup + self.nodes,
            "EscarpmentLLM-V1.1",
            self.inputs,
            self.outputs,
            list(self.params.values()),
        )
        opsets = [H.make_opsetid("", 18)]
        if not self.web and not self.fp32:
            opsets.append(H.make_opsetid("com.microsoft", 1))
        return H.make_model(
            graph, opset_imports=opsets, producer_name="EscarpmentLLM", ir_version=9
        )


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("bundle", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument(
        "--web",
        action="store_true",
        help="Use portable ONNX ops optimised for the WASM player.",
    )
    a.add_argument(
        "--pure",
        action="store_true",
        help="Also use INT4 for the sensitive tied embedding.",
    )
    a.add_argument("--fp32", action="store_true")
    a.add_argument(
        "--dense", action="store_true", help="Benchmark computing all routed experts."
    )
    a.add_argument("--accuracy", type=int, choices=(1, 4), default=4)
    args = a.parse_args()
    weights = args.bundle / "model.safetensors"
    tok = args.bundle / "tokenizer/tokenizer.json"
    if digest(weights) != SHA or digest(tok) != TOK:
        raise ValueError("Expected the January V1.1 checkpoint and matching tokenizer")
    decoder = Decoder(
        load_file(str(weights)),
        args.fp32,
        args.dense,
        args.accuracy,
        args.pure,
        args.web,
    )
    model = decoder.build()
    onnx.checker.check_model(model, full_check=True)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "model.onnx"
    onnx.save(model, path)
    shutil.copyfile(tok, folder / "tokenizer.json")
    data = {
        "source_sha256": SHA,
        "tokenizer_sha256": TOK,
        "sha256": digest(path),
        "bytes": path.stat().st_size,
        "format": "fp32" if args.fp32 else ("int4" if args.pure else "int4-embed8"),
        "group_size": GROUP if not args.fp32 else None,
        "accuracy": args.accuracy if not (args.web or args.fp32) else None,
        "backend": "web" if args.web else "cpu",
        "context": 512,
        "states": decoder.state,
    }
    (folder / "decoder.json").write_text(json.dumps(data, indent=2) + "\n")
    print(path, data["bytes"], data["sha256"])


if __name__ == "__main__":
    main()
