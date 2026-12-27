"""Local EscarpmentLLM-100M V1 bundle and GGUF readers."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

ARCH = "escarpment"
VOCAB = 50000
CONTEXT = 512
TOKENIZER_SHA = "3eaf8786d0e3de7a3f6f1cab4e431f97e3f48500c706110f17c2c55a0bb6a0ce"
PARAMETERS = 100279936
STEPS = {"base": 84756, "chat": 31272}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def vocabulary(folder):
    raw = (folder / "vocab.json").read_bytes()
    merges = (folder / "merges.txt").read_bytes()
    require(
        hashlib.sha256(raw + merges).hexdigest() == TOKENIZER_SHA, "Wrong V1 tokenizer"
    )
    vocab = json.loads(raw)
    require(sorted(vocab.values()) == list(range(VOCAB)), "Invalid token IDs")
    return sorted(vocab, key=vocab.get), merges.decode().splitlines()[1:]


def tokenizer(tokens, merges):
    require(
        len(tokens) == VOCAB
        and tokens[:5] == ["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
        "Invalid vocabulary",
    )
    bpe = models.BPE(
        {token: i for i, token in enumerate(tokens)},
        [tuple(m.split(" ")) for m in merges],
    )
    tok = Tokenizer(bpe)
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, trim_offsets=True, use_regex=True
    )
    tok.decoder = decoders.ByteLevel()
    return tok


def encode(tok, prompt, chat):
    require(bool(prompt.strip()), "Provide a prompt")
    pieces = ["Reader: ", prompt, "\n", "Tutor: "] if chat else [prompt]
    return [
        i for text in pieces for i in tok.encode(text, add_special_tokens=False).ids
    ]


def expected_shapes():
    spec = {"embed": (VOCAB, 512), "norm": (512,)}

    def read(prefix):
        spec.update(
            {
                prefix + ".norm": (512,),
                prefix + ".gates.0": (64, 2048),
                prefix + ".gates.1": (2048, 64),
            }
        )

    read("read")
    for i in range(8):
        name = f"layers.{i}."
        for n in ("1", "2"):
            read(name + "read" + n)
            spec[name + "write" + n] = (4, 512)
        for k, v in {
            "experts.up": (8, 1088, 512),
            "experts.down": (8, 512, 544),
            "router": (8, 512),
            "shared.up": (1088, 512),
            "shared.down": (512, 544),
            "shared_gate": (1, 512),
        }.items():
            spec[name + "moe." + k] = v
        mix = {"out": (512, 512), "gate": (512, 512)}
        if i in (3, 7):
            mix.update(
                q=(512, 512), kv=(256, 512), index=(192, 512), qnorm=(64,), knorm=(64,)
            )
        else:
            mix.update(qkv=(1536, 512), conv=(1536, 1, 4), rates=(16, 512), norm=(64,))
        spec.update({name + "mix." + k: v for k, v in mix.items()})
    return {k + ".weight": v for k, v in spec.items()}


def validate(weights):
    spec = expected_shapes()
    require(weights.keys() == spec.keys(), "Unexpected tensors or missing V1 weights")
    for name, shape in spec.items():
        w = weights[name]
        require(
            tuple(w.shape) == shape and w.dtype == torch.float32,
            "Invalid tensor " + name,
        )
    require(
        sum(w.numel() for w in weights.values()) == PARAMETERS,
        "Incorrect parameter count",
    )


def bundle(path):
    meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
    c = meta["model"]
    stage = "chat" if c["chat"] else "base"
    require(
        c
        == {
            "version": 1,
            "size": "Isolated",
            "chat": stage == "chat",
            "step": STEPS[stage],
            "context": CONTEXT,
            "vocab_size": VOCAB,
            "tokenizer_sha256": TOKENIZER_SHA,
        },
        "Wrong model configuration",
    )
    p = path / "model.safetensors"
    require(checksum(p) == meta["weights_sha256"], "Weights checksum mismatch")
    with safe_open(p, framework="pt", device="cpu") as f:
        require(
            json.loads(f.metadata()["config"]) == c, "Embedded configuration mismatch"
        )
        names = f.keys()
        weights = {name: f.get_tensor(name) for name in names}
    validate(weights)
    tokens, merges = vocabulary(path / "tokenizer")
    return stage, weights, tokens, merges


def gguf_model(path):
    import gguf

    reader = gguf.GGUFReader(path)

    def field(k):
        f = reader.get_field(k)
        require(f is not None, "Missing GGUF field " + k)
        return f.contents()

    require(
        field("general.architecture") == ARCH and field(ARCH + ".version") == 1,
        "Expected EscarpmentLLM V1",
    )
    stage = field(ARCH + ".stage")
    require(
        stage in STEPS and field(ARCH + ".step") == STEPS[stage], "Unknown checkpoint"
    )
    require(
        field(ARCH + ".context_length") == CONTEXT and field(ARCH + ".loop_count") == 2,
        "Unexpected model shape",
    )
    tokens = field("tokenizer.ggml.tokens")
    merges = field("tokenizer.ggml.merges")
    weights = {}
    for t in reader.tensors:
        require(
            t.tensor_type
            in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.Q8_0),
            "Unsupported GGUF tensor type",
        )
        data = gguf.dequantize(t.data, t.tensor_type)
        weights[t.name] = torch.from_numpy(np.array(data, dtype=np.float32, copy=True))
    validate(weights)
    return stage, weights, tokens, merges


def load(path):
    path = Path(path)
    if path.is_dir() and json.loads((path / "config.json").read_text()).get("format"):
        from affine import read_pack

        stage, weights = read_pack(path)
        return stage, weights, tokenizer(*vocabulary(path / "tokenizer"))
    stage, weights, tokens, merges = bundle(path) if path.is_dir() else gguf_model(path)
    return stage, weights, tokenizer(tokens, merges)
