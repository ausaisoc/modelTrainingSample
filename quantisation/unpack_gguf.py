"""Restore a standalone Rust/MLX V1 inference directory from a V1 GGUF or affine directory."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

from v1_io import (
    CONTEXT,
    STEPS,
    TOKENIZER_SHA,
    VOCAB,
    bundle,
    checksum,
    gguf_model,
    require,
)


def unpack(src, dst):
    require(not dst.exists(), "Choose a new output directory")
    if src.is_dir():
        from affine import read_pack
        from v1_io import vocabulary

        stage, weights = read_pack(src)
        tokens, merges = vocabulary(src / "tokenizer")
    else:
        stage, weights, tokens, merges = gguf_model(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        work = Path(tmp) / "bundle"
        tok = work / "tokenizer"
        tok.mkdir(parents=True)
        vocab = {s: i for i, s in enumerate(tokens)}
        (tok / "vocab.json").write_bytes(
            json.dumps(vocab, separators=(",", ":"), ensure_ascii=False).encode()
        )
        (tok / "merges.txt").write_bytes(
            ("#version: 0.2\n" + "\n".join(merges) + "\n").encode()
        )
        info = {
            "version": 1,
            "size": "Isolated",
            "chat": stage == "chat",
            "step": STEPS[stage],
            "context": CONTEXT,
            "vocab_size": VOCAB,
            "tokenizer_sha256": TOKENIZER_SHA,
        }
        file = work / "model.safetensors"
        save_file(
            weights, file, metadata={"config": json.dumps(info, separators=(",", ":"))}
        )
        meta = {"model": info, "weights_sha256": checksum(file)}
        (work / "config.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        check, restored, _, _ = bundle(work)
        require(
            check == stage
            and all(torch.equal(w, restored[k]) for k, w in weights.items()),
            "Round trip failed",
        )
        work.rename(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    torch.set_num_threads(2)
    unpack(opts.source, opts.out)
