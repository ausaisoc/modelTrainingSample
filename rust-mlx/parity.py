"""Create a PyTorch reference and a packed SafeTensors import for the Rust check."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/london-1800-1875/looped_moe"))
from model import Config, LoopedLM


def pack(state, layers=8):
    result = dict(state)
    for i in range(layers):
        for proj in ("up", "down"):
            prefix = f"layers.{i}.moe.experts"
            result[f"{prefix}.{proj}.weight"] = torch.stack(
                [result.pop(f"{prefix}.{j}.{proj}.weight") for j in range(8)]
            )
    return result


def unpack(state, layers=8):
    result = {k: v for k, v in state.items() if not k.startswith("adam_")}
    for i in range(layers):
        for proj in ("up", "down"):
            prefix = f"layers.{i}.moe.experts"
            for j, matrix in enumerate(result.pop(f"{prefix}.{proj}.weight")):
                result[f"{prefix}.{j}.{proj}.weight"] = matrix
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=["small", "full", "v15"], default="small")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / ".build/reference")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    config = {
        "small": Config(width=128, hidden=96),
        "full": Config(),
        "v15": Config(width=768, hidden=1056, layers=12, context=1024),
    }[args.size]
    model = LoopedLM(config).eval()
    if args.checkpoint:
        if args.checkpoint.suffix == ".safetensors":
            from safetensors.torch import load_file

            model.load_state_dict(unpack(load_file(args.checkpoint), config.layers))
        else:
            model.load_state_dict(
                torch.load(
                    args.checkpoint, weights_only=True, map_location="cpu", mmap=True
                )["model"]
            )
    save_file(pack(model.state_dict(), config.layers), args.out / "model.safetensors")
    ids = torch.randint(0, 50000, (1, 161))
    if args.size == "v15":
        # This reference has one document and no packed boundary.
        ids[ids == 2] = 3
    logits, aux = model(ids[:, :-1])
    loss = torch.nn.functional.cross_entropy(logits[0], ids[0, 1:])
    (loss + aux * 0.01).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    logits[0, -1].detach().numpy().tofile(args.out / "logits.f32")
    metrics = {
        "ids": ids[0].tolist(),
        "loss": loss.item(),
        "aux": aux.item(),
        "norm": norm.item(),
    }
    (args.out / "reference.json").write_text(json.dumps(metrics))
    print(args.size, "reference", loss.item(), aux.item(), norm.item())


if __name__ == "__main__":
    main()
