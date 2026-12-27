"""Autoregressive generation from a local looped MoE checkpoint."""

import argparse
from pathlib import Path

import torch

from model import Config, LoopedLM
from prepare import tokenizer, tokenizer_id
from train import auto_device, positive


@torch.inference_mode()
def sample(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    if tokenizer_id() != settings["data"]["tokenizer"]:
        raise ValueError("This checkpoint uses a different tokenizer")
    model = LoopedLM(Config(**settings["config"]))
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    model.to(args.device).eval()
    torch.manual_seed(args.seed)
    tok = tokenizer()
    ids = tok.encode(args.prompt).ids or [2]
    for _ in range(args.tokens):
        window = torch.tensor([ids[-settings["length"] :]], device=args.device)
        logits, _ = model(window, last_only=True)
        scores, choices = logits[0, -1].float().cpu().topk(min(args.top_k, model.cfg.vocab))
        if args.temperature <= 0:
            token = choices[0].item()
        else:
            index = torch.multinomial((scores / args.temperature).softmax(0), 1)
            token = choices[index].item()
        if token == 2:
            break
        ids.append(token)
    print(tok.decode(ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prompt", default="On a cold evening in London,")
    parser.add_argument("--device", default=auto_device())
    parser.add_argument("--tokens", type=positive, default=64)
    parser.add_argument("--top-k", type=positive, default=40)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    sample(parser.parse_args())
