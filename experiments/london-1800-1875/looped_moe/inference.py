"""Run from the downloaded model bundle with Python, torch, tokenizers and safetensors."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from model import Config, LoopedLM

ROOT = Path(__file__).resolve().parent


@torch.inference_mode()
def generate(folder, prompt, base=False, limit=48):
    cfg = Config(**json.loads((folder / "config.json").read_text()))
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    model = LoopedLM(cfg).eval()
    name = "base.safetensors" if base else "model.safetensors"
    model.load_state_dict(load_file(folder / name), strict=True)
    parts = [prompt] if base else ["Reader: ", prompt, "\n", "Tutor: "]
    tokens = [i for part in parts for i in tok.encode(part).ids]
    if not tokens or limit < 1 or len(tokens) + limit > cfg.context:
        raise ValueError("Prompt and reply must fit the 512-token context")
    answer = []
    for _ in range(limit):
        logits, _ = model(torch.tensor([tokens + answer]), last_only=True)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite output")
        index = int(logits[0, -1].argmax())
        if index == tok.token_to_id("</s>"):
            break
        answer.append(index)
    return tok.decode(answer).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--base", action="store_true")
    parser.add_argument("--tokens", default=48, type=int)
    args = parser.parse_args()
    print(generate(ROOT, args.prompt, args.base, args.tokens))
