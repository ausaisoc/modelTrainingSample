"""Chat with a LoopedLM checkpoint in the Reader/Tutor format."""

import argparse
from pathlib import Path

import torch

from instruct import EOS, encode
from posttrain import RUN, load_model
from prepare import tokenizer
from train import auto_device, positive


@torch.inference_mode()
def reply(model, tok, messages, limit=48, temperature=0.0):
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Expected a final reader message")
    ids, _ = encode(tok, messages)
    while len(ids) + limit > model.cfg.context and len(messages) > 1:
        messages = messages[2:]
        ids, _ = encode(tok, messages)
    if len(ids) + limit > model.cfg.context:
        raise ValueError("Please shorten your message or lower --tokens.")
    answer = []
    device = model.embed.weight.device
    for _ in range(limit):
        logits, _ = model(torch.tensor([ids + answer], device=device), last_only=True)
        scores, options = logits[0, -1].cpu().topk(40)
        idx = (
            torch.multinomial((scores / temperature).softmax(0), 1).item() if temperature > 0 else 0
        )
        token = options[idx].item()
        if token == EOS:
            break
        answer.append(token)
    return tok.decode(answer).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RUN / "chat.pt")
    parser.add_argument("--prompt")
    parser.add_argument("--tokens", type=positive, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--device", default=auto_device())
    args = parser.parse_args()
    model, _ = load_model(args.checkpoint, args.device)
    model.eval()
    tok = tokenizer()
    messages = []
    while True:
        try:
            prompt = args.prompt if args.prompt is not None else input("Reader: ")
        except EOFError:
            break
        if not prompt.strip() or prompt == "/quit":
            break
        messages.append({"role": "user", "content": prompt})
        try:
            answer = reply(model, tok, messages, args.tokens, args.temperature)
        except ValueError as error:
            print(error)
            messages.pop()
        else:
            print("Tutor:", answer or "[end of response]")
            if answer:
                messages.append({"role": "assistant", "content": answer})
            else:
                messages.pop()
        if args.prompt is not None:
            break
