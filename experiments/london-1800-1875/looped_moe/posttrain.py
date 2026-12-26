"""Assistant-only supervised fine-tuning of the completed 100M base."""

import argparse
import hashlib
import json
import os
import random
import sys
from array import array
from pathlib import Path

import torch
from torch.nn import functional as F

from instruct import CHAT_DATA, IGNORE, PAD, encode
from model import Config, LoopedLM
from prepare import ROOT, tokenizer, tokenizer_id
from train import auto_device, learning_rate, positive

BASE = ROOT / "outputs/check-100m/latest.pt"
RUN = ROOT / "outputs/instruct-100m"
EPOCHS = 2
SIZE = 8
PEAK = 2e-5


def read_split(split, data=CHAT_DATA):
    tok = tokenizer()
    meta = json.loads((data / "metadata.json").read_text())
    path = data / f"{split}.jsonl"
    if (
        meta["tokenizer"] != tokenizer_id()
        or file_digest(path) != meta[split]["sha256"]
    ):
        raise ValueError("Instruction data or tokenizer has changed")
    rows = []
    with path.open("rb") as f:
        for line in f:
            row = json.loads(line)
            ids, labels = encode(tok, row["messages"])
            if (
                not ids
                or len(ids) > 512
                or len(row["messages"]) % 2
                or labels[-1] == IGNORE
            ):
                raise ValueError(f"Invalid example {row['id']}")
            # Avoid retaining hundreds of millions of Python integers for the larger mix.
            rows.append((row, array("H", ids), array("i", labels)))
    return meta, rows


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    settings = saved["settings"]
    if settings["data"]["tokenizer"] != tokenizer_id():
        raise ValueError("Tokenizer mismatch")
    if saved["step"] != settings["steps"]:
        raise ValueError(f"Incomplete base step {saved['step']}/{settings['steps']}")
    model = LoopedLM(Config(**settings["config"]))
    model.load_state_dict(saved["model"])
    return model.to(device), settings


def groups(rows, epoch):
    # Minimize right padding, randomize neighbours and batch order each epoch.
    rng = random.Random(42 + epoch)
    ordered = sorted(rows, key=lambda r: len(r[1]) + rng.randint(-12, 12))
    batches = [ordered[i : i + SIZE] for i in range(0, len(rows), SIZE)]
    rng.shuffle(batches)
    return batches


def tensors(rows, device):
    longest = max(len(ids) for _, ids, _ in rows) - 1
    length = ((longest + 31) // 32) * 32
    x = torch.full((len(rows), length), PAD, dtype=torch.long)
    y = torch.full_like(x, IGNORE)
    for i, (_, ids, labels) in enumerate(rows):
        x[i, : len(ids) - 1] = torch.tensor(ids[:-1])
        y[i, : len(ids) - 1] = torch.tensor(labels[1:])
    return x.to(device), y.to(device)


def save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def tune(base, run, device, data=CHAT_DATA, interval=40, recycle=False):
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    meta, rows = read_split("train", data)
    model, settings = load_model(base, device)
    if model.cfg != Config() or settings["length"] != 512:
        raise ValueError("Expected the 100M 512-token checkpoint")
    schedule = [b for epoch in range(EPOCHS) for b in groups(rows, epoch)]
    recipe = {
        "data": meta,
        "base_sha256": file_digest(base),
        "epochs": EPOCHS,
        "batch": SIZE,
        "peak": PEAK,
        "updates": len(schedule),
    }
    final, state = run / "chat.pt", run / "progress.pt"
    if final.exists():
        saved = torch.load(final, weights_only=True, map_location="cpu")
        if saved["recipe"] != recipe or saved["update"] != len(schedule):
            raise ValueError("Existing chat checkpoint has a different recipe")
        print("Chat training already complete")
        return
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PEAK, betas=(0.9, 0.95), weight_decay=0.01
    )
    start = 0
    if state.exists():
        previous = torch.load(state, weights_only=True, map_location="cpu")
        if previous["recipe"] != recipe:
            raise ValueError("Cannot resume different instruction recipe")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        start = previous["update"]
        del previous
    print(
        f"Assistant-only SFT on {device}, {len(rows)} rows, updates {start} to {len(schedule)}",
        flush=True,
    )
    model.train()
    for step, batch in enumerate(schedule[start:], start + 1):
        lr = learning_rate(step, len(schedule), PEAK)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, targets = tensors(batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x)
        # Causal right padding cannot affect real tokens. Omit balancing on
        # padded positions by training only on the response cross-entropy.
        loss = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == len(schedule):
            print(
                f"SFT {step}/{len(schedule)} assistant CE {loss.item():.4f} lr {lr:.3g}",
                flush=True,
            )
        del logits, loss
        if step % interval == 0 or step == len(schedule):
            saved = {
                "settings": settings,
                "step": settings["steps"],
                "recipe": recipe,
                "model": model.state_dict(),
                "update": step,
            }
            if step == len(schedule):
                save(saved, final)
                state.unlink(missing_ok=True)
            else:
                save({**saved, "optimizer": optimizer.state_dict()}, state)
                # Varying sequence lengths and expert loads can grow the Metal graph cache.
                # Restart the CLI only after a durable checkpoint. The schedule is seeded.
                if recycle and device == "mps" and step - start >= 1000:
                    print("Reloading the saved MPS worker at update", step, flush=True)
                    return True


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--data", type=Path, default=CHAT_DATA)
    parser.add_argument("--device", default=auto_device())
    parser.add_argument(
        "--interval", type=positive, default=40, help="Save every N updates"
    )
    args = parser.parse_args()
    if tune(args.base, args.run, args.device, args.data, args.interval, recycle=True):
        os.execv(sys.executable, [sys.executable, "-u", *sys.argv])
