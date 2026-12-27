"""Single-device FP32 pretraining with deterministic shuffled windows."""

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import TINY, Config, LoopedLM
from prepare import DATA, ROOT, tokenizer_id


def auto_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_data(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    if meta["tokenizer"] != tokenizer_id():
        raise ValueError("Tokenizer mismatch. Rebuild the dataset.")
    streams = []
    for split in ("train", "val"):
        ids = np.memmap(folder / f"{split}.bin", mode="r", dtype="<u2")
        if hashlib.sha256(ids).hexdigest() != meta[split]["sha256"]:
            raise ValueError(f"Invalid {split} data. Rebuild the dataset.")
        streams.append(ids)
    return meta, *streams


def batch(ids, windows, length, device):
    indices = windows[:, None] * length + np.arange(length + 1)
    tokens = torch.from_numpy(ids[indices].astype(np.int64)).to(device)
    return tokens[:, :-1], tokens[:, 1:]


def losses(model, inputs, targets):
    logits, aux = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten()), aux


@torch.no_grad()
def evaluate(model, ids, length, size, device):
    model.eval()
    n = (len(ids) - 1) // length
    selected = np.linspace(0, n - 1, min(n, 8 * size), dtype=int)
    values = []
    for i in range(0, len(selected), size):
        x, y = batch(ids, selected[i : i + size], length, device)
        ce, _ = losses(model, x, y)
        values.append(ce * len(x))
    model.train()
    return (torch.stack(values).sum() / len(selected)).item()


def learning_rate(step, steps, peak):
    warmup = min(100, max(1, steps // 10))
    if step <= warmup:
        return peak * step / warmup
    phase = (step - warmup) / (steps - warmup)
    return peak * (0.55 + 0.45 * math.cos(math.pi * phase))


def train(args):
    cfg = TINY if args.preset == "tiny" else Config()
    length = args.length if args.length is not None else cfg.context
    if not 1 <= length <= cfg.context:
        raise ValueError(f"length must be between 1 and {cfg.context}")
    torch.manual_seed(args.seed)
    with torch.device("meta"):
        total, active = LoopedLM(cfg).counts()
    print(
        f"{total:,} unique parameters, {active:,} active/token/pass, "
        f"{cfg.layers} layers x {cfg.passes} passes",
        flush=True,
    )
    if args.count:
        return
    meta, train_ids, val_ids = load_data(args.data)
    windows = (len(train_ids) - 1) // length
    if min(windows, (len(val_ids) - 1) // length) < 1:
        raise ValueError("Each split needs at least length + 1 tokens")
    per_step = args.batch * args.accum
    steps = args.steps or math.ceil(windows / per_step)
    settings = {
        "config": asdict(cfg),
        "data": meta,
        "steps": steps,
        "seed": args.seed,
        "length": length,
        "batch": args.batch,
        "accum": args.accum,
        "lr": args.lr,
        "aux": args.aux,
    }
    device = args.device
    run = args.run or ROOT / "outputs" / f"looped-{args.preset}"
    run.mkdir(parents=True, exist_ok=True)
    path = run / "latest.pt"
    if path.exists() and not args.resume:
        raise FileExistsError(f"{path} exists. Use --resume or choose another --run.")
    model = LoopedLM(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1
    )
    start = 0
    if getattr(args, "init_from", None):
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True, mmap=True)
        previous = checkpoint["settings"]
        if (
            previous["config"] != settings["config"]
            or previous["data"]["tokenizer"] != meta["tokenizer"]
        ):
            raise ValueError("Initial weights require the same model and tokenizer")
        model.load_state_dict(checkpoint["model"])
        with args.init_from.open("rb") as f:
            settings["initial_weights_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        print(
            f"Loaded weights from {args.init_from} at step {checkpoint['step']}. Starting fresh AdamW."
        )
        del checkpoint
    if args.resume:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "initial_weights_sha256" in checkpoint["settings"]:
            settings["initial_weights_sha256"] = checkpoint["settings"]["initial_weights_sha256"]
        if checkpoint["settings"] != settings:
            raise ValueError("Resume with the original data, model and training settings")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["step"]
        del checkpoint
    end = min(steps, args.stop_after or steps)
    print(f"{device} | {start} -> {end} of {steps} steps | {per_step * length} tokens/update")
    epoch = -1
    timer = time.monotonic()
    for step in range(start + 1, end + 1):
        lr = learning_rate(step, steps, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        metrics = []
        for micro in range(args.accum):
            offset = (step - 1) * per_step + micro * args.batch
            indices = []
            for idx in range(offset, offset + args.batch):
                current, pos = divmod(idx, windows)
                if current != epoch:
                    epoch = current
                    order = np.random.default_rng(args.seed + epoch).permutation(windows)
                indices.append(order[pos])
            x, y = batch(train_ids, np.asarray(indices), length, device)
            ce, aux = losses(model, x, y)
            ((ce + args.aux * aux) / args.accum).backward()
            metrics.append(torch.stack([ce.detach(), aux.detach()]))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step == start + 1 or step % 10 == 0 or step == end:
            ce, aux = torch.stack(metrics).mean(0).tolist()
            print(
                f"step {step} train {ce:.4f} balance {aux:.4f} lr {lr:.2g} "
                f"elapsed {time.monotonic() - timer:.1f}s",
                flush=True,
            )
        if step % args.interval == 0 or step == end:
            val = evaluate(model, val_ids, length, args.batch, device)
            print(f"step {step} validation {val:.4f} perplexity {math.exp(val):.1f}", flush=True)
            temp = path.with_suffix(".tmp")
            torch.save(
                {
                    "settings": settings,
                    "model": model.state_dict(),
                    "step": step,
                    "optimizer": optimizer.state_dict(),
                    "validation": val,
                },
                temp,
            )
            temp.replace(path)


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return int(value)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["tiny", "100m"], default="100m")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--device", default=auto_device())
    parser.add_argument("--length", type=positive)
    parser.add_argument("--batch", type=positive, default=2)
    parser.add_argument("--accum", type=positive, default=4)
    parser.add_argument(
        "--steps", type=positive, help="Total schedule, defaults to about one epoch"
    )
    parser.add_argument("--stop-after", type=positive, help="Pause after this absolute step")
    parser.add_argument(
        "--interval", type=positive, default=100, help="Validate and save every N steps"
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--aux", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--resume", action="store_true")
    startup.add_argument(
        "--init-from",
        type=Path,
        help="Start a new schedule using compatible checkpoint weights only",
    )
    parser.add_argument("--count", action="store_true")
    train(parser.parse_args())
