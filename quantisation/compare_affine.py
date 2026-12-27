"""Compare next-token distributions on the V1 mixed-text validation stream."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from escarpment import Model
from v1_io import checksum, load, require


def windows(source, n):
    stream = np.memmap(source, mode="r", dtype="<u2")
    size = (len(stream) - 1) // 512
    require(size >= n, "Insufficient windows")
    return np.stack(
        [
            stream[i * 512 : (i + 1) * 512 + 1]
            for i in (j * (size - 1) // (n - 1) for j in range(n))
        ]
    )


@torch.inference_mode()
def compare(source, paths, rows):
    # Use whole windows with no internal EOS. This keeps the standard single-sequence runner valid.
    rows = rows[~np.any(rows[:, 1:512] == 2, axis=1)].astype(np.int64)
    require(len(rows) > 0, "No intact windows")
    x = torch.from_numpy(rows[:, :512])
    y = torch.from_numpy(rows[:, 1:]).reshape(-1)

    def hidden(model):
        return torch.cat([model.hidden(b) for b in x.split(2)]).flatten(0, 1)

    stage, weights, _ = load(source)
    teacher = Model(weights)
    ref = hidden(teacher)
    out = {"stage": stage, "windows": len(rows), "targets": len(y), "models": {}}
    for path in paths:
        s, w, _ = load(path)
        require(s == stage, "Checkpoint mismatch")
        m = Model(w)
        h = hidden(m)
        nll = ce = kl = agree = 0
        for a, b, t in zip(ref.split(128), h.split(128), y.split(128), strict=True):
            fp = F.log_softmax(F.linear(a, teacher.w["embed"]), dim=-1)
            q = F.log_softmax(F.linear(b, m.w["embed"]), dim=-1)
            nll += F.nll_loss(fp, t, reduction="sum").item()
            ce += F.nll_loss(q, t, reduction="sum").item()
            kl += (fp.exp() * (fp - q)).sum().item()
            agree += int((fp.argmax(-1) == q.argmax(-1)).sum().item())
        count = len(y)
        out["fp32_ppl"] = math.exp(nll / count)
        p = path / "model.safetensors" if path.is_dir() else path
        out["models"][checksum(p)] = {
            "bytes": p.stat().st_size,
            "kl_nats": kl / count,
            "perplexity": math.exp(ce / count),
            "top1_equal": agree,
        }
        print(json.dumps(out, allow_nan=False), flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("stream", type=Path, help="Full processed V1 val.bin")
    p.add_argument("packs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--windows-only",
        action="store_true",
        help="Stream already contains the 16 selected rows",
    )
    args = p.parse_args()
    torch.set_num_threads(3)
    selected = (
        np.fromfile(args.stream, dtype="<u2").reshape(16, 513)
        if args.windows_only
        else windows(args.stream, 16)
    )
    scores = compare(args.reference, args.packs, selected)
    args.out.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
