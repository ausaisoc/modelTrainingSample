"""Generate one completion or read one independent prompt per line."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from escarpment import Model
from v1_io import CONTEXT, checksum, encode, load, require


def retrieve(stage, fmt, revision):
    from huggingface_hub import snapshot_download

    names = [
        stage + "/config.json",
        stage + "/model.safetensors",
        stage + "/tokenizer/merges.txt",
        stage + "/tokenizer/vocab.json",
    ]
    if fmt == "KQuant":
        stage = "kquant-mixed/" + stage
        names = ["kquant-mixed/" + name for name in names]
    elif fmt != "safetensors":
        names = [f"gguf/EscarpmentLLM-100M-{stage}-{fmt}.gguf"]
    hashes = json.loads(Path(__file__).with_name("checksums.json").read_text())
    root = Path(
        snapshot_download(
            "au-ai-soc/EscarpmentLLM-100M", revision=revision, allow_patterns=names
        )
    )
    for name in names:
        require(
            checksum(root / name) == hashes[name],
            f"Checksum mismatch for {name}. Use scripts and files from the same revision.",
        )
    return root / (stage if fmt in ("safetensors", "KQuant") else names[0])


@torch.inference_mode()
def generate(model, tok, chat, prompt, count, temperature, top_k, top_p, generator):
    ids = encode(tok, prompt, chat)
    start = len(ids)
    require(
        start + count <= CONTEXT,
        f"{start} prompt tokens plus {count} requested tokens exceed {CONTEXT}",
    )
    for _ in range(count):
        logits = model.logits(ids)[0].cpu()
        require(bool(torch.isfinite(logits).all()), "Nonfinite logits")
        if temperature == 0:
            nxt = logits.argmax().item()
        else:
            scores, idx = torch.topk(logits, top_k)
            probs = torch.softmax(scores / temperature, dim=0)
            probs[(probs.cumsum(0) - probs) >= top_p] = 0
            nxt = idx[torch.multinomial(probs, 1, generator=generator)].item()
        if nxt == 2:
            break
        ids.append(nxt)
    return tok.decode(ids[start:], skip_special_tokens=False)


def native(options, path):
    """Use an installed looped-mlx binary. The temporary bundle is removed on exit."""
    with tempfile.TemporaryDirectory() as tmp:
        if path.is_file() or json.loads((path / "config.json").read_text()).get(
            "format"
        ):
            from unpack_gguf import unpack

            out = Path(tmp) / "bundle"
            unpack(path, out)
            path = out
        cmd = [
            str(options.mlx.resolve()),
            "infer",
            "--bundle",
            str(path),
            "--tokens",
            str(options.tokens),
            "--temperature",
            str(options.temperature),
            "--top-k",
            str(options.top_k),
            "--top-p",
            str(options.top_p),
            "--seed",
            str(options.seed),
        ]
        if options.prompt is not None:
            cmd.extend(["--prompt", options.prompt])
        subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        type=Path,
        help="Local V1 directory (original or mixed), or a V1 GGUF",
    )
    p.add_argument(
        "--stage", choices=["base", "chat"], help="Hub variant, defaults to chat"
    )
    p.add_argument(
        "--format",
        choices=["safetensors", "F32", "Q8_0", "KQuant"],
        help="Hub download format, defaults to safetensors",
    )
    p.add_argument("--revision", default="main", help="Hub revision for downloads")
    p.add_argument(
        "--prompt", help="Omit to read one independent prompt per line, /quit to exit"
    )
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument(
        "--mlx",
        type=Path,
        help="Optional path to the looped-mlx executable on Apple silicon",
    )
    p.add_argument(
        "--metal",
        action="store_true",
        help="Use packed affine MLX kernels for the KQuant-inspired model on Apple silicon",
    )
    args = p.parse_args()
    if args.metal and (args.mlx or args.format not in (None, "KQuant")):
        p.error("--metal requires the mixed pack and cannot be combined with --mlx")
    if args.model and (args.stage or args.format):
        p.error(
            "--model reads its stage and format from the local file. Omit --stage and --format."
        )
    if not (
        0 < args.tokens < CONTEXT
        and 0 <= args.temperature < float("inf")
        and 1 <= args.top_k <= 50000
        and 0 < args.top_p <= 1
        and args.threads > 0
        and 0 <= args.seed < 2**64
    ):
        p.error("Invalid generation parameters")
    if args.prompt is not None and not args.prompt.strip():
        p.error("The prompt is empty")
    torch.set_num_threads(args.threads)
    path = args.model or retrieve(
        args.stage or "chat",
        args.format or ("KQuant" if args.metal else "safetensors"),
        args.revision,
    )
    if args.mlx:
        native(args, path)
        return
    if args.metal:
        if not path.is_dir() or not json.loads((path / "config.json").read_text()).get(
            "format"
        ):
            p.error("--metal requires a mixed pack directory")
        from metal_affine import Packed

        model = Packed(path)
        stage, tok = model.stage, model.tok
    else:
        stage, weights, tok = load(path)
        model = Model(weights)
    generator = torch.Generator().manual_seed(args.seed)

    def answer(prompt):
        return generate(
            model,
            tok,
            stage == "chat",
            prompt,
            args.tokens,
            args.temperature,
            args.top_k,
            args.top_p,
            generator,
        )

    if args.prompt is not None:
        print(answer(args.prompt))
        return
    if sys.stdin.isatty():
        print(
            f"V1 {stage}. Enter one prompt per line, or /quit to exit.", file=sys.stderr
        )
    for line in sys.stdin:
        prompt = line.rstrip("\r\n")
        if prompt == "/quit":
            break
        if prompt.strip():
            try:
                print(answer(prompt), flush=True)
            except ValueError as e:
                print(str(e), file=sys.stderr)


if __name__ == "__main__":
    main()
