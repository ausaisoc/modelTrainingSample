"""Run the V1.1 MLX chat bundle. No network calls or saved history."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

if __package__:
    from .normalize_v11 import normalize_prompt
else:
    from normalize_v11 import normalize_prompt

ROOT = Path(__file__).resolve().parents[1]


def reply(engine, bundle, messages, tokens):
    # Keep complete exchanges. The engine is authoritative about token counts.
    while True:
        request = json.dumps({"messages": messages})
        result = subprocess.run(
            [
                engine,
                "infer",
                "--bundle",
                bundle,
                "--dialogue",
                "--fixed-context",
                "--temperature",
                "0",
                "--tokens",
                str(tokens),
                "--prompt",
                request,
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.rstrip("\n")
        if "exceed 512 tokens" not in result.stderr:
            raise SystemExit(result.stderr.strip() or "Inference failed")
        if len(messages) < 3:
            raise ValueError(
                "Please shorten the question to fit the 512-token context."
            )
        del messages[:2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine", type=Path, default=ROOT / "rust-mlx/target/release/looped-mlx"
    )
    parser.add_argument("--bundle", type=Path, default=ROOT / "outputs/v11/chat")
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("question", nargs="*")
    args = parser.parse_args()
    if not args.engine.is_file() or not (args.bundle / "config.json").is_file():
        parser.error("Build the V1.1 engine and download the chat bundle first.")
    if not 1 <= args.tokens <= 480:
        parser.error("Choose between 1 and 480 output tokens.")
    history = []
    one = bool(args.question)
    if not one:
        print(
            "EscarpmentLLM V1.1 · research checkpoint · answers can be wrong",
            file=sys.stderr,
        )
        print(
            "Use /reset to clear the conversation or /quit to leave.", file=sys.stderr
        )
    while True:
        try:
            text = (
                " ".join(args.question)
                if one
                else input("You > " if sys.stdin.isatty() else "")
            )
        except EOFError:
            break
        text = text.strip()
        if text == "/quit":
            break
        if text == "/reset":
            history.clear()
        elif text or one:
            text = normalize_prompt(text)
            if not text:
                message = "No supported text remains. Please rephrase the question."
                if one:
                    parser.error(message)
                print(message, file=sys.stderr)
                continue
            turns = history + [{"role": "user", "content": text}]
            try:
                answer = reply(args.engine, args.bundle, turns, args.tokens)
            except ValueError as error:
                if one:
                    parser.error(str(error))
                print(error, file=sys.stderr)
                continue
            print(
                ("V1.1 > " if not one and sys.stdin.isatty() else "") + answer,
                flush=True,
            )
            if answer.strip():
                history = turns + [{"role": "assistant", "content": answer}]
        if one:
            break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(file=sys.stderr)
