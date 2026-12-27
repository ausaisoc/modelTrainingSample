"""Collect completed English checkpoints and publish a validated, standalone model bundle."""

import argparse
import json
import math
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from safetensors.torch import save_file

from inference import generate
from model import Config, LoopedLM
from posttrain import file_digest
from prepare import HERE, ROOT, tokenizer, tokenizer_id

STAGE = ROOT / "outputs/release"
REPO = "au-ai-soc/modelTrainingSample"
SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ConnectTimeout=45",
    "-o",
    "ServerAliveInterval=20",
    "--",
]
REMOTE = "cd ~/workspace/TimeCapsuleLLM/outputs && test -f english-chat/complete && "


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fetch(host):
    require(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]*", host), "Supply an SSH alias")
    # Never send credentials to the trainer. Only fetch final files named below.
    command = REMOTE + "cat english-chat/scores.json"
    result = subprocess.run([*SSH, host, command], check=False, stdout=subprocess.PIPE, timeout=120)
    if result.returncode == 1:
        raise SystemExit("Training and evaluation are incomplete. No files published.")
    result.check_returncode()
    scores = json.loads(result.stdout)
    STAGE.mkdir(exist_ok=True, parents=True)
    for name, path in [
        ("base", "english-100m/latest.pt"),
        ("chat", "english-chat/chat.pt"),
    ]:
        digest = scores["sha256"][name]
        require(re.fullmatch("[a-f0-9]{64}", digest), "Missing checkpoint hash")
        dest = STAGE / (name + ".pt")
        if dest.exists() and file_digest(dest) == digest:
            continue
        tmp = STAGE / (digest + ".part")
        offset = tmp.stat().st_size if tmp.exists() else 0
        command = REMOTE + f"tail -c +{offset + 1} " + shlex.quote(path)
        with tmp.open("ab") as out:
            subprocess.run([*SSH, host, command], stdout=out, check=True, timeout=1800)
        if file_digest(tmp) != digest:
            tmp.unlink()
            raise ValueError("Transfer checksum mismatch")
        tmp.replace(dest)
    (STAGE / "scores.json").write_text(json.dumps(scores, indent=2))
    return scores


def check(base, chat, scores):
    settings = base["settings"]
    recipe = chat["recipe"]
    corpus = read(ROOT / "data/processed/english_expanded/metadata.json")
    instruct = read(ROOT / "data/processed/instruct_expanded/metadata.json")
    require(
        settings == chat["settings"]
        and settings["config"] == asdict(Config())
        and settings["data"] == corpus
        and "initial_weights_sha256" not in settings
        and settings["steps"] == base["step"] == chat["step"] == 84756
        and corpus["tokenizer"] == instruct["tokenizer"] == tokenizer_id(),
        "Wrong or unfinished base model",
    )
    require(
        recipe["base_sha256"] == scores["sha256"]["base"]
        and recipe["data"] == instruct
        and scores["validation"] == instruct["val"]
        and recipe["updates"] == chat["update"] == 2 * math.ceil(instruct["train"]["examples"] / 8)
        and recipe["epochs"] == 2
        and recipe["batch"] == 8,
        "Wrong or unfinished chat model",
    )
    for key in ("base", "chat"):
        result = scores[key]
        require(
            result["assistant_tokens"] == instruct["val"]["target_tokens"]
            and all(
                math.isfinite(result[m]) and result[m] >= 1 for m in ("book_ppl", "assistant_ppl")
            )
            and result["exact"]["restore"][1] == 4,
            "Missing or invalid evaluation",
        )


def export_weights(checkpoint, path):
    state = checkpoint["model"]
    with torch.device("meta"):
        model = LoopedLM(Config())
    model.load_state_dict(state, strict=True, assign=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Non-finite weights")
    save_file({k: v.contiguous() for k, v in state.items()}, str(path))


def build(folder, scores):
    checkpoints = {}
    for name in ["base", "chat"]:
        path = STAGE / (name + ".pt")
        require(
            file_digest(path) == scores["sha256"][name],
            "Mismatched benchmark and weights",
        )
        checkpoints[name] = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    base, chat = checkpoints["base"], checkpoints["chat"]
    check(base, chat, scores)
    export_weights(base, folder / "base.safetensors")
    export_weights(chat, folder / "model.safetensors")
    tokenizer().save(str(folder / "tokenizer.json"))
    for path in [
        HERE / "model.py",
        HERE / "inference.py",
        ROOT / "LICENSE",
        ROOT / "data/manifests/expanded_sources.json",
    ]:
        shutil.copyfile(path, folder / path.name)
    public = {
        k: {metric: v for metric, v in scores[k].items() if metric != "samples"}
        for k in checkpoints
    }
    for name, content in [
        ("config", base["settings"]["config"]),
        ("metrics", public),
        (
            "training",
            {
                "base": base["settings"],
                "chat": chat["recipe"],
                "checkpoints": scores["sha256"],
            },
        ),
    ]:
        (folder / (name + ".json")).write_text(json.dumps(content, indent=2, allow_nan=False))
    for is_base in (False, True):
        generate(folder, "What is a river?", base=is_base, limit=2)
    (folder / "README.md").write_text(card(public, base["settings"], chat["recipe"]))
    files = {p.name: file_digest(p) for p in folder.iterdir()}
    (folder / "checksums.json").write_text(json.dumps(files, indent=2))


def card(scores, settings, recipe):
    base, chat = scores["base"], scores["chat"]
    return f"""---
language:
- en
library_name: pytorch
tags:
- text-generation
- mixture-of-experts
- research
datasets:
- wikimedia/wikipedia
- manu/project_gutenberg
- HuggingFaceTB/smol-smoltalk
---

# modelTrainingSample

The Australian AI Society trained this experimental English decoder from scratch to demonstrate pretraining and instruction tuning on a single Apple M4 Max. The instruct weights are in `model.safetensors` and the base weights are in `base.safetensors`.

## Run locally

Download this repository and run the included PyTorch example with Python 3.12. The script uses greedy CPU decoding and the supplied custom architecture.

```bash
python -m pip install torch safetensors tokenizers
python inference.py "What is a river?"
python inference.py --base "The river"
```

## Model and training

The 100,279,936-parameter decoder applies the same eight blocks twice, with six Gated DeltaNet blocks and two sparse attention blocks per pass. Each token selects two of eight routed experts in addition to a shared expert. The 512-token context includes both prompt and answer. The 50,000-token London byte-level BPE and historical code come from [TimeCapsuleLLM by Hayk Grigorian](https://github.com/haykgrigo3/TimeCapsuleLLM). The [Australian AI Society project](https://github.com/ausaisoc/modelTrainingSample) adds a Qwen4-inspired design with shared depth.

Pretraining used 347,159,367 tokens from 1,359 Gutenberg works and 367,147 articles from the November 2023 Simple English and selected English Wikipedia shards. The model trained for {settings["steps"]:,} AdamW updates with {settings["length"] * settings["batch"] * settings["accum"]:,} positions per update, seed {settings["seed"]}, FP32, peak learning rate {settings["lr"]}, 100 warmup steps, cosine decay and a routing penalty of {settings["aux"]}. The last batch wraps into the next shuffled pass.

Instruction tuning used 207,986 filtered Smol-SmolTalk conversations and 487 locally generated examples. Two epochs of eight conversations per batch gave {recipe["updates"]:,} updates with peak learning rate {recipe["peak"]}. Only assistant text and end markers contributed to the loss. English screening is probabilistic. Oversized exchanges were omitted and only complete pairs were kept.

## Held-out results

| Metric | Base | Instruct |
|---|---:|---:|
| Text perplexity | {base["book_ppl"]:.3f} | {chat["book_ppl"]:.3f} |
| Reply perplexity | {base["assistant_ppl"]:.3f} | {chat["assistant_ppl"]:.3f} |
| Missing word exact matches | {base["exact"]["restore"][0]}/4 | {chat["exact"]["restore"][0]}/4 |

Lower perplexity means better next-token prediction. Text evaluation used 8,192 targets from the same validation sample monitored during training. Reply evaluation used 11,176 conversations and {chat["assistant_tokens"]:,} supervised targets including end markers. Greedy missing-word answers were compared ignoring case and surrounding whitespace. Four examples give very weak evidence of generalisation.

## Limitations and attribution

This educational model can repeat data, generate harmful stereotypes, invent facts or fail to follow instructions. These benchmarks do not establish reliability, safety or general reasoning ability. The instruction mix favours short exchanges. Use for experimentation and evaluation.

The MIT licence covers the included code. [Wikipedia contributors](https://huggingface.co/datasets/wikimedia/wikipedia) supplied article text under the dataset's CC BY-SA 3.0 and GFDL terms. [Gutenberg](https://huggingface.co/datasets/manu/project_gutenberg) works have individual rights conditions. See [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) for instruction provenance. The pinned source manifest, training metadata, evaluation metrics and file checksums are included. Raw datasets and optimiser state are omitted.
"""


def publish(folder):
    tokens = re.findall(r"hf_[A-Za-z0-9]{15,}", (ROOT / ".env").read_text())
    require(len(tokens) == 1, "Expected one Hugging Face token in .env")
    api = HfApi(endpoint="https://huggingface.co", token=tokens[0])
    require(api.whoami()["name"] == REPO.split("/")[0], "Unexpected publisher account")
    expected = {p.name: p for p in folder.iterdir()}
    try:
        info = api.model_info(REPO, files_metadata=True)
    except RepositoryNotFoundError:
        api.create_repo(REPO, private=True)
        info = api.model_info(REPO, files_metadata=True)
    files = {s.rfilename: s for s in info.siblings if s.rfilename != ".gitattributes"}
    if not files and info.private:
        api.upload_folder(
            repo_id=REPO,
            folder_path=folder,
            commit_message="Release evaluated English base and instruct models",
        )
        info = api.model_info(REPO, files_metadata=True)
        files = {s.rfilename: s for s in info.siblings if s.rfilename != ".gitattributes"}
    require(
        set(files) == set(expected),
        "Unexpected repository contents. Refusing to overwrite.",
    )
    for name, path in expected.items():
        entry = files[name]
        require(path.stat().st_size == entry.size, "Wrong uploaded size for " + name)
        if entry.lfs:
            require(file_digest(path) == entry.lfs.sha256, "Wrong remote digest for " + name)
        else:
            remote = api.hf_hub_download(repo_id=REPO, revision=info.sha, filename=name)
            require(
                file_digest(path) == file_digest(Path(remote)),
                "Wrong remote content for " + name,
            )
    if info.private:
        api.update_repo_settings(REPO, private=False)
    public = HfApi(endpoint="https://huggingface.co", token=False).model_info(REPO)
    require(
        not public.private and public.sha == info.sha,
        "Public revision verification failed",
    )
    (STAGE / "published.json").write_text(json.dumps({"repo": REPO, "revision": public.sha}))
    print("Published and verified https://huggingface.co/" + REPO)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="Publish after validation")
    parser.add_argument("--host", required=True, help="Training machine SSH alias")
    args = parser.parse_args()
    scores = fetch(args.host)
    with tempfile.TemporaryDirectory(dir=STAGE) as tmp:
        folder = Path(tmp)
        build(folder, scores)
        print((folder / "README.md").read_text())
        if args.publish:
            publish(folder)
