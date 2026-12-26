"""Compare base and chat models on exactly the same held-out examples."""

import argparse
import json
import math
from collections import Counter

import torch
from torch.nn import functional as F

from chat import reply
from instruct import IGNORE
from posttrain import BASE, RUN, file_digest, groups, load_model, read_split, tensors
from prepare import DATA, ROOT, tokenizer
from train import auto_device, evaluate, load_data


@torch.inference_mode()
def measure(path, rows, device, data=DATA):
    model, settings = load_model(path, device)
    model.eval()
    meta, _, val = load_data(data)
    if settings["data"] != meta:
        raise ValueError("Mismatch between checkpoint and validation corpus")
    ce = evaluate(model, val, settings["length"], 2, device)
    model.eval()
    losses, counts = Counter(), Counter()
    for batch in groups(rows, 0):
        inputs, labels = tensors(batch, device)
        logits, _ = model(inputs)
        scores = F.cross_entropy(
            logits.transpose(1, 2), labels, reduction="none", ignore_index=IGNORE
        )
        for (row, _, _), nll, count in zip(
            batch, scores.sum(1).tolist(), (labels != IGNORE).sum(1).tolist()
        ):
            losses[row["task"]] += nll
            counts[row["task"]] += count
    nll = sum(losses.values()) / sum(counts.values())
    print(path.name, "book CE", ce, "assistant CE", nll, flush=True)
    # Greedy CPU decoding avoids compiling a different GPU graph for each prefix length.
    model.cpu()
    tok = tokenizer()
    results = []
    correct, total = Counter(), Counter()
    for row, _, _ in rows:
        task = row["task"]
        if task not in {"speaker", "restore", "writing", "reading", "book_qa"}:
            continue
        messages = row["messages"]
        exact = task in {"speaker", "restore"}
        prompt = messages[:1] if exact else messages[:-1]
        target = messages[len(prompt)]["content"]
        output = reply(model, tok, prompt, limit=12 if exact else 40)
        record = {
            "id": row["id"],
            "prompt": prompt,
            "target": target,
            "generated": output,
        }
        if exact:
            match = output.casefold() == target.strip().casefold()
            correct[task] += int(match)
            total[task] += 1
            record["match"] = match
        results.append(record)
    return {
        "book_ppl": math.exp(ce),
        "assistant_ppl": math.exp(nll),
        "assistant_tokens": sum(counts.values()),
        "assistant_ce": nll,
        "ce_by_task": {k: losses[k] / counts[k] for k in counts},
        "exact": {k: [correct[k], total[k]] for k in total},
        "samples": results,
    }


def benchmark():
    meta, rows = read_split("val")
    device = auto_device()
    summary = {"validation": meta["val"]}
    for name, path in [("base", BASE), ("chat", RUN / "chat.pt")]:
        summary[name] = measure(path, rows, device)
    lines = [
        "# Looped MoE benchmark",
        "",
        "Both models saw the same prompts from *Emma* and *A Tale of Two Cities*.",
        "Lower perplexity is better. Exact matches ignore case and surrounding whitespace.",
        "",
        "| Check | Base | Chat |",
        "|---|---:|---:|",
    ]
    for metric, title in [
        ("book_ppl", "Book perplexity, 8,192 sampled targets"),
        ("assistant_ppl", f"Assistant perplexity, {len(rows)} conversations"),
    ]:
        lines.append(
            f"| {title} | {summary['base'][metric]:.2f} | {summary['chat'][metric]:.2f} |"
        )
    for key, label in [
        ("speaker", "Speaker identification"),
        ("restore", "Missing word"),
    ]:
        scores = [
            "/".join(map(str, summary[name]["exact"][key])) for name in ("base", "chat")
        ]
        lines.append(f"| {label} | {scores[0]} | {scores[1]} |")
    lines.extend(
        [
            "",
            "The book sample was monitored during pretraining. The chat tasks use shared templates.",
            "Missing words can have several plausible answers. These small checks do not establish general chat ability.",
            "Assistant perplexity includes end-of-turn tokens. Free generation uses greedy decoding.",
            "",
            "## Sample replies",
        ]
    )
    for a, b in zip(summary["base"]["samples"], summary["chat"]["samples"]):
        if "match" not in a:
            lines.extend(
                [
                    "",
                    "### " + a["id"],
                    "",
                    "~~~text",
                    *(m["role"] + " — " + m["content"] for m in a["prompt"]),
                    "Base — " + a["generated"],
                    "Chat — " + b["generated"],
                    "~~~",
                ]
            )
    free = [
        sample["generated"]
        for sample in summary["chat"]["samples"]
        if "match" not in sample
    ]
    glosses = sum(
        reply.startswith(("A common meaning of", "You can think of")) for reply in free
    )
    lines[11:11] = [
        "",
        "## Template check",
        "",
        (
            f"{glosses} of {len(free)} free responses began with one of the two stock vocabulary openings, "
            "although these prompts ask for reading comprehension, book facts or original writing. "
            "A lower assistant perplexity can reflect learning the answer format even when the answer is wrong."
        ),
        "",
    ]
    (RUN / "scores.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    temp = RUN / "report.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(RUN / "report.md")
    print("\n".join(lines[:11]))


def english_benchmark():
    base = ROOT / "outputs/english-100m/latest.pt"
    run = ROOT / "outputs/english-chat"
    data = ROOT / "data/processed/english_expanded"
    meta, rows = read_split("val", ROOT / "data/processed/instruct_expanded")
    chat = run / "chat.pt"
    saved = torch.load(chat, map_location="meta", mmap=True, weights_only=True)
    recipe = saved["recipe"]
    if (
        recipe["data"] != meta
        or recipe["base_sha256"] != file_digest(base)
        or saved["update"] != recipe["updates"]
    ):
        raise ValueError("Incomplete or mismatched English training run")
    summary = {"validation": meta["val"], "sha256": {}}
    for name, path in [("base", base), ("chat", chat)]:
        summary["sha256"][name] = file_digest(path)
        summary[name] = measure(path, rows, auto_device(), data)
    lines = [
        "# modelTrainingSample English evaluation",
        "",
        "Both models use the same validation examples. Lower perplexity is better.",
        "",
        "| Metric | Base | Instruct |",
        "|---|---:|---:|",
    ]
    for key, label in [
        ("book_ppl", "Pretraining text perplexity (8,192 sampled targets)"),
        ("assistant_ppl", f"Assistant perplexity ({len(rows):,} conversations)"),
    ]:
        lines.append(
            f"| {label} | {summary['base'][key]:.3f} | {summary['chat'][key]:.3f} |"
        )
    for task, score in summary["base"]["exact"].items():
        chat_score = summary["chat"]["exact"][task]
        lines.append(
            f"| {task} exact match | {score[0]}/{score[1]} | {chat_score[0]}/{chat_score[1]} |"
        )
    lines.extend(
        [
            "",
            "The pretraining sample spans the held-out book and Wikipedia token stream and was monitored during training.",
            "Assistant perplexity covers reply tokens and end markers. Exact matches use greedy decoding with case and surrounding whitespace ignored.",
            "These checks measure fit to this corpus. They give limited evidence about factual accuracy, safety or general chat quality.",
        ]
    )
    (run / "scores.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (run / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--english", action="store_true")
    if parser.parse_args().english:
        english_benchmark()
    else:
        benchmark()
