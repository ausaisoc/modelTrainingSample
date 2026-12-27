"""Merge filtered Smol-SmolTalk and existing local conversations without cutting replies."""

import hashlib
import json
import re
from collections import Counter

from english import HOLDOUT, english
from instruct import CHAT_DATA, IGNORE, encode
from prepare import tokenizer, tokenizer_id
from sources import ROOT, check_space, files, records

DEST = ROOT / "data/processed/instruct_expanded"
TRANSLATION = re.compile(
    r"\b(?:translate|translated|translations?|bilingual|multilingual)\b", re.IGNORECASE
)


def normalize(messages):
    messages = [{"role": m["role"], "content": m["content"].strip()} for m in messages]
    if len(messages) > 1 and messages[0]["role"] == "system" and messages[1]["role"] == "user":
        system = messages.pop(0)
        messages[0]["content"] = system["content"] + "\n\n" + messages[0]["content"]
    if not messages or len(messages) % 2:
        return None
    for i, m in enumerate(messages):
        if not m["content"] or m["role"] != ("assistant" if i % 2 else "user"):
            return None
    return messages


def accepted_language(texts):
    # Check turns separately so a long English prompt cannot mask a foreign answer.
    if any(TRANSLATION.search(t) or HOLDOUT.search(t) or "```" in t for t in texts):
        return False
    parts = []
    for t in texts:
        parts.append(t)
        for p in t.splitlines():
            if p != t and len(p.split()) >= 8 and p.count(" ") > 0:
                parts.append(p)
    return all(english(parts))


def fit_turns(tok, msgs):
    """Keep the longest complete English prefix. Never start with an orphan follow-up."""
    used = targets = end = 0
    for i in range(0, len(msgs), 2):
        pair = msgs[i : i + 2]
        if sum(len(m["content"]) for m in pair) > 4000:
            break
        ids, labels = encode(tok, pair)
        if used + len(ids) > 512:
            break
        used += len(ids)
        targets += sum(y != IGNORE for y in labels)
        end = i + 2
    return msgs[:end], used, targets


def examples(split):
    with (CHAT_DATA / f"{split}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            yield {**row, "source": "local-" + row["task"]}
    for path in files("smoltalk"):
        if not path.name.startswith("test-" if split == "val" else "train-"):
            continue
        for i, row in enumerate(records(path)):
            yield {
                "id": f"{path.stem}-{i}",
                "task": "chat",
                "origin": "HuggingFaceTB/smol-smoltalk",
                "source": row["source"],
                "messages": row["messages"],
            }


def build(dest=DEST):
    dest.mkdir(exist_ok=True, parents=True)
    tok = tokenizer()
    seen = set()
    meta = {"tokenizer": tokenizer_id()}
    # Reserve validation prompts before considering any training examples.
    for split in ["val", "train"]:
        counts, rejected = Counter(), Counter()
        targets = maximum = multi = tokens = shortened = 0
        hasher = hashlib.sha256()
        with (dest / f"{split}.tmp").open("wb") as f:
            for i, row in enumerate(examples(split)):
                if i % 25000 == 0:
                    check_space()
                    print(split, i, "kept", sum(counts.values()), flush=True)
                msgs = normalize(row["messages"])
                if not msgs:
                    rejected["format"] += 1
                    continue
                # Reserve the actual user instruction, independent of the system text.
                prompt = next(m["content"] for m in row["messages"] if m["role"] == "user")
                signature = hashlib.sha256(" ".join(prompt.casefold().split()).encode()).digest()
                if signature in seen:
                    rejected["duplicate"] += 1
                    continue
                original = row["messages"]
                # Language-check the original, separate system and user messages.
                if not accepted_language([m["content"] for m in original]):
                    rejected["language_code_or_holdout"] += 1
                    continue
                kept, length, count = fit_turns(tok, msgs)
                if not kept:
                    rejected["long"] += 1
                    continue
                seen.add(signature)
                shortened += int(len(kept) < len(msgs))
                row.update(
                    messages=kept, tokens=length, target_tokens=count, original_turns=len(msgs) // 2
                )
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                f.write(line)
                hasher.update(line)
                counts[row["source"]] += 1
                maximum = max(maximum, length)
                targets += count
                tokens += length
                multi += int(len(kept) > 2)
        meta[split] = {
            "sha256": hasher.hexdigest(),
            "examples": sum(counts.values()),
            "sources": counts,
            "rejected": rejected,
            "tokens": tokens,
            "target_tokens": targets,
            "max_tokens": maximum,
            "multi_turn": multi,
            "complete_prefixes": shortened,
        }
        if not counts:
            raise ValueError(f"Empty {split}")
    for split in ("val", "train"):
        (dest / f"{split}.tmp").replace(dest / f"{split}.jsonl")
    (dest / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    build()
