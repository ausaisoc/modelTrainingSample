"""Construct immutable V1.1 continuation inputs. Run from the private worker mirror."""

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_text import clean, require

ROOT = Path("data/processed/v11")
TEXT = ROOT / "english"
CHAT = ROOT / "instruct"
TOKEN = "bebc90556181be739fe0140eb3389a1c3b0003d4279ab12b7630e2685d3cbb82"
MIX = "e8733831ab17d3f65f928052d487b64d2e923c4e775dca23e05b00f33a4f775a"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def dump(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def line(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n"


def tokens(tok, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    require(text and min(ids) >= 5 and tok.decode(ids) == text, "unrepresentable text")
    return ids


def conversation(tok, raw, source):
    messages = raw["messages"]
    target = raw.get("target_turn", len(messages) - 1)
    require(target == len(messages) - 1 and target % 2 == 1, "bad target")
    require(len(messages) == 2 or "target_turn" in raw, "ambiguous target")
    rec = dict(id=raw["id"], source=source, target_turn=target, messages=[])
    ids = []
    if raw.get("system"):
        rec["system"] = clean(raw["system"])
        for part in ("system: ", rec["system"], " "):
            ids.extend(tokens(tok, part))
    for i, msg in enumerate(messages):
        role = ("user", "assistant")[i % 2]
        require(msg["role"] == role, "turn order")
        body = clean(msg["content"])
        rec["messages"].append(dict(role=role, content=body))
        ids.extend(tokens(tok, ("reader: ", " tutor: ")[i % 2]))
        part = tokens(tok, body) + ([2] if i % 2 else [])
        if i == target:
            rec["target_tokens"] = len(part)
            rec["target_start"] = len(ids)
        ids.extend(part)
    require(len(ids) <= 512, "chat overflow")
    return dict(rec, tokens=len(ids))


def supplements(src, out, tok):
    originals = {}

    def checked(path):
        h = sha(path)
        result = list(rows(path))
        require(sha(path) == h, "changing input")
        originals[str(path.relative_to(src))] = h
        return result

    passages, replies, held = defaultdict(list), defaultdict(list), defaultdict(list)
    held_groups, held_texts, held_prompts = set(), set(), set()
    ids = set()

    def signature(r):
        return tuple(clean(m["content"]) for m in r["messages"][:-1])

    for tag in ("voice", "dialogue", "listening"):
        folder = src / f"elder_{tag}_v2"
        system = read(folder / "persona.json")["system"]
        registry = read(folder / "sources.json")
        for name in ("persona.json", "sources.json", "manifest.json"):
            originals[str((folder / name).relative_to(src))] = sha(folder / name)
        val = checked(folder / "val/pretrain.jsonl")
        held_groups.update(r["group"] for r in val)
        held_texts.update(clean(r["text"]) for r in val)
        for r in checked(folder / "val/posttrain.jsonl"):
            held_prompts.add(signature(r))
            held[tag].append(conversation(tok, r, tag))
        facts = {r["id"]: r for r in checked(folder / "trial/pretrain.jsonl")}
        chats = checked(folder / "trial/posttrain.jsonl")
        require(
            len(facts) == len(chats) and set(facts) == {r["id"] for r in chats},
            "missing trial pair",
        )
        for r in chats:
            p = facts[r["id"]]
            require(all(p[k] == r[k] for k in ("group", "sources", "topic")), "pair mismatch")
            require(set(p["sources"]) <= registry.keys(), "unknown credit")
            passages[tag].append(p)
        if (folder / "openers").exists():
            earlier = checked(folder / "openers/posttrain.jsonl")
            parents = {row["id"]: row for row in checked(folder / "train/posttrain.jsonl")}
            for r in earlier:
                parent = parents[r["parent"]]
                require(
                    parent["messages"][: len(r["messages"])] == r["messages"]
                    and parent["group"] == r["group"],
                    "invalid opener",
                )
            chats.extend(earlier)
        for r in chats:
            require(r["system"] == system and r["id"] not in ids, "persona or ID")
            ids.add(r["id"])
            replies[tag].append(conversation(tok, r, tag))
    for tag in replies:
        require(
            all(
                r["group"] not in held_groups and clean(r["text"]) not in held_texts
                for r in passages[tag]
            ),
            "voice leakage",
        )
        require(all(signature(r) not in held_prompts for r in replies[tag]), "held-out history")

    ak = src / "aboriginal_knowledge"
    manifest = read(ak / "manifest.json")
    originals["aboriginal_knowledge/manifest.json"] = sha(ak / "manifest.json")
    for name in ("pretrain", "posttrain"):
        require(
            sha(ak / f"teaching_subset/{name}.jsonl")
            == manifest["teaching_subset"]["sha256"][name],
            "unsealed teaching subset",
        )
    val = checked(ak / "val/pretrain.jsonl")
    blocked = {r["group"] for r in val}
    held_texts.update(clean(r["text"]) for r in val)
    held_prompts.update(signature(r) for r in checked(ak / "val/posttrain.jsonl"))
    byfact = defaultdict(list)
    for r in checked(ak / "teaching_subset/posttrain.jsonl"):
        byfact[r["fact"]].append(r)
    deferred = {}
    for r in checked(ak / "teaching_subset/pretrain.jsonl"):
        answers = byfact.pop(r["id"])
        require(len(answers) == 2 and r["sources"] and r["locator"], "unpaired teaching fact")
        if not r["text"].isascii() or any(
            not m["content"].isascii() for a in answers for m in a["messages"]
        ):
            deferred[r["id"]] = "review spelling"
        elif (
            r["group"] in blocked
            or clean(r["text"]) in held_texts
            or any(signature(a) in held_prompts for a in answers)
        ):
            deferred[r["id"]] = "validation overlap"
        else:
            passages["teaching"].append(r)
            for a in answers:
                replies["teaching"].append(
                    conversation(tok, dict(a, id=r["id"] + "-" + a["target"]), "teaching")
                )
    require(not byfact, "unpaired replies")
    dump(out / "deferred.json", deferred)
    dump(out / "sources.json", originals)
    return passages, replies, held


def pack(out, stage, reference, count, records, tok, general, ends, seed, val):
    """Each window starts with EOS. Sample equal-length natural suffixes for controls."""
    rng = random.Random(seed)
    window_count = count * 8
    blocks = [[] for _ in range(window_count)]
    docs = [(r, tokens(tok, clean(r["text"])) + [2]) for r in records]
    require(len(set(r["id"] for r, _ in docs)) == len(docs), "duplicate ID")
    require(len(set(tuple(x) for _, x in docs)) == len(docs), "duplicate passage")
    require(all(r.get("sources") or r.get("locator") for r, _ in docs), "missing provenance")
    rng.shuffle(docs)
    import heapq

    queue = [(0, i) for i in rng.sample(range(window_count), window_count)]
    heapq.heapify(queue)
    for r, doc in docs:
        length, i = heapq.heappop(queue)
        require(length + len(doc) <= 510, "passage does not fit")
        blocks[i].append((r, doc))
        heapq.heappush(queue, (length + len(doc), i))
    rng.shuffle(blocks)
    data = np.empty(count * 4096 + 1, dtype="<u2")
    control = np.empty_like(data)
    data[0] = control[0] = 2
    offset = 1
    ledger = []
    used = set()

    def span(n):
        while True:
            end = rng.choice(ends)
            if end not in used:
                used.add(end)
                return end - n, general[end - n : end]

    for block in blocks:
        for r, doc in block:
            n = len(doc)
            pos, other = span(n)
            data[offset : offset + n] = doc
            control[offset : offset + n] = other
            ledger.append(
                dict(
                    id=r["id"],
                    group=r["group"],
                    topic=r["topic"],
                    sources=r.get("sources", []),
                    locator=r.get("locator"),
                    offset=offset,
                    length=n,
                    control=pos,
                )
            )
            offset += n
        n = 512 - (offset - 1) % 512
        pos, other = span(n)
        data[offset : offset + n] = control[offset : offset + n] = other
        ledger.append(dict(replay=pos, offset=offset, length=n))
        offset += n
    require(
        offset == len(data)
        and np.array_equal(data == 2, control == 2)
        and np.all(data[::512] == 2),
        "boundary mismatch",
    )
    for name, arr in ((stage, data), (reference, control)):
        path = out / name
        path.mkdir()
        arr.tofile(path / "train.bin")
        (path / "ledger.jsonl").write_text("".join(map(line, ledger)))
        shutil.copyfile(TEXT / "val.bin", path / "val.bin")
        digest = sha(path / "train.bin")
        info = dict(
            format="v11",
            tokenizer=TOKEN,
            stage=name,
            steps=count,
            seed=seed,
            matched_control=name == reference,
            ledger=sha(path / "ledger.jsonl"),
            intervention=0 if name == reference else sum(len(x) for _, x in docs),
            train=dict(tokens=len(arr), sha256=digest),
            val=val,
        )
        dump(path / "metadata.json", info)
        print(name, len(docs), info["intervention"], count, flush=True)


def build(src, out):
    out.mkdir(mode=0o700)
    path = ROOT / "tokenizer/tokenizer.json"
    require(sha(path) == TOKEN and sha(Path("au-next/mix.jsonl")) == MIX, "wrong installation")
    tok = Tokenizer.from_file(str(path))
    passages, replies, held = supplements(src, out, tok)
    for tag, group in (("train", replies), ("val", held)):
        for name, records in group.items():
            (out / f"{name}-{tag}.jsonl").write_text("".join(map(line, records)))
            print(
                tag,
                name,
                len(records),
                sum(r["target_tokens"] for r in records),
                max(r["tokens"] for r in records),
            )
    mix = list(rows(Path("au-next/mix.jsonl")))
    require(len(mix) == 16107 and len({r["topic"] for r in mix}) == 45, "selection")
    meta = read(TEXT / "metadata.json")
    for split in ("train", "val"):
        require(sha(TEXT / f"{split}.bin") == meta[split]["sha256"], "text integrity")
    general = np.memmap(TEXT / "train.bin", dtype="<u2", mode="r")
    ends = [
        start + n
        for source, _, start, n in rows(TEXT / "train.index.jsonl")
        if source != "facts" and n > 512
    ]
    require(
        len(ends) > 40000
        and max(ends) <= len(general) - meta["train"]["files"]["facts"]
        and np.all(general[np.array(ends) - 1] == 2),
        "replay index",
    )
    for i, (stage, ctrl, count, docs) in enumerate(
        [
            ("A1", "R1", 832, mix + passages["teaching"]),
            ("F2", "R2", 224, passages["voice"] + passages["dialogue"]),
            ("L3", "R3", 96, passages["listening"]),
        ]
    ):
        pack(out, stage, ctrl, count, docs, tok, general, ends, 42 + i, meta["val"])
    dump(
        out / "receipt.json",
        {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("processed", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.processed, args.out)
