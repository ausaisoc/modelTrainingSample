"""Paired private development questions. Never include references in an inference request."""

import hashlib
import json
from collections import Counter

PARTS = ("heldout", "recall")
DEFAULT_ROWS = 19


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def load(root, limit=DEFAULT_ROWS, system=None):
    info = json.loads((root / "manifest.json").read_bytes())
    require(
        info["private"] and info["version"] == 1 and set(info["files"]) == set(PARTS),
        "invalid probe manifest",
    )
    require(limit is None or limit > 0, "invalid sample size")
    require(digest((root / "credits.json").read_bytes()) == info["credits"], "credits changed")
    if system is not None:
        require(digest(system.encode()) == info["system"], "unexpected role")
    unique = set()
    facts = set()
    result = {}
    for part in PARTS:
        data = (root / (part + ".jsonl")).read_bytes()
        pin = info["files"][part]
        require(pin["sha256"] == digest(data), "changed probe file")
        items = [json.loads(line) for line in data.splitlines()]
        require(
            len(items) == pin["rows"] > 0 and Counter(r["topic"] for r in items) == pin["topics"],
            "coverage changed",
        )
        group = {r["fact"] for r in items}
        require(len(group) == pin["facts"] and not group & facts, "overlapping facts")
        facts.update(group)
        for r in items:
            require(
                r["sources"] and r["expected"].strip() and r["batch"] in info["source_batches"],
                "missing source",
            )
            ms = r["messages"]
            require(len(ms) % 2 == 1, "target in input")
            for i, m in enumerate(ms):
                s = m["content"]
                require(
                    m["role"] == ("assistant" if i % 2 else "user")
                    and s.isascii()
                    and s.isprintable()
                    and s.strip()
                    and "<|" not in s,
                    "invalid prompt",
                )
            key = tuple(m["content"].lower() for m in ms)
            require(key not in unique, "repeated prompt")
            unique.add(key)
        result[part] = items[:limit]
    return result


def prompt(item, lower=False):
    # Always rebuild turns, even for a trusted file, to strip evaluation metadata.
    return {
        "messages": [
            dict(role=m["role"], content=m["content"].lower() if lower else m["content"])
            for m in item["messages"]
        ]
    }


def normal(s):
    return " ".join(s.lower().split()).rstrip(".?!")


def score(items, answers):
    require(len(items) == len(answers) > 0, "incomplete responses")
    matches = [bool(normal(a)) and normal(a) == normal(r["expected"]) for r, a in zip(items, answers)]
    return dict(
        rows=len(items),
        facts=len({r["fact"] for r in items}),
        empty=sum(not a.strip() for a in answers),
        exact_normalized=sum(matches),
        topic_rows=dict(Counter(r["topic"] for r in items)),
        selection=digest(json.dumps([r["id"] for r in items], separators=(",", ":")).encode()),
        lookup=False,
    )
