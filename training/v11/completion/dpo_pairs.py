"""Construct balanced synthetic preference contrasts from V1.1 training records only."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

MIX = "e8733831ab17d3f65f928052d487b64d2e923c4e775dca23e05b00f33a4f775a"
# Only single-valued fields whose value can be checked directly in the passage.
FIELDS = {
    "animal_taxonomy": ("which family does ", r"in the family ([a-z]+idae) and the class "),
    "plant_taxonomy": ("which family does ", r"in the family ([a-z]+aceae) and the class "),
    "school_history": (
        (
            "what year starts the earliest recorded ",
            "give the start year of the earliest ",
            "when did the first listed ",
        ),
        r"(?:began in |starts in |the entry for )([0-9]{4})(?:\.| gives the classification)",
    ),
    "protected_areas": (
        ("what declaration date does capad 2024 give ", "for "),
        r"(?:it gives |the recorded date of declaration is )(\d{1,2} [a-z]+ \d{4})(?: as the declaration date)?\.",
    ),
}


def key(s):
    return " ".join(re.findall("[a-z0-9]+", s.lower()))


def partition(group):
    return "dev" if int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 8 == 0 else "train"


def eligibility(doc):
    topic = doc["topic"]
    if topic not in FIELDS or not doc.get("group") or not doc.get("locator"):
        return None
    start, pattern = FIELDS[topic]
    q, a = doc["qa"][0]
    question = q["content"].lower()
    answer = a["content"].lower()
    text = doc["text"].lower()
    if (
        not question.startswith(start)
        or (topic == "protected_areas" and "declaration date" not in question)
        or not question.isascii()
        or not question.isprintable()
        or re.findall(pattern, text) != [answer.removesuffix(".")]
        or not answer.endswith(".")
        or key(answer) in key(question)
    ):
        return None
    return dict(
        id=doc["id"],
        topic=topic,
        locator=doc["locator"],
        group=doc["group"],
        split=partition(doc["group"]),
        prompt=question,
        chosen=answer,
    )


def pair(rows, texts, limit):
    # Reciprocal pairs make the response distribution identical on both sides.
    # Never cross a split or borrow from the same source group.
    remaining = sorted(rows, key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    output = []
    while remaining and len(output) + 2 <= limit:
        a = remaining.pop()
        for i, b in enumerate(remaining):
            if (
                a["group"] == b["group"]
                or a["split"] != b["split"]
                or a["topic"] != b["topic"]
                or any(
                    key(x["chosen"]) in key(texts[y["id"]] + " " + y["prompt"])
                    for x, y in ((a, b), (b, a))
                )
            ):
                continue
            remaining.pop(i)
            for first, second in ((a, b), (b, a)):
                output.append(
                    dict(
                        first,
                        donor=second["id"],
                        rejected=second["chosen"],
                        preference="synthetic_field_swap",
                    )
                )
            break
    return output


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(worker=Path("completion-dec28")):
    mix = Path("au-next/mix.jsonl")
    root = worker / "sft/general"
    meta = json.loads((root / "metadata.json").read_text())
    if sha(mix) != MIX or any(
        sha(root / (k + ".jsonl")) != meta[k]["sha256"] for k in ("train", "val")
    ):
        raise ValueError("changed V1.1 inputs")
    with mix.open() as f:
        docs = list(map(json.loads, f))
    texts = {r["id"]: r["text"] for r in docs}
    if len(texts) != len(docs):
        raise ValueError("duplicate evidence id")
    candidates = {row["prompt"]: row for d in docs if (row := eligibility(d))}
    counts = Counter()
    matches = set()
    for split in ("train", "val"):
        with (root / (split + ".jsonl")).open() as f:
            for row in map(json.loads, f):
                turns = row["messages"]
                for turn in turns:
                    if turn["role"] == "user":
                        counts[key(turn["content"])] += 1
                item = candidates.get(turns[0]["content"])
                if (
                    item
                    and split == "train"
                    and row["source"] == "facts"
                    and len(turns) == 2
                    and turns[1] == dict(role="assistant", content=item["chosen"])
                    and row["id"].startswith("facts-au-" + item["id"] + "-0-")
                ):
                    matches.add(item["id"])
    pools = defaultdict(list)
    for item in candidates.values():
        if item["id"] in matches and counts[key(item["prompt"])] == 1:
            pools[item["topic"], item["split"]].append(item)
    output = []
    for topic in sorted(FIELDS):
        for split, limit in (("train", 256), ("dev", 32)):
            pairs = pair(pools[topic, split], texts, limit)
            if len(pairs) < 16:
                raise ValueError(f"insufficient verified rows for {topic} {split}: {len(pairs)}")
            output.extend(pairs)
    return b"".join((json.dumps(r, sort_keys=True) + "\n").encode() for r in output)


if __name__ == "__main__":
    import sys

    sys.stdout.buffer.write(build())
