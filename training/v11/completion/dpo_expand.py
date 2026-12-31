"""V1.1 preference expansion, independently reproducible from the frozen pilot."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from dpo_pairs import MIX, key, pair, partition, sha

PILOT = "954a362eef894fd1d838d7cd1594989158b60641312960b303c3d963cbe268a6"
SA = "dc0b0ae7f6bd348a9330c178a4d8c7e8f78c2f368cd6dc9fddaa3a2f7528b563"
PLACES = {"landforms", "coastal_features", "inland_waters", "public_places"}


def field(doc):
    """Identify one answer using an explicit relation in the source passage."""
    topic = doc["topic"]
    if (
        topic not in PLACES | {"victorian_schools", "elections", "localities"}
        or not doc.get("locator")
        or not doc.get("group")
    ):
        return
    slot = int(topic in PLACES or topic == "elections")
    q, a = doc["qa"][slot]
    question, chosen = q["content"].lower(), a["content"].lower()
    text = doc["text"].lower()
    if (
        not chosen.endswith(".")
        or not (question + chosen).isascii()
        or not (question + chosen).isprintable()
        or not key(chosen)
    ):
        return
    value = chosen[:-1]
    if topic == "elections":
        valid = (
            question.startswith("how many candidates ")
            and re.fullmatch(r"[0-9]+ candidates", value)
            and re.findall(r"\b([0-9]+ candidates)\b", text) == [value]
        )
    elif topic == "localities":
        valid = "postcode" in question and re.findall(r"postcode (?:is )?(\d{4})\b", text) == [
            value
        ]
    elif topic == "victorian_schools":
        valid = question.startswith(("which town or suburb", "where in victoria")) and any(
            s in text
            for s in (f" in {value} and groups it in ", f" in {value}. its education sector ")
        )
    else:
        topic = "gazetteer"
        valid = (
            "2021" in question
            and ("sa3" in question or "statistical area" in question)
            and any(
                s in text
                for s in (
                    f" in {value} (sa3)",
                    f" in {value} on the abs 2021",
                    f" (sa3) at that point is {value}.",
                    f" in the {value} statistical area (sa3)",
                    f" in the statistical area of {value} under the 2021",
                )
            )
        )
    if not valid or key(chosen) in key(question):
        return
    return dict(
        id=doc["id"],
        topic=topic,
        group=doc["group"],
        split=partition(doc["group"]),
        locator=doc["locator"],
        prompt=question,
        chosen=chosen,
    ), slot


def facts(worker=Path("completion-dec28"), extra=()):
    mix = Path("au-next/mix.jsonl")
    root = worker / "sft/general"
    meta = json.loads((root / "metadata.json").read_text())
    if sha(mix) != MIX or any(
        sha(root / (split + ".jsonl")) != meta[split]["sha256"] for split in ("train", "val")
    ):
        raise ValueError("source drift")
    docs = list(map(json.loads, mix.read_text().splitlines()))
    texts = {d["id"]: d["text"] for d in docs}
    candidates = {item[0]["prompt"]: item for d in docs if (item := field(d))}
    seen = Counter()
    matches = set()
    held = {key(r["prompt"]) for r in extra}
    for split in ("train", "val"):
        with (root / (split + ".jsonl")).open() as f:
            for r in map(json.loads, f):
                turns = r["messages"]
                for m in turns:
                    if m["role"] == "user":
                        k = key(m["content"])
                        if split == "val" and k in held:
                            raise ValueError("generated prompt in held-out data")
                        seen[k] += 1
                item = candidates.get(turns[0]["content"])
                if item and split == "train" and r["source"] == "facts" and len(turns) == 2:
                    row, index = item
                    if turns[1] == dict(role="assistant", content=row["chosen"]) and r[
                        "id"
                    ].startswith(f"facts-au-{row['id']}-{index}-"):
                        matches.add(row["id"])
    pools = defaultdict(list)
    for row, _ in candidates.values():
        if row["id"] in matches and seen[key(row["prompt"])] == 1:
            pools[row["topic"], row["split"]].append(row)
    rows = []
    for topic in ("elections", "localities", "victorian_schools", "gazetteer"):
        train_n, dev_n = {"elections": (160, 24), "localities": (352, 40)}.get(topic, (256, 32))
        for split, n in (("train", train_n), ("dev", dev_n)):
            pairs = pair(pools[topic, split], texts, n)
            if len(pairs) != n:
                raise ValueError((topic, split, len(pairs), len(pools[topic, split])))
            rows.extend(pairs)
    return rows


# Reciprocal prompts share the same facts. The rejected reply answers the other question.
# Separate situations, vocabulary and templates for diagnostics.
RELEVANCE = [
    (
        "missing",
        "{n} found a {x}. no location was given.",
        "where did {n} find it?",
        "what did {n} find?",
        "you didn't say where.",
        "a {x}.",
    ),
    (
        "rewrite",
        "here is a sentence. {n} owns a {x}.",
        "make it a question.",
        "make it negative.",
        "does {n} own a {x}?",
        "{n} does not own a {x}.",
    ),
    (
        "plans",
        "{n} and i plan to meet at the {place}.",
        "ask {n} to suggest a time.",
        "ask {n} for directions.",
        "{n}, what time should we meet?",
        "{n}, how do i get to the {place}?",
    ),
    (
        "trip",
        "i leave {a} for {b}.",
        "where am i going?",
        "where am i leaving from?",
        "you're going to {b}.",
        "you're leaving from {a}.",
    ),
    (
        "delivery",
        "the {x} is for {n}. the {y} is for {m}.",
        "who gets the {y}?",
        "who gets the {x}?",
        "{m}.",
        "{n}.",
    ),
    (
        "time",
        "the concert starts at {h} and ends at {k}.",
        "when does it start?",
        "when does it end?",
        "it starts at {h}.",
        "it ends at {k}.",
    ),
    (
        "correction",
        "i first wrote {day} on the invitation, then changed it to {other}.",
        "what day was on the first draft?",
        "which day is on the invitation now?",
        "{day}.",
        "{other}.",
    ),
    (
        "note",
        "i'm writing to {n} about the {x}.",
        "ask to borrow it.",
        "thank them for lending it to me.",
        "hi {n}, could i borrow your {x}?",
        "thanks for lending me your {x}, {n}.",
    ),
    (
        "intent",
        "we're meeting at the {place} on {day}.",
        "write a question confirming the day.",
        "write a question confirming the venue.",
        "are we meeting on {day}?",
        "are we meeting at the {place}?",
    ),
    (
        "colour",
        "the {x} is {colour} and the {y} is {shade}.",
        "which item is {colour}?",
        "which item is {shade}?",
        "the {x}.",
        "the {y}.",
    ),
    (
        "route",
        "{n} will be in {a} on {day}.",
        "which city will {n} be in?",
        "which day will {n} be there?",
        "{a}.",
        "{day}.",
    ),
]
RELEVANCE_DEV = [
    (
        "lost",
        "the lost property desk has a {colour} {x} and a {shade} {y}.",
        "what colour is the {y}?",
        "what colour is the {x}?",
        "{shade}.",
        "{colour}.",
    ),
    (
        "notice",
        "the {place} opens at {h} on {day}.",
        "ask an open question about the opening time that day.",
        "ask a yes or no question about opening before {h}.",
        "what time does the {place} open on {day}?",
        "does the {place} open before {h} on {day}?",
    ),
]
# In half of these examples the repeated fragment replaces requested information.
# The other half include an unnecessary repeated phrase or sentence.
REPEAT = [
    (
        "lose",
        "write one line saying i lost a {colour} {x}.",
        "i lost a {colour} {x}.",
        "i lost a {colour} {x}. i lost a {colour} {x}.",
    ),
    (
        "explain",
        "{n} left the {x} at home. tell me what happened.",
        "{n} left the {x} at home.",
        "the {x} is a {x} is a {x}.",
    ),
    (
        "request",
        "ask {n} to bring a {x} and a {y}.",
        "{n}, could you bring a {x} and a {y}?",
        "{n}, could you bring a {x} and a {x}?",
    ),
    (
        "quiet",
        "write a short sign asking for quiet in the {place} on {day}.",
        "please keep quiet in the {place} on {day}.",
        "please keep quiet in the {place} on {day}. please keep quiet in the {place} on {day}.",
    ),
    ("packing", "list the {x} and the {y} just once each.", "{x}, {y}.", "{x}, {x}."),
    (
        "sign",
        "write a sign saying the {place} opens at {h} and closes at {k}.",
        "open from {h} to {k}.",
        "open at {h}. open at {h}.",
    ),
    (
        "directions",
        "please tell {n} to go to the {place}.",
        "{n}, please go to the {place}.",
        "{n}, please go to the {place}. please go to the {place}.",
    ),
    (
        "greeting",
        "give {n} a short welcome to {b}.",
        "welcome to {b}, {n}!",
        "welcome to {b}, {n}! welcome to {b}, {n}!",
    ),
    (
        "thank",
        "thank {n} for finding my {x}.",
        "thanks for finding my {x}, {n}.",
        "thanks for finding my {x}, my {x}, my {x}.",
    ),
    (
        "cancel",
        "let {n} know the {day} class is cancelled.",
        "hi {n}, the class on {day} is cancelled.",
        "hi {n}, hi {n}, hi {n}.",
    ),
    ("list", "join these names with and, in order. {n}, {m}.", "{n} and {m}.", "{n} and {n}."),
    (
        "move",
        "i moved from {a} to {b}. summarise the move in one sentence.",
        "you moved from {a} to {b}.",
        "you moved from {a} to {a}.",
    ),
    (
        "paint",
        "give both paint colours in a short phrase. {colour}, {shade}.",
        "{colour} and {shade}.",
        "{colour} and {colour}.",
    ),
    (
        "reminder",
        "remind me once to pack my {x} for {day}.",
        "remember to pack your {x} for {day}.",
        "remember to pack your {x} for {day}. remember to pack your {x} for {day}.",
    ),
    (
        "edit",
        "remove the repeated words. the {colour} {x} is mine is mine.",
        "the {colour} {x} is mine.",
        "the {colour} {x} is mine is mine.",
    ),
    (
        "days",
        "which two days are mentioned here? we meet on {day} and again on {other}.",
        "{day} and {other}.",
        "{day} and {day}.",
    ),
    (
        "borrow",
        "ask {n} if i can borrow a {x}. keep it brief.",
        "{n}, could i borrow a {x}?",
        "could i borrow a {x}? could i borrow a {x}? could i borrow a {x}?",
    ),
    (
        "return",
        "say sorry to {n} for losing the {y}.",
        "sorry i lost the {y}, {n}.",
        "sorry, sorry, sorry, sorry.",
    ),
    (
        "train",
        "write the departure and arrival times in order. depart at {h}, arrive at {k}.",
        "{h}, then {k}.",
        "{h}, then {h}.",
    ),
    (
        "check",
        "ask if the {place} is open on {day}.",
        "is the {place} open on {day}?",
        "is the {place} open on {day}, on {day}, on {day}?",
    ),
]
REPEAT_DEV = [
    (
        "borrowers",
        "{n} and i need a {x} and a {y}. what should we take?",
        "a {x} and a {y}.",
        "a {x} and a {x}.",
    ),
    (
        "invitation",
        "invite {n} to the {place} in a single question.",
        "would you like to come to the {place}, {n}?",
        "would you like to come to the {place}, {n}? would you like to come to the {place}, {n}?",
    ),
]
TRAIN = [
    "adelaide brisbane darwin melbourne perth sydney cairns bendigo",
    "pencil basket backpack ticket towel notebook camera scarf",
    "mira ben holly max zoe ali grace luca",
    "9am 10am 11am noon 1pm 2pm 3pm 4pm",
    "monday tuesday wednesday thursday friday saturday sunday",
    "park station library cafe pool gallery market theatre",
    "blue green black red yellow brown white purple",
]
DEV = [
    "ballarat bathurst dubbo orange bundaberg toowoomba geelong townsville",
    "jacket helmet suitcase glove wallet jumper watch belt",
    "jem rosa kim theo june jo sam nina",
    "8am 9am 10am 11am noon 1pm 2pm 3pm",
    TRAIN[4],
    "museum bakery cinema studio bookshop clinic hall garden",
    "orange grey pink violet maroon tan silver gold",
]


def all_scenarios():
    for split, sets, rel, rep in (
        ("train", TRAIN, RELEVANCE, REPEAT),
        ("dev", DEV, RELEVANCE_DEV, REPEAT_DEV),
    ):
        cities, objects, names, times, days, places, colours = [s.split() for s in sets]

        def row(family, kind, question, good, bad):
            group = "scenario-" + family
            ident = group + "-" + hashlib.sha256(question.encode()).hexdigest()[:16]
            return dict(
                id=ident,
                locator=ident,
                group=group,
                split=split,
                topic=kind,
                preference="constructed_" + kind,
                prompt=question,
                chosen=good,
                rejected=bad,
            )

        for template in rel + rep:
            family = template[0]
            seen = set()
            for i in range(8):
                for j in range(8):
                    # Pick distinct entities and keep event times in order.
                    t = i % 4
                    v = dict(
                        a=cities[i],
                        b=cities[(i + 1 + j % 7) % 8],
                        x=objects[j],
                        y=objects[(j + 1 + i % 7) % 8],
                        n=names[i],
                        m=names[(i + 1 + j % 7) % 8],
                        h=times[t],
                        k=times[4 + j % 4],
                        day=days[(i + j) % 7],
                        other=days[(i + j + 1 + i % 6) % 7],
                        place=places[j],
                        colour=colours[i],
                        shade=colours[(i + 1 + j % 7) % 8],
                    )
                    vals = [s.format(**v) for s in template[1:]]
                    if tuple(vals) in seen:
                        continue
                    seen.add(tuple(vals))
                    if len(vals) == 5:
                        ctx, q1, q2, a, b = vals
                        yield row(family, "relevance", ctx + " " + q1, a, b)
                        yield row(family, "relevance", ctx + " " + q2, b, a)
                    else:
                        yield row(family, "repetition", *vals)


def scenarios():
    families = defaultdict(list)
    for row in all_scenarios():
        families[row["split"], row["topic"]].append(row)
    for (split, kind), rows in families.items():
        # Keep reciprocal examples together when sampling.
        width = 2 if kind == "relevance" else 1
        blocks = [rows[i : i + width] for i in range(0, len(rows), width)]
        blocks.sort(key=lambda b: hashlib.sha256(b[0]["id"].encode()).digest())
        count = 1024 if split == "train" else 128
        if len(rows) < count:
            raise ValueError((split, kind, len(rows)))
        for block in blocks[: count // width]:
            yield from block


REVIEW_SHA = "e5125d80cd5a8364b085beb414eff565a89e9f96f4ca129f8800b4d5925ecf7b"


def extras(review):
    if sha(review) != REVIEW_SHA:
        raise ValueError("changed assistant review")
    rows = list(map(json.loads, review.read_text().splitlines()))
    if len(rows) != 24 or any(r["split"] != "train" or not r["reason"] for r in rows):
        raise ValueError("missing review")
    return list(scenarios()) + rows


def validate(rows):
    ids = {}
    prompts = set()
    seen = {}
    for r in rows:
        for k in ("prompt", "chosen", "rejected"):
            s = r[k]
            if (
                not s.strip()
                or s.strip() != s
                or not s.isascii()
                or not s.isprintable()
                or s.lower() != s
            ):
                raise ValueError("invalid text")
        if r["split"] not in ("train", "dev") or key(r["chosen"]) == key(r["rejected"]):
            raise ValueError("invalid comparison")
        if r["id"] in ids or key(r["prompt"]) in prompts:
            raise ValueError("duplicate row")
        prompts.add(key(r["prompt"]))
        ids[r["id"]] = r
        for k in ("group", "locator"):
            if seen.setdefault((k, key(r[k])), r["split"]) != r["split"]:
                raise ValueError("split leakage")
    for r in rows:
        if r.get("donor"):
            d = ids[r["donor"]]
            if (
                d["split"] != r["split"]
                or d["topic"] != r["topic"]
                or d["group"] == r["group"]
                or d["donor"] != r["id"]
                or d["chosen"] != r["rejected"]
            ):
                raise ValueError("mismatched donor")
    for split in ("train", "dev"):
        for kind in ("synthetic_field_swap", "constructed_relevance"):
            group = [r for r in rows if r["split"] == split and r["preference"] == kind]
            if Counter(r["chosen"] for r in group) != Counter(r["rejected"] for r in group):
                raise ValueError("answer imbalance")


def combine(pilot, additional, more):
    if sha(pilot) != PILOT:
        raise ValueError("pilot changed")
    rows = list(map(json.loads, pilot.read_text().splitlines())) + additional + more
    validate(rows)
    if Counter(r["split"] for r in rows) != {"train": 4120, "dev": 512}:
        raise ValueError("incomplete mix")
    return b"".join((json.dumps(r, sort_keys=True) + "\n").encode() for r in rows)


def build(worker):
    more = extras(worker / "expanded-review.jsonl")
    return combine(worker / "dpo-pairs.jsonl", facts(worker, more), more)
