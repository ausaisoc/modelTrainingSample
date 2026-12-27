"""Build local, provenance-tagged messages from the Gutenberg splits."""

import csv
import hashlib
import itertools
import json
import random
import re
from collections import Counter

from prepare import BOOKS, HERE, ROOT, tokenizer, tokenizer_id

CHAT_DATA = ROOT / "data/processed/looped_instruct"
EOS = 2
PAD = 1
IGNORE = -100
ROLE = {"user": "Reader: ", "assistant": "Tutor: "}
# A separate encoding for the prefix lets generation end the prompt exactly
# where the first supervised token starts, even with byte-level BPE.


def encode(tok, messages):
    ids, labels = [], []
    for i, msg in enumerate(messages):
        role = msg["role"]
        if role != ("assistant" if i % 2 else "user") or not msg["content"].strip():
            raise ValueError("Expected alternating nonempty reader and tutor messages")
        prefix = tok.encode(ROLE[role]).ids
        content = tok.encode(msg["content"]).ids
        if role == "assistant":
            content.append(EOS)
        else:
            content.extend(tok.encode("\n").ids)
        ids.extend(prefix + content)
        labels.extend([IGNORE] * len(prefix))
        labels.extend(content if role == "assistant" else [IGNORE] * len(content))
    if len(messages) % 2:
        prefix = tok.encode(ROLE["assistant"]).ids
        ids.extend(prefix)
        labels.extend([IGNORE] * len(prefix))
    return ids, labels


def conversation(*texts):
    return [{"role": "assistant" if i % 2 else "user", "content": s} for i, s in enumerate(texts)]


def opening(text, title, fields):
    end, q1, a1, q2, a2, ask, answer, task, reply = fields
    stop = text.index(end) + len(end)
    passage = text[:stop]
    if passage[-1] not in ".?!":
        passage = passage.rstrip(",;") + "…"
    yield "reading", conversation(f"From {title}\n\n{passage}\n\n{q1}", a1, q2, a2), text[:stop]
    yield "book_qa", conversation(ask, answer), text[:stop]
    yield "writing", conversation(task, reply), text[:stop]


NAME = r"(?:(?:Mr|Mrs|Dr)\. |(?:Miss|Sir|Lady|Colonel|Captain|Aunt|Uncle) )?[A-Z][a-z]{2,}"
SPEAKER = re.compile(
    rf'^[“"‘](.{{12,165}}?[!?,.])[”"’] (?:said|cried|asked|replied|answered|returned|'
    rf"observed|exclaimed|whispered|continued|added) ({NAME})(?=[.,!?])"
)
GLOSSARY = json.loads((HERE / "glossary.json").read_text(encoding="utf-8"))
QUOTES = {"“": "”", '"': '"', "‘": "’"}


def spoken(p):
    if not 18 <= len(p) <= 190 or p[0] not in QUOTES or p[-1] != QUOTES[p[0]]:
        return False
    return p[-2] in "?!." and not re.search(r'["“”‘]|’(?:\s|$)', p[1:-1])


def candidates(paragraphs, title, rng):
    pairs = list(itertools.pairwise(paragraphs))
    rng.shuffle(pairs)
    used_words = set()
    for p, following in pairs:
        if len(p) > 550 or "_" in p or "[" in p:
            continue
        if 85 <= len(p) <= 320 and p[-1] in ".!?“”’" and "____" not in p:
            terms = [
                w for w in re.findall(r"\b[a-z]+\b", p) if w in GLOSSARY and w not in used_words
            ]
            if terms:
                word = rng.choice(terms)
                used_words.add(word)
                prompt = rng.choice(
                    [
                        f"Can you explain the word “{word}” in simple terms?",
                        f"Give a short gloss for “{word}”.",
                        f"I’m puzzled by “{word}”. What does it usually mean?",
                    ]
                )
                answer = rng.choice(
                    [
                        f"A common meaning of “{word}” is “{GLOSSARY[word]}”.",
                        f"You can think of “{word}” as “{GLOSSARY[word]}”.",
                        f"“{word}” usually means “{GLOSSARY[word]}”.",
                    ]
                )
                yield "vocabulary", conversation(f"{p}\n\n{prompt}", answer), p
        if spoken(p) and p[-2] == "?" and spoken(following) and "_" not in following:
            prompt = rng.choice(
                [
                    f"Complete this exchange from {title}. Give just the next speaker’s line.",
                    f"What reply follows this question in {title}? Omit the quotation marks.",
                    f"Continue the dialogue in {title} with the next reply only.",
                ]
            )
            yield "dialogue", conversation(f"{prompt}\n\n{p}", following[1:-1]), p + " " + following
        match = SPEAKER.match(p)
        if (
            match
            and match[2]
            not in {"Mrs", "Miss", "Sir", "Lady", "Captain", "Lord", "Aunt", "Uncle", "Colonel"}
            and not re.search(r'["“”‘]|’\s', match[1])
            and p.endswith((".", "!", "?", "”", "’", '"'))
        ):
            quote, name = match.groups()
            question = rng.choice(
                [
                    "Who speaks first here?",
                    "Who says the opening words?",
                    "Identify the first speaker in this extract.",
                ]
            )
            yield (
                "speaker",
                conversation(
                    f"{p}\n\n{question}",
                    name,
                    "Quote just their opening words, keeping the original punctuation.",
                    quote,
                ),
                p,
            )
        if 90 < len(p) < 390 and p[-1] in ".!?”’" and p[0].isupper():
            words = list(re.finditer(r"\b[a-z]{5,12}\b", p))
            if len(words) >= 5:
                word = rng.choice(words[1:-1])
                gap = p[: word.start()] + "____" + p[word.end() :]
                if word[0].lower() not in gap.lower():
                    prompt = rng.choice(
                        [
                            "Restore the missing word.",
                            "Which word belongs in the blank?",
                            "Fill the gap with one word from the original.",
                        ]
                    )
                    yield "restore", conversation(f"{prompt} ({title})\n\n{gap}", word[0]), p
        if (
            80 < len(p) < 340
            and 70 < len(following) < 300
            and p.endswith((".", "!", "?"))
            and following[0].isupper()
            and following[-1] in ".!?"
            and not re.search(r"[_\[\]]", following)
        ):
            yield (
                "continuation",
                conversation(
                    f"Give the paragraph that follows this passage in {title}.\n\n{p}",
                    following,
                ),
                p + " " + following,
            )


def build():
    tok = tokenizer()
    written = json.loads((HERE / "readings.json").read_text(encoding="utf-8"))
    with (ROOT / "data/manifests/gutenberg_london.csv").open(encoding="utf-8") as f:
        books = list(csv.DictReader(f))
    CHAT_DATA.mkdir(parents=True, exist_ok=True)
    reports = {"tokenizer": tokenizer_id()}
    seen = set()
    for split in ("train", "val"):
        rows = []
        for book in books:
            if book["split"] != split:
                continue
            key, title = book["id"], book["title"]
            raw = (BOOKS / split / f"{key}.txt").read_text(encoding="utf-8")
            paragraphs = [" ".join(p.split()) for p in raw.split("\n\n") if p.strip()]
            text = " ".join(paragraphs)
            counts = Counter()
            limits = {
                "speaker": 12,
                "dialogue": 12,
                "restore": 6,
                "continuation": 6,
                "vocabulary": 14,
            }
            rng = random.Random(int(key))
            sources = [opening(text, title, written[key]), candidates(paragraphs, title, rng)]
            for source in sources:
                for task, messages, evidence in source:
                    if counts[task] >= limits.get(task, 1):
                        continue
                    prompt = messages[0]["content"].casefold()
                    if prompt in seen:
                        continue
                    start = text.index(evidence)
                    ids, labels = encode(tok, messages)
                    if len(ids) > 512:
                        continue
                    seen.add(prompt)
                    counts[task] += 1
                    rows.append(
                        {
                            "id": f"{key}-{task}-{start}",
                            "book_id": key,
                            "title": title,
                            "task": task,
                            "origin": (
                                "glossary"
                                if task == "vocabulary"
                                else "extractive"
                                if task in limits
                                else "codex"
                            ),
                            "source_start": start,
                            "source_end": start + len(evidence),
                            "messages": messages,
                            "tokens": len(ids),
                            "target_tokens": sum(y != IGNORE for y in labels),
                        }
                    )
            if sum(counts[t] for t in ("reading", "book_qa", "writing")) != 3:
                raise ValueError(f"Check authored conversations for {title}")
        random.Random(42).shuffle(rows)
        blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        (CHAT_DATA / f"{split}.jsonl").write_bytes(blob)
        reports[split] = {
            "sha256": hashlib.sha256(blob).hexdigest(),
            "examples": len(rows),
            "tasks": dict(Counter(r["task"] for r in rows)),
            "multi_turn": sum(len(r["messages"]) > 2 for r in rows),
            "max_tokens": max(r["tokens"] for r in rows),
            "target_tokens": sum(r["target_tokens"] for r in rows),
        }
    (CHAT_DATA / "metadata.json").write_text(json.dumps(reports, indent=2))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    build()
