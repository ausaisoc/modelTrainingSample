"""English screening shared between pretraining and instruction data."""

import re
from functools import lru_cache

import fasttext

from sources import files

# Reject non-Latin prose, but allow accented Latin names, punctuation and maths.
OTHER_SCRIPT = re.compile(r"[\u0370-\u052f\u0590-\u1cff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
HOLDOUT = re.compile(
    r"\b(?:emma woodhouse|a tale of two cities|jane austen.s emma|emma \(novel\))\b", re.IGNORECASE
)


@lru_cache(maxsize=1)
def detector():
    return fasttext.load_model(str(next(files("language"))))


def english(texts, confidence=0.80):
    """Decide independently for each paragraph or conversation turn."""
    if not texts:
        return []
    cleaned = [" ".join(s.split()) for s in texts]
    labels, scores = detector().predict(cleaned, k=1)
    return [
        bool(
            tag
            and tag[0] == "__label__en"
            and score[0] >= confidence
            and not OTHER_SCRIPT.search(s)
            and "\ufffd" not in s
        )
        for s, tag, score in zip(cleaned, labels, scores, strict=True)
    ]
