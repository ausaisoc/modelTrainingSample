"""Download and prepare the two public validation subsets used for the V1 comparison."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

from huggingface_hub import hf_hub_download
from pyarrow import parquet

from v1_io import checksum, require

SETS = {
    "arc": (
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Easy/validation-00000-of-00001.parquet",
        "ed890ff1e4cef7a7140d3a30dcea3ed2c9d467c6458f447ad9ef0176d8dcbb74",
    ),
    "piqa": (
        "baber/piqa",
        "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
        "piqa_validation.parquet",
        "2b17ee1215b1ceb2ddabf4c90a05c5a8b833bef9d207960f57d111c43a2080f3",
    ),
}
EXPECTED = "8f6bdd75283aecef873257f12b7b29ab78c1e71c75e8089706c8eb26630e1682"


def clean(text):
    replacements = {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "«": '"',
        "»": '"',
        "–": "-",
        "—": " - ",
        "‑": "-",
        "−": "-",
        "…": "...",
        "•": "*",
        "§": " section ",
        "£": " GBP ",
        "€": " EUR ",
        "°": " degrees ",
        "×": " x ",
        "≤": " <= ",
        "≥": " >= ",
        "≠": " != ",
        "½": " 1/2 ",
        "¼": " 1/4 ",
        "¾": " 3/4 ",
        "æ": "ae",
        "Æ": "AE",
        "œ": "oe",
        "Œ": "OE",
        "\u00ad": "",
    }
    normal = unicodedata.normalize("NFD", text.translate(str.maketrans(replacements)))
    text = " ".join(
        "".join(ch for ch in normal if not 0x300 <= ord(ch) <= 0x36F).split()
    )
    return text if text.isascii() and text.isprintable() else ""


def examples(name):
    repo, rev, filename, sha = SETS[name]
    f = hf_hub_download(repo, filename, revision=rev, repo_type="dataset", token=False)
    require(checksum(f) == sha, "Unexpected validation file")
    raw = parquet.read_table(f).to_pylist()
    raw.sort(key=lambda row: hashlib.sha256(str(row).encode()).digest())
    count = 0
    for row in raw:
        if name == "arc":
            prompt = clean(row["question"])
            options = list(map(clean, row["choices"]["text"]))
            answer = row["choices"]["label"].index(row["answerKey"])
        else:
            prompt = clean(row["goal"])
            options = [clean(row["sol1"]), clean(row["sol2"])]
            answer = int(row["label"])
        if prompt and all(options) and len(prompt) + max(map(len, options)) <= 500:
            yield {"task": name, "prompt": prompt, "choices": options, "answer": answer}
            count += 1
            if count == 200:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    raw = "".join(
        json.dumps(row) + "\n" for name in SETS for row in examples(name)
    ).encode()
    require(
        hashlib.sha256(raw).hexdigest() == EXPECTED,
        "The selected examples differ from the evaluation set",
    )
    with out.open("xb") as f:
        f.write(raw)
    print("400 questions verified")
