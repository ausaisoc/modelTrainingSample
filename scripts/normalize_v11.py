"""Print V1.1 prompt text without loading the model. Read arguments or one prompt per line."""

import argparse
import re
import sys
import unicodedata

# Mirror the literal replacements in the published tokenizer. Keep this tool
# standalone so the two inference scripts work without training dependencies.
MAPPING = {
    "‘’‚‛": "'",
    "“”„‟«»": '"',
    "‐‑‒–−": "-",
    "—―": " - ",
    "…": "...",
    "•": "*",
    "§": " section ",
    "£": " gbp ",
    "€": " eur ",
    "°": " degrees ",
    "×": " x ",
    "÷": " / ",
    "≤": " <= ",
    "≥": " >= ",
    "≠": " != ",
    "½": " 1/2 ",
    "¼": " 1/4 ",
    "¾": " 3/4 ",
    "æÆ": "ae",
    "œŒ": "oe",
    "ßẞ": "ss",
    "øØ": "o",
    "łŁ": "l",
    "ðÐ": "d",
    "þÞ": "th",
    "đĐ": "d",
    "\u00ad": "",
}
TRANS = str.maketrans({c: dst for src, dst in MAPPING.items() for c in src})


def normalize_prompt(text):
    """Keep printable lowercase ASCII. Separate words across unsupported characters."""
    text = unicodedata.normalize("NFKD", text.translate(TRANS))
    text = re.sub("[\u0300-\u036f]", "", text)
    text = re.sub("[^ -~]+", " ", text.lower())
    return " ".join(text.split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="*")
    args = parser.parse_args()
    if args.text:
        result = normalize_prompt(" ".join(args.text))
        if not result:
            parser.error("No supported text remains. Please rephrase the question.")
        print(result)
    else:
        # A blank output line preserves alignment with an empty or unsupported input.
        for line in sys.stdin:
            print(normalize_prompt(line))


if __name__ == "__main__":
    main()
