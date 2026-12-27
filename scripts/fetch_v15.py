"""Fetch the additional English Gutenberg shards into a separate cache."""

import json

from fetch_expansion import ROOT, fetch

if __name__ == "__main__":
    for row in json.loads((ROOT / "data/manifests/v15_books.json").read_text()):
        fetch(row, ROOT / "data/raw/v15")
