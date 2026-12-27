"""Train a lowercase BPE from scratch. Validation is never a fitting input."""

import json
import string

from prepare_text import MAPPING, PRINTABLE, require
from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

CONTROL = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
ALPHABET = " " + string.ascii_lowercase + string.digits + string.punctuation
VOCAB = 16384
PATTERN = r"'s|'t|'re|'ve|'m|'ll|'d| ?[a-z]+| ?[0-9]{1,3}| ?[^a-z0-9 ]+| +"


def records(path):
    with path.open("rb") as f:
        for line in f:
            yield json.loads(line)


def chunks(text, maximum=16384):
    # Cut before a real word boundary so the next piece keeps its leading space.
    pos = 0
    while pos + maximum < len(text):
        end = text.rfind(" ", pos + 1, pos + maximum)
        if end < 0:
            end = text.find(" ", pos + maximum)
            if end < 0:
                break
        yield text[pos:end]
        pos = end
    yield text[pos:]


def normalizer():
    # Normalisation also lives inside tokenizer.json for Rust and Python inference.
    replacements = [
        normalizers.Replace(Regex("[" + src + "]"), dst) for src, dst in MAPPING.items()
    ]
    return normalizers.Sequence(
        replacements
        + [
            normalizers.NFKD(),
            normalizers.Replace(Regex("[\u0300-\u036f]"), ""),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[^ -~]+"), " "),
            normalizers.Replace(Regex(" +"), " "),
        ]
    )


def validate(tok, size=VOCAB):
    vocab = tok.get_vocab()
    require(len(vocab) == size and sorted(vocab.values()) == list(range(size)), "Bad IDs")
    require([tok.id_to_token(i) for i in range(5)] == CONTROL, "Control IDs changed")
    require(all(PRINTABLE.fullmatch(s) for s in vocab), "Non-printable or uppercase token")
    require(all(ch in vocab for ch in ALPHABET), "Incomplete alphabet")
    for s in (ALPHABET, *CONTROL, "test 123 !?", " a space "):
        ids = tok.encode(s).ids
        require(min(ids) >= 5 and tok.decode(ids) == s, "Non-reversible text or control injection")
    require(tok.encode("AUSTRALIA").ids == tok.encode("australia").ids, "Case mismatch")


def fit(lines, size=VOCAB):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(PATTERN), behavior="isolated")
    tok.decoder = decoders.Fuse()
    settings = trainers.BpeTrainer(
        vocab_size=size,
        special_tokens=CONTROL,
        initial_alphabet=list(ALPHABET),
        min_frequency=2,
        show_progress=False,
        max_token_length=32,
    )

    def screened():
        for text in lines:
            require(PRINTABLE.fullmatch(text), "Unscreened BPE training input")
            yield text

    tok.train_from_iterator(screened(), trainer=settings)
    # Reserve IDs in the model but never match text such as "<pad>" as a control.
    spec = json.loads(tok.to_str())
    spec["added_tokens"] = []
    tok = Tokenizer.from_str(json.dumps(spec))
    tok.normalizer = normalizer()
    validate(tok, size)
    return tok


def load(path, canonical=False):
    tok = Tokenizer.from_file(str(path))
    validate(tok)
    if canonical:
        # The bulk encoder independently verifies that its inputs are already canonical.
        tok.normalizer = None
    return tok
