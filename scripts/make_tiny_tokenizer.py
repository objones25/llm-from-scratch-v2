"""Build tests/fixtures/tiny_tokenizer.json: a 512-entry word-level tokenizer for the training tests.

The training tests run a 16-wide, 2-layer model. With the real 32,768-entry vocabulary, the output layer,
the loss and every checkpoint are dominated by the vocabulary, and those tests ran 2 to 4 s on CI. Training
uses a tokenizer only to encode and decode the progress-sample prompts and to copy it on export, so a small
one exercises the same code. Ids 0 and 1 are [UNK] and [PAD] as in the real tokenizer; every other id is a
word "w<id>", so any id the model emits decodes. Run it from the repository root:

    uv run python scripts/make_tiny_tokenizer.py
"""

from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

VOCAB_SIZE = 512
OUT_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "tiny_tokenizer.json"


def build() -> Tokenizer:
    vocab = {"[UNK]": 0, "[PAD]": 1} | {f"w{i}": i for i in range(2, VOCAB_SIZE)}
    unknown = "[UNK]"  # the tokenizer's marker for unknown words, not a credential
    tokenizer = Tokenizer(WordLevel(vocab, unk_token=unknown))
    tokenizer.pre_tokenizer = Whitespace()
    compiled = tokenizer.compile()
    if compiled.decode([VOCAB_SIZE - 1]) != f"w{VOCAB_SIZE - 1}":
        raise RuntimeError(f"id {VOCAB_SIZE - 1} does not decode to w{VOCAB_SIZE - 1}")
    return tokenizer


def main() -> None:
    build().save(str(OUT_PATH))
    print(f"wrote {OUT_PATH}")  # obs: allow LOG004 -- a one-off command-line script


if __name__ == "__main__":
    main()
