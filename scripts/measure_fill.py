"""Measure how full the old run's rows were, and build artifacts/padding_example.json for the dashboard.

The old run gave every document its own 2,048-token row, cutting longer ones. This tokenizes the 2,000
documents that follow the 1,000 validation documents in the old shuffled stream (made by
scripts/make_validation_ids.py with --fill-sample) with the recovered tokenizer, and reports:

- mean fill: real tokens over 2,048 positions, averaged over documents, with its standard error,
- the share of documents longer than 2,048 tokens,
- the share of all tokens lost to cutting.

It then lays out 64 rows the old way (one document each) and 64 rows packed (documents end to end, an end
token after each), as segment lengths, not token ids. Run from the repository root:

    uv run python scripts/measure_fill.py ~/.cache/packedlm/fill_sample.jsonl \\
        artifacts/tokenizer.json artifacts/validation_ids.json artifacts/padding_example.json
"""

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

SEQ_LEN = 2048
END_ID = 1
N_ROWS = 64
SAMPLE_DESCRIPTION = (
    "2,000 FineWeb-Edu sample-100BT documents at positions 1,000 to 2,999 of the old run's stream: "
    "load_dataset(streaming=True).shuffle(seed=42, buffer_size=1000), datasets 5.0.1, revision "
    "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
)
# The earlier audit's figures, from a tokenizer trained the same way as the old one but not the old file.
SPEC_FIGURES = {
    "mean_fill": 0.386,
    "standard_error": 0.006,
    "share_over_seq_len": 0.085,
    "share_tokens_lost": 0.23,
}


def unpacked_rows(lengths: list[int]) -> list[list[list[int]]]:
    """One row per document, cut at SEQ_LEN: [[document, real tokens, filler]]."""
    return [[[index, min(n, SEQ_LEN), SEQ_LEN - min(n, SEQ_LEN)]] for index, n in enumerate(lengths[:N_ROWS])]


def packed_rows(lengths: list[int]) -> list[list[list[int]]]:
    """Documents end to end, each followed by an end token, cut into rows: [[document, real tokens, 0], ...]."""
    rows: list[list[list[int]]] = []
    row: list[list[int]] = []
    room = SEQ_LEN
    for index, n in enumerate(lengths):
        left = n + 1  # the end token belongs to its document
        while left > 0:
            take = min(left, room)
            row.append([index, take, 0])
            left -= take
            room -= take
            if room == 0:
                rows.append(row)
                if len(rows) == N_ROWS:
                    return rows
                row, room = [], SEQ_LEN
    raise SystemExit(f"the sample is too short for {N_ROWS} packed rows")


def main(sample_path: Path, tokenizer_path: Path, validation_path: Path, out_path: Path) -> None:
    sample = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    validation_ids = {d["id"] for d in validation["documents"]}
    if len(sample) != 2000 or len({d["id"] for d in sample}) != 2000 or validation_ids & {d["id"] for d in sample}:
        raise SystemExit("the sample must be 2,000 distinct documents, none of them a validation document")

    tok = Tokenizer.from_file(str(tokenizer_path)).compile()
    lengths = [len(e.ids) for e in tok.encode_batch([d["text"] for d in sample])]
    fills = [min(n, SEQ_LEN) / SEQ_LEN for n in lengths]
    mean = statistics.fmean(fills)
    standard_error = statistics.stdev(fills) / math.sqrt(len(fills))
    over = sum(n > SEQ_LEN for n in lengths) / len(lengths)
    lost = sum(max(n - SEQ_LEN, 0) for n in lengths) / sum(lengths)

    result: dict[str, Any] = {
        "script": "scripts/measure_fill.py",
        "seq_len": SEQ_LEN,
        "source": SAMPLE_DESCRIPTION,
        "sample_ids_sha256": hashlib.sha256("\n".join(d["id"] for d in sample).encode()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "fill": {
            "documents": len(lengths),
            "tokens": sum(lengths),
            "mean_fill": mean,
            "standard_error": standard_error,
            "share_over_seq_len": over,
            "share_tokens_lost": lost,
            "earlier_figures": SPEC_FIGURES,
        },
        "row_format": "each row is a list of segments [document index, real tokens, filler]; document index is "
        "the position in the sample; in packed rows each document's end token counts as one of its real tokens",
        "unpacked_rows": unpacked_rows(lengths),
        "packed_rows": packed_rows(lengths),
    }
    out_path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(result["fill"], indent=1) + "\n")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:5]))
