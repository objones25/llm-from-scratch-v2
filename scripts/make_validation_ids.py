"""Build artifacts/validation_ids.json: the 1,000 validation documents of the old run, and the old file order.

The old repo (commit b991e01, src/llmtrain/data/streaming.py) streamed FineWeb-Edu `sample-100BT` and called
`dataset.shuffle(seed=42, buffer_size=1000)`, then `take(1000)` for validation and `skip(1000)` for training.
It saved no document list, so this script replays that call and records what it yields. Run it from the
repository root, in a throwaway environment with the datasets version from the old uv.lock (5.0.1) and the
huggingface-hub, pyarrow, numpy and fsspec versions that lock names:

    uv run --no-project --python 3.13 \\
        --with datasets==5.0.1 --with huggingface-hub==1.26.0 --with pyarrow==25.0.0 \\
        --with numpy==2.5.1 --with fsspec==2026.6.0 \\
        python scripts/make_validation_ids.py artifacts/validation_ids.json \\
        --fill-sample ~/.cache/packedlm/fill_sample.jsonl

`--fill-sample` also saves the 2,000 documents that follow the validation documents in the same stream, as
JSON lines, for scripts/measure_fill.py. Nothing is uploaded.

How the old stream is ordered: in datasets 5.0.1, `shuffle` first shuffles the list of parquet files, then
deals the files into `max_buffer_input_shards` (default 10) contiguous groups, reads the groups round-robin
one row at a time, and finally mixes the rows through a buffer of `buffer_size`. So the first 1,000 documents
come from the first rows of the first file of each group. The file for each document is found by reading the
head of those files directly. The script fails if any document is missing, repeated, or its text differs.
"""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
from typing import Any

import datasets
import numpy as np
from datasets import load_dataset

DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-100BT"
SPLIT = "train"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SEED = 42
BUFFER_SIZE = 1000
N_VALIDATION = 1000
N_FILL_SAMPLE = 2000
# Rows read from the head of each group's first file. Each group supplies about (1000 + 3000) / 10 rows to the
# first 3,000 documents; the margin covers the buffer's random spread.
HEAD_ROWS = 2000
URL_PREFIX = f"hf://datasets/{DATASET}@{REVISION}/"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _unwrap(iterable: Any) -> Any:
    while not hasattr(iterable, "kwargs"):
        iterable = iterable.ex_iterable
    return iterable


def _file_groups(stream: Any) -> list[list[str]]:
    """The shuffled files of each round-robin group, as repository paths."""
    groups = [list(_unwrap(group).kwargs["files"]) for group in stream._ex_iterable.ex_iterable.ex_iterables]
    for group in groups:
        for url in group:
            if not url.startswith(URL_PREFIX):
                raise RuntimeError(f"unexpected file url {url}")
    return [[url.removeprefix(URL_PREFIX) for url in group] for group in groups]


def _head(path: str) -> dict[str, tuple[int, str]]:
    """Map document id to (row, text hash) for the first HEAD_ROWS rows of one file."""
    rows = load_dataset("parquet", data_files=URL_PREFIX + path, split="train", streaming=True)
    head: dict[str, tuple[int, str]] = {}
    for row_index, row in enumerate(itertools.islice(rows, HEAD_ROWS)):
        if row["id"] in head:
            raise RuntimeError(f"id {row['id']} repeats inside {path}")
        head[row["id"]] = (row_index, _sha256(row["text"]))
    return head


def build(fill_sample: Path | None) -> dict[str, Any]:
    stream = load_dataset(DATASET, name=CONFIG, split=SPLIT, streaming=True, revision=REVISION).shuffle(
        seed=SEED, buffer_size=BUFFER_SIZE
    )
    groups = _file_groups(stream)
    file_order = [path for group in groups for path in group]
    if len(set(file_order)) != len(file_order):
        raise RuntimeError("a file appears twice in the shuffled order")

    wanted = N_VALIDATION + (N_FILL_SAMPLE if fill_sample is not None else 0)
    rows = list(itertools.islice(stream, wanted))
    if len(rows) != wanted:
        raise RuntimeError(f"stream gave {len(rows)} rows, expected {wanted}")
    validation = rows[:N_VALIDATION]

    heads = {group[0]: _head(group[0]) for group in groups}
    documents: list[dict[str, str]] = []
    for row in validation:
        digest = _sha256(row["text"])
        found = [(path, head[row["id"]]) for path, head in heads.items() if row["id"] in head]
        if len(found) != 1:
            raise RuntimeError(f"id {row['id']} found in {len(found)} head files")
        path, (_, head_digest) = found[0]
        if head_digest != digest:
            raise RuntimeError(f"text of {row['id']} differs between the stream and {path}")
        documents.append({"id": row["id"], "sha256": digest, "file": path})
    if len({d["id"] for d in documents}) != N_VALIDATION:
        raise RuntimeError("validation ids are not unique")

    if fill_sample is not None:
        with fill_sample.open("w", encoding="utf-8") as out:
            for row in rows[N_VALIDATION:]:
                out.write(json.dumps({"id": row["id"], "text": row["text"]}) + "\n")

    return {
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "revision": REVISION,
        "seed": SEED,
        "buffer_size": BUFFER_SIZE,
        "max_buffer_input_shards": 10,
        "datasets_version": datasets.__version__,
        "numpy_version": np.__version__,
        "file_groups": groups,
        "file_order": file_order,
        "documents": documents,
    }


def write(result: dict[str, Any], path: Path) -> None:
    header = {key: value for key, value in result.items() if key != "documents"}
    lines = [json.dumps(doc, separators=(",", ":")) for doc in result["documents"]]
    head_text = json.dumps(header, indent=1, sort_keys=True)
    path.write_text(head_text[:-2] + ',\n "documents": [\n  ' + ",\n  ".join(lines) + "\n ]\n}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--fill-sample", type=Path, default=None)
    args = parser.parse_args()
    write(build(args.fill_sample), args.out)
    # datasets 5.0.1 leaves a prefetch thread blocked on the half-read stream, which keeps the interpreter
    # from exiting after the files are written. Everything is on disk by now, so leave directly.
    os._exit(0)


if __name__ == "__main__":
    main()
