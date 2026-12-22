"""Evaluation: validation losses, benchmark scores, greedy answers and the result file.

``packed_loss`` is the loss the new run optimizes. ``old_protocol_loss`` reimplements the old run's
``evaluate`` (one document per row, cut at the sequence length, mean of the batch means) so the base model can
be compared with the old one on the same terms. The old and new models go through the same functions here, so a
difference between them is a difference between the models.

    python -m packedlm.evaluate --weights DIR --out results.json --kind chat --validation DIR --prompts FILE
"""

import argparse
import hashlib
import json
import logging
import math
import re
import shutil
import subprocess
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow.parquet as pq  # pyright: ignore[reportMissingTypeStubs] -- pyarrow ships no type stubs
import torch
from numpy.typing import NDArray
from tokenizers import Tokenizer
from torch import Tensor

from packedlm.batches import IGNORE_INDEX
from packedlm.chat import format_prompt
from packedlm.checks import require
from packedlm.convert import load_weights
from packedlm.generate import generate_greedy
from packedlm.model import Transformer
from packedlm.obslog.setup import configure
from packedlm.optim import summed_loss
from packedlm.shards import TokenStore, sha256_file, write_text_atomic

__all__ = [
    "BENCHMARKS",
    "EvaluationError",
    "Item",
    "answer_prompts",
    "arc_item",
    "bootstrap_interval",
    "chance_level",
    "correct_flags",
    "evaluate_weights",
    "git_state",
    "hellaswag_item",
    "includes_chance",
    "load_prompts",
    "main",
    "old_protocol_loss",
    "packed_loss",
    "piqa_item",
    "read_items",
    "score_choices",
]

logger = logging.getLogger(__name__)

SEQ_LEN = 2048
ROWS_PER_BATCH = 8  # only memory depends on it: packed_loss gives the same value for any batch size
MAX_NEW_TOKENS = 150  # as in the old README's examples
N_PROMPTS = 200
N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
DOWNLOAD_TIMEOUT_S = 60
SCORING = "argmax of mean log-likelihood per answer token (not lm-eval acc or acc_norm)"
END_TOKEN = "[PAD]"  # noqa: S105 -- a tokenizer token, not a password; the end token of both models


class EvaluationError(Exception):
    """An operating error of an evaluation run: a dirty tree, no git, a malformed prompt file."""


@contextmanager
def _evaluating(model: Transformer) -> Generator[None]:
    """No gradients and eval mode, with the train flag put back afterwards even if the body raises."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)


def _read_scalars(values: list[Tensor]) -> list[float]:
    """The one device-to-host transfer of an evaluation."""
    return cast(list[float], torch.stack(values).tolist())  # pyright: ignore[reportUnknownMemberType] -- torch stubs


def packed_loss(model: Transformer, store: TokenStore, *, seq_len: int, rows_per_batch: int) -> float:
    """Summed cross entropy over every target in the store's complete windows, divided by the target count.

    Targets are the positions the store flags (all of them for pretraining data, assistant turns for chat data).
    The tail that does not fill a window is left out, as in training.
    """
    require(seq_len >= 1, f"seq_len must be at least 1, got {seq_len}")
    require(rows_per_batch >= 1, f"rows_per_batch must be at least 1, got {rows_per_batch}")
    n_windows = (store.manifest.n_tokens - 1) // seq_len
    if n_windows < 1:
        raise ValueError(f"the store has {store.manifest.n_tokens} tokens: no complete window of {seq_len}")
    device = next(model.parameters()).device
    sums: list[Tensor] = []
    n_targets = 0
    with _evaluating(model):
        for first in range(0, n_windows, rows_per_batch):
            windows = [store.window(i, seq_len) for i in range(first, min(first + rows_per_batch, n_windows))]
            ids = np.stack([tokens[:-1].astype(np.int64) for tokens, _ in windows])
            targets = np.stack(
                [np.where(flags[1:], tokens[1:].astype(np.int64), IGNORE_INDEX) for tokens, flags in windows]
            )
            n_targets += int((targets != IGNORE_INDEX).sum())  # counted on the CPU batch: no device read
            sums.append(summed_loss(model, torch.as_tensor(ids).to(device), torch.as_tensor(targets).to(device)))
    if n_targets == 0:
        raise ValueError("the store has no targets")
    return _finite(sum(_read_scalars(sums)) / n_targets)


def old_protocol_loss(
    model: Transformer, unpacked: Path, *, end_id: int, seq_len: int = 2048, batch_size: int = 32
) -> float:
    """The old run's validation loss on ``unpacked.npz``.

    Each document is one row, cut at ``seq_len``; the last ``len(documents) % batch_size`` documents are dropped
    (the old loader used ``drop_last=True``); every batch's loss is the mean over its targets, and the result is
    the mean of the batch means. Target ``t+1`` of a row is scored unless it equals ``end_id``, which the old
    collate function used as padding and masked everywhere. Rows are padded only to the longest in the batch,
    not to ``seq_len``: attention is causal, so the padding cannot change an earlier position.
    """
    require(seq_len >= 2, f"seq_len must be at least 2, got {seq_len}")
    require(batch_size >= 1, f"batch_size must be at least 1, got {batch_size}")
    with np.load(unpacked) as data:
        tokens = np.asarray(data["tokens"], dtype=np.int64)
        offsets = np.asarray(data["offsets"], dtype=np.int64)
    n_batches = (len(offsets) - 1) // batch_size
    if n_batches < 1:
        raise ValueError(f"{unpacked} has {len(offsets) - 1} documents: fewer documents than one batch of {batch_size}")
    device = next(model.parameters()).device
    means: list[Tensor] = []
    with _evaluating(model):
        for batch in range(n_batches):
            rows = [
                tokens[offsets[i] : min(offsets[i + 1], offsets[i] + seq_len)]
                for i in range(batch * batch_size, (batch + 1) * batch_size)
            ]
            ids = np.full((batch_size, max(len(row) for row in rows)), end_id, dtype=np.int64)
            targets = np.full_like(ids, IGNORE_INDEX)
            for index, row in enumerate(rows):
                ids[index, : len(row)] = row
                if len(row) >= 2:
                    targets[index, : len(row) - 1] = np.where(row[1:] == end_id, IGNORE_INDEX, row[1:])
            n_targets = int((targets != IGNORE_INDEX).sum())
            if n_targets == 0:
                raise ValueError(f"batch {batch} of {unpacked} has no targets")
            loss = summed_loss(model, torch.as_tensor(ids).to(device), torch.as_tensor(targets).to(device))
            means.append(loss / n_targets)
    return _finite(sum(_read_scalars(means)) / n_batches)


def _finite(value: float) -> float:
    require(math.isfinite(value), f"validation loss is not finite: {value}")
    return value


# --- Multiple-choice scoring ---------------------------------------------------------------------------------


def score_choices(model: Transformer, context: Sequence[int], choices: Sequence[Sequence[int]]) -> int:
    """Index of the choice with the highest mean log-likelihood per answer token given the context.

    The first of equal scores wins. The choices are right-padded into one batch; attention is causal, so the
    padding cannot change the score of an earlier position.
    """
    require(len(context) >= 1, "the context needs at least one token")
    require(len(choices) >= 2, f"need at least two choices, got {len(choices)}")
    require(all(len(choice) >= 1 for choice in choices), "a choice is empty")
    width = len(context) + max(len(choice) for choice in choices)
    if width > SEQ_LEN:
        raise ValueError(f"context and answer take {width} positions; the model was trained on {SEQ_LEN}")
    device = next(model.parameters()).device
    ids = np.zeros((len(choices), width), dtype=np.int64)
    for row, choice in enumerate(choices):
        ids[row, : len(context) + len(choice)] = [*context, *choice]
    with _evaluating(model):
        logits = model.logits(model(torch.as_tensor(ids).to(device)))
        log_probs = logits.float().log_softmax(dim=-1)
        means = [
            log_probs[row, len(context) - 1 :]  # rows past the answer are padding: gather reads only len(choice) rows
            .gather(1, torch.as_tensor(choice, dtype=torch.long, device=device)[:, None])
            .mean()
            for row, choice in enumerate(choices)
        ]
        scores = _read_scalars(means)
    return max(range(len(scores)), key=scores.__getitem__)  # max keeps the first of equal values


def bootstrap_interval(correct: NDArray[np.bool_], seed: int, n_resamples: int = N_RESAMPLES) -> tuple[float, float]:
    """95% percentile bootstrap interval of the share of True values.

    Resampling n items with replacement from n zero-or-one outcomes gives a Binomial(n, p) count of ones, so the
    resampled means are drawn directly instead of building n_resamples index arrays.
    """
    require(correct.dtype == np.bool_, f"correct must be a bool array, got {correct.dtype}")
    require(correct.ndim == 1 and correct.size > 0, f"correct is empty or not 1-d: shape {correct.shape}")
    require(n_resamples >= 1, f"n_resamples must be at least 1, got {n_resamples}")
    n = int(correct.size)
    counts = np.random.default_rng(seed).binomial(n, int(correct.sum()) / n, size=n_resamples)
    low, high = np.percentile(counts / n, [2.5, 97.5])
    return float(low), float(high)


def includes_chance(interval: tuple[float, float], chance: float) -> bool:
    return interval[0] <= chance <= interval[1]


# --- Benchmarks ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """One multiple-choice question: the text before the answer, the answers (each with its leading space)."""

    context: str
    choices: tuple[str, ...]
    answer: int

    def __post_init__(self) -> None:
        if len(self.choices) < 2:
            raise ValueError(f"item needs at least two choices, got {len(self.choices)}")
        if not 0 <= self.answer < len(self.choices):
            raise ValueError(f"item answer {self.answer} is outside its {len(self.choices)} choices")
        if not self.context.strip() or any(not choice.strip() for choice in self.choices):
            raise ValueError("item has an empty context or choice")


def _clean_hellaswag(text: str) -> str:
    """HellaSwag text clean-up, the same as `preprocess` in lm-evaluation-harness.

    Source: lm_eval/tasks/hellaswag/utils.py on the main branch, read on 2026-12-21. The brackets are artifacts of
    the WikiHow part of the dataset.
    """
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def hellaswag_item(row: Mapping[str, Any]) -> Item:
    context = _clean_hellaswag(f"{row['activity_label']}: {row['ctx_a']} {str(row['ctx_b']).capitalize()}")
    return Item(context, tuple(" " + _clean_hellaswag(str(e)) for e in row["endings"]), int(row["label"]))


def arc_item(row: Mapping[str, Any]) -> Item:
    labels = [str(label) for label in row["choices"]["label"]]
    key = str(row["answerKey"])
    if key not in labels:
        raise ValueError(f"answer key {key!r} is not among the labels {labels}")
    return Item(
        f"Question: {row['question']}\nAnswer:", tuple(" " + str(t) for t in row["choices"]["text"]), labels.index(key)
    )


def piqa_item(row: Mapping[str, Any]) -> Item:
    # Not stripped: lm-evaluation-harness (piqa.yaml, read on 2026-12-21) scores " " + sol1 and " " + sol2 as written.
    solutions = (" " + str(row["sol1"]), " " + str(row["sol2"]))
    return Item(f"Question: {row['goal']}\nAnswer:", solutions, int(row["label"]))


def benchmark_summary(correct: NDArray[np.bool_], chance: float, *, n_resamples: int = N_RESAMPLES) -> dict[str, Any]:
    interval = bootstrap_interval(correct, BOOTSTRAP_SEED, n_resamples)
    return {
        "score": float(correct.mean()),
        "interval": list(interval),
        "chance": chance,
        "includes_chance": includes_chance(interval, chance),
        "n": int(correct.size),
    }


def chance_level(items: Sequence[Item]) -> float:
    return sum(1 / len(item.choices) for item in items) / len(items)


def read_items(path: Path, to_item: Callable[[Mapping[str, Any]], Item]) -> list[Item]:
    read_table: Callable[..., Any] = pq.read_table  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] -- pyarrow has no stubs
    rows = cast(list[dict[str, Any]], read_table(path).to_pylist())
    if not rows:
        raise ValueError(f"{path} has no rows")
    return [to_item(row) for row in rows]


@dataclass(frozen=True)
class Benchmark:
    repo: str
    revision: str  # the Hub commit of the repo, so the rows cannot change under a saved result
    filename: str
    n_items: int
    to_item: Callable[[Mapping[str, Any]], Item]


# Looked up on 2026-12-21. Each repo holds plain parquet files, so datasets 5.2.0 and pyarrow read them without a
# loading script (the original PIQA repo, ybisk/piqa, is a script).
BENCHMARKS: dict[str, Benchmark] = {
    "hellaswag": Benchmark(
        "Rowan/hellaswag",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "data/validation-00000-of-00001.parquet",
        10042,
        hellaswag_item,
    ),
    "arc_easy": Benchmark(
        "allenai/ai2_arc",
        "210d026faf9955653af8916fad021475a3f00453",
        "ARC-Easy/test-00000-of-00001.parquet",
        2376,
        arc_item,
    ),
    "piqa": Benchmark(
        "lighteval/piqa",
        "41782e6bf0ef7de82a2ca8a9feb1dca042837fae",
        "plain_text/validation-00000-of-00001.parquet",
        1838,
        piqa_item,
    ),
}


def load_benchmark(name: str) -> list[Item]:
    """Download one benchmark split at its pinned revision and check that it has the standard size."""
    import huggingface_hub  # imported here: scoring and its tests never need it

    benchmark = BENCHMARKS[name]
    # Explicit timeouts (seconds): the library's defaults are 10 s, which a slow link can exceed on a large file.
    import huggingface_hub.constants as hub_constants

    hub_constants.HF_HUB_DOWNLOAD_TIMEOUT = DOWNLOAD_TIMEOUT_S
    download = cast(Callable[..., str], huggingface_hub.hf_hub_download)  # pyright: ignore[reportUnknownMemberType] -- overloaded
    path = download(
        benchmark.repo,
        benchmark.filename,
        repo_type="dataset",
        revision=benchmark.revision,
        etag_timeout=DOWNLOAD_TIMEOUT_S,
    )
    items = read_items(Path(path), benchmark.to_item)
    if len(items) != benchmark.n_items:
        raise EvaluationError(f"{name}: {len(items)} items, expected {benchmark.n_items}")
    return items


Encode = Callable[[str], list[int]]


def _check_split_encoding(item: Item, encode: Encode) -> None:
    context_ids = encode(item.context)
    for choice in item.choices:
        if context_ids + encode(choice) != encode(item.context + choice):
            raise EvaluationError(
                f"encoding the context and the choice {choice!r} separately differs from encoding them together"
            )


def correct_flags(model: Transformer, items: Sequence[Item], encode: Encode) -> NDArray[np.bool_]:
    """For each item, whether the model's highest-scoring choice is the labelled one.

    The context and each choice are encoded separately. In this byte-level BPE a choice's leading space merges
    with the word after it ("Ġstarts"), never with the context, so separate and joint encoding give the same ids.
    That is checked on the first item and raises if the tokenizer ever differs.
    """
    if items:
        _check_split_encoding(items[0], encode)
    flags = [
        score_choices(model, encode(item.context), [encode(choice) for choice in item.choices]) == item.answer
        for item in items
    ]
    return np.array(flags, dtype=np.bool_)


# --- Greedy answers ------------------------------------------------------------------------------------------


def load_prompts(path: Path, count: int = N_PROMPTS) -> list[str]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(isinstance(p, str) for p in cast(list[object], raw)):
        raise ValueError(f"{path} must hold a JSON list of strings")
    prompts = cast(list[str], raw)
    if len(prompts) != count:
        raise ValueError(f"{path}: expected {count} prompts, got {len(prompts)}")
    if any(not p.strip() for p in prompts):
        raise ValueError(f"{path}: a prompt is empty")
    if len(set(prompts)) != len(prompts):
        raise ValueError(f"{path}: prompts repeat")
    return prompts


def answer_prompts(
    model: Transformer,
    prompts: Sequence[str],
    encode: Encode,
    decode: Callable[[list[int]], str],
    *,
    end_id: int,
    max_new_tokens: int,
) -> list[dict[str, str]]:
    """Greedy answer to each prompt in the chat format, stopping at the end token."""
    return [
        {
            "prompt": prompt,
            "answer": decode(generate_greedy(model, encode(format_prompt(prompt)), max_new_tokens, end_id)),
        }
        for prompt in prompts
    ]


# --- Provenance and the result file ------------------------------------------------------------------------


UNTRACKED_OK = "artifacts"


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool


def _git(repo: Path, *args: str) -> str:
    git = shutil.which("git")
    if git is None:
        raise EvaluationError("git is not installed")
    try:
        done = subprocess.run(  # noqa: S603 -- fixed argv, no shell
            [git, "-C", str(repo), *args], check=True, capture_output=True, text=True, timeout=30
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise EvaluationError(f"git {' '.join(args)} failed in {repo}: {error}") from error
    return done.stdout.strip()


def git_state(repo: Path, *, allow_dirty: bool) -> GitState:
    """The commit of the code being run.

    Untracked files count as changes, except under ``artifacts/``, where the prompts file is kept untracked.
    """
    commit = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain", "--untracked-files=all").splitlines()
    dirty = any(not line.startswith(f"?? {UNTRACKED_OK}/") for line in status)
    if dirty and not allow_dirty:
        raise EvaluationError(f"{repo} has uncommitted changes, so the result would not name the code that ran")
    return GitState(commit, dirty)


KINDS = ("base", "chat")
DTYPES = ("fp32", "bf16")
OLD_BATCH_SIZE = 32  # the old run's validation batch


def evaluate_weights(
    weights: Path,
    out: Path,
    *,
    repo: Path,
    kind: str,
    validation: Path | None,
    benchmarks: Mapping[str, Sequence[Item]],
    prompts: Sequence[str],
    allow_dirty: bool,
    seq_len: int = SEQ_LEN,
    rows_per_batch: int = ROWS_PER_BATCH,
    max_new_tokens: int = MAX_NEW_TOKENS,
    n_resamples: int = N_RESAMPLES,
    device: torch.device | None = None,
    old_protocol_only: bool = False,
    old_batch_size: int = OLD_BATCH_SIZE,
    bf16_autocast: bool = False,
) -> None:
    """Score the exported weights in ``weights`` and write ``out`` (atomically).

    ``old_protocol_only`` is the cross-check against the old run's own number: only the old-protocol loss is
    computed (from ``unpacked.npz``), at ``old_batch_size`` rows, in fp32 or with bf16 autocast (CUDA only).

    A base model gets the old-protocol and packed validation losses; a chat model gets the SmolTalk test loss.
    Every benchmark and every prompt given is scored for either kind. ``validation`` is the directory written by
    ``prepare validation``.
    """
    require(kind in KINDS, f"kind must be one of {KINDS}, got {kind!r}")
    require(set(benchmarks) <= set(BENCHMARKS), f"unknown benchmarks {sorted(set(benchmarks) - set(BENCHMARKS))}")
    require(not old_protocol_only or kind == "base", "the old-protocol check is for a base model")
    require(not bf16_autocast or old_protocol_only, "bf16 autocast is only for the old-protocol check")
    git = git_state(repo, allow_dirty=allow_dirty)  # first: a dirty tree should cost no compute
    model = load_weights(weights)
    device = device or default_device()
    require(not bf16_autocast or device.type == "cuda", f"bf16 autocast needs a CUDA device, got {device.type}")
    model.to(device)
    tokenizer = Tokenizer.from_file(str(weights / "tokenizer.json")).compile()
    end_id = tokenizer.token_to_id(END_TOKEN)
    require(end_id is not None, f"the tokenizer has no {END_TOKEN} token")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text).ids

    compute = {
        "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
        "device": device.type,
        "autocast": "bfloat16" if bf16_autocast else "none",
    }
    losses: dict[str, dict[str, Any]] = {}
    old_compute = {**compute, "batch_size": old_batch_size}
    if validation is not None and kind == "base":
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16_autocast):
            old = old_protocol_loss(
                model, validation / "unpacked.npz", end_id=cast(int, end_id), batch_size=old_batch_size
            )
        losses = {"old_protocol_loss": {"value": old, **old_compute}}
        if not old_protocol_only:
            packed_store = TokenStore(validation / "packed", verify_hashes=True)
            packed = packed_loss(model, packed_store, seq_len=seq_len, rows_per_batch=rows_per_batch)
            losses["packed_loss"] = {"value": packed, **compute}
    elif validation is not None:
        sft_store = TokenStore(validation / "sft", verify_hashes=True)
        chat = packed_loss(model, sft_store, seq_len=seq_len, rows_per_batch=rows_per_batch)
        losses = {"smoltalk_loss": {"value": chat, **compute}}
    results: dict[str, dict[str, Any]] = {}
    datasets: dict[str, dict[str, Any]] = {}
    for name, items in benchmarks.items():
        logger.info("scoring %s: %d items", name, len(items))
        correct = correct_flags(model, items, encode)
        results[name] = benchmark_summary(correct, chance_level(items), n_resamples=n_resamples)
        benchmark = BENCHMARKS[name]
        datasets[name] = {"repo": benchmark.repo, "revision": benchmark.revision, "file": benchmark.filename}
    answers = answer_prompts(
        model, prompts, encode, tokenizer.decode, end_id=cast(int, end_id), max_new_tokens=max_new_tokens
    )
    record = {
        "kind": kind,
        "weights_sha256": sha256_file(weights / "model.safetensors"),
        "tokenizer_sha256": sha256_file(weights / "tokenizer.json"),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "script": "python -m packedlm.evaluate",
        "datasets": datasets,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "n_resamples": n_resamples},
        "scoring": SCORING,
        "compute": compute,
        "prompts_sha256": hashlib.sha256(json.dumps(list(prompts)).encode()).hexdigest(),
        "losses": losses,
        "benchmarks": results,
        "answers": answers,
    }
    write_text_atomic(out, json.dumps(record, indent=2, sort_keys=True) + "\n")
    logger.info("wrote %s", out)


def default_device() -> torch.device:
    return torch.accelerator.current_accelerator(check_available=True) or torch.device("cpu")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m packedlm.evaluate", description="Score exported weights.")
    parser.add_argument("--weights", type=Path, required=True, help="directory written by export_weights")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=KINDS, required=True)
    parser.add_argument("--validation", type=Path, required=True, help="output directory of `prepare validation`")
    parser.add_argument("--prompts", type=Path, default=None, help="JSON list of the 200 prompts (chat only)")
    parser.add_argument(
        "--device", default=None, help="torch device; default: the accelerator if there is one, else cpu"
    )
    parser.add_argument(
        "--old-protocol",
        action="store_true",
        help="base model only: score just the old-protocol loss, as a cross-check against the old run's number",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="rows per batch with --old-protocol (default 32)")
    parser.add_argument(
        "--dtype",
        choices=DTYPES,
        default=None,
        help="with --old-protocol: fp32 (default) or bf16, which is autocast on CUDA and refused on cpu",
    )
    parser.add_argument(
        "--allow-dirty", action="store_true", help="run on a tree with uncommitted changes (tests only)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    configure(level="INFO", fmt="json", service="packedlm-evaluate")
    chat = args.kind == "chat"
    prompts_path: Path | None = args.prompts
    if chat and prompts_path is None:
        raise SystemExit("--prompts is required for a chat model")
    if not chat and prompts_path is not None:
        raise SystemExit("--prompts is only for a chat model")
    old_only: bool = args.old_protocol
    if not old_only and (args.batch_size is not None or args.dtype is not None):
        raise SystemExit("--batch-size and --dtype are only for --old-protocol")
    if old_only and (chat or prompts_path is not None):
        raise SystemExit("--old-protocol is for a base model, without --prompts")
    device = torch.device(args.device) if args.device else default_device()
    bf16 = args.dtype == "bf16"
    if bf16 and device.type != "cuda":
        raise SystemExit(f"--dtype bf16 is autocast and needs a CUDA device, got {device.type}")
    evaluate_weights(
        args.weights,
        args.out,
        repo=Path(__file__).resolve().parents[2],
        kind=args.kind,
        validation=args.validation,
        benchmarks={name: load_benchmark(name) for name in BENCHMARKS} if chat else {},
        prompts=load_prompts(prompts_path) if prompts_path is not None else [],
        allow_dirty=args.allow_dirty,
        device=device,
        old_protocol_only=old_only,
        old_batch_size=args.batch_size if args.batch_size is not None else OLD_BATCH_SIZE,
        bf16_autocast=bf16,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
