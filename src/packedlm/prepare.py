"""Builds the validation, pretraining and SFT data.

    python -m packedlm.prepare {validation,pretrain,sft} --out DIR [--min-tokens N]
    python -m packedlm.prepare distill --answers DIR --out DIR

Reading the source (``fineweb_source``, ``smoltalk_source``) is kept apart from packing (``build_*``): the
build functions take a callable that opens the source at a position and yields plain Python objects, so tests
never touch the network.

On-disk layout of a finished ``pretrain`` or ``sft`` directory: the shard files and ``manifest.json`` (see
``shards.py``), plus ``prepare.json``, which holds the plan and the number of excluded documents. While a run
is unfinished the directory also holds ``progress.json``, saved atomically after each sealed shard; a rerun of
the same command continues from it. A ``validation`` directory holds ``packed/`` and ``sft/`` stores,
``unpacked.npz`` and ``validation.json``, which is written last.
"""

import argparse
import hashlib
import itertools
import json
import logging
import os
import sys
import time
import traceback
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
from tokenizers import CompiledTokenizer, Tokenizer

from packedlm.chat import Message, encode_conversations
from packedlm.checks import bounded, require
from packedlm.config import MODEL_479M
from packedlm.shards import (
    MANIFEST_NAME,
    PRETRAIN,
    SFT,
    Manifest,
    ShardError,
    ShardWriter,
    WriterState,
    write_text_atomic,
)
from packedlm.teacher import TeacherError, answers_digest, read_answers

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
FINEWEB = "HuggingFaceFW/fineweb-edu"
FINEWEB_CONFIG = "sample-100BT"
FINEWEB_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SMOLTALK = "HuggingFaceTB/smoltalk"
SMOLTALK_CONFIG = "all"
SMOLTALK_REVISION = "5feaf2fd3ffca7c237fc38d1861bc30365d48ffa"
END_ID = 1  # [PAD], which the old run and this one use as the end token
N_VALIDATION = 1000
PRETRAIN_TOKENS = 18_500 * 256 * 2_048 + 1
DEFAULT_SHARD_TOKENS = 2**28
BATCH_DOCUMENTS = 1024
# The validation documents sit in the first few hundred rows of their files; this only stops a bad list
# from reading a whole file.
HEAD_ROW_LIMIT = 20_000
# A hard stop on how many source items one run may read. The real sources hold about 10**7 and 2 * 10**6.
SOURCE_ITEM_LIMIT = 10**10
PROGRESS_NAME = "progress.json"
SIDECAR_NAME = "prepare.json"
VALIDATION_NAME = "validation.json"


class PrepareError(Exception):
    """The source, a saved file or the options do not allow the run to continue."""


@dataclass(frozen=True)
class SourcePosition:
    """Where a document sits in its source: which file, and which row of it."""

    file_index: int
    row: int


@dataclass(frozen=True)
class SourceDocument:
    position: SourcePosition
    id: str
    text: str


@dataclass(frozen=True)
class SourceConversation:
    position: SourcePosition
    messages: tuple[Message, ...]


class _HasPosition(Protocol):
    @property
    def position(self) -> SourcePosition: ...


@dataclass(frozen=True)
class Plan:
    """Everything that must be the same for a run to be continued or called finished."""

    kind: str
    source_revision: str
    tokenizer_sha256: str
    shard_tokens: int
    min_tokens: int | None
    exclusion_sha256: str
    read_order_sha256: str


@dataclass(frozen=True)
class Exclusion:
    ids: frozenset[str]
    hashes: frozenset[str]

    def matches(self, document: SourceDocument) -> bool:
        return document.id in self.ids or text_sha256(document.text) in self.hashes


@dataclass(frozen=True)
class Summary:
    tokens: int
    documents: int
    skipped: int
    excluded: int
    manifest_sha256: str
    already_finished: bool = field(default=False, compare=False)

    def line(self) -> str:
        return (
            f"tokens={self.tokens} documents={self.documents} skipped={self.skipped} "
            f"excluded={self.excluded} manifest_sha256={self.manifest_sha256}"
        )


@dataclass
class _PhaseSeconds:
    read: float = 0.0
    encode: float = 0.0
    write: float = 0.0


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


# --- Validation list -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationDocument:
    id: str
    sha256: str
    file: str


@dataclass(frozen=True)
class ValidationList:
    revision: str
    file_order: tuple[str, ...]
    file_groups: tuple[tuple[str, ...], ...]
    documents: tuple[ValidationDocument, ...]
    sha256: str


def load_validation_list(path: Path, expected_documents: int = N_VALIDATION) -> ValidationList:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        documents = tuple(ValidationDocument(d["id"], d["sha256"], d["file"]) for d in raw["documents"])
        file_order = tuple(str(name) for name in raw["file_order"])
        file_groups = tuple(tuple(str(name) for name in group) for group in raw["file_groups"])
        revision = str(raw["revision"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PrepareError(f"cannot read the validation list {path}: {error}") from error
    if len(documents) != expected_documents:
        raise PrepareError(f"validation list has {len(documents)} documents, expected {expected_documents}")
    if len({d.id for d in documents}) != len(documents):
        raise PrepareError("validation list ids repeat")
    return ValidationList(revision, file_order, file_groups, documents, _file_sha256(path))


def read_order(file_order: Sequence[str], file_groups: Sequence[Sequence[str]]) -> tuple[str, ...]:
    """The order ``prepare pretrain`` reads whole files: every group's first file, then every group's second.

    The old run read its groups round-robin from the start, so this reads the files it used first. The groups
    must be equal in size and, joined in order, equal ``file_order``.
    """
    sizes = {len(group) for group in file_groups}
    if len(sizes) != 1 or 0 in sizes:
        raise PrepareError(f"the file groups do not divide the file list evenly: sizes {sorted(sizes)}")
    if tuple(name for group in file_groups for name in group) != tuple(file_order):
        raise PrepareError("the file groups, joined in order, are not the validation list's file_order")
    size = sizes.pop()
    return tuple(file_groups[g][i] for i in range(size) for g in range(len(file_groups)))


def exclusion_of(listing: ValidationList) -> Exclusion:
    return Exclusion(frozenset(d.id for d in listing.documents), frozenset(d.sha256 for d in listing.documents))


def find_validation_documents(
    listing: ValidationList, open_head: Callable[[str], Iterator[SourceDocument]]
) -> list[SourceDocument]:
    """Read the head of each listed file and return the validation documents in list order.

    Fails unless every document is found and its text hash matches.
    """
    wanted_by_file: dict[str, dict[str, ValidationDocument]] = {}
    for document in listing.documents:
        wanted_by_file.setdefault(document.file, {})[document.id] = document
    found: dict[str, SourceDocument] = {}
    for name, wanted in wanted_by_file.items():
        remaining = set(wanted)
        for row_number, row in enumerate(open_head(name)):
            if row_number >= HEAD_ROW_LIMIT:
                break
            if row.id not in remaining:
                continue
            if text_sha256(row.text) != wanted[row.id].sha256:
                raise PrepareError(f"validation document {row.id} in {name} has a different text hash than listed")
            found[row.id] = row
            remaining.discard(row.id)
            if not remaining:
                break
    for document in listing.documents:
        if document.id not in found:
            raise PrepareError(f"validation document {document.id} was not found in the head of {document.file}")
    return [found[d.id] for d in listing.documents]


# --- Building --------------------------------------------------------------------------------------------------


def _plan_differences(saved: dict[str, Any], plan: Plan) -> list[str]:
    current = asdict(plan)
    return [name for name in current if saved.get(name) != current[name]]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PrepareError(f"cannot read {path}: {error}") from error
    if not isinstance(raw, dict):
        raise PrepareError(f"{path} does not hold a JSON object")
    return cast(dict[str, Any], raw)


def _check_same_plan(path: Path, saved: dict[str, Any], plan: Plan) -> None:
    differing = _plan_differences(saved, plan)
    if differing:
        raise PrepareError(f"{path.parent} was made with a different {', '.join(differing)}")


def _summary_of(out: Path, excluded: int, *, already_finished: bool) -> Summary:
    manifest = Manifest.from_json((out / MANIFEST_NAME).read_text(encoding="utf-8"))
    return Summary(
        tokens=manifest.n_tokens,
        documents=manifest.n_documents,
        skipped=manifest.n_skipped,
        excluded=excluded,
        manifest_sha256=manifest.digest(),
        already_finished=already_finished,
    )


@dataclass
class _Progress:
    position: SourcePosition
    n_excluded: int


def _load_progress(out: Path, plan: Plan) -> tuple[_Progress, WriterState] | None:
    path = out / PROGRESS_NAME
    if not path.exists():
        return None
    raw = _read_json(path)
    _check_same_plan(path, raw.get("plan", {}), plan)
    try:
        position = SourcePosition(**raw["position"])
        state = WriterState.from_json(json.dumps(raw["writer"]))
        return _Progress(position, int(raw["n_excluded"])), state
    except (KeyError, TypeError, ValueError, ShardError) as error:
        raise PrepareError(f"cannot read {path}: {error}") from error


def _build[T: _HasPosition](
    out: Path,
    plan: Plan,
    open_source: Callable[[SourcePosition], Iterator[T]],
    encode: Callable[[Sequence[T]], list[tuple[list[int], list[bool] | None]]],
    is_excluded: Callable[[T], bool],
    *,
    vocab_size: int,
    end_id: int,
) -> Summary:
    require(plan.min_tokens is None or plan.min_tokens >= 1, "min_tokens must be at least 1")
    sidecar = out / SIDECAR_NAME
    if (out / MANIFEST_NAME).exists():
        saved = _read_json(sidecar)
        _check_same_plan(sidecar, saved.get("plan", {}), plan)
        logger.info("%s is already finished", out)
        return _summary_of(out, int(saved["excluded"]), already_finished=True)

    loaded = _load_progress(out, plan)
    progress = loaded[0] if loaded else _Progress(SourcePosition(0, 0), 0)

    def save_progress(state: WriterState) -> None:
        document = {
            "plan": asdict(plan),
            "position": asdict(progress.position),
            "n_excluded": progress.n_excluded,
            "writer": json.loads(state.to_json()),
        }
        write_text_atomic(out / PROGRESS_NAME, json.dumps(document, sort_keys=True))
        logger.info(
            "sealed shard %d: %d tokens, source at file %d row %d",
            len(state.shards),
            len(state.shards) * plan.shard_tokens,
            progress.position.file_index,
            progress.position.row,
        )

    seconds = _PhaseSeconds()
    writer = ShardWriter(
        out,
        kind=plan.kind,
        vocab_size=vocab_size,
        end_id=end_id,
        source_revision=plan.source_revision,
        tokenizer_sha256=plan.tokenizer_sha256,
        shard_tokens=plan.shard_tokens,
        on_seal=save_progress,
    )
    reached = False
    with writer:
        if loaded:
            try:
                writer.restore(loaded[1])
            except ShardError as error:
                raise PrepareError(f"cannot resume {out}: {error}") from error
            logger.info("resuming at file %d row %d", progress.position.file_index, progress.position.row)
        # Closing the source stops the dataset library's prefetch threads, which would otherwise keep the
        # process from exiting once the target is reached with the source half read.
        with closing(_timed(bounded(open_source(progress.position), SOURCE_ITEM_LIMIT, "source"), seconds)) as source:
            for batch in itertools.batched(source, BATCH_DOCUMENTS, strict=False):
                reached = _add_batch(writer, batch, encode, is_excluded, progress, plan.min_tokens, seconds)
                if reached:
                    break
        if plan.min_tokens is not None and not reached:
            raise PrepareError(f"the source ran out after {writer.n_tokens} tokens; the target is {plan.min_tokens}")
        write_text_atomic(sidecar, json.dumps({"plan": asdict(plan), "excluded": progress.n_excluded}))
    (out / PROGRESS_NAME).unlink(missing_ok=True)
    summary = _summary_of(out, progress.n_excluded, already_finished=False)
    logger.info(
        "finished: %s; seconds reading %.1f, encoding %.1f, writing %.1f",
        summary.line(),
        seconds.read,
        seconds.encode,
        seconds.write,
    )
    return summary


def _timed[T](items: Iterable[T], seconds: _PhaseSeconds) -> Generator[T]:
    iterator = iter(items)
    while True:  # nsp: ignore NSP005 ends when the wrapped iterator does; its length is bounded by the caller
        started = time.perf_counter()
        item = next(iterator, None)
        seconds.read += time.perf_counter() - started
        if item is None:
            return
        yield item


def _add_batch[T: _HasPosition](
    writer: ShardWriter,
    batch: Sequence[T],
    encode: Callable[[Sequence[T]], list[tuple[list[int], list[bool] | None]]],
    is_excluded: Callable[[T], bool],
    progress: _Progress,
    min_tokens: int | None,
    seconds: _PhaseSeconds,
) -> bool:
    """Add the batch's items in order; return True once ``min_tokens`` is reached, leaving the rest unread."""
    excluded = [is_excluded(item) for item in batch]
    started = time.perf_counter()
    encoded = iter(encode([item for item, skip in zip(batch, excluded, strict=True) if not skip]))
    seconds.encode += time.perf_counter() - started
    for item, skip in zip(batch, excluded, strict=True):
        progress.position = item.position
        if skip:
            progress.n_excluded += 1
            continue
        ids, flags = next(encoded)
        started = time.perf_counter()
        try:
            writer.add(ids, flags)
        except ShardError as error:  # only the replay check raises this: the source changed since the kill
            raise PrepareError(f"cannot resume: {error}") from error
        seconds.write += time.perf_counter() - started
        if min_tokens is not None and writer.n_tokens >= min_tokens:
            return True
    return False


def build_pretrain(
    out: Path,
    plan: Plan,
    open_documents: Callable[[SourcePosition], Iterator[SourceDocument]],
    tok: CompiledTokenizer,
    exclusion: Exclusion,
    *,
    vocab_size: int,
    end_id: int,
) -> Summary:
    """Pack plain documents end to end, skipping validation documents, until ``plan.min_tokens`` is reached."""
    if plan.kind != PRETRAIN:
        raise PrepareError(f"build_pretrain needs a plan of kind {PRETRAIN!r}, got {plan.kind!r}")

    def encode(documents: Sequence[SourceDocument]) -> list[tuple[list[int], list[bool] | None]]:
        return [(encoding.ids, None) for encoding in tok.encode_batch([d.text for d in documents])]

    return _build(out, plan, open_documents, encode, exclusion.matches, vocab_size=vocab_size, end_id=end_id)


def build_sft(
    out: Path,
    plan: Plan,
    open_conversations: Callable[[SourcePosition], Iterator[SourceConversation]],
    tok: CompiledTokenizer,
    *,
    vocab_size: int,
    end_id: int,
) -> Summary:
    """Pack every conversation, in order, with its assistant turns as targets."""
    if plan.kind != SFT:
        raise PrepareError(f"build_sft needs a plan of kind {SFT!r}, got {plan.kind!r}")

    def encode(conversations: Sequence[SourceConversation]) -> list[tuple[list[int], list[bool] | None]]:
        return [(ids, flags) for ids, flags in encode_conversations(tok, [c.messages for c in conversations], end_id)]

    return _build(out, plan, open_conversations, encode, lambda _c: False, vocab_size=vocab_size, end_id=end_id)


# --- Validation data -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidationSummary:
    documents: int
    tokens: int
    conversations: int
    packed_manifest_sha256: str
    sft_manifest_sha256: str
    already_finished: bool = field(default=False, compare=False)

    def line(self) -> str:
        return (
            f"documents={self.documents} tokens={self.tokens} conversations={self.conversations} "
            f"manifest_sha256={self.packed_manifest_sha256} sft_manifest_sha256={self.sft_manifest_sha256}"
        )


def build_validation(
    out: Path,
    listing: ValidationList,
    open_head: Callable[[str], Iterator[SourceDocument]],
    open_conversations: Callable[[SourcePosition], Iterator[SourceConversation]],
    tok: CompiledTokenizer,
    *,
    tokenizer_sha256: str,
    sft_revision: str,
    vocab_size: int,
    end_id: int,
    n_conversations: int,
) -> ValidationSummary:
    """Write the validation documents packed and unpacked, and the first SmolTalk test conversations packed."""
    config = {
        "validation_list_sha256": listing.sha256,
        "fineweb_revision": listing.revision,
        "tokenizer_sha256": tokenizer_sha256,
        "sft_revision": sft_revision,
        "n_conversations": n_conversations,
    }
    marker = out / VALIDATION_NAME
    if marker.exists():
        saved = _read_json(marker)
        if saved.get("config") != config:
            raise PrepareError(f"{out} was made with a different configuration")
        logger.info("%s is already finished", out)
        return ValidationSummary(
            **{k: saved["summary"][k] for k in ValidationSummary.__dataclass_fields__ if k != "already_finished"},
            already_finished=True,
        )
    if out.exists() and any(out.iterdir()):
        raise PrepareError(f"{out} is not finished and not empty; remove it and run again")

    documents = find_validation_documents(listing, open_head)
    encodings = tok.encode_batch([d.text for d in documents])
    conversations = [c.messages for c in itertools.islice(open_conversations(SourcePosition(0, 0)), n_conversations)]
    if len(conversations) != n_conversations:
        raise PrepareError(f"the test split has {len(conversations)} conversations, expected {n_conversations}")
    chat = encode_conversations(tok, conversations, end_id)

    out.mkdir(parents=True, exist_ok=True)
    document_ids = [encoding.ids for encoding in encodings]
    offsets = np.concatenate(([0], np.cumsum([len(ids) for ids in document_ids]))).astype(np.int64)
    np.savez(
        out / "unpacked.npz",
        ids=np.array([d.id for d in documents]),
        tokens=np.array([i for ids in document_ids for i in ids], dtype=np.uint16),
        offsets=offsets,
    )
    packed_digest = _write_store(
        out / "packed",
        PRETRAIN,
        listing.revision,
        tokenizer_sha256,
        vocab_size,
        end_id,
        [(i, None) for i in document_ids],
    )
    sft_digest = _write_store(out / "sft", SFT, sft_revision, tokenizer_sha256, vocab_size, end_id, list(chat))
    packed = Manifest.from_json((out / "packed" / MANIFEST_NAME).read_text(encoding="utf-8"))
    summary = ValidationSummary(
        documents=len(documents),
        tokens=packed.n_tokens,
        conversations=len(conversations),
        packed_manifest_sha256=packed_digest,
        sft_manifest_sha256=sft_digest,
    )
    require(packed.n_documents == len(documents), "a validation document was dropped while packing")
    write_text_atomic(
        marker,
        json.dumps(
            {
                "config": config,
                "summary": {k: v for k, v in asdict(summary).items() if k != "already_finished"},
                "unpacked_sha256": _file_sha256(out / "unpacked.npz"),
            },
            sort_keys=True,
        ),
    )
    return summary


def _write_store(
    directory: Path,
    kind: str,
    revision: str,
    tokenizer_sha256: str,
    vocab_size: int,
    end_id: int,
    items: Sequence[tuple[list[int], list[bool] | None]],
) -> str:
    with ShardWriter(
        directory,
        kind=kind,
        vocab_size=vocab_size,
        end_id=end_id,
        source_revision=revision,
        tokenizer_sha256=tokenizer_sha256,
    ) as writer:
        for ids, flags in items:
            writer.add(ids, flags)
    return Manifest.from_json((directory / MANIFEST_NAME).read_text(encoding="utf-8")).digest()


# --- Reading the real sources ----------------------------------------------------------------------------------


def _stream(path: str, *, skip: int, **kwargs: Any) -> Iterable[dict[str, Any]]:
    """Rows of a streamed Hugging Face dataset, without the first ``skip``."""
    # Imported here so the packing code and its tests never load the dataset library.
    import datasets  # pyright: ignore[reportMissingTypeStubs]  # datasets ships no type stubs

    load_dataset: Callable[..., Any] = datasets.load_dataset  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # same
    rows: Any = load_dataset(path, streaming=True, **kwargs)
    return rows.skip(skip) if skip else rows


def _open_parquet(url: str, columns: list[str] | None, skip: int) -> Iterable[dict[str, Any]]:
    return _stream("parquet", skip=skip, data_files=url, split="train", columns=columns)


def fineweb_source(
    file_order: Sequence[str], revision: str, *, start_file: int = 0
) -> Callable[[SourcePosition], Iterator[SourceDocument]]:
    """Whole files of FineWeb-Edu in the given order, reading from a saved position."""

    def open_documents(position: SourcePosition) -> Iterator[SourceDocument]:
        require(start_file <= position.file_index <= len(file_order), "position is outside the file list")
        for file_index in range(position.file_index, len(file_order)):
            skip = position.row if file_index == position.file_index else 0
            url = f"hf://datasets/{FINEWEB}@{revision}/{file_order[file_index]}"
            for row_index, row in enumerate(_open_parquet(url, ["id", "text"], skip), start=skip):
                yield SourceDocument(SourcePosition(file_index, row_index), str(row["id"]), str(row["text"]))

    return open_documents


def fineweb_head(revision: str) -> Callable[[str], Iterator[SourceDocument]]:
    def open_head(name: str) -> Iterator[SourceDocument]:
        url = f"hf://datasets/{FINEWEB}@{revision}/{name}"
        for row_index, row in enumerate(_open_parquet(url, ["id", "text"], 0)):
            yield SourceDocument(SourcePosition(0, row_index), str(row["id"]), str(row["text"]))

    return open_head


def smoltalk_source(split: str, revision: str) -> Callable[[SourcePosition], Iterator[SourceConversation]]:
    def open_conversations(position: SourcePosition) -> Iterator[SourceConversation]:
        require(position.file_index == 0, "smoltalk is read as one stream")
        rows = _stream(SMOLTALK, name=SMOLTALK_CONFIG, skip=position.row, split=split, revision=revision)
        for row_index, row in enumerate(rows, start=position.row):
            yield SourceConversation(SourcePosition(0, row_index), _messages(row["messages"], row_index))

    return open_conversations


def teacher_source(answers: Path) -> Callable[[SourcePosition], Iterator[SourceConversation]]:
    """The kept teacher answers (``packedlm.teacher``) as one-turn conversations, by chunk and row."""

    def open_conversations(position: SourcePosition) -> Iterator[SourceConversation]:
        for chunk, row, prompt, answer in read_answers(answers):
            if (chunk, row) < (position.file_index, position.row):
                continue
            messages: tuple[Message, ...] = (
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            )
            yield SourceConversation(SourcePosition(chunk, row), messages)

    return open_conversations


def _messages(raw: object, row_index: int) -> tuple[Message, ...]:
    if not isinstance(raw, list):
        raise PrepareError(f"row {row_index} has no message list")
    messages: list[Message] = []
    for item in cast(list[object], raw):
        if not isinstance(item, dict):
            raise PrepareError(f"row {row_index} holds a message that is not a mapping")
        entry = cast(dict[str, object], item)
        role, content = entry.get("role"), entry.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise PrepareError(f"row {row_index} holds a message without a text role and content")
        messages.append({"role": role, "content": content})
    return tuple(messages)


# --- Command line ----------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m packedlm.prepare", description=(__doc__ or "").split("\n")[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("validation", "pretrain", "sft", "distill"):
        stage = stages.add_parser(name)
        stage.add_argument("--out", type=Path, required=True)
        stage.add_argument("--tokenizer", type=Path, default=REPO_ROOT / "artifacts" / "tokenizer.json")
        stage.add_argument("--validation-ids", type=Path, default=REPO_ROOT / "artifacts" / "validation_ids.json")
        if name != "validation":
            stage.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
        if name == "pretrain":
            stage.add_argument("--min-tokens", type=int, default=PRETRAIN_TOKENS)
        if name == "distill":
            stage.add_argument("--answers", type=Path, required=True, help="the teacher stage's answers/ folder")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return _run(argv)
    except (PrepareError, TeacherError) as error:
        logger.error(  # obs: allow LOG006 (PrepareError is typed and expected; its message is the explanation)
            "%s", error
        )
        return 1


def _run(argv: Sequence[str] | None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "fsspec"):  # one INFO line per HTTP request
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    tokenizer_sha256 = _file_sha256(args.tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer)).compile()
    require(tok.get_vocab_size() == MODEL_479M.vocab_size, "the tokenizer does not match the model's vocabulary")
    require(tok.token_to_id("[PAD]") == END_ID, "the end token is not [PAD]")
    listing = load_validation_list(args.validation_ids)
    if listing.revision != FINEWEB_REVISION:
        raise PrepareError(f"the validation list is for revision {listing.revision}, not {FINEWEB_REVISION}")
    vocab = MODEL_479M.vocab_size
    if args.stage == "validation":
        result = build_validation(
            args.out,
            listing,
            fineweb_head(FINEWEB_REVISION),
            smoltalk_source("test", SMOLTALK_REVISION),
            tok,
            tokenizer_sha256=tokenizer_sha256,
            sft_revision=SMOLTALK_REVISION,
            vocab_size=vocab,
            end_id=END_ID,
            n_conversations=N_VALIDATION,
        )
    elif args.stage == "pretrain":
        order = read_order(listing.file_order, listing.file_groups)
        plan = Plan(
            PRETRAIN,
            FINEWEB_REVISION,
            tokenizer_sha256,
            args.shard_tokens,
            args.min_tokens,
            listing.sha256,
            hashlib.sha256("\n".join(order).encode("utf-8")).hexdigest(),
        )
        result = build_pretrain(
            args.out,
            plan,
            fineweb_source(order, FINEWEB_REVISION),
            tok,
            exclusion_of(listing),
            vocab_size=vocab,
            end_id=END_ID,
        )
    elif args.stage == "distill":
        plan = Plan(SFT, answers_digest(args.answers), tokenizer_sha256, args.shard_tokens, None, "", "")
        result = build_sft(args.out, plan, teacher_source(args.answers), tok, vocab_size=vocab, end_id=END_ID)
    else:
        plan = Plan(SFT, SMOLTALK_REVISION, tokenizer_sha256, args.shard_tokens, None, "", "")
        result = build_sft(
            args.out,
            plan,
            smoltalk_source("train", SMOLTALK_REVISION),
            tok,
            vocab_size=vocab,
            end_id=END_ID,
        )
    if result.already_finished:
        sys.stdout.write(f"{args.out} is already finished; nothing was written\n")
    sys.stdout.write(result.line() + "\n")
    return 0


def _exit_code(stop: object) -> int:
    """The process code for a ``SystemExit`` value: None and 0 succeed, other ints pass through, text fails."""
    if stop is None:
        return 0
    if isinstance(stop, int):
        return stop
    sys.stderr.write(f"{stop}\n")
    return 1


def cli(argv: Sequence[str] | None = None) -> int:
    """Run ``main`` and turn every way out of it into a printed message and a process code.

    0 only when ``main`` returned 0; argparse's own code for usage errors; 130 for Ctrl-C; 1 for anything else.
    stdout, stderr and the logging handlers are flushed whatever happened.
    """
    try:
        code = main(argv)
    except SystemExit as stop:  # obs: allow LOG007 (reported on stderr by _exit_code and returned as the code)
        code = _exit_code(stop.code)
    except KeyboardInterrupt:  # obs: allow LOG007 (reported on stderr as "interrupted", code 130)
        sys.stderr.write("interrupted\n")
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        root = logging.getLogger()  # obs: allow LOG003 (flushing the root handlers is the point)
        for handler in root.handlers:
            handler.flush()
        sys.stdout.flush()
        sys.stderr.flush()
    return code


if __name__ == "__main__":
    # With the source stopped part way through a parquet file, pyarrow's thread pool still holds the unread
    # row group, and its destructor waits for it forever at interpreter exit (seen on pyarrow 27.0.0, macOS:
    # the process printed its summary and then never ended). cli() has already printed and flushed everything,
    # on success and on every error, so leave without teardown. Only this entry point does so: importing the
    # module or calling main() or cli() never ends the process.
    os._exit(cli())
