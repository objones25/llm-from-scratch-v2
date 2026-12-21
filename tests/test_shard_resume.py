"""Resuming a ShardWriter after a kill: sealed shards are kept, everything else is redone byte for byte."""

import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from packedlm.checks import CheckFailed
from packedlm.shards import (
    PRETRAIN,
    SFT,
    Manifest,
    ShardError,
    ShardWriter,
    WriterState,
    write_text_atomic,
)

VOCAB = 512
END = 1

Document = tuple[list[int], list[bool] | None]
plain_document = st.lists(st.integers(2, VOCAB - 1), min_size=1, max_size=9).map(lambda ids: (ids, None))
sft_document = st.lists(st.tuples(st.integers(2, VOCAB - 1), st.booleans()), min_size=1, max_size=9).map(
    lambda pairs: ([p[0] for p in pairs], [p[1] for p in pairs] if any(p[1] for p in pairs) else [True] * len(pairs))
)
# Each example writes real shard files twice, so the example counts keep a test well under 2 s.
tiny_shard = st.integers(3, 8)


@pytest.fixture(autouse=True, scope="module")
def _no_fsync() -> Iterator[None]:
    # fsync dominates the property tests' run time and checks nothing they test.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("packedlm.shards.os.fsync", lambda _fd: None)
        yield


@dataclass
class Saved:
    state: WriterState
    document_index: int


def _writer(directory: Path, kind: str, shard_tokens: int, saved: list[Saved] | None = None) -> ShardWriter:
    position = [0]

    def on_seal(state: WriterState) -> None:
        if saved is not None:
            saved.append(Saved(state, position[0]))

    writer = ShardWriter(
        directory,
        kind=kind,
        vocab_size=VOCAB,
        end_id=END,
        source_revision="rev-1",
        tokenizer_sha256="tok-hash",
        shard_tokens=shard_tokens,
        on_seal=on_seal,
    )
    writer.position = position  # type: ignore[attr-defined]  # test-only handle on the document being added
    return writer


def _feed(writer: ShardWriter, documents: Sequence[Document], start: int = 0) -> None:
    position: list[int] = writer.position  # type: ignore[attr-defined]
    for index in range(start, len(documents)):
        position[0] = index
        ids, flags = documents[index]
        writer.add(ids, flags)


@contextmanager
def _tmp_dir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory() as name:
        yield Path(name)


def _files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(directory.iterdir()) if not path.name.endswith(".tmp")}


def _write_all(directory: Path, kind: str, documents: Sequence[Document], shard_tokens: int) -> list[Saved]:
    saved: list[Saved] = []
    with _writer(directory, kind, shard_tokens, saved) as writer:
        _feed(writer, documents)
    return saved


def _resumed(directory: Path, kind: str, documents: Sequence[Document], shard_tokens: int, saved: Saved) -> None:
    with _writer(directory, kind, shard_tokens) as writer:
        writer.restore(saved.state)
        _feed(writer, documents, start=saved.document_index)


def _crash_copy(whole: Path, crashed: Path, saved: Saved, extra_shards: int) -> None:
    """Make the directory a kill right after sealing ``saved`` could leave: the first sealed shards, plus
    ``extra_shards`` later ones the progress file does not list, plus a half-written temporary file."""
    crashed.mkdir()
    names = sorted(name for name in _files(whole) if name.startswith("shard-"))
    n_kept = len(saved.state.shards) * (2 if saved.state.shards[0].targets_file else 1)
    for name in names[: n_kept + extra_shards * (2 if saved.state.shards[0].targets_file else 1)]:
        (crashed / name).write_bytes((whole / name).read_bytes())
    (crashed / "shard-99999.u16.tmp").write_bytes(b"\x01\x02\x03")


@settings(max_examples=40)
@given(
    documents=st.lists(plain_document, min_size=2, max_size=8),
    shard_tokens=tiny_shard,
    pick=st.integers(0, 100),
    extra=st.integers(0, 1),
)
def test_resumed_pretrain_write_equals_an_uninterrupted_one(
    documents: list[Document], shard_tokens: int, pick: int, extra: int
):
    with _tmp_dir() as root:
        saved = _write_all(root / "whole", PRETRAIN, documents, shard_tokens)
        assume(len(saved) > 0)
        chosen = saved[pick % len(saved)]
        _crash_copy(root / "whole", root / "crashed", chosen, extra)

        _resumed(root / "crashed", PRETRAIN, documents, shard_tokens, chosen)

        assert _files(root / "crashed") == _files(root / "whole")
        assert (
            Manifest.from_json((root / "crashed" / "manifest.json").read_text()).digest()
            == Manifest.from_json((root / "whole" / "manifest.json").read_text()).digest()
        )


@settings(max_examples=40)
@given(
    documents=st.lists(sft_document, min_size=2, max_size=8),
    shard_tokens=tiny_shard,
    pick=st.integers(0, 100),
)
def test_resumed_sft_write_equals_an_uninterrupted_one(documents: list[Document], shard_tokens: int, pick: int):
    with _tmp_dir() as root:
        saved = _write_all(root / "whole", SFT, documents, shard_tokens)
        assume(len(saved) > 0)
        chosen = saved[pick % len(saved)]
        _crash_copy(root / "whole", root / "crashed", chosen, 0)

        _resumed(root / "crashed", SFT, documents, shard_tokens, chosen)

        assert _files(root / "crashed") == _files(root / "whole")


def test_resume_inside_a_document_that_spans_the_boundary(tmp_path: Path):
    # Shard size 4: the 7-token document (6 ids and an end token) fills shard 0 after the 3-token first
    # document's 3 tokens plus 1 of its own, so the crossing document has 1 token already sealed.
    documents: list[Document] = [([5, 6], None), ([7, 8, 9, 10, 11, 12], None), ([13], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)

    first = saved[0]

    assert first.document_index == 1
    assert first.state.partial_tokens == 1
    assert first.state.n_documents == 1
    assert first.state.n_end_tokens == 1
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", first, 1)
    _resumed(tmp_path / "crashed", PRETRAIN, documents, 4, first)
    assert _files(tmp_path / "crashed") == _files(tmp_path / "whole")


def test_resume_when_the_boundary_falls_exactly_at_the_end_of_a_document(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7], None), ([8, 9], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)

    first = saved[0]

    assert first.state.partial_tokens == 4
    assert first.document_index == 0
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", first, 0)
    _resumed(tmp_path / "crashed", PRETRAIN, documents, 4, first)
    assert _files(tmp_path / "crashed") == _files(tmp_path / "whole")


def test_restore_removes_temporary_files_and_unlisted_shards_only(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7, 8, 9, 10, 11, 12], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 1)
    (tmp_path / "crashed" / "notes.txt").write_text("keep me")

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer:
        writer.restore(saved[0].state)
        names = sorted(path.name for path in (tmp_path / "crashed").iterdir())
        _feed(writer, documents)

    assert names == ["notes.txt", "shard-00000.u16"]


def test_restore_rejects_a_sealed_shard_with_a_flipped_byte(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7, 8, 9, 10], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)
    shard = tmp_path / "crashed" / "shard-00000.u16"
    shard.write_bytes(bytes([shard.read_bytes()[0] ^ 1]) + shard.read_bytes()[1:])

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer, pytest.raises(ShardError, match="SHA-256"):
        writer.restore(saved[0].state)


def test_restore_rejects_a_missing_sealed_shard(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7, 8, 9, 10], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)
    (tmp_path / "crashed" / "shard-00000.u16").unlink()

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer, pytest.raises(ShardError, match="missing"):
        writer.restore(saved[0].state)


def test_restore_rejects_a_state_made_with_another_shard_size(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7, 8, 9, 10], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)

    with _writer(tmp_path / "crashed", PRETRAIN, 5) as writer, pytest.raises(ShardError, match="shard size"):
        writer.restore(saved[0].state)


def test_a_replayed_document_that_differs_from_the_sealed_part_is_rejected(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7, 8, 9, 10], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer:
        writer.restore(saved[0].state)
        with pytest.raises(ShardError, match="does not repeat"):
            writer.add([5, 6, 7, 99, 10])


def test_a_replayed_document_shorter_than_the_sealed_part_is_rejected(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7, 8, 9, 10], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer:
        writer.restore(saved[0].state)
        with pytest.raises(ShardError, match="does not repeat"):
            writer.add([5, 6])


def test_a_replayed_sft_document_with_other_target_flags_is_rejected(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7, 8, 9, 10], [False, True, True, True, True, True])]
    saved = _write_all(tmp_path / "whole", SFT, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)

    with _writer(tmp_path / "crashed", SFT, 4) as writer:
        writer.restore(saved[0].state)
        with pytest.raises(ShardError, match="does not repeat"):
            writer.add([5, 6, 7, 8, 9, 10], [True] * 6)


def test_restore_after_adding_documents_is_a_programmer_error(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7, 8, 9, 10], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)

    with _writer(tmp_path / "again", PRETRAIN, 4) as writer:
        writer.add([5])
        with pytest.raises(CheckFailed, match="before adding"):
            writer.restore(saved[0].state)


def test_n_tokens_counts_everything_added_including_the_open_shard(tmp_path: Path):
    with _writer(tmp_path / "out", PRETRAIN, 4) as writer:
        writer.add([5, 6])
        writer.add([7, 8, 9])

        assert writer.n_tokens == 7


def test_state_round_trips_through_json(tmp_path: Path):
    saved = _write_all(tmp_path / "whole", SFT, [([5, 6, 7, 8, 9, 10], [True] * 6)], 4)

    assert WriterState.from_json(saved[0].state.to_json()) == saved[0].state


def test_state_from_malformed_json_is_a_shard_error():
    with pytest.raises(ShardError, match="unreadable"):
        WriterState.from_json('{"shards": []}')


def test_atomic_text_write_replaces_the_file_and_leaves_no_temporary(tmp_path: Path):
    target = tmp_path / "progress.json"
    write_text_atomic(target, "one")

    write_text_atomic(target, "two")

    assert target.read_text() == "two"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["progress.json"]


def test_sealed_shard_bytes_are_unchanged_by_the_resume_machinery(tmp_path: Path):
    # The format the reader expects: little-endian uint16 tokens, end token last.
    _write_all(tmp_path / "out", PRETRAIN, [([5, 6, 7], None)], 4)

    raw = np.fromfile(tmp_path / "out" / "shard-00000.u16", dtype="<u2")

    assert raw.tolist() == [5, 6, 7, END]


def test_restore_rejects_a_state_made_by_a_write_of_the_other_kind(tmp_path: Path):
    saved = _write_all(tmp_path / "whole", SFT, [([5, 6, 7, 8, 9, 10], [True] * 6)], 4)

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer, pytest.raises(ShardError, match="does not belong"):
        writer.restore(saved[0].state)


def test_restore_rejects_a_shard_that_is_not_in_its_numbered_place(tmp_path: Path):
    saved = _write_all(tmp_path / "whole", PRETRAIN, [([5, 6, 7, 8, 9, 10], None)], 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)
    renamed = replace(saved[0].state.shards[0], tokens_file="shard-00007.u16")

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer, pytest.raises(ShardError, match="does not belong"):
        writer.restore(replace(saved[0].state, shards=(renamed,)))


def test_restore_rejects_a_truncated_sealed_shard(tmp_path: Path):
    saved = _write_all(tmp_path / "whole", PRETRAIN, [([5, 6, 7, 8, 9, 10], None)], 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)
    shard = tmp_path / "crashed" / "shard-00000.u16"
    shard.write_bytes(shard.read_bytes()[:6])

    with (
        _writer(tmp_path / "crashed", PRETRAIN, 4) as writer,
        pytest.raises(ShardError, match="has size 6, expected 8"),
    ):
        writer.restore(saved[0].state)


def test_restore_keeps_files_that_only_look_a_little_like_shards(tmp_path: Path):
    saved = _write_all(tmp_path / "whole", PRETRAIN, [([5, 6, 7, 8, 9, 10], None)], 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)
    (tmp_path / "crashed" / "shard-notes.txt").write_text("a")
    (tmp_path / "crashed" / "readme.u16").write_text("b")

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer:
        writer.restore(saved[0].state)
        names = sorted(path.name for path in (tmp_path / "crashed").iterdir())

    assert names == ["readme.u16", "shard-00000.u16", "shard-notes.txt"]


def test_a_boundary_at_a_document_end_may_be_resumed_from_the_next_document(tmp_path: Path):
    documents: list[Document] = [([5, 6, 7], None), ([8, 9], None)]
    saved = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", saved[0], 0)
    after_first_document = replace(saved[0].state, partial_tokens=0, n_documents=1, n_end_tokens=1)

    with _writer(tmp_path / "crashed", PRETRAIN, 4) as writer:
        writer.restore(after_first_document)
        _feed(writer, documents, start=1)

    assert _files(tmp_path / "crashed") == _files(tmp_path / "whole")


def test_resume_inside_an_sft_conversation_that_spans_three_shards(tmp_path: Path):
    flags = [False, True, True, False, False, True, False, True, True, True]
    documents: list[Document] = [([5, 6, 7, 8, 9, 10, 11, 12, 13, 14], flags)]
    saved = _write_all(tmp_path / "whole", SFT, documents, 4)

    second = saved[1]

    assert second.state.partial_tokens == 8
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", second, 0)
    _resumed(tmp_path / "crashed", SFT, documents, 4, second)
    assert _files(tmp_path / "crashed") == _files(tmp_path / "whole")


def test_a_resumed_write_saves_the_same_states_as_an_uninterrupted_one(tmp_path: Path):
    documents: list[Document] = [([5, 6], None), (list(range(7, 20)), None), ([30, 31], None)]
    whole_states = _write_all(tmp_path / "whole", PRETRAIN, documents, 4)
    _crash_copy(tmp_path / "whole", tmp_path / "crashed", whole_states[0], 0)
    later: list[Saved] = []

    with _writer(tmp_path / "crashed", PRETRAIN, 4, later) as writer:
        writer.restore(whole_states[0].state)
        _feed(writer, documents, start=whole_states[0].document_index)

    assert [s.state.partial_tokens for s in whole_states] == [1, 5, 9, 13, 3]
    assert later == whole_states[1:]
