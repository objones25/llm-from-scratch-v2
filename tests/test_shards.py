import hashlib
import itertools
import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from packedlm.checks import CheckFailed
from packedlm.shards import Manifest, ShardError, ShardWriter, TokenStore

VOCAB = 512
END = 1
Documents = list[list[int]]

plain_documents = st.lists(st.lists(st.integers(2, VOCAB - 1), max_size=8), min_size=1, max_size=5)
# Each example writes and reads real files, so the example counts are set to keep a test under 2 s.
# Every sealed shard is fsynced, so the shard count per example is kept small.
tiny_shard = st.integers(4, 12)


@pytest.fixture(autouse=True, scope="module")
def _no_fsync() -> Iterator[None]:
    # fsync on every sealed shard dominates the property tests' run time and checks nothing they test.
    # test_shard_is_flushed_to_disk_before_it_takes_its_final_name covers the call itself.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("packedlm.shards.os.fsync", lambda _fd: None)
        yield


def _writer(directory: Path, kind: str = "pretrain", shard_tokens: int = 2**20) -> ShardWriter:
    return ShardWriter(
        directory,
        kind=kind,
        vocab_size=VOCAB,
        end_id=END,
        source_revision="rev-1",
        tokenizer_sha256="tok-hash",
        shard_tokens=shard_tokens,
    )


@contextmanager
def _tmp_dir() -> Iterator[Path]:
    # Hypothesis reruns the test body per example, so a function-scoped tmp_path would be shared.
    with tempfile.TemporaryDirectory() as name:
        yield Path(name) / "out"


def _write_plain(directory: Path, documents: Documents, shard_tokens: int) -> None:
    with _writer(directory, shard_tokens=shard_tokens) as writer:
        for document in documents:
            writer.add(document)


def _expected_stream(documents: Documents) -> list[int]:
    stream: list[int] = []
    for document in documents:
        if document:
            stream += [*document, END]
    return stream


def _read_all(store: TokenStore, n: int) -> tuple[list[int], list[bool]]:
    tokens, flags = store.window(0, n - 1)
    return tokens.tolist(), flags.tolist()


@settings(max_examples=50)
@given(documents=plain_documents, shard_tokens=tiny_shard)
def test_stream_is_every_document_in_order_joined_by_end_tokens(documents: Documents, shard_tokens: int):
    expected = _expected_stream(documents)
    assume(len(expected) >= 2)
    with _tmp_dir() as out:
        _write_plain(out, documents, shard_tokens)

        store = TokenStore(out, verify_hashes=True)

        assert _read_all(store, len(expected)) == (expected, [True] * len(expected))
        manifest = store.manifest
        assert manifest.n_tokens == len(expected)
        assert manifest.n_documents == sum(1 for d in documents if d)
        assert manifest.n_skipped == sum(1 for d in documents if not d)
        assert manifest.n_end_tokens == manifest.n_documents


@settings(max_examples=50)
@given(documents=plain_documents, shard_tokens=tiny_shard, length=st.integers(1, 4))
def test_windows_overlap_by_exactly_one_token(documents: Documents, shard_tokens: int, length: int):
    expected = _expected_stream(documents)
    n_windows = (len(expected) - 1) // length
    assume(n_windows >= 1)
    with _tmp_dir() as out:
        _write_plain(out, documents, shard_tokens)
        store = TokenStore(out, verify_hashes=False)

        windows = [store.window(i, length)[0].tolist() for i in range(n_windows)]

    assert windows == [expected[i * length : i * length + length + 1] for i in range(n_windows)]
    assert all(len(w) == length + 1 for w in windows)
    assert all(a[-1] == b[0] for a, b in itertools.pairwise(windows))


def _write_sft(directory: Path, kept: list[list[tuple[int, bool]]], shard_tokens: int) -> None:
    with _writer(directory, kind="sft", shard_tokens=shard_tokens) as writer:
        for conversation in kept:
            writer.add([t for t, _ in conversation], [flag for _, flag in conversation])


conversations = st.lists(
    st.lists(st.tuples(st.integers(2, VOCAB - 1), st.booleans()), max_size=8),
    min_size=1,
    max_size=5,
)


@settings(max_examples=30)
@given(conversations=conversations, shard_tokens=tiny_shard, length=st.integers(1, 4))
def test_reading_across_a_shard_boundary_equals_reading_one_big_shard(
    conversations: list[list[tuple[int, bool]]], shard_tokens: int, length: int
):
    kept = [c for c in conversations if any(flag for _, flag in c)]
    stream = [t for c in kept for t, _ in c]
    flags = [f for c in kept for _, f in c]
    n_windows = (len(stream) - 1) // length
    assume(n_windows >= 1)
    expected_tokens = [stream[i * length : i * length + length + 1] for i in range(n_windows)]
    expected_flags = [flags[i * length : i * length + length + 1] for i in range(n_windows)]
    with _tmp_dir() as small_dir, _tmp_dir() as big_dir:
        _write_sft(small_dir, kept, shard_tokens)
        _write_sft(big_dir, kept, 2**20)
        small = TokenStore(small_dir, verify_hashes=True)
        big = TokenStore(big_dir, verify_hashes=True)

        small_windows = [small.window(i, length) for i in range(n_windows)]
        big_windows = [big.window(i, length) for i in range(n_windows)]

        assert [t.tolist() for t, _ in small_windows] == expected_tokens
        assert [f.tolist() for _, f in small_windows] == expected_flags
        assert [(t.tolist(), f.tolist()) for t, f in small_windows] == [
            (t.tolist(), f.tolist()) for t, f in big_windows
        ]
        assert len(big.manifest.shards) == 1
        assert len(small.manifest.shards) == -(-len(stream) // shard_tokens)


def test_sft_flags_follow_the_tokens_they_were_given(tmp_path: Path):
    with _writer(tmp_path, kind="sft", shard_tokens=4) as writer:
        writer.add([10, 11, 12, 1], [False, True, True, True])
        writer.add([20, 21, 1], [False, False, True])

    tokens, flags = TokenStore(tmp_path, verify_hashes=True).window(0, 6)

    assert tokens.tolist() == [10, 11, 12, 1, 20, 21, 1][:7]
    assert flags.tolist() == [False, True, True, True, False, False, True]


def test_sft_documents_keep_their_own_end_tokens_and_get_no_extra(tmp_path: Path):
    with _writer(tmp_path, kind="sft") as writer:
        writer.add([10, 11, END], [False, True, True])

    manifest = TokenStore(tmp_path, verify_hashes=True).manifest

    assert (manifest.n_tokens, manifest.n_documents, manifest.n_end_tokens) == (3, 1, 1)


def test_plain_document_gets_one_end_token_and_end_ids_inside_it_are_counted(tmp_path: Path):
    with _writer(tmp_path) as writer:
        writer.add([5, END, 6])

    store = TokenStore(tmp_path, verify_hashes=True)

    assert store.window(0, 3)[0].tolist() == [5, END, 6, END]
    assert (store.manifest.n_documents, store.manifest.n_end_tokens) == (1, 2)


def test_empty_document_is_skipped_and_counted(tmp_path: Path):
    with _writer(tmp_path) as writer:
        writer.add([])
        writer.add([7, 8])

    manifest = TokenStore(tmp_path, verify_hashes=True).manifest

    assert (manifest.n_documents, manifest.n_skipped, manifest.n_tokens) == (1, 1, 3)


def test_conversation_without_assistant_turn_is_skipped_and_counted(tmp_path: Path):
    with _writer(tmp_path, kind="sft") as writer:
        writer.add([7, 8, 9], [False, False, False])
        writer.add([7, 8, END], [False, True, True])

    manifest = TokenStore(tmp_path, verify_hashes=True).manifest

    assert (manifest.n_documents, manifest.n_skipped, manifest.n_tokens) == (1, 1, 3)


def test_empty_sft_conversation_is_skipped_and_counted(tmp_path: Path):
    with _writer(tmp_path, kind="sft") as writer:
        writer.add([], [])
        writer.add([7, END], [True, True])

    manifest = TokenStore(tmp_path, verify_hashes=True).manifest

    assert (manifest.n_documents, manifest.n_skipped) == (1, 1)


@pytest.mark.parametrize("document", [[3, VOCAB], [VOCAB], [VOCAB + 1], [-1], [3, -1]])
def test_rejects_token_id_at_vocab_size(tmp_path: Path, document: list[int]):
    with pytest.raises(CheckFailed, match="token id"), _writer(tmp_path) as writer:
        writer.add(document)


def test_accepts_the_smallest_and_largest_valid_token_ids(tmp_path: Path):
    with _writer(tmp_path) as writer:
        writer.add([0, VOCAB - 1])

    tokens, _ = TokenStore(tmp_path, verify_hashes=True).window(0, 2)

    assert tokens.tolist() == [0, VOCAB - 1, END]


def test_rejects_flags_of_the_wrong_length(tmp_path: Path):
    with pytest.raises(CheckFailed, match="one flag per token"), _writer(tmp_path, kind="sft") as writer:
        writer.add([3, 4, END], [True, True])


def test_pretrain_data_rejects_flags(tmp_path: Path):
    with pytest.raises(CheckFailed, match="pretrain"), _writer(tmp_path) as writer:
        writer.add([3], [True])


def test_sft_data_requires_flags(tmp_path: Path):
    with pytest.raises(CheckFailed, match="sft"), _writer(tmp_path, kind="sft") as writer:
        writer.add([3])


def test_writer_rejects_end_id_outside_vocabulary(tmp_path: Path):
    with pytest.raises(CheckFailed, match="end_id"):
        ShardWriter(
            tmp_path, kind="pretrain", vocab_size=VOCAB, end_id=VOCAB, source_revision="r", tokenizer_sha256="t"
        )


def test_writer_rejects_unknown_kind(tmp_path: Path):
    with pytest.raises(CheckFailed, match="kind"):
        ShardWriter(tmp_path, kind="dpo", vocab_size=VOCAB, end_id=END, source_revision="r", tokenizer_sha256="t")


def test_writer_refuses_to_overwrite_a_finished_directory(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4]], 8)

    with pytest.raises(FileExistsError, match="manifest"):
        _write_plain(tmp_path, [[5]], 8)


def _shard_path(directory: Path, name_key: str = "tokens_file") -> Path:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return directory / manifest["shards"][0][name_key]


def _flip_a_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[0] ^= 0xFF
    path.write_bytes(bytes(data))


def test_reader_rejects_a_flipped_byte(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)
    _flip_a_byte(_shard_path(tmp_path))

    with pytest.raises(ShardError, match="SHA-256"):
        TokenStore(tmp_path, verify_hashes=True)


def test_reader_rejects_a_flipped_target_flag(tmp_path: Path):
    with _writer(tmp_path, kind="sft") as writer:
        writer.add([3, 4, END], [False, True, True])
    _flip_a_byte(_shard_path(tmp_path, "targets_file"))

    with pytest.raises(ShardError, match="SHA-256"):
        TokenStore(tmp_path, verify_hashes=True)


def test_reader_without_hash_check_still_rejects_a_truncated_shard(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)
    path = _shard_path(tmp_path)
    path.write_bytes(path.read_bytes()[:-2])

    with pytest.raises(ShardError, match="size"):
        TokenStore(tmp_path, verify_hashes=False)


def test_reader_rejects_a_missing_shard(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)
    _shard_path(tmp_path).unlink()

    with pytest.raises(ShardError, match="missing"):
        TokenStore(tmp_path, verify_hashes=False)


def test_reader_rejects_a_directory_without_manifest(tmp_path: Path):
    with pytest.raises(ShardError, match="manifest"):
        TokenStore(tmp_path, verify_hashes=False)


def test_reader_rejects_a_manifest_whose_counts_disagree_with_its_shards(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["n_tokens"] += 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ShardError, match="n_tokens"):
        TokenStore(tmp_path, verify_hashes=False)


def test_reader_rejects_a_manifest_missing_a_field(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["end_id"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ShardError, match="manifest"):
        TokenStore(tmp_path, verify_hashes=False)


def test_unfinished_write_leaves_no_manifest(tmp_path: Path):
    def write_then_crash() -> None:
        with _writer(tmp_path, shard_tokens=4) as writer:
            writer.add([3, 4, 5, 6, 7, 8])
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        write_then_crash()

    assert not (tmp_path / "manifest.json").exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_shard_takes_its_final_name_only_when_complete(tmp_path: Path):
    with _writer(tmp_path, shard_tokens=4) as writer:
        writer.add([3, 4])  # 3 tokens with the end token, one short of a shard

        assert not list(tmp_path.glob("shard-*.u16"))
        assert list(tmp_path.glob("*.tmp"))

        writer.add([6])

        assert len(list(tmp_path.glob("shard-*.u16"))) == 1
        assert (tmp_path / "shard-00000.u16").stat().st_size == 8


def test_tokens_are_stored_as_little_endian_uint16(tmp_path: Path):
    with _writer(tmp_path) as writer:
        writer.add([0x0102])

    assert (tmp_path / "shard-00000.u16").read_bytes() == bytes([0x02, 0x01, END, 0x00])


def test_manifest_hashes_match_the_shard_files_including_targets(tmp_path: Path):
    with _writer(tmp_path, kind="sft", shard_tokens=3) as writer:
        writer.add([3, 4, 5, 6, END], [True, False, True, True, True])

    manifest = TokenStore(tmp_path, verify_hashes=True).manifest

    assert [s.n_tokens for s in manifest.shards] == [3, 2]
    assert [s.targets_file is not None for s in manifest.shards] == [True, True]
    token_hashes = [hashlib.sha256((tmp_path / s.tokens_file).read_bytes()).hexdigest() for s in manifest.shards]
    target_hashes = [hashlib.sha256((tmp_path / str(s.targets_file)).read_bytes()).hexdigest() for s in manifest.shards]
    assert [s.tokens_sha256 for s in manifest.shards] == token_hashes
    assert [s.targets_sha256 for s in manifest.shards] == target_hashes


def test_manifest_records_its_provenance(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4]], 2**20)

    manifest = TokenStore(tmp_path, verify_hashes=False).manifest

    assert (manifest.kind, manifest.vocab_size, manifest.end_id) == ("pretrain", VOCAB, END)
    assert (manifest.source_revision, manifest.tokenizer_sha256) == ("rev-1", "tok-hash")
    assert manifest.shards[0].targets_file is None


def test_manifest_digest_changes_when_any_field_changes(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4]], 2**20)
    manifest = TokenStore(tmp_path, verify_hashes=False).manifest

    changed = Manifest(**{**manifest.__dict__, "n_skipped": manifest.n_skipped + 1})

    assert manifest.digest() == Manifest(**manifest.__dict__).digest()
    assert manifest.digest() != changed.digest()
    assert len(manifest.digest()) == 64


def test_plain_data_windows_are_all_targets(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)

    tokens, flags = TokenStore(tmp_path, verify_hashes=False).window(0, 3)

    assert tokens.dtype == np.uint16
    assert flags.dtype == np.bool_
    assert flags.tolist() == [True] * 4


@pytest.mark.parametrize(("index", "length"), [(-1, 2), (2, 2), (0, 0), (0, 4)])
def test_window_rejects_a_range_outside_the_data(tmp_path: Path, index: int, length: int):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)  # 4 tokens: one window of length 3, none longer
    store = TokenStore(tmp_path, verify_hashes=False)

    with pytest.raises(CheckFailed, match=r"out of range|at least 1"):
        store.window(index, length)


def test_last_window_may_end_exactly_at_the_last_token(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)

    tokens, _ = TokenStore(tmp_path, verify_hashes=False).window(1, 1)

    assert tokens.tolist() == [4, 5]


def test_shard_is_flushed_to_disk_before_it_takes_its_final_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    events: list[str] = []
    monkeypatch.setattr("packedlm.shards.os.fsync", lambda _fd: events.append("fsync"))
    real_replace = Path.replace

    def spy_replace(self: Path, target: Path) -> Path:
        events.append(f"rename {target.name}")
        return real_replace(self, target)

    monkeypatch.setattr(Path, "replace", spy_replace)

    _write_plain(tmp_path, [[3, 4]], 2**20)

    assert events == ["fsync", "rename shard-00000.u16", "fsync", "rename manifest.json"]


def _overwrite_first_token(directory: Path, value: int) -> None:
    path = _shard_path(directory)
    data = bytearray(path.read_bytes())
    data[0:2] = value.to_bytes(2, "little")
    path.write_bytes(bytes(data))


@pytest.mark.parametrize("bad_id", [0xFFFF, VOCAB])
def test_window_rejects_an_id_outside_the_vocabulary_in_a_damaged_shard(tmp_path: Path, bad_id: int):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)
    _overwrite_first_token(tmp_path, bad_id)
    store = TokenStore(tmp_path, verify_hashes=False)

    with pytest.raises(ShardError, match=rf"window 0.*token id {bad_id}"):
        store.window(0, 3)


def test_window_accepts_the_largest_id_in_the_vocabulary_in_an_edited_shard(tmp_path: Path):
    _write_plain(tmp_path, [[3, 4, 5]], 2**20)
    _overwrite_first_token(tmp_path, VOCAB - 1)

    tokens, _ = TokenStore(tmp_path, verify_hashes=False).window(0, 3)

    assert tokens.tolist() == [VOCAB - 1, 4, 5, END]
