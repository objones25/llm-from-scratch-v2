"""Data preparation with plain Python documents: no network and no dataset library."""

import itertools
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
from tokenizers import CompiledTokenizer, Tokenizer

from packedlm import prepare
from packedlm.chat import Message, encode_conversation
from packedlm.checks import CheckFailed
from packedlm.prepare import (
    Exclusion,
    Plan,
    PrepareError,
    SourceConversation,
    SourceDocument,
    SourcePosition,
    Summary,
    ValidationList,
)
from packedlm.shards import Manifest, TokenStore

ROOT = Path(__file__).resolve().parent.parent
END = 1
VOCAB = 32768
PER_FILE = 3


@pytest.fixture(autouse=True, scope="module")
def _no_fsync() -> Iterator[None]:
    # fsync after every sealed shard dominates run time and checks nothing these tests are about.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("packedlm.shards.os.fsync", lambda _fd: None)
        yield


@pytest.fixture(autouse=True)
def _small_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    # A source killed while it fills a batch of 1,024 documents would die before anything is written.
    monkeypatch.setattr(prepare, "BATCH_DOCUMENTS", 3)


@pytest.fixture(scope="module")
def tok() -> CompiledTokenizer:
    return Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json")).compile()


class Killed(Exception):
    """Stands in for the process being killed while the source is being read."""


def _texts(n: int) -> list[str]:
    return [" ".join(f"word{i} item{j}" for j in range(1 + i % 4)) for i in range(n)]


class FakeSource:
    """Documents spread over files of PER_FILE rows, readable from any position, like the real source."""

    def __init__(self, texts: Sequence[str], kill_after: int | None = None) -> None:
        self.texts = list(texts)
        self.kill_after = kill_after
        self.opened_at: list[SourcePosition] = []

    def __call__(self, position: SourcePosition) -> Iterator[SourceDocument]:
        self.opened_at.append(position)
        start = position.file_index * PER_FILE + position.row
        for index in range(start, len(self.texts)):
            if self.kill_after is not None and index - start >= self.kill_after:
                raise Killed
            yield SourceDocument(SourcePosition(index // PER_FILE, index % PER_FILE), f"id-{index}", self.texts[index])


def _plan(**changes: object) -> Plan:
    fields: dict[str, object] = {
        "kind": "pretrain",
        "source_revision": "rev-1",
        "tokenizer_sha256": "tok-hash",
        "shard_tokens": 8,
        "min_tokens": None,
        "exclusion_sha256": "",
        "read_order_sha256": "",
    }
    fields.update(changes)
    return Plan(**fields)  # type: ignore[arg-type]


NO_EXCLUSION = Exclusion(frozenset(), frozenset())


def _build(
    out: Path,
    source: FakeSource,
    tok: CompiledTokenizer,
    plan: Plan | None = None,
    exclusion: Exclusion = NO_EXCLUSION,
) -> Summary:
    return prepare.build_pretrain(out, plan or _plan(), source, tok, exclusion, vocab_size=VOCAB, end_id=END)


def _stream(out: Path) -> list[int]:
    manifest = Manifest.from_json((out / "manifest.json").read_text())
    parts = [np.fromfile(out / s.tokens_file, dtype="<u2") for s in manifest.shards]
    return np.concatenate(parts).tolist()


def _expected(tok: CompiledTokenizer, texts: Sequence[str]) -> list[int]:
    return [i for text in texts for i in [*tok.encode(text).ids, END]]


def _directory_bytes(out: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())}


def test_pretrain_stream_is_every_document_in_order_with_an_end_token_after_each(
    tmp_path: Path, tok: CompiledTokenizer
):
    texts = _texts(7)

    summary = _build(tmp_path / "out", FakeSource(texts), tok)

    assert _stream(tmp_path / "out") == _expected(tok, texts)
    assert summary.documents == 7
    assert summary.tokens == len(_expected(tok, texts))


def test_validation_ids_and_identical_text_are_excluded_from_training(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(8)
    texts[5] = texts[2]  # same text as a validation document, under another id
    exclusion = Exclusion(
        frozenset({"id-1"}), frozenset({prepare.text_sha256(texts[2])})
    )  # id-1 is in the list by id only

    summary = _build(tmp_path / "out", FakeSource(texts), tok, exclusion=exclusion)

    kept = [text for index, text in enumerate(texts) if index not in (1, 2, 5)]
    assert _stream(tmp_path / "out") == _expected(tok, kept)
    assert summary.excluded == 3
    assert summary.documents == 5


def test_empty_documents_are_skipped_and_counted(tmp_path: Path, tok: CompiledTokenizer):
    texts = ["alpha beta", "", "gamma delta"]

    summary = _build(tmp_path / "out", FakeSource(texts), tok)

    assert _stream(tmp_path / "out") == _expected(tok, ["alpha beta", "gamma delta"])
    assert summary.skipped == 1
    assert summary.documents == 2


def test_it_stops_at_the_first_document_boundary_at_or_past_the_target(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(30)
    lengths = [len(tok.encode(t).ids) + 1 for t in texts]
    target = lengths[0] + lengths[1] + 1  # one token into the third document

    summary = _build(tmp_path / "out", FakeSource(texts), tok, _plan(min_tokens=target))

    assert summary.documents == 3
    assert summary.tokens == sum(lengths[:3])
    assert _stream(tmp_path / "out") == _expected(tok, texts[:3])


def test_it_stops_exactly_when_the_target_is_met_at_a_document_end(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(30)
    lengths = [len(tok.encode(t).ids) + 1 for t in texts]

    summary = _build(tmp_path / "out", FakeSource(texts), tok, _plan(min_tokens=lengths[0] + lengths[1]))

    assert summary.documents == 2


def test_prepare_fails_when_the_source_has_too_few_tokens(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(4)
    total = len(_expected(tok, texts))

    with pytest.raises(PrepareError, match="ran out"):
        _build(tmp_path / "out", FakeSource(texts), tok, _plan(min_tokens=total + 1))

    assert not (tmp_path / "out" / "manifest.json").exists()


def test_prepare_succeeds_when_the_source_has_exactly_enough_tokens(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(4)
    total = len(_expected(tok, texts))

    summary = _build(tmp_path / "out", FakeSource(texts), tok, _plan(min_tokens=total))

    assert summary.tokens == total


def test_prepare_resumes_after_the_last_complete_shard(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(24)
    whole = _build(tmp_path / "whole", FakeSource(texts), tok)
    with pytest.raises(Killed):
        _build(tmp_path / "crashed", FakeSource(texts, kill_after=14), tok)
    progress = json.loads((tmp_path / "crashed" / "progress.json").read_text())
    # A hard kill leaves a half-written shard behind.
    (tmp_path / "crashed" / "shard-00099.u16.tmp").write_bytes(b"\x00\x01")
    resumed_source = FakeSource(texts)

    resumed = _build(tmp_path / "crashed", resumed_source, tok)

    assert resumed_source.opened_at == [SourcePosition(**progress["position"])]
    assert progress["writer"]["partial_tokens"] > 0  # the document at the boundary spans two shards
    assert resumed == whole
    whole_files = _directory_bytes(tmp_path / "whole")
    resumed_files = _directory_bytes(tmp_path / "crashed")
    assert resumed_files == whole_files


def test_a_resumed_run_counts_exclusions_made_before_the_kill_once(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(24)
    exclusion = Exclusion(frozenset({"id-0", "id-3", "id-20"}), frozenset())
    whole = _build(tmp_path / "whole", FakeSource(texts), tok, exclusion=exclusion)
    with pytest.raises(Killed):
        _build(tmp_path / "crashed", FakeSource(texts, kill_after=14), tok, exclusion=exclusion)

    resumed = _build(tmp_path / "crashed", FakeSource(texts), tok, exclusion=exclusion)

    assert whole.excluded == 3
    assert resumed == whole


def test_a_resume_with_no_sealed_shard_starts_over(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(24)
    whole = _build(tmp_path / "whole", FakeSource(texts), tok, _plan(shard_tokens=10_000))
    with pytest.raises(Killed):
        _build(tmp_path / "crashed", FakeSource(texts, kill_after=5), tok, _plan(shard_tokens=10_000))
    source = FakeSource(texts)

    resumed = _build(tmp_path / "crashed", source, tok, _plan(shard_tokens=10_000))

    assert source.opened_at == [SourcePosition(0, 0)]
    assert resumed == whole


@pytest.mark.parametrize(
    "change",
    [
        {"source_revision": "rev-2"},
        {"tokenizer_sha256": "other"},
        {"shard_tokens": 16},
        {"min_tokens": 5},
        {"exclusion_sha256": "other"},
        {"read_order_sha256": "other"},
    ],
)
def test_resume_refuses_when_the_plan_differs(tmp_path: Path, tok: CompiledTokenizer, change: dict[str, object]):
    texts = _texts(24)
    with pytest.raises(Killed):
        _build(tmp_path / "out", FakeSource(texts, kill_after=14), tok, _plan(min_tokens=1_000_000))
    before = _directory_bytes(tmp_path / "out")
    source = FakeSource(texts)

    with pytest.raises(PrepareError, match="different"):
        _build(tmp_path / "out", source, tok, _plan(**{"min_tokens": 1_000_000, **change}))

    assert source.opened_at == []
    assert _directory_bytes(tmp_path / "out") == before


def test_resume_refuses_a_directory_with_a_damaged_sealed_shard(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(24)
    with pytest.raises(Killed):
        _build(tmp_path / "out", FakeSource(texts, kill_after=14), tok)
    shard = tmp_path / "out" / "shard-00000.u16"
    shard.write_bytes(b"\xff" + shard.read_bytes()[1:])

    with pytest.raises(PrepareError, match="SHA-256"):
        _build(tmp_path / "out", FakeSource(texts), tok)


def test_a_finished_directory_is_reported_and_left_alone(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(10)
    first = _build(tmp_path / "out", FakeSource(texts), tok)
    before = _directory_bytes(tmp_path / "out")
    source = FakeSource(texts)

    again = _build(tmp_path / "out", source, tok)

    assert again == first
    assert (first.already_finished, again.already_finished) == (False, True)
    assert source.opened_at == []
    assert _directory_bytes(tmp_path / "out") == before


def test_a_finished_directory_refuses_a_different_plan(tmp_path: Path, tok: CompiledTokenizer):
    texts = _texts(10)
    _build(tmp_path / "out", FakeSource(texts), tok)

    with pytest.raises(PrepareError, match="different"):
        _build(tmp_path / "out", FakeSource(texts), tok, _plan(source_revision="rev-2"))


def test_progress_file_is_gone_once_the_run_finishes(tmp_path: Path, tok: CompiledTokenizer):
    _build(tmp_path / "out", FakeSource(_texts(24)), tok)

    assert not (tmp_path / "out" / "progress.json").exists()


def test_manifest_records_the_exclusion_free_counts_and_provenance(tmp_path: Path, tok: CompiledTokenizer):
    _build(tmp_path / "out", FakeSource(_texts(5)), tok)

    manifest = Manifest.from_json((tmp_path / "out" / "manifest.json").read_text())

    assert (manifest.kind, manifest.source_revision, manifest.tokenizer_sha256) == ("pretrain", "rev-1", "tok-hash")
    assert manifest.vocab_size == VOCAB
    assert manifest.end_id == END


def test_summary_line_names_every_count_and_the_manifest_digest(tmp_path: Path, tok: CompiledTokenizer):
    summary = _build(tmp_path / "out", FakeSource(["alpha beta", "", "gamma"]), tok)

    digest = Manifest.from_json((tmp_path / "out" / "manifest.json").read_text()).digest()

    assert summary.line() == (f"tokens={summary.tokens} documents=2 skipped=1 excluded=0 manifest_sha256={digest}")


def _conversations(n: int) -> list[list[Message]]:
    return [
        [
            {"role": "user", "content": f"question {i}"},
            {"role": "assistant", "content": f"answer {i} " * (1 + i % 3)},
        ]
        for i in range(n)
    ]


class FakeConversations:
    def __init__(self, conversations: Sequence[Sequence[Message]], kill_after: int | None = None) -> None:
        self.conversations = list(conversations)
        self.kill_after = kill_after
        self.opened_at: list[SourcePosition] = []

    def __call__(self, position: SourcePosition) -> Iterator[SourceConversation]:
        self.opened_at.append(position)
        for index in range(position.row, len(self.conversations)):
            if self.kill_after is not None and index - position.row >= self.kill_after:
                raise Killed
            yield SourceConversation(SourcePosition(0, index), tuple(self.conversations[index]))


def _sft(out: Path, source: FakeConversations, tok: CompiledTokenizer, shard_tokens: int = 16) -> Summary:
    return prepare.build_sft(
        out, _plan(kind="sft", shard_tokens=shard_tokens), source, tok, vocab_size=VOCAB, end_id=END
    )


def test_sft_packs_every_conversation_in_dataset_order_with_target_flags(tmp_path: Path, tok: CompiledTokenizer):
    conversations = _conversations(6)
    expected = [encode_conversation(tok, c, END) for c in conversations]

    summary = _sft(tmp_path / "out", FakeConversations(conversations), tok)

    store = TokenStore(tmp_path / "out", verify_hashes=True)
    n_tokens = store.manifest.n_tokens
    ids = [i for e in expected for i in e[0]]
    flags = [f for e in expected for f in e[1]]
    window, window_flags = store.window(0, n_tokens - 1)
    assert window.tolist() == ids
    assert window_flags.tolist() == flags
    assert summary.documents == 6


def test_sft_conversation_without_an_assistant_turn_is_skipped_and_counted(tmp_path: Path, tok: CompiledTokenizer):
    conversations = [*_conversations(2), [{"role": "user", "content": "hello?"}], *_conversations(1)]

    summary = _sft(tmp_path / "out", FakeConversations(conversations), tok)

    assert summary.skipped == 1
    assert summary.documents == 3


def test_sft_resumes_to_the_same_bytes(tmp_path: Path, tok: CompiledTokenizer):
    conversations = _conversations(20)
    whole = _sft(tmp_path / "whole", FakeConversations(conversations), tok)
    with pytest.raises(Killed):
        _sft(tmp_path / "crashed", FakeConversations(conversations, kill_after=12), tok)
    assert (tmp_path / "crashed" / "progress.json").exists()

    resumed = _sft(tmp_path / "crashed", FakeConversations(conversations), tok)

    assert resumed == whole
    assert _directory_bytes(tmp_path / "crashed") == _directory_bytes(tmp_path / "whole")


def test_sft_without_the_flag_files_matching_a_pretrain_plan_is_refused(tmp_path: Path, tok: CompiledTokenizer):
    with pytest.raises(PrepareError, match="kind"):
        prepare.build_sft(
            tmp_path / "out", _plan(kind="pretrain"), FakeConversations([]), tok, vocab_size=VOCAB, end_id=END
        )


def _validation_list(texts: Sequence[str], files: Sequence[str]) -> ValidationList:
    documents = tuple(
        prepare.ValidationDocument(id=f"id-{i}", sha256=prepare.text_sha256(t), file=f)
        for i, (t, f) in enumerate(zip(texts, files, strict=True))
    )
    return ValidationList(
        revision="rev-1",
        file_order=tuple(dict.fromkeys(files)),
        file_groups=(tuple(dict.fromkeys(files)),),
        documents=documents,
        sha256="list-hash",
    )


def _heads(texts: Sequence[str], files: Sequence[str], extra: int = 0):
    """Each file's first rows: its validation documents in a scrambled place among other documents."""
    by_file: dict[str, list[SourceDocument]] = {}
    for index, (text, name) in enumerate(zip(texts, files, strict=True)):
        rows = by_file.setdefault(name, [])
        rows.append(SourceDocument(SourcePosition(0, len(rows)), f"id-{index}", text))
    for name, rows in by_file.items():
        rows.insert(0, SourceDocument(SourcePosition(0, 0), f"other-{name}", "not a validation document"))
        for k in range(extra):
            rows.append(SourceDocument(SourcePosition(0, len(rows)), f"filler-{name}-{k}", "more"))

    def open_head(name: str) -> Iterator[SourceDocument]:
        yield from by_file[name]

    return open_head


def test_validation_documents_are_found_in_list_order_across_files(tok: CompiledTokenizer):
    texts = _texts(6)
    files = ["a", "b", "a", "c", "b", "a"]

    found = prepare.find_validation_documents(_validation_list(texts, files), _heads(texts, files))

    assert [d.text for d in found] == texts
    assert [d.id for d in found] == [f"id-{i}" for i in range(6)]


def test_validation_fails_when_a_document_is_missing(tok: CompiledTokenizer):
    texts = _texts(4)
    files = ["a", "a", "b", "b"]
    listing = _validation_list(texts, files)
    open_head = _heads(texts[:3], files[:3])

    with pytest.raises(PrepareError, match="id-3"):
        prepare.find_validation_documents(listing, open_head)


def test_validation_fails_when_a_text_hash_does_not_match(tok: CompiledTokenizer):
    texts = _texts(4)
    files = ["a", "a", "b", "b"]
    listing = _validation_list(texts, files)
    changed = [*texts[:2], "something else", texts[3]]

    with pytest.raises(PrepareError, match=r"id-2.*hash"):
        prepare.find_validation_documents(listing, _heads(changed, files))


def test_validation_scan_of_a_file_stops_at_its_row_limit(monkeypatch: pytest.MonkeyPatch):
    texts = _texts(2)
    files = ["a", "a"]
    monkeypatch.setattr(prepare, "HEAD_ROW_LIMIT", 3)
    # Rows 0 to 2 are read; the second document is row 3, one past the limit.
    rows = [
        SourceDocument(SourcePosition(0, 0), "id-0", texts[0]),
        SourceDocument(SourcePosition(0, 1), "x1", "x"),
        SourceDocument(SourcePosition(0, 2), "x2", "x"),
        SourceDocument(SourcePosition(0, 3), "id-1", texts[1]),
    ]

    with pytest.raises(PrepareError, match="id-1"):
        prepare.find_validation_documents(_validation_list(texts, files), lambda _name: iter(rows))


def test_validation_scan_stops_once_the_files_documents_are_found(monkeypatch: pytest.MonkeyPatch):
    texts = _texts(2)
    consumed: list[int] = []

    def open_head(_name: str) -> Iterator[SourceDocument]:
        for index in range(100):
            consumed.append(index)
            yield SourceDocument(SourcePosition(0, index), f"id-{index}", texts[index] if index < 2 else "x")

    prepare.find_validation_documents(_validation_list(texts, ["a", "a"]), open_head)

    assert consumed == [0, 1]


def _validation_json(documents: int = 3) -> dict[str, object]:
    return {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-100BT",
        "revision": "rev-1",
        "file_order": ["f1", "f2"],
        "file_groups": [["f1"], ["f2"]],
        "documents": [{"id": f"id-{i}", "sha256": f"{i:064x}", "file": "f1"} for i in range(documents)],
    }


def test_validation_list_loads_documents_in_order(tmp_path: Path):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(_validation_json(3)))

    listing = prepare.load_validation_list(path, expected_documents=3)

    assert [d.id for d in listing.documents] == ["id-0", "id-1", "id-2"]
    assert listing.file_order == ("f1", "f2")
    assert listing.file_groups == (("f1",), ("f2",))
    assert listing.revision == "rev-1"
    assert len(listing.sha256) == 64


def test_validation_list_with_the_wrong_document_count_is_rejected(tmp_path: Path):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(_validation_json(2)))

    with pytest.raises(PrepareError, match="expected 3"):
        prepare.load_validation_list(path, expected_documents=3)


def test_validation_list_with_a_repeated_id_is_rejected(tmp_path: Path):
    data = _validation_json(2)
    data["documents"][1]["id"] = "id-0"  # type: ignore[index]
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(data))

    with pytest.raises(PrepareError, match="repeat"):
        prepare.load_validation_list(path, expected_documents=2)


def test_validation_list_that_is_not_json_is_rejected(tmp_path: Path):
    path = tmp_path / "ids.json"
    path.write_text("{not json")

    with pytest.raises(PrepareError, match="validation list"):
        prepare.load_validation_list(path, expected_documents=1)


def test_exclusion_comes_from_the_validation_list(tmp_path: Path):
    listing = _validation_list(["alpha", "beta"], ["a", "a"])

    exclusion = prepare.exclusion_of(listing)

    assert exclusion.ids == frozenset({"id-0", "id-1"})
    assert exclusion.hashes == frozenset({prepare.text_sha256("alpha"), prepare.text_sha256("beta")})


def test_text_hash_is_sha256_of_the_utf8_bytes():
    # SHA-256 of the two bytes c3 a9 (U+00E9 in UTF-8), computed with `printf '\\303\\251' | shasum -a 256`.
    assert prepare.text_sha256("\u00e9") == "4a99557e4033c3539de2eb65472017cad5f9557f7a0625a09f1c3f6e2ba69c4c"


def _sft_test_rows(n: int) -> list[list[Message]]:
    return _conversations(n)


def test_validation_outputs_hold_the_same_documents_packed_and_unpacked(tmp_path: Path, tok: CompiledTokenizer):
    texts = ["alpha beta " * 5, "gamma delta", "epsilon " * 40]
    files = ["a", "b", "a"]
    listing = _validation_list(texts, files)
    conversations = _sft_test_rows(4)

    summary = prepare.build_validation(
        tmp_path / "val",
        listing,
        _heads(texts, files),
        FakeConversations(conversations),
        tok,
        tokenizer_sha256="tok-hash",
        sft_revision="sft-rev",
        vocab_size=VOCAB,
        end_id=END,
        n_conversations=3,
    )

    unpacked = np.load(tmp_path / "val" / "unpacked.npz", allow_pickle=False)
    offsets = unpacked["offsets"].tolist()
    per_document = [unpacked["tokens"][a:b].tolist() for a, b in itertools.pairwise(offsets)]
    assert unpacked["ids"].tolist() == ["id-0", "id-1", "id-2"]
    assert per_document == [tok.encode(t).ids for t in texts]  # whole documents, nothing cut off
    packed = TokenStore(tmp_path / "val" / "packed", verify_hashes=True)
    assert packed.window(0, packed.manifest.n_tokens - 1)[0].tolist() == _expected(tok, texts)
    sft = TokenStore(tmp_path / "val" / "sft", verify_hashes=True)
    assert sft.manifest.n_documents == 3  # the first three conversations, not all four
    assert summary.line().startswith("documents=3 ")


def test_validation_writes_the_unpacked_ids_and_tokens_as_plain_arrays(tmp_path: Path, tok: CompiledTokenizer):
    texts = ["alpha beta", "gamma"]
    files = ["a", "a"]

    prepare.build_validation(
        tmp_path / "val",
        _validation_list(texts, files),
        _heads(texts, files),
        FakeConversations(_sft_test_rows(2)),
        tok,
        tokenizer_sha256="tok-hash",
        sft_revision="sft-rev",
        vocab_size=VOCAB,
        end_id=END,
        n_conversations=2,
    )

    unpacked = np.load(tmp_path / "val" / "unpacked.npz", allow_pickle=False)
    assert sorted(unpacked.files) == ["ids", "offsets", "tokens"]
    assert unpacked["tokens"].dtype == np.uint16
    assert unpacked["offsets"].dtype == np.int64


def test_validation_fails_and_writes_no_completion_marker_when_a_document_is_missing(
    tmp_path: Path, tok: CompiledTokenizer
):
    texts = ["alpha beta", "gamma"]
    files = ["a", "a"]

    with pytest.raises(PrepareError, match="id-1"):
        prepare.build_validation(
            tmp_path / "val",
            _validation_list(texts, files),
            _heads(texts[:1], files[:1]),
            FakeConversations(_sft_test_rows(2)),
            tok,
            tokenizer_sha256="tok-hash",
            sft_revision="sft-rev",
            vocab_size=VOCAB,
            end_id=END,
            n_conversations=2,
        )

    assert not (tmp_path / "val" / "validation.json").exists()


def test_validation_fails_when_the_test_split_has_too_few_conversations(tmp_path: Path, tok: CompiledTokenizer):
    texts = ["alpha beta"]
    files = ["a"]

    with pytest.raises(PrepareError, match="conversations"):
        prepare.build_validation(
            tmp_path / "val",
            _validation_list(texts, files),
            _heads(texts, files),
            FakeConversations(_sft_test_rows(2)),
            tok,
            tokenizer_sha256="tok-hash",
            sft_revision="sft-rev",
            vocab_size=VOCAB,
            end_id=END,
            n_conversations=5,
        )


def test_a_finished_validation_directory_is_reported_and_left_alone(tmp_path: Path, tok: CompiledTokenizer):
    texts = ["alpha beta", "gamma"]
    files = ["a", "a"]

    def run() -> prepare.ValidationSummary:
        return prepare.build_validation(
            tmp_path / "val",
            _validation_list(texts, files),
            _heads(texts, files),
            FakeConversations(_sft_test_rows(2)),
            tok,
            tokenizer_sha256="tok-hash",
            sft_revision="sft-rev",
            vocab_size=VOCAB,
            end_id=END,
            n_conversations=2,
        )

    first = run()
    before = {p: p.read_bytes() for p in sorted((tmp_path / "val").rglob("*")) if p.is_file()}

    again = run()

    assert again == first
    assert {p: p.read_bytes() for p in sorted((tmp_path / "val").rglob("*")) if p.is_file()} == before


def test_unfinished_validation_directory_is_refused(tmp_path: Path, tok: CompiledTokenizer):
    (tmp_path / "val").mkdir()
    (tmp_path / "val" / "unpacked.npz").write_bytes(b"left over")

    with pytest.raises(PrepareError, match="not finished"):
        prepare.build_validation(
            tmp_path / "val",
            _validation_list(["alpha"], ["a"]),
            _heads(["alpha"], ["a"]),
            FakeConversations(_sft_test_rows(1)),
            tok,
            tokenizer_sha256="tok-hash",
            sft_revision="sft-rev",
            vocab_size=VOCAB,
            end_id=END,
            n_conversations=1,
        )


def test_parser_reads_the_stage_and_options():
    args = prepare.build_parser().parse_args(["pretrain", "--out", "somewhere", "--min-tokens", "5"])

    assert (args.stage, args.out, args.min_tokens) == ("pretrain", Path("somewhere"), 5)


def test_parser_defaults_to_the_full_pretraining_target():
    args = prepare.build_parser().parse_args(["pretrain", "--out", "somewhere"])

    assert args.min_tokens == 9_699_328_001


def test_parser_rejects_an_unknown_stage():
    with pytest.raises(SystemExit):
        prepare.build_parser().parse_args(["nonsense", "--out", "x"])


def test_main_reports_a_prepare_error_and_exits_nonzero(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    code = prepare.main(
        ["validation", "--out", str(tmp_path / "v"), "--validation-ids", str(tmp_path / "missing.json")]
    )

    assert code == 1
    assert "cannot read the validation list" in caplog.text


def test_an_empty_source_cannot_meet_a_token_target(tmp_path: Path, tok: CompiledTokenizer):
    with pytest.raises(PrepareError, match="ran out after 0 tokens"):
        _build(tmp_path / "out", FakeSource([]), tok, _plan(min_tokens=1))


def test_a_target_of_one_token_stops_after_the_first_document(tmp_path: Path, tok: CompiledTokenizer):
    summary = _build(tmp_path / "out", FakeSource(_texts(5)), tok, _plan(min_tokens=1))

    assert summary.documents == 1


def test_a_target_of_zero_tokens_is_a_programmer_error(tmp_path: Path, tok: CompiledTokenizer):
    with pytest.raises(CheckFailed, match="min_tokens"):
        _build(tmp_path / "out", FakeSource(_texts(5)), tok, _plan(min_tokens=0))


def test_validation_scan_reads_exactly_up_to_its_row_limit(monkeypatch: pytest.MonkeyPatch):
    texts = _texts(2)
    monkeypatch.setattr(prepare, "HEAD_ROW_LIMIT", 3)
    rows = [
        SourceDocument(SourcePosition(0, 0), "id-0", texts[0]),
        SourceDocument(SourcePosition(0, 1), "x1", "x"),
        SourceDocument(SourcePosition(0, 2), "id-1", texts[1]),
    ]

    found = prepare.find_validation_documents(_validation_list(texts, ["a", "a"]), lambda _name: iter(rows))

    assert [d.id for d in found] == ["id-0", "id-1"]


GROUPS = (("a0", "a1", "a2", "a3"), ("b0", "b1", "b2", "b3"), ("c0", "c1", "c2", "c3"))
FLAT = tuple(name for group in GROUPS for name in group)


def test_read_order_is_the_first_file_of_every_group_then_the_second_of_every_group():
    order = prepare.read_order(FLAT, GROUPS)

    assert order == ("a0", "b0", "c0", "a1", "b1", "c1", "a2", "b2", "c2", "a3", "b3", "c3")


def test_the_first_files_read_are_the_first_file_of_each_group_in_group_order():
    order = prepare.read_order(FLAT, GROUPS)

    assert order[: len(GROUPS)] == tuple(group[0] for group in GROUPS)


def test_every_file_is_read_exactly_once():
    order = prepare.read_order(FLAT, GROUPS)

    assert sorted(order) == sorted(FLAT)
    assert len(set(order)) == len(FLAT)


def test_read_order_of_one_group_is_that_groups_order():
    assert prepare.read_order(("x", "y", "z"), (("x", "y", "z"),)) == ("x", "y", "z")


def test_groups_of_different_sizes_are_rejected():
    groups = (("a0", "a1", "a2"), ("b0", "b1"))

    with pytest.raises(PrepareError, match="divide"):
        prepare.read_order(("a0", "a1", "a2", "b0", "b1"), groups)


def test_groups_that_do_not_make_up_the_file_order_are_rejected():
    with pytest.raises(PrepareError, match="file_order"):
        prepare.read_order((*FLAT[:-1], "other"), GROUPS)


def test_no_groups_are_rejected():
    with pytest.raises(PrepareError, match="divide"):
        prepare.read_order((), ())


def test_validation_list_without_file_groups_is_rejected(tmp_path: Path):
    data = _validation_json(2)
    del data["file_groups"]
    path = tmp_path / "ids.json"
    path.write_text(json.dumps(data))

    with pytest.raises(PrepareError, match="validation list"):
        prepare.load_validation_list(path, expected_documents=2)


def test_the_committed_validation_list_reads_ten_groups_of_fourteen_files_interleaved():
    listing = prepare.load_validation_list(ROOT / "artifacts" / "validation_ids.json")

    order = prepare.read_order(listing.file_order, listing.file_groups)

    assert len(order) == 140
    assert order[:10] == tuple(group[0] for group in listing.file_groups)
    assert order[10:20] == tuple(group[1] for group in listing.file_groups)
    assert {d.file for d in listing.documents} == set(order[:10])


def test_groups_of_one_file_each_are_read_in_group_order():
    assert prepare.read_order(("x", "y"), (("x",), ("y",))) == ("x", "y")


def test_groups_with_no_files_are_rejected():
    with pytest.raises(PrepareError, match="divide"):
        prepare.read_order((), ((), ()))
