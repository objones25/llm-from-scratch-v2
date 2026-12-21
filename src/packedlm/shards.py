"""Shard writer, manifest and memory-mapped reader.

On-disk format, in one directory:

- ``shard-NNNNN.u16``: token ids, little-endian ``uint16``, regardless of the machine that wrote them.
- ``shard-NNNNN.flags``: SFT data only. One ``uint8`` per token, 1 where the token is a training target.
- ``manifest.json``: counts, provenance and a SHA-256 for every file above. Written last, so a directory
  without it is an unfinished write.

A shard is written under a ``.tmp`` name and renamed only once it is complete, flushed to disk and hashed.
Documents and conversations may cross a shard boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

from packedlm.checks import expect, require

MANIFEST_NAME = "manifest.json"
TOKEN_DTYPE = np.dtype("<u2")
FLAG_DTYPE = np.dtype("u1")
PRETRAIN = "pretrain"
SFT = "sft"
KINDS = (PRETRAIN, SFT)
HASH_CHUNK_BYTES = 1 << 24


class ShardError(Exception):
    """A shard directory is unfinished, damaged or does not match its manifest."""


@dataclass(frozen=True)
class ShardInfo:
    tokens_file: str
    n_tokens: int
    tokens_sha256: str
    targets_file: str | None
    targets_sha256: str | None


@dataclass(frozen=True)
class Manifest:
    kind: str
    vocab_size: int
    end_id: int
    n_tokens: int
    n_documents: int
    n_skipped: int
    n_end_tokens: int
    source_revision: str
    tokenizer_sha256: str
    shards: tuple[ShardInfo, ...]

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()

    @staticmethod
    def from_json(text: str) -> Manifest:
        try:
            raw = json.loads(text)
            shards = tuple(ShardInfo(**shard) for shard in raw.pop("shards"))
            return Manifest(**raw, shards=shards)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise ShardError(f"unreadable manifest: {error}") from error


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    """Write ``text`` so that ``path`` holds either its old content or all of the new, never a part."""
    out = _OpenFile(path)
    out.write(text.encode("utf-8"))
    out.seal()


@dataclass(frozen=True)
class WriterState:
    """What a killed write needs to continue, taken right after a shard is sealed.

    The counters cover the documents that were completely written before the one that crossed the shard
    boundary. ``partial_tokens`` is how many of that document's tokens (its end token included) are already
    in the sealed shards; the writer drops that many from it when the source replays it.
    """

    shards: tuple[ShardInfo, ...]
    n_documents: int
    n_skipped: int
    n_end_tokens: int
    partial_tokens: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @staticmethod
    def from_json(text: str) -> WriterState:
        try:
            raw = json.loads(text)
            shards = tuple(ShardInfo(**shard) for shard in raw.pop("shards"))
            return WriterState(**raw, shards=shards)
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            raise ShardError(f"unreadable writer state: {error}") from error


class _OpenFile:
    """A file being written under a temporary name, hashed as it goes."""

    def __init__(self, final: Path) -> None:
        self.final = final
        self.tmp = final.with_name(final.name + ".tmp")
        self.file: BinaryIO = self.tmp.open("wb")
        self.sha = hashlib.sha256()

    def write(self, data: bytes) -> None:
        self.file.write(data)
        self.sha.update(data)

    def seal(self) -> str:
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()
        self.tmp.replace(self.final)
        return self.sha.hexdigest()

    def discard(self) -> None:
        self.file.close()
        self.tmp.unlink(missing_ok=True)


class ShardWriter:
    """Writes documents as shards of ``shard_tokens`` tokens; the last one may be shorter.

    A plain document (``is_target`` None) gets one end token appended. An SFT conversation arrives with its
    end tokens in place, so none is added. Empty documents and conversations with no target are skipped.
    """

    def __init__(
        self,
        directory: Path,
        *,
        kind: str,
        vocab_size: int,
        end_id: int,
        source_revision: str,
        tokenizer_sha256: str,
        shard_tokens: int = 2**28,
        on_seal: Callable[[WriterState], None] | None = None,
    ) -> None:
        require(kind in KINDS, f"kind must be one of {KINDS}, got {kind!r}")
        require(0 <= end_id < vocab_size, f"end_id {end_id} is outside the vocabulary of {vocab_size}")
        require(vocab_size <= 2**16, f"vocab_size {vocab_size} does not fit in uint16")
        require(shard_tokens >= 1, f"shard_tokens must be at least 1, got {shard_tokens}")
        self._directory = directory
        self._kind = kind
        self._vocab_size = vocab_size
        self._end_id = end_id
        self._source_revision = source_revision
        self._tokenizer_sha256 = tokenizer_sha256
        self._shard_tokens = shard_tokens
        self._on_seal = on_seal
        self._shards: list[ShardInfo] = []
        self._tokens_out: _OpenFile | None = None
        self._flags_out: _OpenFile | None = None
        self._open_tokens = 0
        self._n_tokens = 0
        self._n_documents = 0
        self._n_skipped = 0
        self._n_end_tokens = 0
        # Counters before the document being added, so a state saved mid-document leaves it out.
        self._before_document = (0, 0, 0, 0)
        # Tokens at the front of the next document that a restored writer has already sealed.
        self._replay_tokens: NDArray[np.uint16] = np.empty(0, dtype=np.uint16)
        self._replay_flags: NDArray[np.bool_] = np.empty(0, dtype=np.bool_)

    @property
    def n_tokens(self) -> int:
        """Tokens added so far, including those in the shard still open."""
        return self._n_tokens

    def __enter__(self) -> ShardWriter:
        if (self._directory / MANIFEST_NAME).exists():
            raise FileExistsError(f"{self._directory} already has a {MANIFEST_NAME}")
        self._directory.mkdir(parents=True, exist_ok=True)
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if exc_type is not None:
            for out in (self._tokens_out, self._flags_out):
                if out is not None:
                    out.discard()
            return
        if self._open_tokens > 0:
            self._seal_shard()
        manifest = Manifest(
            kind=self._kind,
            vocab_size=self._vocab_size,
            end_id=self._end_id,
            n_tokens=self._n_tokens,
            n_documents=self._n_documents,
            n_skipped=self._n_skipped,
            n_end_tokens=self._n_end_tokens,
            source_revision=self._source_revision,
            tokenizer_sha256=self._tokenizer_sha256,
            shards=tuple(self._shards),
        )
        require(manifest.n_tokens == sum(s.n_tokens for s in manifest.shards), "shard sizes do not add up")
        out = _OpenFile(self._directory / MANIFEST_NAME)
        out.write(manifest.to_json().encode("utf-8"))
        out.seal()

    def add(self, ids: Sequence[int], is_target: Sequence[bool] | None = None) -> None:
        require(self._kind == SFT or is_target is None, "pretrain data takes no target flags")
        require(self._kind == PRETRAIN or is_target is not None, "sft data needs target flags")
        tokens = np.asarray(ids, dtype=np.int64)
        require(tokens.ndim == 1, "ids must be a flat sequence")
        if tokens.size > 0:
            require(int(tokens.min()) >= 0, f"token id {int(tokens.min())} is negative")
            require(int(tokens.max()) < self._vocab_size, f"token id {int(tokens.max())} is outside the vocabulary")
        if is_target is None:
            if tokens.size == 0:
                self._n_skipped += 1
                return
            tokens = np.append(tokens, self._end_id)
            flags = None
        else:
            require(len(is_target) == len(ids), "need one flag per token")
            flags = np.asarray(is_target, dtype=np.uint8)
            if not flags.any():
                self._n_skipped += 1
                return
        replayed = int(self._replay_tokens.size)
        self._before_document = (self._n_documents, self._n_skipped, self._n_end_tokens, self._n_tokens - replayed)
        self._n_documents += 1
        self._n_end_tokens += int(np.count_nonzero(tokens == self._end_id))
        if replayed:
            tokens, flags = self._drop_replayed(tokens, flags)
        self._write(tokens.astype(TOKEN_DTYPE), flags)

    def _write(self, tokens: NDArray[np.generic], flags: NDArray[np.uint8] | None) -> None:
        position = 0
        # Each pass writes at least one token, so this cannot run past the document's length.
        while position < tokens.size:
            if self._tokens_out is None:
                name = f"shard-{len(self._shards):05d}"
                self._tokens_out = _OpenFile(self._directory / f"{name}.u16")
                if self._kind == SFT:
                    self._flags_out = _OpenFile(self._directory / f"{name}.flags")
            take = min(tokens.size - position, self._shard_tokens - self._open_tokens)
            self._tokens_out.write(tokens[position : position + take].tobytes())
            if flags is not None:
                flags_out = expect(self._flags_out, "sft shard has no flag file")
                flags_out.write(flags[position : position + take].tobytes())
            position += take
            self._open_tokens += take
            self._n_tokens += take
            if self._open_tokens == self._shard_tokens:
                self._seal_shard()
                if self._on_seal is not None:
                    self._on_seal(self._state())

    def _state(self) -> WriterState:
        n_documents, n_skipped, n_end_tokens, tokens_before = self._before_document
        require(self._open_tokens == 0, "a state is only taken right after a shard is sealed")
        return WriterState(
            shards=tuple(self._shards),
            n_documents=n_documents,
            n_skipped=n_skipped,
            n_end_tokens=n_end_tokens,
            partial_tokens=self._n_tokens - tokens_before,
        )

    def restore(self, state: WriterState) -> None:
        """Continue a killed write from ``state``; call it right after entering, before any ``add``.

        Checks every sealed shard against its hash, then deletes ``.tmp`` files and shard files that the
        state does not list. The caller must replay the document that crossed the boundary next.
        """
        require(self._n_tokens == 0 and not self._shards, "restore must come before adding anything")
        names: set[str] = set()
        for index, shard in enumerate(state.shards):
            name = f"shard-{index:05d}"
            if shard.n_tokens != self._shard_tokens:
                raise ShardError(f"{name} holds {shard.n_tokens} tokens but the shard size is {self._shard_tokens}")
            if shard.tokens_file != f"{name}.u16" or (shard.targets_file is not None) != (self._kind == SFT):
                raise ShardError(f"{name} does not belong to a {self._kind} write")
            names.add(shard.tokens_file)
            self._verify(shard.tokens_file, shard.n_tokens, TOKEN_DTYPE, shard.tokens_sha256)
            if shard.targets_file is not None and shard.targets_sha256 is not None:
                names.add(shard.targets_file)
                self._verify(shard.targets_file, shard.n_tokens, FLAG_DTYPE, shard.targets_sha256)
        for path in sorted(self._directory.iterdir()):
            is_shard_file = path.name.startswith("shard-") and path.suffix in (".u16", ".flags")
            if path.name.endswith(".tmp") or (is_shard_file and path.name not in names):
                path.unlink()
        sealed = len(state.shards) * self._shard_tokens
        if not 0 <= state.partial_tokens <= sealed:
            raise ShardError(f"partial_tokens {state.partial_tokens} is outside the {sealed} sealed tokens")
        self._shards = list(state.shards)
        self._n_tokens = sealed
        self._n_documents = state.n_documents
        self._n_skipped = state.n_skipped
        self._n_end_tokens = state.n_end_tokens
        self._replay_tokens, self._replay_flags = self._sealed_tail(state.partial_tokens)

    def _verify(self, name: str, n_items: int, dtype: np.dtype[np.generic], sha256: str) -> None:
        path = self._directory / name
        if not path.is_file():
            raise ShardError(f"sealed shard file {name} is missing")
        if path.stat().st_size != n_items * dtype.itemsize:
            raise ShardError(f"{name} has size {path.stat().st_size}, expected {n_items * dtype.itemsize}")
        if _sha256_file(path) != sha256:
            raise ShardError(f"{name} does not match its SHA-256 in the saved state")

    def _sealed_tail(self, count: int) -> tuple[NDArray[np.uint16], NDArray[np.bool_]]:
        """The last ``count`` sealed tokens and their target flags."""
        tokens: list[NDArray[np.uint16]] = []
        flags: list[NDArray[np.bool_]] = []
        needed = count
        # Bounded by the number of sealed shards; each pass takes from one shard or stops.
        for shard in reversed(self._shards):
            if needed == 0:
                break
            take = min(needed, shard.n_tokens)
            raw = np.fromfile(self._directory / shard.tokens_file, dtype=TOKEN_DTYPE)
            tokens.append(raw[shard.n_tokens - take :].astype(np.uint16))
            if shard.targets_file is None:
                flags.append(np.ones(take, dtype=np.bool_))
            else:
                raw_flags = np.fromfile(self._directory / shard.targets_file, dtype=FLAG_DTYPE)
                flags.append(raw_flags[shard.n_tokens - take :].astype(np.bool_))
            needed -= take
        require(needed == 0, "partial_tokens is larger than the sealed shards")
        return np.concatenate(tokens[::-1]) if tokens else np.empty(0, np.uint16), (
            np.concatenate(flags[::-1]) if flags else np.empty(0, np.bool_)
        )

    def _drop_replayed(
        self, tokens: NDArray[np.int64], flags: NDArray[np.uint8] | None
    ) -> tuple[NDArray[np.int64], NDArray[np.uint8] | None]:
        count = int(self._replay_tokens.size)
        same_tokens = tokens.size >= count and np.array_equal(tokens[:count], self._replay_tokens)
        same_flags = flags is None or (flags.size >= count and np.array_equal(flags[:count] != 0, self._replay_flags))
        if not (same_tokens and same_flags):
            raise ShardError("the source does not repeat the document that crossed the last sealed shard boundary")
        self._replay_tokens = np.empty(0, dtype=np.uint16)
        self._replay_flags = np.empty(0, dtype=np.bool_)
        return tokens[count:], None if flags is None else flags[count:]

    def _seal_shard(self) -> None:
        tokens_out = expect(self._tokens_out, "no open shard to seal")
        flags_out = self._flags_out
        info = ShardInfo(
            tokens_file=tokens_out.final.name,
            n_tokens=self._open_tokens,
            tokens_sha256=tokens_out.seal(),
            targets_file=None if flags_out is None else flags_out.final.name,
            targets_sha256=None if flags_out is None else flags_out.seal(),
        )
        self._shards.append(info)
        self._tokens_out = None
        self._flags_out = None
        self._open_tokens = 0


class TokenStore:
    """Reads a finished shard directory through memory maps; shards are never copied into memory."""

    def __init__(self, directory: Path, verify_hashes: bool) -> None:
        manifest_path = directory / MANIFEST_NAME
        if not manifest_path.is_file():
            raise ShardError(f"{directory} has no {MANIFEST_NAME}: the write did not finish")
        self.manifest = Manifest.from_json(manifest_path.read_text(encoding="utf-8"))
        total = sum(s.n_tokens for s in self.manifest.shards)
        if total != self.manifest.n_tokens:
            raise ShardError(f"manifest n_tokens is {self.manifest.n_tokens} but its shards hold {total}")
        self._directory = directory
        # Shards are mapped on first use: mapping costs a system call and most runs touch every shard anyway,
        # but a tool that reads one window should not map all of them.
        self._maps: dict[str, np.memmap[tuple[int], np.dtype[np.generic]]] = {}
        for shard in self.manifest.shards:
            self._check(directory / shard.tokens_file, shard.tokens_sha256, shard.n_tokens, TOKEN_DTYPE, verify_hashes)
            if shard.targets_file is not None and shard.targets_sha256 is not None:
                self._check(
                    directory / shard.targets_file, shard.targets_sha256, shard.n_tokens, FLAG_DTYPE, verify_hashes
                )
        self._starts = np.concatenate(([0], np.cumsum([s.n_tokens for s in self.manifest.shards]))).astype(np.int64)

    @staticmethod
    def _check(path: Path, sha256: str, n_items: int, dtype: np.dtype[np.generic], verify_hashes: bool) -> None:
        if not path.is_file():
            raise ShardError(f"shard file {path.name} is missing")
        expected_size = n_items * dtype.itemsize
        if path.stat().st_size != expected_size:
            raise ShardError(f"{path.name} has size {path.stat().st_size}, expected {expected_size}")
        if verify_hashes and _sha256_file(path) != sha256:
            raise ShardError(f"{path.name} does not match its SHA-256 in the manifest")

    def _map(self, name: str, dtype: np.dtype[np.generic], n_items: int) -> np.memmap[tuple[int], np.dtype[np.generic]]:
        if name not in self._maps:
            self._maps[name] = np.memmap(self._directory / name, dtype=dtype, mode="r", shape=(n_items,))
        return self._maps[name]

    def window(self, index: int, length: int) -> tuple[NDArray[np.uint16], NDArray[np.bool_]]:
        """Return ``length + 1`` tokens starting at ``index * length``, with their target flags.

        The extra token is the next window's first, so inputs and labels both come from one read.
        """
        require(length >= 1, f"window length must be at least 1, got {length}")
        start = index * length
        require(
            index >= 0 and start + length + 1 <= self.manifest.n_tokens,
            f"window {index} of length {length} is out of range",
        )
        stop = start + length + 1
        first = int(np.searchsorted(self._starts, start, side="right")) - 1
        tokens: list[NDArray[np.uint16]] = []
        flags: list[NDArray[np.bool_]] = []
        shard = first
        position = start
        # Bounded by the number of shards; each pass consumes the rest of one shard or the window.
        for shard in range(first, len(self.manifest.shards)):
            if position >= stop:
                break
            base = int(self._starts[shard])
            end = min(stop, int(self._starts[shard + 1]))
            info = self.manifest.shards[shard]
            token_map = self._map(info.tokens_file, TOKEN_DTYPE, info.n_tokens)
            tokens.append(np.asarray(token_map[position - base : end - base], dtype=np.uint16))
            if info.targets_file is None:
                flags.append(np.ones(end - position, dtype=np.bool_))
            else:
                flag_map = self._map(info.targets_file, FLAG_DTYPE, info.n_tokens)
                flags.append(np.asarray(flag_map[position - base : end - base], dtype=np.bool_))
            position = end
        require(position == stop, "window was not filled")
        window_tokens = np.concatenate(tokens)
        largest = int(window_tokens.max())
        if largest >= self.manifest.vocab_size:
            raise ShardError(
                f"window {index} holds token id {largest}, outside the vocabulary of {self.manifest.vocab_size}"
            )
        return window_tokens, np.concatenate(flags)
