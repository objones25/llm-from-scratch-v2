import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from packedlm.batches import IGNORE_INDEX, BatchPlan
from packedlm.shards import PRETRAIN, SFT, ShardWriter, TokenStore

VOCAB = 4096
END = 1


@pytest.fixture(autouse=True, scope="module")
def _no_fsync() -> Iterator[None]:
    # fsync after every sealed shard dominates run time and checks nothing these tests are about.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("packedlm.shards.os.fsync", lambda _fd: None)
        yield


def _store(directory: Path, n_ids: int, kind: str = PRETRAIN, flags: list[bool] | None = None) -> TokenStore:
    """A store whose tokens count up from 2, so a token's value says where it sits in the stream.

    Pretraining data gets an end token after the ``n_ids`` ids; SFT data does not.
    """
    ids = list(range(2, n_ids + 2))
    with ShardWriter(
        directory,
        kind=kind,
        vocab_size=VOCAB,
        end_id=END,
        source_revision="rev",
        tokenizer_sha256="tok",
        shard_tokens=max(1, n_ids // 3 + 1),
    ) as writer:
        writer.add(ids, flags)
    return TokenStore(directory, verify_hashes=False)


@contextmanager
def _tmp_dir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory() as name:
        yield Path(name) / "store"


# Each example writes real shard files, so the example count keeps a test well under 2 s.
shapes = st.tuples(st.integers(2, 6), st.integers(1, 4), st.integers(0, 50))  # seq_len, rows, extra windows


def _n_ids(seq_len: int, rows: int, extra: int) -> int:
    # n_tokens = n_ids + 1, so there are (rows + extra) windows and the token after the last one is an id.
    return (rows + extra) * seq_len + 1


@settings(max_examples=40)
@given(shape=shapes, seed=st.integers(0, 2**32 - 1))
def test_no_window_repeats_within_a_pass(shape: tuple[int, int, int], seed: int):
    seq_len, rows, _ = shape
    with _tmp_dir() as directory:
        plan = BatchPlan(_store(directory, _n_ids(*shape)), seq_len, rows, seed)

        windows = [
            int(ids[row, 0]) - 2
            for step in range(plan.steps_per_pass)
            for ids, _ in [plan.step(step)]
            for row in range(rows)
        ]

    assert len(windows) == plan.steps_per_pass * rows
    assert len(set(windows)) == len(windows)
    assert all(w % seq_len == 0 and 0 <= w // seq_len < plan.n_windows for w in windows)


@settings(max_examples=40)
@given(shape=shapes, seed=st.integers(0, 2**32 - 1), step_pick=st.integers(0, 1000))
def test_same_step_gives_same_batch_from_a_new_object(shape: tuple[int, int, int], seed: int, step_pick: int):
    seq_len, rows, _ = shape
    with _tmp_dir() as directory:
        store = _store(directory, _n_ids(*shape))
        first = BatchPlan(store, seq_len, rows, seed)
        second = BatchPlan(TokenStore(directory, verify_hashes=False), seq_len, rows, seed)
        step = step_pick % first.steps_per_pass

        a_ids, a_targets = first.step(step)
        b_ids, b_targets = second.step(step)

    assert torch.equal(a_ids, b_ids)
    assert torch.equal(a_targets, b_targets)


@settings(max_examples=40)
@given(shape=shapes, seed=st.integers(0, 2**32 - 1), step_pick=st.integers(0, 1000))
def test_targets_are_inputs_shifted_by_one(shape: tuple[int, int, int], seed: int, step_pick: int):
    seq_len, rows, _ = shape
    with _tmp_dir() as directory:
        plan = BatchPlan(_store(directory, _n_ids(*shape)), seq_len, rows, seed)

        ids, targets = plan.step(step_pick % plan.steps_per_pass)

    assert torch.equal(targets[:, :-1], ids[:, 1:])
    # The last target of a row is the first token of the stream position right after the row.
    assert torch.equal(targets[:, -1], ids[:, 0] + seq_len)


def test_rejects_step_past_the_end_of_the_pass(tmp_path: Path):
    plan = BatchPlan(_store(tmp_path / "s", 40), seq_len=4, rows_per_step=2, seed=0)

    with pytest.raises(IndexError, match="step 5"):
        plan.step(plan.steps_per_pass)


def test_rejects_a_negative_step(tmp_path: Path):
    plan = BatchPlan(_store(tmp_path / "s", 40), seq_len=4, rows_per_step=2, seed=0)

    with pytest.raises(IndexError, match="step -1"):
        plan.step(-1)


def test_the_last_step_of_the_pass_is_valid(tmp_path: Path):
    plan = BatchPlan(_store(tmp_path / "s", 40), seq_len=4, rows_per_step=2, seed=0)

    ids, _ = plan.step(plan.steps_per_pass - 1)

    assert ids.shape == (2, 4)


def test_counts_follow_the_window_formula(tmp_path: Path):
    # 41 tokens: (41 - 1) // 4 = 10 windows, 10 // 3 = 3 steps; the last window and its 4 tokens are unused.
    plan = BatchPlan(_store(tmp_path / "s", 40), seq_len=4, rows_per_step=3, seed=0)

    assert (plan.n_windows, plan.steps_per_pass) == (10, 3)


def test_a_store_with_exactly_one_step_of_windows_is_accepted(tmp_path: Path):
    plan = BatchPlan(_store(tmp_path / "s", 8), seq_len=4, rows_per_step=2, seed=0)  # 9 tokens, 2 windows

    assert plan.steps_per_pass == 1


def test_rejects_a_store_too_small_for_one_step(tmp_path: Path):
    store = _store(tmp_path / "s", 7)  # 8 tokens, 1 window of 4

    with pytest.raises(ValueError, match="too small"):
        BatchPlan(store, seq_len=4, rows_per_step=2, seed=0)


def test_the_order_is_the_seeded_permutation_of_windows(tmp_path: Path):
    plan = BatchPlan(_store(tmp_path / "s", 40), seq_len=4, rows_per_step=2, seed=7)
    order = np.random.default_rng(7).permutation(10)

    ids, _ = plan.step(1)

    assert [(int(v) - 2) // 4 for v in ids[:, 0]] == order[2:4].tolist()


def test_different_seeds_give_different_orders(tmp_path: Path):
    store = _store(tmp_path / "s", 400)
    a = BatchPlan(store, 4, 2, seed=1).step(0)[0]
    b = BatchPlan(store, 4, 2, seed=2).step(0)[0]

    assert not torch.equal(a, b)


def test_batches_are_int64_with_one_row_per_window(tmp_path: Path):
    plan = BatchPlan(_store(tmp_path / "s", 40), seq_len=4, rows_per_step=3, seed=0)

    ids, targets = plan.step(0)

    assert (ids.dtype, targets.dtype) == (torch.int64, torch.int64)
    assert ids.shape == targets.shape == (3, 4)


def test_positions_that_are_not_targets_are_marked_ignored(tmp_path: Path):
    # One flag per token; token i has the value i + 2. SFT data gets no end token from the writer.
    flags = [i % 3 != 0 for i in range(12)]
    plan = BatchPlan(_store(tmp_path / "s", 12, kind=SFT, flags=flags), seq_len=4, rows_per_step=2, seed=0)

    ids, targets = plan.step(0)

    for row in range(2):
        for position in range(4):
            target_index = int(ids[row, 0]) - 2 + position + 1
            expected = target_index + 2 if flags[target_index] else IGNORE_INDEX
            assert int(targets[row, position]) == expected


def test_plain_pretraining_data_has_no_ignored_targets(tmp_path: Path):
    plan = BatchPlan(_store(tmp_path / "s", 40), seq_len=4, rows_per_step=2, seed=0)

    _, targets = plan.step(0)

    assert not (targets == IGNORE_INDEX).any()


@pytest.mark.parametrize(("seq_len", "rows"), [(0, 1), (1, 0), (-1, 1)])
def test_rejects_nonpositive_sizes(tmp_path: Path, seq_len: int, rows: int):
    with pytest.raises(AssertionError, match="at least 1"):
        BatchPlan(_store(tmp_path / "s", 40), seq_len=seq_len, rows_per_step=rows, seed=0)


def test_accepts_one_row_of_one_position(tmp_path: Path):
    plan = BatchPlan(_store(tmp_path / "s", 5), seq_len=1, rows_per_step=1, seed=0)

    ids, targets = plan.step(0)

    assert ids.shape == targets.shape == (1, 1)
    assert plan.steps_per_pass == plan.n_windows == 5
