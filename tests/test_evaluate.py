import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from packedlm.checks import CheckFailed
from packedlm.config import ModelConfig
from packedlm.evaluate import old_protocol_loss, packed_loss
from packedlm.model import Transformer
from packedlm.shards import PRETRAIN, SFT, ShardWriter, TokenStore

CONFIG = ModelConfig(vocab_size=32, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=24, rope_theta=10000.0)
END = 31


def _model() -> Transformer:
    torch.manual_seed(0)
    return Transformer(CONFIG)


def _store(directory: Path, documents: list[list[int]], flags: list[list[bool]] | None = None) -> TokenStore:
    kind = PRETRAIN if flags is None else SFT
    with ShardWriter(
        directory, kind=kind, vocab_size=32, end_id=END, source_revision="r", tokenizer_sha256="t", shard_tokens=40
    ) as writer:
        for index, document in enumerate(documents):
            writer.add(document, None if flags is None else flags[index])
    return TokenStore(directory, verify_hashes=True)


def _documents(count: int, length: int, seed: int = 1) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    return [[int(t) for t in rng.integers(0, 30, size=length)] for _ in range(count)]


def _reference_sum(model: Transformer, ids: torch.Tensor, targets: torch.Tensor) -> tuple[float, int]:
    with torch.no_grad():
        logits = model.logits(model(ids))
    total = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100, reduction="sum"
    )
    return float(total), int((targets != -100).sum())


# --- packed_loss ---------------------------------------------------------------------------------------------


def test_packed_loss_is_the_summed_loss_over_all_targets_divided_by_their_count(tmp_path):
    model = _model()
    store = _store(tmp_path / "s", _documents(6, 9))  # 6 * (9 + 1 end token) = 60 tokens, windows of 8
    seq_len = 8
    windows = [store.window(i, seq_len)[0].astype(np.int64) for i in range((60 - 1) // seq_len)]
    ids = torch.tensor(np.stack([w[:-1] for w in windows]))
    targets = torch.tensor(np.stack([w[1:] for w in windows]))
    total, count = _reference_sum(model, ids, targets)

    assert packed_loss(model, store, seq_len=seq_len, rows_per_batch=3) == pytest.approx(total / count, rel=1e-5)
    assert count == 7 * seq_len


def test_packed_loss_does_not_depend_on_the_batch_size(tmp_path):
    model = _model()
    store = _store(tmp_path / "s", _documents(6, 9))

    one = packed_loss(model, store, seq_len=8, rows_per_batch=1)
    many = packed_loss(model, store, seq_len=8, rows_per_batch=4)

    assert one == pytest.approx(many, rel=1e-5)


def test_packed_loss_counts_only_flagged_targets(tmp_path):
    model = _model()
    document = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    flags = [False, False, True, True, True, False, True, True, True]
    store = _store(tmp_path / "s", [document], [flags])
    ids = torch.tensor([document[:8]])
    targets = torch.tensor([[t if f else -100 for t, f in zip(document[1:], flags[1:], strict=True)]])
    total, count = _reference_sum(model, ids, targets)

    assert count == 6  # flags[1:] has 8 entries, two of them False
    assert packed_loss(model, store, seq_len=8, rows_per_batch=2) == pytest.approx(total / count, rel=1e-5)


def test_packed_loss_restores_the_training_flag_and_leaves_no_gradients(tmp_path):
    model = _model()
    model.train()
    store = _store(tmp_path / "s", _documents(3, 9))

    packed_loss(model, store, seq_len=8, rows_per_batch=2)

    assert model.training
    assert all(p.grad is None for p in model.parameters())


def test_packed_loss_refuses_a_store_shorter_than_one_window(tmp_path):
    store = _store(tmp_path / "s", [[1, 2]])

    with pytest.raises(ValueError, match="no complete window"):
        packed_loss(_model(), store, seq_len=8, rows_per_batch=2)


# --- old_protocol_loss ---------------------------------------------------------------------------------------


def _save_unpacked(path: Path, documents: list[list[int]]) -> Path:
    offsets = np.concatenate(([0], np.cumsum([len(d) for d in documents]))).astype(np.int64)
    np.savez(
        path,
        ids=np.array([f"doc{i}" for i in range(len(documents))]),
        tokens=np.array([t for d in documents for t in d], dtype=np.uint16),
        offsets=offsets,
    )
    return path


def _old_formula(model: Transformer, documents: list[list[int]], seq_len: int, batch_size: int) -> float:
    """The old run's evaluate(), transcribed: truncate, pad with the end token, drop the last short batch,
    cross entropy of shifted labels with padding ignored, mean per batch, mean of the batch means."""
    losses: list[float] = []
    for start in range(0, len(documents) - batch_size + 1, batch_size):
        rows = [d[:seq_len] + [END] * (seq_len - len(d[:seq_len])) for d in documents[start : start + batch_size]]
        input_ids = torch.tensor(rows)
        labels = input_ids.clone()
        labels[input_ids == END] = -100
        with torch.no_grad():
            logits = model.logits(model(input_ids))
        losses.append(
            float(
                F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100
                )
            )
        )
    return sum(losses) / len(losses)


def test_old_protocol_loss_equals_a_transcription_of_the_old_formula(tmp_path):
    model = _model()
    rng = np.random.default_rng(5)
    documents = [[int(t) for t in rng.integers(0, 30, size=n)] for n in (12, 3, 7, 5, 9, 2, 6, 4, 11)]
    path = _save_unpacked(tmp_path / "unpacked.npz", documents)

    got = old_protocol_loss(model, path, end_id=END, seq_len=8, batch_size=4)

    assert got == pytest.approx(_old_formula(model, documents, 8, 4), rel=1e-5)


def _hand_model() -> Transformer:
    """Blocks are zeroed, so a token's hidden state is 2 * one-hot(token) and its logits are 1.0 on that token.

    With 4 tokens: the next token equals the current one with loss ln(1 + 3/e), any other with ln(e + 3)."""
    config = ModelConfig(vocab_size=4, d_model=4, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=8, rope_theta=10000.0)
    model = Transformer(config)
    with torch.no_grad():
        for parameter in model.blocks.parameters():
            parameter.zero_()
        model.token_emb.weight.copy_(0.5 * torch.eye(4))
    return model


def test_old_protocol_loss_matches_a_hand_computed_case(tmp_path):
    same = math.log(1 + 3 / math.e)
    other = math.log(math.e + 3)
    # batch 1: transitions 0>0 same, 0>1 other | 2>2 same, 2>2 same -> 4 targets
    # batch 2: 1>2 other | 2>2 same -> 2 targets (the batches weigh differently, so mean of means is not pooled)
    # 3rd batch: one document left over, dropped
    documents = [[0, 0, 1], [2, 2, 2], [1, 2], [2, 2], [0, 1]]
    path = _save_unpacked(tmp_path / "unpacked.npz", documents)
    batch_1 = (same + other + same + same) / 4
    batch_2 = (other + same) / 2

    got = old_protocol_loss(_hand_model(), path, end_id=3, seq_len=8, batch_size=2)

    assert got == pytest.approx((batch_1 + batch_2) / 2, rel=1e-5)
    assert got != pytest.approx((4 * same + 2 * other) / 6, rel=1e-3)


def test_old_protocol_loss_cuts_documents_at_seq_len(tmp_path):
    same = math.log(1 + 3 / math.e)
    path = _save_unpacked(tmp_path / "unpacked.npz", [[0, 0, 0, 1, 1, 1]])

    got = old_protocol_loss(_hand_model(), path, end_id=3, seq_len=3, batch_size=1)

    assert got == pytest.approx(same, rel=1e-5)  # only 0>0 and 0>0 remain


def test_old_protocol_loss_ignores_end_tokens_inside_a_document_as_padding(tmp_path):
    # The old collate masked every pad id in the labels, including one that is part of the text.
    same = math.log(1 + 3 / math.e)
    other = math.log(math.e + 3)
    path = _save_unpacked(tmp_path / "unpacked.npz", [[0, 0, 3, 0, 0]])

    got = old_protocol_loss(_hand_model(), path, end_id=3, seq_len=8, batch_size=1)

    # 0>0 scored, 0>3 masked (the label is a pad id), 3>0 scored with the end token as input, 0>0 scored
    assert got == pytest.approx((2 * same + other) / 3, rel=1e-5)


def test_old_protocol_loss_needs_a_full_batch_and_targets_in_every_batch(tmp_path):
    model = _hand_model()
    few = _save_unpacked(tmp_path / "few.npz", [[0, 0]])
    single = _save_unpacked(tmp_path / "single.npz", [[0], [1]])

    with pytest.raises(ValueError, match="has 1 documents: fewer documents than one batch of 2"):
        old_protocol_loss(model, few, end_id=3, seq_len=8, batch_size=2)
    with pytest.raises(ValueError, match="no targets"):
        old_protocol_loss(model, single, end_id=3, seq_len=8, batch_size=2)


def test_old_protocol_loss_rejects_non_positive_sizes(tmp_path):
    path = _save_unpacked(tmp_path / "u.npz", [[0, 0]])

    with pytest.raises(CheckFailed, match="batch_size"):
        old_protocol_loss(_hand_model(), path, end_id=3, seq_len=8, batch_size=0)


def test_old_protocol_defaults_are_the_old_runs_2048_positions_and_32_rows(tmp_path):
    model = _model()
    rng = np.random.default_rng(9)
    lengths = [2100] + [5] * 32  # 33 documents: the 33rd is dropped, the first is cut at 2048
    documents = [[int(t) for t in rng.integers(0, 30, size=n)] for n in lengths]
    path = _save_unpacked(tmp_path / "unpacked.npz", documents)

    got = old_protocol_loss(model, path, end_id=END)

    assert got == pytest.approx(_old_formula(model, documents, 2048, 32), rel=1e-5)


def test_old_protocol_loss_scores_the_one_target_of_a_row_cut_to_two_tokens(tmp_path):
    same = math.log(1 + 3 / math.e)
    path = _save_unpacked(tmp_path / "unpacked.npz", [[0, 0, 1, 1]])

    got = old_protocol_loss(_hand_model(), path, end_id=3, seq_len=2, batch_size=1)

    assert got == pytest.approx(same, rel=1e-5)


def test_old_protocol_loss_refuses_a_seq_len_with_no_target(tmp_path):
    path = _save_unpacked(tmp_path / "u.npz", [[0, 0]])

    with pytest.raises(CheckFailed, match="seq_len"):
        old_protocol_loss(_hand_model(), path, end_id=3, seq_len=1, batch_size=1)
