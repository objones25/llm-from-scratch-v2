import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, models, pre_tokenizers

from packedlm.checks import CheckFailed
from packedlm.config import ModelConfig
from packedlm.convert import export_weights
from packedlm.evaluate import (
    EvaluationError,
    Item,
    answer_prompts,
    arc_item,
    benchmark_summary,
    bootstrap_interval,
    chance_level,
    correct_flags,
    evaluate_weights,
    git_state,
    hellaswag_item,
    includes_chance,
    load_prompts,
    main,
    old_protocol_loss,
    packed_loss,
    piqa_item,
    read_items,
    score_choices,
)
from packedlm.model import Transformer
from packedlm.shards import PRETRAIN, SFT, ShardWriter, TokenStore

CONFIG = ModelConfig(vocab_size=32, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=24, rope_theta=10000.0)
END = 31
CPU = torch.device("cpu")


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


# --- score_choices -------------------------------------------------------------------------------------------

SAME = math.log(1 + 3 / math.e)  # _hand_model: loss of predicting the token it just saw
OTHER = math.log(math.e + 3)  # ... and of any other token


def test_score_choices_divides_by_answer_length():
    # [0, 0, 0] has the lower total log-likelihood (-3 * SAME < -OTHER) but the higher mean per token.
    assert score_choices(_hand_model(), [0], [[1], [0, 0, 0]]) == 1


def test_score_choices_picks_the_most_likely_answer():
    assert score_choices(_hand_model(), [0], [[1], [0]]) == 1
    assert score_choices(_hand_model(), [0], [[0], [1]]) == 0


def test_score_choices_returns_the_first_of_equal_scores():
    assert score_choices(_hand_model(), [0], [[0], [0]]) == 0


def _mean_log_likelihood(model: Transformer, context: list[int], choice: list[int]) -> float:
    """One unpadded forward pass per choice: the oracle for the batched, padded scoring."""
    with torch.no_grad():
        log_probs = model.logits(model(torch.tensor([context + choice]))).log_softmax(-1)[0]
    picked = [float(log_probs[len(context) - 1 + i, token]) for i, token in enumerate(choice)]
    return sum(picked) / len(choice)


@pytest.mark.parametrize("seed", range(8))
def test_score_choices_does_not_depend_on_padding_in_the_batch(seed):
    torch.manual_seed(seed)
    model = Transformer(CONFIG)
    rng = np.random.default_rng(seed)
    context = [int(t) for t in rng.integers(0, 30, size=int(rng.integers(1, 6)))]
    choices = [[int(t) for t in rng.integers(0, 30, size=n)] for n in (1, 5, 2, 3)]
    expected = [_mean_log_likelihood(model, context, choice) for choice in choices]

    assert score_choices(model, context, choices) == expected.index(max(expected))


def test_score_choices_takes_exactly_the_trained_length_and_refuses_more():
    model = _hand_model()

    assert score_choices(model, [0] * 2047, [[0], [1]]) == 0
    with pytest.raises(ValueError, match="2049 positions"):
        score_choices(model, [0] * 2048, [[0], [1]])


def test_score_choices_refuses_an_empty_choice_and_a_single_choice():
    with pytest.raises(CheckFailed, match="empty"):
        score_choices(_hand_model(), [0], [[0], []])
    with pytest.raises(CheckFailed, match="two"):
        score_choices(_hand_model(), [0], [[0]])


def test_score_choices_restores_the_training_flag():
    model = _hand_model()
    model.train()

    score_choices(model, [0], [[0], [1]])

    assert model.training


# --- bootstrap_interval --------------------------------------------------------------------------------------


def test_bootstrap_interval_of_all_correct_is_one_to_one():
    assert bootstrap_interval(np.ones(50, dtype=np.bool_), seed=0) == pytest.approx((1.0, 1.0))


def test_bootstrap_interval_of_a_single_item_is_that_item():
    assert bootstrap_interval(np.array([True]), seed=0) == pytest.approx((1.0, 1.0))


def test_bootstrap_interval_of_none_correct_is_zero_to_zero():
    assert bootstrap_interval(np.zeros(50, dtype=np.bool_), seed=0) == pytest.approx((0.0, 0.0))


def test_bootstrap_interval_of_half_right_matches_the_normal_approximation():
    correct = np.arange(100) % 2 == 0  # p = 0.5, n = 100: sd of the mean is 0.05, so 0.5 -/+ 1.96 * 0.05

    low, high = bootstrap_interval(correct, seed=3)

    assert low == pytest.approx(0.402, abs=0.006)
    assert high == pytest.approx(0.598, abs=0.006)


def test_bootstrap_interval_is_repeatable_per_seed_and_differs_between_seeds():
    correct = np.arange(60) % 3 == 0

    first = bootstrap_interval(correct, seed=1, n_resamples=200)

    assert bootstrap_interval(correct, seed=1, n_resamples=200) == first
    assert bootstrap_interval(correct, seed=2, n_resamples=200) != first


def test_bootstrap_interval_uses_the_number_of_resamples_it_is_given():
    correct = np.arange(60) % 3 == 0

    assert (
        bootstrap_interval(correct, seed=1, n_resamples=1)[0] == bootstrap_interval(correct, seed=1, n_resamples=1)[1]
    )
    assert (
        bootstrap_interval(correct, seed=1, n_resamples=2)[0] != bootstrap_interval(correct, seed=1, n_resamples=2)[1]
    )


def test_bootstrap_interval_default_is_ten_thousand_resamples():
    correct = np.arange(3000) % 3 == 0  # many items, so the interval is fine-grained enough to show the count

    assert bootstrap_interval(correct, seed=4) == bootstrap_interval(correct, seed=4, n_resamples=10_000)
    assert bootstrap_interval(correct, seed=4) != bootstrap_interval(correct, seed=4, n_resamples=1_000)


def test_bootstrap_interval_refuses_empty_and_non_boolean_input():
    with pytest.raises(CheckFailed, match="empty"):
        bootstrap_interval(np.zeros(0, dtype=np.bool_), seed=0)
    with pytest.raises(CheckFailed, match="bool"):
        bootstrap_interval(np.ones(5), seed=0)
    with pytest.raises(CheckFailed, match="n_resamples"):
        bootstrap_interval(np.ones(5, dtype=np.bool_), seed=0, n_resamples=0)


@pytest.mark.parametrize(
    ("interval", "chance", "expected"),
    [
        ((0.2, 0.3), 0.25, True),
        ((0.25, 0.4), 0.25, True),
        ((0.1, 0.25), 0.25, True),
        ((0.26, 0.4), 0.25, False),
        ((0.1, 0.24), 0.25, False),
    ],
)
def test_includes_chance_is_true_when_the_interval_touches_chance(interval, chance, expected):
    assert includes_chance(interval, chance) is expected


# --- benchmark items -----------------------------------------------------------------------------------------


def test_hellaswag_item_joins_the_activity_and_context_and_cleans_the_endings():
    row = {
        "activity_label": "Roof shingle removal",
        "ctx_a": "A man is sitting on a roof.",
        "ctx_b": "he",
        "endings": [
            "is using wrap to wrap a pair of skis.",
            "is ripping  level tiles [header] off.",
            "x",
            "starts pulling up roofing on a roof.",
        ],
        "label": "3",
    }

    item = hellaswag_item(row)

    assert item == Item(
        "Roof shingle removal: A man is sitting on a roof. He",
        (
            " is using wrap to wrap a pair of skis.",
            " is ripping level tiles off.",
            " x",
            " starts pulling up roofing on a roof.",
        ),
        3,
    )


def test_arc_item_uses_the_position_of_the_answer_key_even_when_labels_are_numbers():
    row = {
        "question": "Which is cold?",
        "choices": {"text": ["fire", "ice", "sun"], "label": ["1", "2", "3"]},
        "answerKey": "2",
    }

    assert arc_item(row) == Item("Question: Which is cold?\nAnswer:", (" fire", " ice", " sun"), 1)


def test_arc_item_rejects_an_answer_key_that_is_not_a_label():
    row = {"question": "q", "choices": {"text": ["a", "b"], "label": ["A", "B"]}, "answerKey": "C"}

    with pytest.raises(ValueError, match="answer key"):
        arc_item(row)


def test_piqa_item_keeps_the_solutions_as_written_after_the_separating_space():
    row = {
        "goal": "dresser",
        "sol1": "replace drawer with bobby pin ",
        "sol2": "finish, woodgrain with  bobby pin ",
        "label": 1,
    }

    assert piqa_item(row) == Item(
        "Question: dresser\nAnswer:", (" replace drawer with bobby pin ", " finish, woodgrain with  bobby pin "), 1
    )


def test_piqa_item_does_not_strip_a_leading_space_either():
    row = {"goal": "g", "sol1": " lead", "sol2": "trail ", "label": 0}

    assert piqa_item(row).choices == ("  lead", " trail ")


def test_hellaswag_title_markers_become_sentence_breaks_and_brackets_are_dropped():
    row = {
        "activity_label": "Sports",
        "ctx_a": "A man plays. [title] Then",
        "ctx_b": "he [header] runs",
        "endings": ["x [title] y", "[step] z", "p", "q"],
        "label": "0",
    }

    item = hellaswag_item(row)

    assert item.context == "Sports: A man plays.. Then He runs"
    assert item.choices == (" x. y", "  z", " p", " q")


@pytest.mark.parametrize(
    ("choices", "answer"),
    [(("a",), 0), (("a", "b"), 2), (("a", "b"), -1), (("a", ""), 0)],
)
def test_item_rejects_a_single_choice_an_answer_out_of_range_and_an_empty_choice(choices, answer):
    with pytest.raises(ValueError, match="item"):
        Item("context", choices, answer)


def test_chance_level_is_the_mean_of_one_over_the_number_of_choices():
    items = [Item("c", ("a", "b"), 0), Item("c", ("a", "b", "c", "d"), 1)]

    assert chance_level(items) == pytest.approx((0.5 + 0.25) / 2)


def test_read_items_maps_every_row_of_a_parquet_file(tmp_path):
    path = tmp_path / "piqa.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"goal": "g1", "sol1": "a", "sol2": "b", "label": 0},
                {"goal": "g2", "sol1": "c", "sol2": "d", "label": 1},
            ]
        ),
        path,
    )

    items = read_items(path, piqa_item)

    assert [i.answer for i in items] == [0, 1]
    assert items[1].context == "Question: g2\nAnswer:"


def test_read_items_refuses_an_empty_file(tmp_path):
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"goal": pa.array([], pa.string())}), path)

    with pytest.raises(ValueError, match="no rows"):
        read_items(path, piqa_item)


def test_benchmark_summary_labels_a_perfect_score_as_clear_of_chance():
    summary = benchmark_summary(np.ones(40, dtype=np.bool_), 0.5, n_resamples=100)

    assert summary["interval"] == pytest.approx([1.0, 1.0])
    assert summary["score"] == pytest.approx(1.0)
    assert (summary["chance"], summary["includes_chance"], summary["n"]) == pytest.approx((0.5, False, 40))


def test_benchmark_summary_labels_a_coin_flip_score_as_including_chance():
    summary = benchmark_summary(np.arange(40) % 2 == 0, 0.5, n_resamples=100)

    assert summary["score"] == pytest.approx(0.5)
    assert summary["includes_chance"] is True


def test_benchmark_summary_labels_a_score_below_chance_as_clear_of_chance():
    summary = benchmark_summary(np.zeros(40, dtype=np.bool_), 0.5, n_resamples=100)

    assert summary["score"] == pytest.approx(0.0)
    assert summary["includes_chance"] is False


# --- scoring items and answering prompts -------------------------------------------------------------------

WORDS = ["[UNK]", "[PAD]", *"abcdefghijklmnopqrstuvwxyz"[:20]]


def _tiny_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))  # noqa: S106 -- a tokenizer token, not a password
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer


def _encode(text: str) -> list[int]:
    return _tiny_tokenizer().encode(text).ids


def test_correct_flags_marks_each_item_by_whether_the_chosen_answer_is_the_labelled_one():
    model = _hand_model()
    wrong = Item("a", (" a", " b"), 1)  # token 0 follows 0 most easily, so choice 0 wins
    right = Item("a", (" a", " b"), 0)

    flags = correct_flags(model, [right, wrong, right], lambda text: [WORDS.index(w) % 3 for w in text.split()])

    assert flags.tolist() == [True, False, True]
    assert flags.dtype == np.bool_


def test_correct_flags_refuses_a_tokenizer_whose_separate_encoding_differs_from_the_joint_one():
    merges_at_the_boundary = lambda text: [len(text)]  # noqa: E731 -- one token per string, so pieces never add up

    with pytest.raises(EvaluationError, match="separately"):
        correct_flags(_hand_model(), [Item("a", (" a", " b"), 0)], merges_at_the_boundary)


def test_answer_prompts_wraps_each_prompt_in_the_chat_format_and_stops_at_the_end_token():
    model = _model()
    seen: list[str] = []

    def encode(text: str) -> list[int]:
        seen.append(text)
        return [2, 3]

    answers = answer_prompts(
        model, ["first", "second"], encode, lambda ids: "-".join(map(str, ids)), end_id=END, max_new_tokens=4
    )

    assert seen == ["<|user|>\nfirst\n<|assistant|>\n", "<|user|>\nsecond\n<|assistant|>\n"]
    assert [a["prompt"] for a in answers] == ["first", "second"]
    assert answers[0]["answer"] == answers[1]["answer"]  # the same ids go in, so the same greedy ids come out
    assert len(answers[0]["answer"].split("-")) <= 4


def test_load_prompts_requires_the_expected_count_of_distinct_non_empty_prompts(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(["one", "two", "three"]))

    assert load_prompts(path, count=3) == ["one", "two", "three"]
    with pytest.raises(ValueError, match="expected 4 prompts"):
        load_prompts(path, count=4)
    path.write_text(json.dumps(["one", "one"]))
    with pytest.raises(ValueError, match="repeat"):
        load_prompts(path, count=2)
    path.write_text(json.dumps(["one", " "]))
    with pytest.raises(ValueError, match="empty"):
        load_prompts(path, count=2)


# --- git and the result file ------------------------------------------------------------------------------

GIT = shutil.which("git") or "git"


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run([GIT, "-C", str(repo), *args], check=True, capture_output=True, text=True)  # noqa: S603 -- fixed argv, tmp repo
    return done.stdout.strip()


def _repo(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-q")
    (path / "tracked.txt").write_text("one")
    _git(path, "add", "tracked.txt")
    _git(path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "first")
    return path


def test_git_state_names_the_head_commit_of_a_clean_tree(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "artifacts").mkdir()
    (repo / "artifacts" / "prompts.json").write_text(
        "[]"
    )  # the prompts file lives untracked, so it must not count as dirty

    state = git_state(repo, allow_dirty=False)

    assert (state.commit, state.dirty) == (_git(repo, "rev-parse", "HEAD"), False)


def test_git_state_refuses_a_dirty_tree_unless_allowed(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "tracked.txt").write_text("two")

    with pytest.raises(EvaluationError, match="uncommitted changes"):
        git_state(repo, allow_dirty=False)
    assert git_state(repo, allow_dirty=True).dirty is True


def test_git_state_counts_an_untracked_file_outside_artifacts_as_dirty(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "new_module.py").write_text("x = 1")

    with pytest.raises(EvaluationError, match="uncommitted changes"):
        git_state(repo, allow_dirty=False)


def test_git_state_refuses_a_folder_that_is_not_a_repository(tmp_path):
    with pytest.raises(EvaluationError, match="git"):
        git_state(tmp_path, allow_dirty=False)


def _weights(directory: Path) -> Path:
    tokenizer_path = directory / "tok.json"
    _tiny_tokenizer().save(str(tokenizer_path))
    export_weights(_model(), tokenizer_path, directory / "weights")
    return directory / "weights"


def _items() -> list[Item]:
    return [Item("a b", (" c", " d"), 0), Item("e f", (" g", " h"), 1), Item("i j", (" k", " l", " m"), 2)]


def test_result_file_names_its_weights_and_commit(tmp_path):
    repo = _repo(tmp_path / "repo")
    weights = _weights(tmp_path)
    out = tmp_path / "results.json"

    evaluate_weights(
        weights,
        out,
        repo=repo,
        kind="chat",
        validation=None,
        benchmarks={"piqa": _items()},
        prompts=["a b", "c d"],
        allow_dirty=False,
        device=CPU,
        max_new_tokens=3,
        n_resamples=50,
    )

    result = json.loads(out.read_text())
    assert result["weights_sha256"] == hashlib.sha256((weights / "model.safetensors").read_bytes()).hexdigest()
    assert result["git_commit"] == _git(repo, "rev-parse", "HEAD")
    assert result["git_dirty"] is False
    assert result["datasets"]["piqa"]["repo"] == "lighteval/piqa"
    assert len(result["datasets"]["piqa"]["revision"]) == 40
    piqa = result["benchmarks"]["piqa"]
    assert piqa["n"] == 3
    assert piqa["chance"] == pytest.approx((0.5 + 0.5 + 1 / 3) / 3)
    assert 0.0 <= piqa["interval"][0] <= piqa["score"] <= piqa["interval"][1] <= 1.0
    assert piqa["includes_chance"] is includes_chance(tuple(piqa["interval"]), piqa["chance"])
    assert result["scoring"] == "argmax of mean log-likelihood per answer token (not lm-eval acc or acc_norm)"
    assert result["compute"] == {"dtype": "float32", "device": "cpu", "autocast": "none"}
    assert [a["prompt"] for a in result["answers"]] == ["a b", "c d"]
    assert list(out.parent.glob("*.tmp")) == []


def test_evaluate_weights_refuses_a_dirty_tree_before_writing_anything(tmp_path):
    repo = _repo(tmp_path / "repo")
    (repo / "tracked.txt").write_text("changed")
    out = tmp_path / "results.json"

    with pytest.raises(EvaluationError, match="uncommitted changes"):
        evaluate_weights(
            _weights(tmp_path),
            out,
            repo=repo,
            kind="chat",
            validation=None,
            benchmarks={},
            prompts=["a b"],
            allow_dirty=False,
            device=CPU,
            max_new_tokens=2,
        )

    assert not out.exists()


def test_evaluate_weights_reports_both_validation_losses_for_a_base_model(tmp_path):
    repo = _repo(tmp_path / "repo")
    validation = tmp_path / "validation"
    documents = _documents(34, 6)
    _store(validation / "packed", documents)
    _save_unpacked(validation / "unpacked.npz", documents)
    out = tmp_path / "results.json"

    evaluate_weights(
        _weights(tmp_path),
        out,
        repo=repo,
        kind="base",
        validation=validation,
        benchmarks={},
        prompts=[],
        allow_dirty=False,
        device=CPU,
        seq_len=8,
        rows_per_batch=2,
    )

    losses = json.loads(out.read_text())["losses"]
    assert losses["old_protocol_loss"]["value"] == pytest.approx(
        old_protocol_loss(_model(), validation / "unpacked.npz", end_id=1), rel=1e-5
    )
    assert losses["packed_loss"]["value"] == pytest.approx(
        packed_loss(_model(), TokenStore(validation / "packed", verify_hashes=True), seq_len=8, rows_per_batch=2),
        rel=1e-5,
    )
    assert set(losses) == {"old_protocol_loss", "packed_loss"}
    assert {k: (v["dtype"], v["device"], v["autocast"]) for k, v in losses.items()} == {
        "old_protocol_loss": ("float32", "cpu", "none"),
        "packed_loss": ("float32", "cpu", "none"),
    }


def test_evaluate_weights_reports_the_smoltalk_loss_for_a_chat_model(tmp_path):
    repo = _repo(tmp_path / "repo")
    validation = tmp_path / "validation"
    documents = _documents(6, 9)
    flags = [[False, *([True] * 8)] for _ in documents]
    _store(validation / "sft", documents, flags)
    out = tmp_path / "results.json"

    evaluate_weights(
        _weights(tmp_path),
        out,
        repo=repo,
        kind="chat",
        validation=validation,
        benchmarks={},
        prompts=[],
        allow_dirty=False,
        device=CPU,
        seq_len=8,
        rows_per_batch=2,
    )

    losses = json.loads(out.read_text())["losses"]
    expected = packed_loss(_model(), TokenStore(validation / "sft", verify_hashes=True), seq_len=8, rows_per_batch=2)
    assert set(losses) == {"smoltalk_loss"}
    assert losses["smoltalk_loss"]["value"] == pytest.approx(expected, rel=1e-5)
    assert (losses["smoltalk_loss"]["dtype"], losses["smoltalk_loss"]["device"]) == ("float32", "cpu")


# --- command line ------------------------------------------------------------------------------------------


def test_main_scores_a_base_model_without_prompts_or_downloads(tmp_path):
    validation = tmp_path / "validation"
    documents = _documents(400, 6)  # 2,800 tokens: one complete 2,048-token window
    _store(validation / "packed", documents)
    _save_unpacked(validation / "unpacked.npz", documents)
    out = tmp_path / "results.json"

    code = main(
        [
            "--weights",
            str(_weights(tmp_path)),
            "--out",
            str(out),
            "--kind",
            "base",
            "--validation",
            str(validation),
            "--allow-dirty",
            "--device",
            "cpu",
        ]
    )

    result = json.loads(out.read_text())
    assert code == 0
    assert (result["kind"], result["benchmarks"], result["answers"]) == ("base", {}, [])
    assert set(result["losses"]) == {"old_protocol_loss", "packed_loss"}


def _old_protocol_argv(tmp_path: Path, validation: Path, out: Path, *extra: str) -> list[str]:
    return [
        "--weights",
        str(_weights(tmp_path)),
        "--out",
        str(out),
        "--kind",
        "base",
        "--validation",
        str(validation),
        "--allow-dirty",
        "--device",
        "cpu",
        "--old-protocol",
        *extra,
    ]


def _unpacked_only(tmp_path: Path) -> Path:
    validation = tmp_path / "validation"
    validation.mkdir()
    _save_unpacked(validation / "unpacked.npz", _documents(10, 6))
    return validation


def test_old_protocol_mode_scores_only_the_old_protocol_loss_and_records_how(tmp_path):
    validation = _unpacked_only(tmp_path)  # no packed store: the mode must not need one
    out = tmp_path / "results.json"

    code = main(_old_protocol_argv(tmp_path, validation, out, "--batch-size", "2", "--dtype", "fp32"))

    result = json.loads(out.read_text())
    expected = old_protocol_loss(_model(), validation / "unpacked.npz", end_id=1, batch_size=2)
    entry = result["losses"]["old_protocol_loss"]
    assert code == 0
    assert set(result["losses"]) == {"old_protocol_loss"}
    assert entry["value"] == pytest.approx(expected, rel=1e-5)
    assert (entry["dtype"], entry["device"], entry["batch_size"]) == ("float32", "cpu", 2)
    assert (result["benchmarks"], result["answers"]) == ({}, [])


def test_old_protocol_mode_defaults_to_the_old_runs_batch_of_32(tmp_path):
    validation = tmp_path / "validation"
    validation.mkdir()
    _save_unpacked(validation / "unpacked.npz", _documents(32, 6))
    out = tmp_path / "results.json"

    main(_old_protocol_argv(tmp_path, validation, out))

    assert json.loads(out.read_text())["losses"]["old_protocol_loss"]["batch_size"] == 32


def test_old_protocol_mode_refuses_bf16_on_cpu(tmp_path):
    validation = _unpacked_only(tmp_path)
    out = tmp_path / "results.json"

    with pytest.raises(SystemExit, match="bf16"):
        main(_old_protocol_argv(tmp_path, validation, out, "--batch-size", "2", "--dtype", "bf16"))
    assert not out.exists()


def test_old_protocol_mode_refuses_a_chat_model_and_prompts(tmp_path):
    validation = _unpacked_only(tmp_path)

    with pytest.raises(SystemExit, match="base"):
        main(
            [
                *_old_protocol_argv(tmp_path, validation, tmp_path / "r.json", "--batch-size", "2")[:4],
                "--kind",
                "chat",
                "--validation",
                str(validation),
                "--old-protocol",
                "--prompts",
                str(tmp_path / "p.json"),
            ]
        )


def test_batch_size_and_dtype_need_the_old_protocol_flag(tmp_path):
    validation = _unpacked_only(tmp_path)
    argv = _old_protocol_argv(tmp_path, validation, tmp_path / "r.json", "--batch-size", "2")
    argv.remove("--old-protocol")

    with pytest.raises(SystemExit, match="--old-protocol"):
        main(argv)


def test_main_refuses_a_chat_model_without_prompts(tmp_path):
    with pytest.raises(SystemExit, match="--prompts"):
        main(
            [
                "--weights",
                str(tmp_path),
                "--out",
                str(tmp_path / "r.json"),
                "--kind",
                "chat",
                "--validation",
                str(tmp_path),
            ]
        )


def _hand_weights(directory: Path) -> Path:
    """Weights whose logits favour repeating the context token, with a tokenizer that maps a, b to ids 2, 3."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "[PAD]": 1, "a": 2, "b": 3}, unk_token="[UNK]"))  # noqa: S106 -- a tokenizer token
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_path = directory / "hand_tok.json"
    tokenizer.save(str(tokenizer_path))
    export_weights(_hand_model(), tokenizer_path, directory / "hand_weights")
    return directory / "hand_weights"


def _chance_labels(tmp_path: Path, answers: list[int]) -> dict[str, object]:
    items = [Item("a", (" a", " b"), answer) for answer in answers]  # the model always prefers " a": answer 0 is right
    out = tmp_path / "results.json"
    evaluate_weights(
        _hand_weights(tmp_path),
        out,
        repo=_repo(tmp_path / "repo"),
        kind="chat",
        validation=None,
        benchmarks={"piqa": items},
        prompts=[],
        allow_dirty=False,
        device=CPU,
        n_resamples=200,
    )
    return json.loads(out.read_text())["benchmarks"]["piqa"]


def test_a_benchmark_the_model_always_gets_right_is_written_as_clear_of_chance(tmp_path):
    piqa = _chance_labels(tmp_path, [0] * 30)

    assert (piqa["score"], piqa["chance"]) == pytest.approx((1.0, 0.5))
    assert piqa["includes_chance"] is False


def test_a_benchmark_the_model_gets_half_right_is_written_as_including_chance(tmp_path):
    piqa = _chance_labels(tmp_path, [0] * 20 + [1] * 20)

    assert (piqa["score"], piqa["chance"]) == pytest.approx((0.5, 0.5))
    assert piqa["includes_chance"] is True


def test_main_refuses_prompts_for_a_base_model(tmp_path):
    with pytest.raises(SystemExit, match="--prompts"):
        main(
            [
                "--weights",
                str(tmp_path),
                "--out",
                str(tmp_path / "r.json"),
                "--kind",
                "base",
                "--validation",
                str(tmp_path),
                "--prompts",
                "p.json",
            ]
        )
