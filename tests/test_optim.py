import copy
import dataclasses
import math
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from packedlm.checks import CheckFailed
from packedlm.config import ModelConfig
from packedlm.model import Transformer
from packedlm.optim import (
    PRETRAIN_CONFIG,
    StepResult,
    TrainConfig,
    learning_rate,
    make_optimizer,
    sft_config,
    summed_loss,
    training_step,
)

SMALL = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, rope_theta=10000.0)
SEQ = 8
ROWS = 8
IGNORE = -100

STEP_CFG = TrainConfig(
    stage="pretrain",
    steps=20,
    micro_batches=4,
    rows_per_micro_batch=2,
    seq_len=SEQ,
    lr_max=1e-2,
    lr_min=1e-3,
    warmup_steps=5,
    weight_decay=0.1,
    beta1=0.9,
    beta2=0.95,
    grad_clip_norm=1.0,
    seed=0,
)


def make_model(seed: int = 0) -> Transformer:
    torch.manual_seed(seed)
    return Transformer(SMALL)


def make_batch(
    seed: int = 1, masked_rows: tuple[int, ...] = (), masked_cols: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, SMALL.vocab_size, (ROWS, SEQ), generator=gen)
    targets = torch.randint(0, SMALL.vocab_size, (ROWS, SEQ), generator=gen)
    targets[:, :masked_cols] = IGNORE
    for row in masked_rows:
        targets[row, :] = IGNORE
    return ids, targets


def reference_sum_loss(model: Transformer, ids: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = model.logits(model(ids))
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=IGNORE, reduction="sum"
    )


def grads_of(model: Transformer) -> dict[str, torch.Tensor]:
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def params_of(model: Transformer) -> dict[str, torch.Tensor]:
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def global_norm(grads: dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(g.double().pow(2).sum()) for g in grads.values()))


def old_formula(step: int, steps: int, warmup: int, lr_max: float, lr_min: float) -> float:
    """The old run's schedule, written out again here: linear warmup, then cosine to the floor."""
    if step < warmup:
        return lr_max * (step + 1) / warmup
    progress = (step - warmup) / (steps - warmup)
    return lr_min + 0.5 * (1 + math.cos(math.pi * progress)) * (lr_max - lr_min)


# --- schedule ---


@pytest.mark.parametrize(("step", "expected"), [(0, 1.5e-6), (199, 3e-4), (200, 3e-4), (9_350, 1.65e-4)])
def test_pretraining_learning_rate(step, expected):
    assert learning_rate(step, PRETRAIN_CONFIG) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("step", [0, 1, 99, 198, 199, 200, 201, 5_000, 9_350, 14_000, 18_000, 18_498, 18_499])
def test_pretraining_learning_rate_matches_the_old_formula_exactly(step):
    expected = old_formula(step, 18_500, 200, 3e-4, 3e-5)
    assert learning_rate(step, PRETRAIN_CONFIG) == expected


@pytest.mark.parametrize(
    ("step", "old_value"),
    [
        (0, 1.4999999999999998e-06),
        (199, 0.0003),
        (9_350, 0.00016499999999999997),
        (18_499, 3.0000001989304826e-05),
    ],
)
def test_pretraining_learning_rate_equals_values_computed_by_the_old_repos_get_lr(step, old_value):
    # Values printed by the old repo's get_lr (llmtrain/training/train.py), extracted by AST and run on its
    # defaults: lr 3e-4, min_lr 3e-5, warmup_steps 200, max_steps 18500. Nothing here imports the old repo.
    assert learning_rate(step, PRETRAIN_CONFIG) == pytest.approx(old_value, rel=1e-12)


def test_last_step_learning_rate_is_just_above_the_floor():
    last = learning_rate(18_499, PRETRAIN_CONFIG)
    assert 3e-5 < last < 3e-5 + 1e-9


def test_sft_learning_rate_peaks_at_the_end_of_its_warmup():
    cfg = sft_config(steps=1_960)
    assert learning_rate(0, cfg) == pytest.approx(3e-5 / 50, rel=1e-12)
    assert learning_rate(50, cfg) == pytest.approx(3e-5, rel=1e-12)


@pytest.mark.parametrize("step", [-1, 18_500, 20_000])
def test_learning_rate_rejects_steps_outside_the_run(step):
    with pytest.raises(CheckFailed, match="step"):
        learning_rate(step, PRETRAIN_CONFIG)


def test_learning_rate_without_warmup_starts_at_the_peak():
    cfg = dataclasses.replace(STEP_CFG, warmup_steps=0)
    assert learning_rate(0, cfg) == pytest.approx(cfg.lr_max, rel=1e-12)


# --- config ---


def test_pretrain_config_has_the_held_fixed_values():
    assert dataclasses.asdict(PRETRAIN_CONFIG) == pytest.approx(
        {
            "stage": "pretrain",
            "steps": 18_500,
            "micro_batches": 8,
            "rows_per_micro_batch": 32,
            "seq_len": 2_048,
            "lr_max": 3e-4,
            "lr_min": 3e-5,
            "warmup_steps": 200,
            "weight_decay": 0.1,
            "beta1": 0.9,
            "beta2": 0.95,
            "grad_clip_norm": 1.0,
            "seed": 42,
        }
    )


def test_sft_config_changes_only_stage_steps_and_learning_rates():
    cfg = sft_config(steps=1_960)
    assert cfg == dataclasses.replace(
        PRETRAIN_CONFIG, stage="sft", steps=1_960, lr_max=3e-5, lr_min=3e-6, warmup_steps=50
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("stage", "dpo"),
        ("steps", 0),
        ("micro_batches", 0),
        ("rows_per_micro_batch", 0),
        ("seq_len", 0),
        ("lr_max", 0.0),
        ("lr_min", -1e-9),
        ("lr_min", 2e-2),
        ("warmup_steps", -1),
        ("warmup_steps", 20),
        ("weight_decay", -0.1),
        ("beta1", 0.0),
        ("beta1", 1.0),
        ("beta2", 1.5),
        ("grad_clip_norm", 0.0),
        ("seed", -1),
    ],
)
def test_train_config_rejects_invalid_values(field, value):
    with pytest.raises(CheckFailed, match=field):
        dataclasses.replace(STEP_CFG, **{field: value})


# --- loss ---


def test_summed_loss_equals_plain_cross_entropy_sum():
    ids, targets = make_batch(masked_rows=(2,))
    ours, plain = make_model(), make_model()

    ours_loss = summed_loss(ours, ids, targets)
    ours_loss.backward()
    plain_loss = reference_sum_loss(plain, ids, targets)
    plain_loss.backward()

    assert ours_loss.dtype == torch.float32
    torch.testing.assert_close(ours_loss, plain_loss, rtol=1e-5, atol=1e-5)
    ours_grads, plain_grads = grads_of(ours), grads_of(plain)
    assert ours_grads.keys() == plain_grads.keys()
    assert "token_emb.weight" in ours_grads
    for name, grad in ours_grads.items():
        torch.testing.assert_close(grad, plain_grads[name], rtol=1e-4, atol=1e-6, msg=lambda m, n=name: f"{n}: {m}")


def test_summed_loss_ignores_masked_positions():
    ids, targets = make_batch(masked_cols=4)
    model = make_model()
    loss_a = summed_loss(model, ids, targets)

    # Changing the input ids after the last real target cannot matter for earlier positions, but changing
    # what a masked target would have been must not: the masked entry is -100 either way.
    only_last = targets.clone()
    only_last[:, :-1] = IGNORE
    loss_b = summed_loss(model, ids, only_last)

    expected_b = reference_sum_loss(model, ids, only_last)
    torch.testing.assert_close(loss_b, expected_b, rtol=1e-5, atol=1e-5)
    assert loss_a.item() > loss_b.item() > 0


def test_summed_loss_is_zero_when_every_target_is_masked():
    ids, _ = make_batch()
    targets = torch.full_like(ids, IGNORE)
    model = make_model()

    loss = summed_loss(model, ids, targets)
    loss.backward()

    assert loss.item() == pytest.approx(0.0, abs=0)
    assert [float(g.abs().max()) for g in grads_of(model).values()] == pytest.approx(
        [0.0] * len(grads_of(model)), abs=0
    )


def test_summed_loss_runs_under_bf16_autocast_on_cpu():
    ids, targets = make_batch()
    model = make_model()
    expected = summed_loss(model, ids, targets).item()

    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = summed_loss(model, ids, targets)
    loss.backward()

    assert math.isfinite(loss.item())
    assert loss.item() == pytest.approx(expected, rel=0.05)
    assert all(torch.isfinite(g).all() for g in grads_of(model).values())


# --- optimizer ---


def test_weight_decay_applies_only_to_matrices():
    model = make_model()
    optimizer = make_optimizer(model, STEP_CFG)

    decayed = [g for g in optimizer.param_groups if g["weight_decay"] == STEP_CFG.weight_decay]
    plain = [g for g in optimizer.param_groups if g["weight_decay"] == pytest.approx(0.0, abs=0)]
    assert len(decayed) == 1
    assert len(plain) == 1
    assert all(p.ndim >= 2 for p in decayed[0]["params"])
    assert all(p.ndim < 2 for p in plain[0]["params"])
    assert any(p is model.token_emb.weight for p in decayed[0]["params"])
    grouped = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert sorted(grouped) == sorted(id(p) for p in model.parameters())


def test_optimizer_uses_the_held_fixed_adamw_settings():
    optimizer = make_optimizer(make_model(), STEP_CFG)
    assert type(optimizer) is torch.optim.AdamW
    assert [g["betas"] for g in optimizer.param_groups] == [pytest.approx((0.9, 0.95))] * 2
    assert [g["eps"] for g in optimizer.param_groups] == [pytest.approx(1e-8, rel=0)] * 2


def test_norm_gain_is_not_decayed_but_the_embedding_is():
    model = make_model()
    optimizer = make_optimizer(model, STEP_CFG)
    before = params_of(model)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.param_groups[0]["lr"] = optimizer.param_groups[1]["lr"] = 0.5

    optimizer.step()

    after = params_of(model)
    torch.testing.assert_close(after["ln_f.weight"], before["ln_f.weight"])
    torch.testing.assert_close(
        after["token_emb.weight"], before["token_emb.weight"] * (1 - 0.5 * STEP_CFG.weight_decay)
    )


# --- training step ---


def test_micro_batches_with_uneven_targets_equal_one_large_batch():
    # Rows 0-1 (micro-batch 0) have no targets at all; the others have different counts.
    ids, targets = make_batch(masked_rows=(0, 1))
    targets[2, 4:] = IGNORE
    split_model, whole_model = make_model(), make_model()
    split_opt, whole_opt = make_optimizer(split_model, STEP_CFG), make_optimizer(whole_model, STEP_CFG)
    whole_cfg = dataclasses.replace(STEP_CFG, micro_batches=1, rows_per_micro_batch=ROWS)

    untrained = make_model()  # the losses are measured before the step moves the weights
    mean_loss = F.cross_entropy(
        untrained.logits(untrained(ids)).reshape(-1, SMALL.vocab_size), targets.reshape(-1), ignore_index=IGNORE
    ).item()
    split = training_step(split_model, split_opt, ids, targets, 3, STEP_CFG)
    whole = training_step(whole_model, whole_opt, ids, targets, 3, whole_cfg)

    n_targets = int((targets != IGNORE).sum())
    assert split.n_targets == whole.n_targets == n_targets
    assert split.loss == pytest.approx(whole.loss, rel=1e-5)
    assert split.loss == pytest.approx(mean_loss, rel=1e-5)
    assert split.grad_norm == pytest.approx(whole.grad_norm, rel=1e-4)
    # The gradients are the claim. Adam's first update is about lr * sign(grad), so it hides a wrong gradient
    # scale and amplifies float noise on near-zero entries; the weights are only checked loosely.
    split_grads, whole_grads = grads_of(split_model), grads_of(whole_model)
    for name, grad in split_grads.items():
        torch.testing.assert_close(grad, whole_grads[name], rtol=1e-4, atol=1e-7)
    for name, p in split_model.named_parameters():
        torch.testing.assert_close(p, dict(whole_model.named_parameters())[name], rtol=0, atol=1e-4)


def test_training_step_reports_mean_loss_and_the_norm_before_clipping():
    ids, targets = make_batch()
    reference = make_model()
    reference_sum_loss(reference, ids, targets).backward()
    n_targets = int((targets != IGNORE).sum())
    expected_norm = global_norm({k: g / n_targets for k, g in grads_of(reference).items()})
    cfg = dataclasses.replace(STEP_CFG, grad_clip_norm=1e-3)
    model = make_model()

    result = training_step(model, make_optimizer(model, cfg), ids, targets, 0, cfg)

    assert isinstance(result, StepResult)
    assert expected_norm > 1e-3
    assert result.grad_norm == pytest.approx(expected_norm, rel=1e-4)
    # Gradients stay on the parameters after the step, now clipped to the limit.
    assert global_norm(grads_of(model)) == pytest.approx(1e-3, rel=1e-4)
    assert result.loss == pytest.approx(reference_sum_loss(make_model(), ids, targets).item() / n_targets, rel=1e-5)


def test_training_step_sets_the_learning_rate_on_every_group_and_moves_the_weights():
    ids, targets = make_batch()
    model = make_model()
    optimizer = make_optimizer(model, STEP_CFG)
    before = params_of(model)

    result = training_step(model, optimizer, ids, targets, 7, STEP_CFG)

    expected_lr = learning_rate(7, STEP_CFG)
    assert result.lr == expected_lr
    assert [g["lr"] for g in optimizer.param_groups] == [expected_lr, expected_lr]
    assert any(not torch.equal(p, before[name]) for name, p in model.named_parameters())


def test_training_step_ignores_gradients_left_on_the_parameters():
    ids, targets = make_batch()
    clean, dirty = make_model(), make_model()
    for p in dirty.parameters():
        p.grad = torch.full_like(p, 100.0)

    clean_result = training_step(clean, make_optimizer(clean, STEP_CFG), ids, targets, 2, STEP_CFG)
    dirty_result = training_step(dirty, make_optimizer(dirty, STEP_CFG), ids, targets, 2, STEP_CFG)

    assert dirty_result.grad_norm == pytest.approx(clean_result.grad_norm, rel=1e-6)
    for name, p in dirty.named_parameters():
        torch.testing.assert_close(p, dict(clean.named_parameters())[name])


def test_training_step_runs_under_bf16_autocast_on_cpu():
    ids, targets = make_batch()
    model = make_model()

    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = training_step(model, make_optimizer(model, STEP_CFG), ids, targets, 0, STEP_CFG)

    assert math.isfinite(result.loss)
    assert math.isfinite(result.grad_norm)


def test_rejects_step_with_no_targets():
    ids, _ = make_batch()
    targets = torch.full_like(ids, IGNORE)
    model = make_model()
    optimizer = make_optimizer(model, STEP_CFG)
    before = params_of(model)

    with pytest.raises(ValueError, match="no target"):
        training_step(model, optimizer, ids, targets, 0, STEP_CFG)

    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters())
    assert optimizer.state == {}


@pytest.mark.parametrize(
    ("shape", "match"),
    [((ROWS - 2, SEQ), "rows"), ((ROWS, SEQ + 1), "seq_len")],
)
def test_training_step_rejects_a_batch_that_does_not_match_the_config(shape, match):
    ids = torch.zeros(shape, dtype=torch.long)
    model = make_model()

    with pytest.raises(CheckFailed, match=match):
        training_step(model, make_optimizer(model, STEP_CFG), ids, ids.clone(), 0, STEP_CFG)


def test_non_finite_gradient_raises_and_leaves_weights_unchanged():
    ids, targets = make_batch()
    model = make_model()
    optimizer = make_optimizer(model, STEP_CFG)
    training_step(model, optimizer, ids, targets, 0, STEP_CFG)  # real state to protect
    weights_before = params_of(model)
    state_before = copy.deepcopy(optimizer.state_dict())
    # A finite loss with an infinite gradient: the hook fires during backward.
    handle = model.ln_f.weight.register_hook(lambda grad: grad * float("inf"))

    with pytest.raises(FloatingPointError, match="gradient"):
        training_step(model, optimizer, ids, targets, 1, STEP_CFG)

    handle.remove()
    assert all(torch.equal(p, weights_before[name]) for name, p in model.named_parameters())
    assert all(p.grad is None for p in model.parameters())
    assert_same_state(optimizer.state_dict(), state_before)


def test_non_finite_loss_raises_before_the_optimizer_changes_anything():
    ids, targets = make_batch()
    model = make_model()
    optimizer = make_optimizer(model, STEP_CFG)
    training_step(model, optimizer, ids, targets, 0, STEP_CFG)
    with torch.no_grad():
        model.token_emb.weight[ids[0, 0]] = float("nan")
    weights_before = params_of(model)
    state_before = copy.deepcopy(optimizer.state_dict())

    with pytest.raises(FloatingPointError, match="loss"):
        training_step(model, optimizer, ids, targets, 1, STEP_CFG)

    for name, p in model.named_parameters():
        torch.testing.assert_close(p, weights_before[name], equal_nan=True, rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())
    assert_same_state(optimizer.state_dict(), state_before)


def assert_same_state(actual: dict, expected: dict) -> None:
    assert actual["param_groups"] == expected["param_groups"]
    assert actual["state"].keys() == expected["state"].keys()
    for key, entry in expected["state"].items():
        for field, value in entry.items():
            assert torch.equal(actual["state"][key][field], value), f"state {key}.{field} changed"


def test_unrelated_runtime_error_from_clipping_propagates_unchanged():
    ids, targets = make_batch()
    model = make_model()
    optimizer = make_optimizer(model, STEP_CFG)

    with (
        mock.patch.object(
            torch.nn.utils, "clip_grad_norm_", autospec=True, side_effect=RuntimeError("CUDA out of memory")
        ),
        pytest.raises(RuntimeError, match="CUDA out of memory"),
    ):
        training_step(model, optimizer, ids, targets, 0, STEP_CFG)

    assert optimizer.state == {}


def test_loss_and_gradient_norm_are_read_to_the_host_once_per_step(monkeypatch):
    ids, targets = make_batch()
    model = make_model()
    optimizer = make_optimizer(model, STEP_CFG)
    reads = {"tolist": 0, "item": 0, "float": 0}

    def counting(name, original):
        def wrapper(self, *args, **kwargs):
            reads[name] += 1
            return original(self, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(torch.Tensor, "tolist", counting("tolist", torch.Tensor.tolist))
    monkeypatch.setattr(torch.Tensor, "item", counting("item", torch.Tensor.item))
    monkeypatch.setattr(torch.Tensor, "__float__", counting("float", torch.Tensor.__float__))

    # AdamW reads its own CPU step counters with .item(); those are not device transfers, so it is stubbed out.
    with mock.patch.object(optimizer, "step", autospec=True):
        training_step(model, optimizer, ids, targets, 0, STEP_CFG)

    assert reads == {"tolist": 1, "item": 0, "float": 0}


def test_non_finite_loss_and_gradient_errors_name_the_value():
    ids, targets = make_batch()
    model = make_model()
    with torch.no_grad():
        model.token_emb.weight[ids[0, 0]] = float("nan")

    with pytest.raises(FloatingPointError, match=r"loss.*nan"):
        training_step(model, make_optimizer(model, STEP_CFG), ids, targets, 0, STEP_CFG)


def test_a_target_count_passed_in_gives_the_same_step_without_reading_the_targets(monkeypatch):
    ids, targets = make_batch(masked_rows=(1,))
    counted = int((targets != IGNORE).sum())
    free_model, passed_model = make_model(), make_model()
    free = training_step(free_model, make_optimizer(free_model, STEP_CFG), ids, targets, 2, STEP_CFG)
    reads: list[int] = []
    original = torch.Tensor.__int__
    monkeypatch.setattr(torch.Tensor, "__int__", lambda self: reads.append(1) or original(self))

    passed = training_step(
        passed_model, make_optimizer(passed_model, STEP_CFG), ids, targets, 2, STEP_CFG, n_targets=counted
    )

    assert reads == []
    assert passed == free
    assert all(torch.equal(a, b) for a, b in zip(free_model.parameters(), passed_model.parameters(), strict=True))


def test_a_passed_target_count_of_zero_is_refused():
    ids, targets = make_batch()
    model = make_model()

    with pytest.raises(ValueError, match="no target"):
        training_step(model, make_optimizer(model, STEP_CFG), ids, targets, 0, STEP_CFG, n_targets=0)


@pytest.mark.parametrize("count", [-1, ROWS * SEQ + 1])
def test_a_passed_target_count_outside_the_batch_is_refused(count):
    ids, targets = make_batch()
    model = make_model()

    with pytest.raises(CheckFailed, match="n_targets"):
        training_step(model, make_optimizer(model, STEP_CFG), ids, targets, 0, STEP_CFG, n_targets=count)
