import math
import random

import pytest
import torch

from packedlm.checks import CheckFailed
from packedlm.config import ModelConfig
from packedlm.metrics import block_health, gradient_health
from packedlm.model import Transformer

TINY = ModelConfig(vocab_size=32, d_model=16, n_layers=3, n_heads=4, n_kv_heads=2, d_ff=24, rope_theta=10000.0)
BLOCK_METRICS = (
    "residual_norm",
    "input_output_cosine",
    "inactive_gate_share",
    "max_attention_logit",
    "attention_entropy",
    "q_proj_output_norm",
    "k_proj_output_norm",
    "v_proj_output_norm",
    "out_proj_output_norm",
    "w_down_output_norm",
)


def _model(config: ModelConfig = TINY) -> Transformer:
    return Transformer(config)


def _ids(config: ModelConfig = TINY, batch: int = 2, length: int = 8) -> torch.Tensor:
    generator = torch.Generator().manual_seed(3)
    return torch.randint(0, config.vocab_size, (batch, length), generator=generator)


def _zero_block(model: Transformer, index: int) -> None:
    with torch.no_grad():
        for parameter in model.blocks[index].parameters():
            parameter.zero_()


def _grad_snapshot(model: Transformer) -> dict[str, list[float] | None]:
    return {name: None if p.grad is None else p.grad.flatten().tolist() for name, p in model.named_parameters()}


def _hook_count(model: torch.nn.Module) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def test_probe_changes_no_gradient_rng_state_or_train_mode():
    model = _model()
    model.blocks[1].eval()
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.5)
    model.token_emb.weight.grad = None
    modes = {name: m.training for name, m in model.named_modules()}
    grads = _grad_snapshot(model)
    torch_state, python_state = torch.get_rng_state(), random.getstate()

    block_health(model, _ids())

    assert {name: m.training for name, m in model.named_modules()} == modes
    assert _grad_snapshot(model) == grads
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    assert _hook_count(model) == 0


def test_probe_builds_no_autograd_graph_and_leaves_grad_mode_on():
    model = _model()

    block_health(model, _ids())

    assert all(p.grad is None for p in model.parameters())
    assert torch.is_grad_enabled()


def test_hooks_are_removed_when_the_forward_raises():
    model = _model()
    model.train()
    out_of_range = torch.full((1, 4), TINY.vocab_size, dtype=torch.long)

    with pytest.raises(IndexError):
        block_health(model, out_of_range)

    assert _hook_count(model) == 0
    assert model.training


def test_the_probe_forward_runs_without_gradients_even_when_the_caller_has_them_on():
    model = _model()
    seen: list[tuple[bool, bool]] = []

    def record(_module: torch.nn.Module, _args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        seen.append((torch.is_grad_enabled(), output.requires_grad))

    model.blocks[0].register_forward_hook(record)

    with torch.enable_grad():
        block_health(model, _ids())

    assert seen == [(False, False)]


def test_a_torch_compile_wrapper_is_rejected():
    class Wrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner

    wrapped = Wrapper(_model())

    with pytest.raises(CheckFailed, match="plain module"):
        block_health(wrapped, _ids())  # pyright: ignore[reportArgumentType]


def test_max_attention_logit_matches_a_hand_computed_block():
    # One block, one head, head_dim 4, two positions. Embeddings have root-mean-square 1, so ln1 leaves them as they are.
    #   x0 = (1, 1, 1, 1)    x1 = (1, -1, -1, -1)
    # q_proj is the identity, k_proj is minus a cyclic shift, so k0 = (-1, -1, -1, -1).
    # RoPE (halves layout) pairs (0, 2) with angle position * 1 and (1, 3) with angle position * 0.01.
    # Position 1: q1 = (cos 1 + sin 1, -cos .01 + sin .01, sin 1 - cos 1, -cos .01 - sin .01), so sum(q1) = 2 sin 1 - 2 cos .01.
    # The causal scores are s00 = -2, s11 = -0.1585 - ..., and s10 = q1 . k0 / 2 = cos .01 - sin 1 = 0.1585, the largest.
    # Without the causal mask s01 = 0.5303 would win; without RoPE the answer would be 1.0.
    config = ModelConfig(vocab_size=2, d_model=4, n_layers=1, n_heads=1, n_kv_heads=1, d_ff=4, rope_theta=10000.0)
    model = _model(config)
    shift = torch.tensor([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=torch.float32)
    with torch.no_grad():
        model.token_emb.weight.copy_(torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, -1.0, -1.0, -1.0]]))
        model.blocks[0].attn.q_proj.weight.copy_(torch.eye(4))
        model.blocks[0].attn.k_proj.weight.copy_(-shift)

    health = block_health(model, torch.tensor([[0, 1]]))

    expected = math.cos(0.01) - math.sin(1.0)
    assert health["health/block_00/max_attention_logit"] == pytest.approx(expected, abs=1e-5)


def test_max_attention_logit_takes_the_largest_over_heads_and_shared_kv_heads():
    model = _model()
    ids = _ids()
    seen: dict[str, torch.Tensor] = {}
    attn = model.blocks[2].attn
    attn.q_proj.register_forward_hook(lambda _m, _i, out: seen.__setitem__("q", out.detach()))
    attn.k_proj.register_forward_hook(lambda _m, _i, out: seen.__setitem__("k", out.detach()))

    health = block_health(model, ids)

    # Independent reference: explicit loops over heads, rotating each head by hand in float64.
    b, t = ids.shape
    head_dim = TINY.d_model // TINY.n_heads
    q = seen["q"].double().view(b, t, TINY.n_heads, head_dim)
    k = seen["k"].double().view(b, t, TINY.n_kv_heads, head_dim)
    inv_freq = TINY.rope_theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)

    def rotate(vector: torch.Tensor, position: int) -> torch.Tensor:
        angle = position * inv_freq
        half = head_dim // 2
        first, second = vector[:half], vector[half:]
        return torch.cat((first * angle.cos() - second * angle.sin(), second * angle.cos() + first * angle.sin()))

    best = -math.inf
    for row in range(b):
        for head in range(TINY.n_heads):
            kv_head = head // (TINY.n_heads // TINY.n_kv_heads)
            for i in range(t):
                for j in range(i + 1):
                    score = rotate(q[row, i, head], i) @ rotate(k[row, j, kv_head], j) / math.sqrt(head_dim)
                    best = max(best, float(score))
    assert health["health/block_02/max_attention_logit"] == pytest.approx(best, rel=1e-4)


def test_attention_logit_is_computed_in_float32_under_bf16_autocast():
    model = _model()
    ids = _ids()
    seen: dict[str, torch.Tensor] = {}
    attn = model.blocks[0].attn
    attn.q_proj.register_forward_hook(lambda _m, _i, out: seen.__setitem__("q", out.detach()))
    attn.k_proj.register_forward_hook(lambda _m, _i, out: seen.__setitem__("k", out.detach()))

    with torch.autocast("cpu", dtype=torch.bfloat16):
        health = block_health(model, ids)

    assert seen["q"].dtype == torch.bfloat16
    head_dim = TINY.d_model // TINY.n_heads
    b, t = ids.shape
    q = seen["q"].double().view(b, t, TINY.n_heads, head_dim).transpose(1, 2)
    k = seen["k"].double().view(b, t, TINY.n_kv_heads, head_dim).transpose(1, 2)
    k = k.repeat_interleave(TINY.n_heads // TINY.n_kv_heads, dim=1)
    inv_freq = TINY.rope_theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = torch.outer(torch.arange(t, dtype=torch.float64), inv_freq)
    cos, sin = torch.cat((angles, angles), -1).cos(), torch.cat((angles, angles), -1).sin()

    def rotate(x: torch.Tensor) -> torch.Tensor:
        half = head_dim // 2
        return x * cos + torch.cat((-x[..., half:], x[..., :half]), -1) * sin

    scores = (rotate(q) @ rotate(k).transpose(-1, -2)) / math.sqrt(head_dim)
    scores = scores.masked_fill(~torch.ones(t, t, dtype=torch.bool).tril(), -math.inf)
    assert health["health/block_00/max_attention_logit"] == pytest.approx(float(scores.max()), rel=1e-5)


def test_max_attention_logit_counts_a_position_attending_to_itself():
    # q_proj and k_proj are the identity and the embeddings are x0 = (1, 1, 1, 1), x1 = (1, 1, 1, -1), both with
    # root-mean-square 1. RoPE keeps vector lengths, so the diagonal scores are |x|^2 / sqrt(4) / sqrt(4) = 4 / 2 = 2.
    # The off-diagonal score s10 = q1 . k0 / 2 is smaller, so the largest score, 2.0, sits on the diagonal.
    config = ModelConfig(vocab_size=2, d_model=4, n_layers=1, n_heads=1, n_kv_heads=1, d_ff=4, rope_theta=10000.0)
    model = _model(config)
    with torch.no_grad():
        model.token_emb.weight.copy_(torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, -1.0]]))
        model.blocks[0].attn.q_proj.weight.copy_(torch.eye(4))
        model.blocks[0].attn.k_proj.weight.copy_(torch.eye(4))

    health = block_health(model, torch.tensor([[0, 1]]))

    assert health["health/block_00/max_attention_logit"] == pytest.approx(2.0, abs=1e-5)


def test_zeroed_block_has_cosine_one():
    model = _model()
    _zero_block(model, 1)

    health = block_health(model, _ids())

    assert health["health/block_01/input_output_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert health["health/block_00/input_output_cosine"] < 1.0 - 1e-6


def test_input_output_cosine_is_taken_per_token_over_the_feature_axis():
    model = _model()
    generator = torch.Generator().manual_seed(9)
    with torch.no_grad():  # big output weights, so the block changes the stream enough for the axis to matter
        model.blocks[0].attn.out_proj.weight.copy_(torch.randn(TINY.d_model, TINY.d_model, generator=generator))
        model.blocks[0].mlp.w_down.weight.copy_(torch.randn(TINY.d_model, TINY.d_ff, generator=generator))
    seen: dict[str, torch.Tensor] = {}

    def capture(_module: torch.nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        seen["in"], seen["out"] = args[0].detach().double(), output.detach().double()

    model.blocks[0].register_forward_hook(capture)

    health = block_health(model, _ids())

    a, b = seen["in"], seen["out"]
    expected = float(((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))).mean())
    assert 0.0 < expected < 0.95
    assert health["health/block_00/input_output_cosine"] == pytest.approx(expected, rel=1e-4)


def test_attention_entropy_is_log_of_the_prefix_length_when_every_score_is_equal():
    model = _model()
    with torch.no_grad():
        model.blocks[1].attn.q_proj.weight.zero_()  # every score 0, so each query spreads evenly over its prefix

    health = block_health(model, _ids(length=4))

    # Query i sees i + 1 keys uniformly: entropy ln(i + 1), averaged over the 4 positions (same in every head and row).
    expected = (math.log(1) + math.log(2) + math.log(3) + math.log(4)) / 4
    assert health["health/block_01/attention_entropy"] == pytest.approx(expected, rel=1e-5)


def test_attention_entropy_matches_a_float64_reference_over_heads_and_shared_kv_heads():
    model = _model()
    ids = _ids()
    seen: dict[str, torch.Tensor] = {}
    attn = model.blocks[0].attn
    attn.q_proj.register_forward_hook(lambda _m, _i, out: seen.__setitem__("q", out.detach()))
    attn.k_proj.register_forward_hook(lambda _m, _i, out: seen.__setitem__("k", out.detach()))

    health = block_health(model, ids)

    b, t = ids.shape
    head_dim = TINY.d_model // TINY.n_heads
    q = seen["q"].double().view(b, t, TINY.n_heads, head_dim)
    k = seen["k"].double().view(b, t, TINY.n_kv_heads, head_dim)
    inv_freq = TINY.rope_theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)

    def rotate(vector: torch.Tensor, position: int) -> torch.Tensor:
        angle = position * inv_freq
        half = head_dim // 2
        first, second = vector[:half], vector[half:]
        return torch.cat((first * angle.cos() - second * angle.sin(), second * angle.cos() + first * angle.sin()))

    entropies: list[float] = []
    for row in range(b):
        for head in range(TINY.n_heads):
            kv_head = head // (TINY.n_heads // TINY.n_kv_heads)
            for i in range(t):
                scores = torch.stack(
                    [
                        rotate(q[row, i, head], i) @ rotate(k[row, j, kv_head], j) / math.sqrt(head_dim)
                        for j in range(i + 1)
                    ]
                )
                weights = scores.softmax(dim=0)
                entropies.append(float(-(weights * weights.log()).sum()))
    assert health["health/block_00/attention_entropy"] == pytest.approx(sum(entropies) / len(entropies), rel=1e-4)


def test_projection_output_norms_match_hand_computed_values():
    # One token x = (1, 1, 1, 1), norm 2. Its root-mean-square is 1, so ln1 and ln2 pass it through unchanged.
    # q = 2x, k = x, v = 3x. A lone token attends only to itself, so the attention output is v and out_proj (the
    # identity) gives 3x, norm 6. The stream becomes 4x, which ln2 maps back to x. The MLP gives
    # w_down(silu(x) * x) = silu(1) * x, norm 2 silu(1).
    config = ModelConfig(vocab_size=1, d_model=4, n_layers=1, n_heads=1, n_kv_heads=1, d_ff=4, rope_theta=10000.0)
    model = _model(config)
    block = model.blocks[0]
    with torch.no_grad():
        model.token_emb.weight.fill_(1.0)
        block.attn.q_proj.weight.copy_(2 * torch.eye(4))
        block.attn.k_proj.weight.copy_(torch.eye(4))
        block.attn.v_proj.weight.copy_(3 * torch.eye(4))
        block.attn.out_proj.weight.copy_(torch.eye(4))
        block.mlp.w_gate.weight.copy_(torch.eye(4))
        block.mlp.w_up.weight.copy_(torch.eye(4))
        block.mlp.w_down.weight.copy_(torch.eye(4))

    health = block_health(model, torch.tensor([[0]]))

    assert health["health/block_00/q_proj_output_norm"] == pytest.approx(4.0, rel=1e-4)
    assert health["health/block_00/k_proj_output_norm"] == pytest.approx(2.0, rel=1e-4)
    assert health["health/block_00/v_proj_output_norm"] == pytest.approx(6.0, rel=1e-4)
    assert health["health/block_00/out_proj_output_norm"] == pytest.approx(6.0, rel=1e-4)
    assert health["health/block_00/w_down_output_norm"] == pytest.approx(2 / (1 + math.exp(-1.0)), rel=1e-4)


def test_residual_and_final_norms_match_hand_computed_values():
    config = ModelConfig(vocab_size=2, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=8, rope_theta=10000.0)
    model = _model(config)
    for index in range(config.n_layers):
        _zero_block(model, index)
    row_a, row_b = torch.zeros(16), torch.zeros(16)
    row_a[:2] = torch.tensor([3.0, 4.0])  # norm 5
    row_b[:2] = torch.tensor([5.0, 12.0])  # norm 13
    with torch.no_grad():
        model.token_emb.weight.copy_(torch.stack((row_a, row_b)))
        model.ln_f.weight.fill_(2.0)

    health = block_health(model, torch.tensor([[0, 1]]))

    # Zeroed blocks pass the stream through, so every block sees the mean of 5 and 13. RMSNorm gives each token
    # norm sqrt(16) times its weight, here 4 * 2.
    assert health["health/block_00/residual_norm"] == pytest.approx(9.0, rel=1e-5)
    assert health["health/block_01/residual_norm"] == pytest.approx(9.0, rel=1e-5)
    assert health["health/final_norm_output"] == pytest.approx(8.0, rel=1e-4)


def test_dead_gates_are_counted():
    model = _model()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        model.blocks[0].mlp.w_gate.weight.copy_(torch.randn(TINY.d_ff, TINY.d_model, generator=generator))
        model.blocks[1].mlp.w_gate.weight.copy_(torch.randn(TINY.d_ff, TINY.d_model, generator=generator))
        model.blocks[2].mlp.w_gate.weight.copy_(torch.randn(TINY.d_ff, TINY.d_model, generator=generator))
        model.blocks[1].mlp.w_gate.weight[:6] = 0.0  # silu(0) = 0 at every token

    health = block_health(model, _ids())

    assert health["health/block_01/inactive_gate_share"] == pytest.approx(6 / TINY.d_ff)
    assert health["health/block_00/inactive_gate_share"] == pytest.approx(0.0)
    assert health["health/block_02/inactive_gate_share"] == pytest.approx(0.0)


def test_a_gate_that_fires_on_one_token_is_active():
    config = ModelConfig(vocab_size=2, d_model=4, n_layers=1, n_heads=1, n_kv_heads=1, d_ff=2, rope_theta=10000.0)
    model = _model(config)
    with torch.no_grad():
        model.token_emb.weight.copy_(torch.tensor([[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]]))
        # Unit 0 reads the sign of the input: large for token 0, about 0 for token 1 (silu of -4 is -0.07, still large).
        # Unit 1 has zero weights and never fires.
        model.blocks[0].mlp.w_gate.weight.copy_(torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]]))

    health = block_health(model, torch.tensor([[0, 1]]))

    assert health["health/block_00/inactive_gate_share"] == pytest.approx(0.5)


def test_every_block_reports_every_metric():
    model = _model()

    health = block_health(model, _ids())

    expected = {f"health/block_{i:02d}/{metric}" for i in range(TINY.n_layers) for metric in BLOCK_METRICS}
    expected.add("health/final_norm_output")
    assert set(health) == expected
    assert all(type(value) is float and math.isfinite(value) for value in health.values())


def test_block_keys_are_zero_padded_to_two_digits():
    config = ModelConfig(vocab_size=8, d_model=8, n_layers=11, n_heads=2, n_kv_heads=1, d_ff=8, rope_theta=10000.0)

    health = block_health(_model(config), torch.tensor([[1, 2, 3]]))

    assert "health/block_00/residual_norm" in health
    assert "health/block_10/residual_norm" in health
    assert "health/block_0/residual_norm" not in health


def test_probe_reads_the_device_once(monkeypatch: pytest.MonkeyPatch):
    reads = {"tolist": 0, "item": 0, "float": 0}
    real_tolist, real_item, real_float = torch.Tensor.tolist, torch.Tensor.item, torch.Tensor.__float__

    def counted(name: str, real):
        def wrapper(self, *args, **kwargs):
            reads[name] += 1
            return real(self, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(torch.Tensor, "tolist", counted("tolist", real_tolist))
    monkeypatch.setattr(torch.Tensor, "item", counted("item", real_item))
    monkeypatch.setattr(torch.Tensor, "__float__", counted("float", real_float))

    block_health(_model(), _ids())

    assert reads == {"tolist": 1, "item": 0, "float": 0}


def _block_params(model: Transformer, index: int) -> list[torch.nn.Parameter]:
    return list(model.blocks[index].parameters())


def test_gradient_health_reports_one_norm_per_block_without_before():
    model = _model()
    for index, scale in enumerate((1.0, 2.0, 0.0)):
        for parameter in _block_params(model, index):
            parameter.grad = torch.full_like(parameter, scale)

    health = gradient_health(model, None)

    assert set(health) == {f"health/block_{i:02d}/grad_norm" for i in range(TINY.n_layers)}
    block_size = sum(p.numel() for p in _block_params(model, 0))
    assert health["health/block_00/grad_norm"] == pytest.approx(math.sqrt(block_size))
    assert health["health/block_01/grad_norm"] == pytest.approx(2 * math.sqrt(block_size))
    assert health["health/block_02/grad_norm"] == pytest.approx(0.0)
    assert all(type(value) is float for value in health.values())


def test_gradient_health_undoes_the_clip_scale_to_report_pre_clip_norms():
    model = _model()
    for parameter in _block_params(model, 0):
        parameter.grad = torch.full_like(parameter, 1.0)
    for parameter in _block_params(model, 1):
        parameter.grad = torch.full_like(parameter, 2.0)
    for parameter in _block_params(model, 2):
        parameter.grad = torch.zeros_like(parameter)

    health = gradient_health(model, None, grad_scale=0.25)

    block_size = sum(p.numel() for p in _block_params(model, 0))
    assert health["health/block_00/grad_norm"] == pytest.approx(4 * math.sqrt(block_size))
    assert health["health/block_01/grad_norm"] == pytest.approx(8 * math.sqrt(block_size))


@pytest.mark.parametrize("scale", [0.0, -0.5, 1.5])
def test_gradient_health_rejects_a_scale_that_is_not_a_clip_coefficient(scale):
    with pytest.raises(CheckFailed, match="grad_scale"):
        gradient_health(_model(), None, grad_scale=scale)


def test_update_to_weight_is_the_relative_size_of_the_step():
    model = _model()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with torch.no_grad():
        for parameter in _block_params(model, 0):
            parameter.mul_(1.1)
        for parameter in _block_params(model, 2):
            parameter.mul_(1.5)

    health = gradient_health(model, before)

    assert health["health/block_00/update_to_weight"] == pytest.approx(0.1, rel=1e-4)
    assert health["health/block_01/update_to_weight"] == pytest.approx(0.0)
    assert health["health/block_02/update_to_weight"] == pytest.approx(0.5, rel=1e-4)
    assert len(health) == 2 * TINY.n_layers


def test_gradient_health_reads_the_device_once(monkeypatch: pytest.MonkeyPatch):
    model = _model()
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    reads = {"tolist": 0, "item": 0, "float": 0}
    real_tolist, real_item, real_float = torch.Tensor.tolist, torch.Tensor.item, torch.Tensor.__float__

    def counted(name: str, real):
        def wrapper(self, *args, **kwargs):
            reads[name] += 1
            return real(self, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(torch.Tensor, "tolist", counted("tolist", real_tolist))
    monkeypatch.setattr(torch.Tensor, "item", counted("item", real_item))
    monkeypatch.setattr(torch.Tensor, "__float__", counted("float", real_float))

    gradient_health(model, before)

    assert reads == {"tolist": 1, "item": 0, "float": 0}


def _grads_set(model: Transformer) -> dict[str, torch.Tensor]:
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    return {name: p.detach().clone() for name, p in model.named_parameters()}


def test_before_missing_a_block_parameter_is_rejected():
    model = _model()
    before = _grads_set(model)
    del before["blocks.1.attn.q_proj.weight"]

    with pytest.raises(CheckFailed, match=r"blocks\.1\.attn\.q_proj\.weight"):
        gradient_health(model, before)


def test_before_with_an_unknown_name_is_rejected():
    model = _model()
    before = _grads_set(model)
    before["blocks.1.attn.q_proj.wieght"] = torch.zeros(1)

    with pytest.raises(CheckFailed, match="wieght"):
        gradient_health(model, before)


def test_before_with_a_wrong_shape_is_rejected():
    model = _model()
    before = _grads_set(model)
    before["blocks.2.mlp.w_up.weight"] = torch.zeros(3, 3)

    with pytest.raises(CheckFailed, match=r"blocks\.2\.mlp\.w_up\.weight"):
        gradient_health(model, before)


def test_before_may_hold_only_the_block_parameters():
    model = _model()
    before = {k: v for k, v in _grads_set(model).items() if k.startswith("blocks.")}

    health = gradient_health(model, before)

    assert len(health) == 2 * TINY.n_layers


def test_a_missing_gradient_is_rejected():
    model = _model()
    _grads_set(model)
    model.blocks[1].ln2.weight.grad = None

    with pytest.raises(CheckFailed, match=r"blocks\.1\.ln2\.weight"):
        gradient_health(model, None)


def test_a_block_whose_weights_are_all_zero_before_is_rejected_for_the_ratio():
    model = _model()
    before = _grads_set(model)
    before = {n: torch.zeros_like(t) if n.startswith("blocks.0.") else t for n, t in before.items()}

    with pytest.raises(CheckFailed, match=r"health/block_00/update_to_weight"):
        gradient_health(model, before)


def test_a_non_finite_gradient_is_reported_as_a_failed_check_naming_the_metric():
    model = _model()
    _grads_set(model)
    model.blocks[0].ln1.weight.grad = torch.full_like(model.blocks[0].ln1.weight, math.inf)

    with pytest.raises(CheckFailed, match=r"health/block_00/grad_norm"):
        gradient_health(model, None)
