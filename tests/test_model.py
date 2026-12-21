import dataclasses
import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from packedlm.checks import CheckFailed
from packedlm.config import MODEL_479M, ModelConfig
from packedlm.model import KVCache, Transformer, apply_rope, attend, rope_tables

TINY = ModelConfig(vocab_size=512, d_model=160, n_layers=3, n_heads=10, n_kv_heads=2, d_ff=426, rope_theta=10000.0)
FIXTURE = Path(__file__).parent / "fixtures" / "llama_tiny.npz"

_HF_LAYER_SUFFIX = {
    "input_layernorm.weight": "ln1.weight",
    "post_attention_layernorm.weight": "ln2.weight",
    "self_attn.q_proj.weight": "attn.q_proj.weight",
    "self_attn.k_proj.weight": "attn.k_proj.weight",
    "self_attn.v_proj.weight": "attn.v_proj.weight",
    "self_attn.o_proj.weight": "attn.out_proj.weight",
    "mlp.gate_proj.weight": "mlp.w_gate.weight",
    "mlp.up_proj.weight": "mlp.w_up.weight",
    "mlp.down_proj.weight": "mlp.w_down.weight",
}


def _our_name(hf_name: str) -> str:
    if hf_name == "model.embed_tokens.weight":
        return "token_emb.weight"
    if hf_name == "model.norm.weight":
        return "ln_f.weight"
    match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", hf_name)
    assert match is not None, f"unmapped Hugging Face tensor {hf_name}"
    return f"blocks.{match.group(1)}.{_HF_LAYER_SUFFIX[match.group(2)]}"


def _load_fixture() -> tuple[Transformer, torch.Tensor, torch.Tensor, dict[str, np.ndarray]]:
    """The tiny model holding the Hugging Face weights, the ids, and the Hugging Face logits."""
    with np.load(FIXTURE, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    weights = {name[len("weight/") :]: arr for name, arr in arrays.items() if name.startswith("weight/")}
    state = {_our_name(name): torch.from_numpy(arr.astype(np.float32)) for name, arr in weights.items()}
    assert len(state) == len(weights), "two Hugging Face tensors map to one of ours"
    model = Transformer(TINY)
    assert set(state) == set(model.state_dict()), "every tensor must be used exactly once"
    model.load_state_dict(state, strict=True)
    return model.eval(), torch.from_numpy(arrays["ids"]), torch.from_numpy(arrays["logits"]), arrays


def test_fixture_config_matches_the_tiny_config_and_float32_norm_epsilon():
    *_, arrays = _load_fixture()
    config = json.loads(str(arrays["config"]))
    assert config["rms_norm_eps"] == torch.finfo(torch.float32).eps
    assert (config["vocab_size"], config["hidden_size"], config["num_hidden_layers"]) == (512, 160, 3)
    assert (config["num_attention_heads"], config["num_key_value_heads"], config["intermediate_size"]) == (10, 2, 426)
    assert config["tie_word_embeddings"] is True


def test_logits_equal_hf_llama_on_copied_weights():
    model, ids, expected, _ = _load_fixture()

    with torch.no_grad():
        logits = model.logits(model(ids))

    assert logits.shape == expected.shape
    assert (logits - expected).abs().max().item() < 1e-5


def test_fixture_logits_are_large_enough_for_the_tolerance_to_mean_something():
    _, _, expected, _ = _load_fixture()
    assert expected.std().item() > 0.3


def _interleaved_rope(x, cos, sin):
    """RoPE pairing neighbours (x0, x1), (x2, x3) instead of the halves layout, for the sensitivity test."""
    half = cos.shape[-1] // 2
    cos, sin = cos[..., :half].repeat_interleave(2, dim=-1), sin[..., :half].repeat_interleave(2, dim=-1)
    x_pairs = x.float().unflatten(-1, (-1, 2))
    rotated = torch.stack((-x_pairs[..., 1], x_pairs[..., 0]), dim=-1).flatten(-2)
    return (x.float() * cos + rotated * sin).to(x.dtype)


def test_fixture_logits_differ_by_far_more_than_the_tolerance_under_the_wrong_rope_layout(monkeypatch):
    model, ids, expected, _ = _load_fixture()
    monkeypatch.setattr("packedlm.model.apply_rope", _interleaved_rope)

    with torch.no_grad():
        logits = model.logits(model(ids))

    assert (logits - expected).abs().max().item() > 1e-2


def _swap_kv_heads(model: Transformer) -> None:
    head_dim = TINY.d_model // TINY.n_heads
    for name, weight in model.named_parameters():
        if name.endswith(("k_proj.weight", "v_proj.weight")):
            weight.copy_(weight.roll(head_dim, dims=0))


def test_fixture_logits_differ_by_far_more_than_the_tolerance_when_two_kv_heads_are_swapped():
    model, ids, expected, _ = _load_fixture()
    with torch.no_grad():
        _swap_kv_heads(model)
        logits = model.logits(model(ids))

    assert (logits - expected).abs().max().item() > 1e-2


def test_cached_decode_equals_full_forward():
    model, ids, _, _ = _load_fixture()
    ids = ids[:, :64]
    cache = KVCache(TINY.n_layers, capacity=64)

    with torch.no_grad():
        full = model.logits(model(ids))
        pieces = [model.logits(model(ids[:, :40], cache))]
        pieces += [model.logits(model(ids[:, t : t + 1], cache)) for t in range(40, 64)]
    cached = torch.cat(pieces, dim=1)

    assert cache.length == 64
    assert (cached - full).abs().max().item() < 1e-5


def test_forward_depends_on_rope_theta():
    torch.manual_seed(0)
    model = Transformer(TINY).eval()
    other = Transformer(dataclasses.replace(TINY, rope_theta=500.0)).eval()
    other.load_state_dict(model.state_dict())
    ids = torch.randint(0, TINY.vocab_size, (1, 16))

    with torch.no_grad():
        base = model.logits(model(ids))
        changed = other.logits(other(ids))

    assert (base - changed).abs().max().item() > 1e-3


def test_changing_a_future_token_leaves_earlier_logits_unchanged():
    torch.manual_seed(0)
    model = Transformer(TINY).eval()
    ids = torch.randint(0, TINY.vocab_size, (2, 24))
    changed = ids.clone()
    changed[:, 12] = (changed[:, 12] + 1) % TINY.vocab_size

    with torch.no_grad():
        before = model.logits(model(ids))
        after = model.logits(model(changed))

    assert torch.equal(before[:, :12], after[:, :12])
    assert not torch.equal(before[:, 12:], after[:, 12:])


def test_embedding_and_output_share_one_parameter():
    model = Transformer(TINY)
    vocab_by_width = [name for name, p in model.named_parameters() if p.shape == (TINY.vocab_size, TINY.d_model)]
    hidden = torch.randn(1, 2, TINY.d_model)
    before = model.logits(hidden)

    with torch.no_grad():
        model.token_emb.weight.mul_(2.0)
    after = model.logits(hidden)

    assert vocab_by_width == ["token_emb.weight"]
    assert torch.allclose(after, before * 2.0)


def test_479m_config_has_478_553_760_parameters():
    with torch.device("meta"):
        model = Transformer(MODEL_479M)
    unique = {id(p): p.numel() for p in model.parameters()}

    assert sum(unique.values()) == 478_553_760


def test_one_batch_can_be_memorized():
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=64, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, rope_theta=10000.0)
    model = Transformer(config)
    ids = torch.randint(0, config.vocab_size, (2, 17))
    inputs, targets = ids[:, :-1], ids[:, 1:]
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    for _ in range(200):
        loss = F.cross_entropy(model.logits(model(inputs)).flatten(0, 1), targets.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    assert loss.item() < 0.05


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"n_heads": 7}, r"^n_heads 7 must divide d_model 160$"),
        ({"n_kv_heads": 3}, r"^n_kv_heads 3 must divide n_heads 10$"),
        ({"d_model": 150, "n_heads": 10}, r"^head_dim 15 must be even for RoPE$"),
    ],
)
def test_rejects_heads_that_do_not_divide_width(changes, message):
    with pytest.raises(CheckFailed, match=message):
        dataclasses.replace(TINY, **changes)


@pytest.mark.parametrize("field", ["vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff"])
def test_rejects_a_size_below_one(field):
    with pytest.raises(CheckFailed, match=rf"^{field} must be positive, got 0$"):
        dataclasses.replace(TINY, **{field: 0})


def test_rejects_a_non_positive_rope_theta():
    with pytest.raises(CheckFailed, match=r"^rope_theta must be positive, got 0.0$"):
        dataclasses.replace(TINY, rope_theta=0.0)


def test_rejects_multi_token_query_on_non_empty_cache():
    model = Transformer(TINY).eval()
    cache = KVCache(TINY.n_layers, capacity=16)
    ids = torch.zeros(1, 4, dtype=torch.long)
    with torch.no_grad():
        model(ids, cache)

    with pytest.raises(CheckFailed, match=r"^a cache that already holds 4 positions takes one token at a time, got 3$"):
        model(ids[:, :3], cache)


def test_rejects_cache_overflow():
    model = Transformer(TINY).eval()
    cache = KVCache(TINY.n_layers, capacity=4)
    ids = torch.zeros(1, 4, dtype=torch.long)
    with torch.no_grad():
        model(ids, cache)

    with pytest.raises(CheckFailed, match=r"^cache holds 4 of 4 positions; 0 more fits, got 1$"):
        model(ids[:, :1], cache)


def test_rejects_a_prefill_longer_than_the_cache_capacity():
    model = Transformer(TINY).eval()
    cache = KVCache(TINY.n_layers, capacity=3)

    with pytest.raises(CheckFailed, match=r"^cache holds 0 of 3 positions; 3 more fits, got 4$"):
        model(torch.zeros(1, 4, dtype=torch.long), cache)


def test_cache_with_the_wrong_layer_count_is_rejected():
    model = Transformer(TINY).eval()
    with pytest.raises(CheckFailed, match=r"^cache has 2 layers, model has 3$"):
        model(torch.zeros(1, 2, dtype=torch.long), KVCache(2, capacity=8))


@pytest.mark.parametrize(("filled", "later"), [(2, 1), (3, 2)])
def test_cache_rejects_a_batch_size_change(filled, later):
    model = Transformer(TINY).eval()
    cache = KVCache(TINY.n_layers, capacity=8)
    with torch.no_grad():
        model(torch.zeros(filled, 2, dtype=torch.long), cache)

    with pytest.raises(CheckFailed, match=rf"^cache was filled with batch size {filled}, got {later}$"):
        model(torch.zeros(later, 1, dtype=torch.long), cache)


def test_cache_of_one_layer_and_one_position_works():
    cache = KVCache(1, capacity=1)
    kv = torch.ones(1, 1, 1, 2)

    stored_k, _ = cache.update(0, kv, kv)
    cache.advance(1)

    assert torch.equal(stored_k, kv)
    assert cache.length == 1


def test_cache_starts_empty():
    assert KVCache(3, capacity=8).length == 0


@pytest.mark.parametrize(("n_layers", "capacity"), [(0, 8), (3, 0)])
def test_cache_rejects_a_non_positive_size(n_layers, capacity):
    with pytest.raises(CheckFailed, match=r"must be positive"):
        KVCache(n_layers, capacity)


def test_cache_update_returns_everything_stored_so_far():
    cache = KVCache(1, capacity=4)
    first = torch.arange(2 * 2 * 3 * 4, dtype=torch.float32).reshape(2, 2, 3, 4)
    second = first[:, :, :1] + 100

    k0, _ = cache.update(0, first, first)
    cache.advance(3)
    k1, v1 = cache.update(0, second, second)

    assert k0.shape == (2, 2, 3, 4)
    assert torch.equal(k1[:, :, :3], first)
    assert torch.equal(k1[:, :, 3:], second)
    assert torch.equal(v1, k1)


def test_cache_update_rejects_a_layer_out_of_range():
    cache = KVCache(2, capacity=4)
    kv = torch.zeros(1, 1, 1, 2)
    with pytest.raises(CheckFailed, match=r"^layer 2 is outside 2 layers$"):
        cache.update(2, kv, kv)


def test_cache_update_rejects_overflow_directly():
    cache = KVCache(1, capacity=2)
    kv = torch.zeros(1, 1, 3, 2)
    with pytest.raises(CheckFailed, match=r"^writing 3 positions at 0 overflows capacity 2$"):
        cache.update(0, kv, kv)


def test_cache_advance_rejects_going_past_capacity():
    cache = KVCache(1, capacity=2)
    with pytest.raises(CheckFailed, match=r"^advancing by 3 from 0 overflows capacity 2$"):
        cache.advance(3)


def test_forward_rejects_ids_that_are_not_two_dimensional():
    model = Transformer(TINY)
    with pytest.raises(CheckFailed, match=r"^ids must be \(batch, time\), got shape \(4,\)$"):
        model(torch.zeros(4, dtype=torch.long))


def test_forward_rejects_an_empty_sequence():
    model = Transformer(TINY)
    with pytest.raises(CheckFailed, match=r"^ids must hold at least one position$"):
        model(torch.zeros(1, 0, dtype=torch.long))


def test_hidden_states_are_normalized_with_the_output_shape():
    model = Transformer(TINY).eval()
    ids = torch.randint(0, TINY.vocab_size, (2, 7))
    with torch.no_grad():
        hidden = model(ids)
        logits = model.logits(hidden)

    assert hidden.shape == (2, 7, TINY.d_model)
    assert logits.shape == (2, 7, TINY.vocab_size)


def test_init_scales_output_projections_by_depth():
    torch.manual_seed(0)
    config = dataclasses.replace(TINY, n_layers=8)
    model = Transformer(config)
    attn_out = model.blocks[0].attn.out_proj.weight.std().item()  # type: ignore[union-attr]
    q_proj = model.blocks[0].attn.q_proj.weight.std().item()  # type: ignore[union-attr]
    down = model.blocks[0].mlp.w_down.weight.std().item()  # type: ignore[union-attr]
    emb = model.token_emb.weight.std().item()

    assert q_proj == pytest.approx(0.02, rel=0.1)
    assert emb == pytest.approx(0.02, rel=0.1)
    assert attn_out == pytest.approx(0.02 / (2 * 8) ** 0.5, rel=0.1)
    assert down == pytest.approx(0.02 / (2 * 8) ** 0.5, rel=0.1)


def test_all_norm_weights_start_at_one():
    model = Transformer(TINY)
    norms = [p for name, p in model.named_parameters() if "ln" in name]

    assert len(norms) == 2 * TINY.n_layers + 1
    assert all(torch.equal(p, torch.ones_like(p)) for p in norms)


def test_forward_runs_under_bf16_autocast_on_cpu():
    torch.manual_seed(0)
    model = Transformer(TINY).eval()
    ids = torch.randint(0, TINY.vocab_size, (1, 8))
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model.logits(model(ids))

    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()


def _reference_attention(q, k, v):
    """Textbook causal attention with each kv head repeated for its group of query heads."""
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    t, s = q.shape[2], k.shape[2]
    future = torch.ones(t, s, dtype=torch.bool).triu(diagonal=s - t + 1)
    return scores.masked_fill(future, float("-inf")).softmax(dim=-1) @ v


@pytest.mark.parametrize(("t", "s"), [(5, 5), (2, 2), (1, 6)])
def test_attend_matches_textbook_grouped_attention(t, s):
    generator = torch.Generator().manual_seed(1)
    q = torch.randn(2, 6, t, 8, generator=generator)
    k = torch.randn(2, 3, s, 8, generator=generator)
    v = torch.randn(2, 3, s, 8, generator=generator)

    assert torch.allclose(attend(q, k, v), _reference_attention(q, k, v), atol=1e-6)


def test_attend_two_queries_cannot_see_the_second_key_from_the_first():
    q = torch.randn(1, 1, 2, 4)
    k = torch.randn(1, 1, 2, 4)
    v = torch.randn(1, 1, 2, 4)

    assert torch.allclose(attend(q, k, v)[:, :, 0], v[:, :, 0], atol=1e-6)


def test_attend_rejects_query_heads_that_do_not_group_over_kv_heads():
    with pytest.raises(CheckFailed, match=r"^6 query heads do not group over 4 kv heads$"):
        attend(torch.zeros(1, 6, 1, 4), torch.zeros(1, 4, 1, 4), torch.zeros(1, 4, 1, 4))


def test_attend_rejects_several_queries_over_a_longer_history():
    with pytest.raises(CheckFailed, match=r"^2 queries over 5 positions needs a mask this model does not build$"):
        attend(torch.zeros(1, 2, 2, 4), torch.zeros(1, 2, 5, 4), torch.zeros(1, 2, 5, 4))


def test_rope_tables_start_at_the_given_offset():
    cos, sin = rope_tables(5, 3, 8, 10000.0, torch.device("cpu"))
    first_cos, first_sin = rope_tables(0, 1, 8, 10000.0, torch.device("cpu"))
    whole_cos, whole_sin = rope_tables(0, 8, 8, 10000.0, torch.device("cpu"))

    assert torch.equal(cos, whole_cos[5:8])
    assert torch.equal(sin, whole_sin[5:8])
    assert torch.equal(first_cos, torch.ones(1, 8))
    assert torch.equal(first_sin, torch.zeros(1, 8))


def test_rope_tables_use_the_halves_layout_with_geometric_frequencies():
    cos, _ = rope_tables(1, 1, 8, 10000.0, torch.device("cpu"))
    expected_angles = 10000.0 ** (-torch.arange(0, 8, 2) / 8)

    assert torch.allclose(cos[0], torch.cat((expected_angles.cos(), expected_angles.cos())), atol=1e-6)


def test_rope_tables_reject_a_negative_offset_and_an_empty_length():
    with pytest.raises(CheckFailed, match=r"^offset must not be negative, got -1$"):
        rope_tables(-1, 1, 8, 10000.0, torch.device("cpu"))
    with pytest.raises(CheckFailed, match=r"^length must be at least 1, got 0$"):
        rope_tables(0, 0, 8, 10000.0, torch.device("cpu"))


def test_apply_rope_keeps_the_dtype_and_preserves_vector_length():
    x = torch.randn(1, 2, 3, 8, dtype=torch.bfloat16)
    cos, sin = rope_tables(0, 3, 8, 10000.0, torch.device("cpu"))

    rotated = apply_rope(x, cos, sin)

    assert rotated.dtype == torch.bfloat16
    assert torch.allclose(rotated.float().norm(dim=-1), x.float().norm(dim=-1), rtol=2e-2)


def test_apply_rope_rejects_tables_that_do_not_fit():
    cos, sin = rope_tables(0, 2, 8, 10000.0, torch.device("cpu"))
    with pytest.raises(CheckFailed, match=r"^tables \(2, 8\) do not fit x \(1, 1, 3, 8\)$"):
        apply_rope(torch.zeros(1, 1, 3, 8), cos, sin)
