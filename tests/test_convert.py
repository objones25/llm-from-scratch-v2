import dataclasses
import json
from pathlib import Path

import pytest
import torch
from torch import Tensor

from packedlm.config import ModelConfig, config_hash
from packedlm.convert import convert_old_state, export_weights, load_weights
from packedlm.model import Transformer

# The fused kv matrix has 8 rows (2 * 1 kv head * head_dim 4); no other tensor has that many.
SMALL = ModelConfig(vocab_size=48, d_model=16, n_layers=2, n_heads=4, n_kv_heads=1, d_ff=24, rope_theta=10000.0)
KV_DIM = SMALL.n_kv_heads * (SMALL.d_model // SMALL.n_heads)


def _old_state(config: ModelConfig) -> dict[str, Tensor]:
    gen = torch.Generator().manual_seed(0)
    d, kv, ff = config.d_model, 2 * config.n_kv_heads * (config.d_model // config.n_heads), config.d_ff

    def rand(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=gen)

    emb = rand(config.vocab_size, d)
    state = {"token_emb.weight": emb, "head.weight": emb.clone(), "ln_f.weight": rand(d)}
    for n in range(config.n_layers):
        p = f"blocks.{n}."
        state[p + "ln1.weight"] = rand(d)
        state[p + "ln2.weight"] = rand(d)
        state[p + "attn.q_proj.weight"] = rand(d, d)
        state[p + "attn.kv_proj.weight"] = rand(kv, d)
        state[p + "attn.out_proj.weight"] = rand(d, d)
        state[p + "mlp.w_gate.weight"] = rand(ff, d)
        state[p + "mlp.w_up.weight"] = rand(ff, d)
        state[p + "mlp.w_down.weight"] = rand(d, ff)
    return state


def test_splits_fused_key_value_projection():
    old = _old_state(SMALL)

    new = convert_old_state(old, SMALL)

    fused = old["blocks.1.attn.kv_proj.weight"]
    assert new["blocks.1.attn.k_proj.weight"].shape == (KV_DIM, SMALL.d_model)
    assert torch.equal(new["blocks.1.attn.k_proj.weight"], fused[:KV_DIM])
    assert torch.equal(new["blocks.1.attn.v_proj.weight"], fused[KV_DIM:])


def test_converted_state_has_exactly_the_models_names_and_shapes_and_no_head():
    new = convert_old_state(_old_state(SMALL), SMALL)

    expected = {name: tuple(t.shape) for name, t in Transformer(SMALL).state_dict().items()}
    assert {name: tuple(t.shape) for name, t in new.items()} == expected
    assert "head.weight" not in new


def test_conversion_does_not_change_the_old_state():
    old = _old_state(SMALL)
    before = {name: t.clone() for name, t in old.items()}

    convert_old_state(old, SMALL)

    assert old.keys() == before.keys()
    assert all(torch.equal(old[name], before[name]) for name in before)


def test_rejects_unmapped_tensor():
    old = _old_state(SMALL)
    old["blocks.0.attn.bias"] = torch.zeros(3)

    with pytest.raises(ValueError, match=r"unexpected.*blocks\.0\.attn\.bias"):
        convert_old_state(old, SMALL)


@pytest.mark.parametrize("name", ["blocks.1.mlp.w_up.weight", "ln_f.weight", "head.weight", "token_emb.weight"])
def test_rejects_missing_tensor(name: str):
    old = _old_state(SMALL)
    del old[name]

    with pytest.raises(ValueError, match=f"missing.*{name}"):
        convert_old_state(old, SMALL)


def test_rejects_tied_weights_that_differ():
    old = _old_state(SMALL)
    old["head.weight"] = old["head.weight"] + 1e-3

    with pytest.raises(ValueError, match=r"head\.weight.*token_emb\.weight"):
        convert_old_state(old, SMALL)


@pytest.mark.parametrize(
    "name",
    ["blocks.0.attn.kv_proj.weight", "blocks.1.attn.q_proj.weight", "blocks.0.mlp.w_down.weight", "ln_f.weight"],
)
def test_rejects_a_wrong_shape_and_names_the_tensor(name: str):
    old = _old_state(SMALL)
    old[name] = torch.zeros(*old[name].shape[:-1], old[name].shape[-1] + 1)

    with pytest.raises(ValueError, match=name.replace(".", r"\.")):
        convert_old_state(old, SMALL)


def _logits(model: Transformer, ids: Tensor) -> Tensor:
    with torch.no_grad():
        return model.logits(model.eval()(ids))


def test_export_then_load_gives_identical_logits(tmp_path: Path):
    model = Transformer(SMALL)
    model.load_state_dict(convert_old_state(_old_state(SMALL), SMALL))
    tokenizer = tmp_path / "source_tokenizer.json"
    tokenizer.write_bytes(b'{"not": "a real tokenizer"}')
    ids = torch.randint(0, SMALL.vocab_size, (2, 7), generator=torch.Generator().manual_seed(1))

    export_weights(model, tokenizer, tmp_path / "out")
    loaded = load_weights(tmp_path / "out")

    assert torch.equal(_logits(model, ids), _logits(loaded, ids))
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
    ]
    assert (tmp_path / "out" / "tokenizer.json").read_bytes() == tokenizer.read_bytes()


def test_config_hash_survives_the_round_trip(tmp_path: Path):
    tokenizer = tmp_path / "t.json"
    tokenizer.write_text("{}")

    export_weights(Transformer(SMALL), tokenizer, tmp_path / "out")

    loaded = load_weights(tmp_path / "out")
    assert config_hash(loaded.config) == config_hash(SMALL)
    assert isinstance(loaded.config.rope_theta, float)


def test_load_makes_a_float_of_an_integer_rope_theta(tmp_path: Path):
    tokenizer = tmp_path / "t.json"
    tokenizer.write_text("{}")
    export_weights(Transformer(SMALL), tokenizer, tmp_path / "out")
    config_path = tmp_path / "out" / "config.json"
    fields = json.loads(config_path.read_text())
    fields["rope_theta"] = 10000
    config_path.write_text(json.dumps(fields))

    loaded = load_weights(tmp_path / "out")

    assert isinstance(loaded.config.rope_theta, float)
    assert config_hash(loaded.config) == config_hash(SMALL)


def test_load_rejects_a_config_with_unknown_or_missing_fields(tmp_path: Path):
    tokenizer = tmp_path / "t.json"
    tokenizer.write_text("{}")
    export_weights(Transformer(SMALL), tokenizer, tmp_path / "out")
    config_path = tmp_path / "out" / "config.json"
    fields = json.loads(config_path.read_text())
    config_path.write_text(json.dumps({**fields, "dropout": 0.0}))

    with pytest.raises(ValueError, match="dropout"):
        load_weights(tmp_path / "out")

    del fields["d_ff"]
    config_path.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match="d_ff"):
        load_weights(tmp_path / "out")


def test_load_rejects_weights_that_do_not_fit_the_config(tmp_path: Path):
    tokenizer = tmp_path / "t.json"
    tokenizer.write_text("{}")
    export_weights(Transformer(SMALL), tokenizer, tmp_path / "out")
    config_path = tmp_path / "out" / "config.json"
    wider = dataclasses.replace(SMALL, d_ff=SMALL.d_ff + 2)
    config_path.write_text(json.dumps(dataclasses.asdict(wider)))

    with pytest.raises(RuntimeError, match="mlp"):
        load_weights(tmp_path / "out")
