"""Old checkpoint to this model's state dict, and the published weights format (safetensors plus config)."""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors.torch import (
    load_file,  # pyright: ignore[reportUnknownVariableType] -- stubs leave PathLike unparameterized
    save_file,  # pyright: ignore[reportUnknownVariableType] -- stubs leave PathLike unparameterized
)
from torch import Tensor

from packedlm.checks import require
from packedlm.config import ModelConfig
from packedlm.model import Transformer

__all__ = ["convert_old_state", "export_weights", "load_weights"]

WEIGHTS_NAME = "model.safetensors"
CONFIG_NAME = "config.json"
TOKENIZER_NAME = "tokenizer.json"


def _expected_old_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    d, ff = config.d_model, config.d_ff
    kv_rows = 2 * config.n_kv_heads * (d // config.n_heads)
    shapes: dict[str, tuple[int, ...]] = {
        "token_emb.weight": (config.vocab_size, d),
        "head.weight": (config.vocab_size, d),
        "ln_f.weight": (d,),
    }
    for n in range(config.n_layers):
        p = f"blocks.{n}."
        shapes[p + "ln1.weight"] = (d,)
        shapes[p + "ln2.weight"] = (d,)
        shapes[p + "attn.q_proj.weight"] = (d, d)
        shapes[p + "attn.kv_proj.weight"] = (kv_rows, d)
        shapes[p + "attn.out_proj.weight"] = (d, d)
        shapes[p + "mlp.w_gate.weight"] = (ff, d)
        shapes[p + "mlp.w_up.weight"] = (ff, d)
        shapes[p + "mlp.w_down.weight"] = (d, ff)
    return shapes


def convert_old_state(old: Mapping[str, Tensor], config: ModelConfig) -> dict[str, Tensor]:
    """Rename and split the old model's tensors into this model's layout.

    The old fused ``kv_proj`` has the key rows first and the value rows after them. ``head.weight`` must
    equal ``token_emb.weight`` (the new model has no head) and is dropped. A file that does not match
    the config exactly raises ValueError naming the tensor.
    """
    expected = _expected_old_shapes(config)
    missing = sorted(expected.keys() - old.keys())
    if missing:
        raise ValueError(f"missing tensors in the old state: {missing}")
    extra = sorted(old.keys() - expected.keys())
    if extra:
        raise ValueError(f"unexpected tensors in the old state: {extra}")
    for name, shape in expected.items():
        if tuple(old[name].shape) != shape:
            raise ValueError(f"{name} has shape {tuple(old[name].shape)}, expected {shape}")
    if not torch.equal(old["head.weight"], old["token_emb.weight"]):
        raise ValueError("head.weight differs from token_emb.weight; the new model ties them")

    kv_dim = config.n_kv_heads * (config.d_model // config.n_heads)
    new: dict[str, Tensor] = {}
    for name, tensor in old.items():
        if name == "head.weight":
            continue
        if name.endswith("attn.kv_proj.weight"):
            prefix = name.removesuffix("kv_proj.weight")
            new[prefix + "k_proj.weight"] = tensor[:kv_dim].clone()
            new[prefix + "v_proj.weight"] = tensor[kv_dim:].clone()
        else:
            new[name] = tensor
    # one head dropped, and each layer's kv matrix became two tensors
    require(len(new) == len(old) - 1 + config.n_layers, f"converted {len(old)} tensors into {len(new)}")
    return new


def export_weights(model: Transformer, tokenizer_path: Path, out_dir: Path) -> None:
    """Write model.safetensors, config.json and tokenizer.json into out_dir (created if needed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().contiguous() for name, tensor in model.state_dict().items()}
    save_file(state, out_dir / WEIGHTS_NAME, metadata={"format": "pt"})
    (out_dir / CONFIG_NAME).write_text(json.dumps(dataclasses.asdict(model.config), indent=2, sort_keys=True) + "\n")
    shutil.copyfile(tokenizer_path, out_dir / TOKENIZER_NAME)


def load_weights(directory: Path) -> Transformer:
    """Rebuild a Transformer from a directory written by export_weights."""
    fields = json.loads((directory / CONFIG_NAME).read_text())
    names = {field.name for field in dataclasses.fields(ModelConfig)}
    if fields.keys() != names:
        raise ValueError(
            f"{CONFIG_NAME} fields differ from ModelConfig: missing {sorted(names - fields.keys())}, "
            f"unexpected {sorted(fields.keys() - names)}"
        )
    fields["rope_theta"] = float(fields["rope_theta"])
    config = ModelConfig(**fields)
    with torch.device("meta"):
        model = Transformer(config)
    model.load_state_dict(load_file(directory / WEIGHTS_NAME), strict=True, assign=True)
    return model
