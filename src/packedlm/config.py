"""Model configuration and the hash that identifies a configuration."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass

from packedlm.checks import require

__all__ = ["MODEL_479M", "ModelConfig", "config_hash"]


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    rope_theta: float

    def __post_init__(self) -> None:
        for name in ("vocab_size", "d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff"):
            value = getattr(self, name)
            require(value > 0, f"{name} must be positive, got {value}")
        require(self.rope_theta > 0, f"rope_theta must be positive, got {self.rope_theta}")
        require(self.d_model % self.n_heads == 0, f"n_heads {self.n_heads} must divide d_model {self.d_model}")
        require(self.n_heads % self.n_kv_heads == 0, f"n_kv_heads {self.n_kv_heads} must divide n_heads {self.n_heads}")
        require(
            (self.d_model // self.n_heads) % 2 == 0, f"head_dim {self.d_model // self.n_heads} must be even for RoPE"
        )


MODEL_479M = ModelConfig(
    vocab_size=32768, d_model=1440, n_layers=20, n_heads=20, n_kv_heads=4, d_ff=3840, rope_theta=10000.0
)


def config_hash(*configs: object) -> str:
    """SHA-256 of the sorted-key JSON of each config's fields, in the order given."""
    require(len(configs) > 0, "config_hash needs at least one config")
    for config in configs:
        require(
            dataclasses.is_dataclass(config) and not isinstance(config, type),
            f"config_hash needs dataclass instances, got {type(config).__name__}",
        )
    fields = [dataclasses.asdict(config) for config in configs]  # type: ignore[arg-type]
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
