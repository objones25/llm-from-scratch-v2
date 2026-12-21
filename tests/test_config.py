import dataclasses

import pytest

from packedlm.checks import CheckFailed
from packedlm.config import MODEL_479M, ModelConfig, config_hash

TINY = ModelConfig(vocab_size=512, d_model=160, n_layers=3, n_heads=10, n_kv_heads=2, d_ff=426, rope_theta=10000.0)

CHANGED_FIELD_VALUES = {
    "vocab_size": 513,
    "d_model": 320,
    "n_layers": 4,
    "n_heads": 20,
    "n_kv_heads": 5,
    "d_ff": 427,
    "rope_theta": 500000.0,
}


def test_479m_config_matches_the_design_values():
    assert (
        ModelConfig(
            vocab_size=32768, d_model=1440, n_layers=20, n_heads=20, n_kv_heads=4, d_ff=3840, rope_theta=10000.0
        )
        == MODEL_479M
    )


def test_config_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        TINY.n_layers = 4  # type: ignore[misc]


def test_config_fields_are_all_covered_by_the_hash_test_table():
    assert set(CHANGED_FIELD_VALUES) == {f.name for f in dataclasses.fields(ModelConfig)}


@pytest.mark.parametrize("field", sorted(CHANGED_FIELD_VALUES))
def test_config_hash_changes_when_any_field_changes(field):
    changed = dataclasses.replace(TINY, **{field: CHANGED_FIELD_VALUES[field]})
    assert config_hash(changed) != config_hash(TINY)


def test_config_hash_is_stable_for_equal_configs():
    assert config_hash(TINY) == config_hash(dataclasses.replace(TINY))


def test_config_hash_is_a_sha256_hex_digest():
    digest = config_hash(TINY)
    assert len(digest) == 64
    assert set(digest) <= set("0123456789abcdef")


def test_config_hash_of_several_configs_differs_from_one_alone():
    assert config_hash(TINY, MODEL_479M) != config_hash(TINY)


def test_config_hash_depends_on_the_order_of_the_configs():
    assert config_hash(TINY, MODEL_479M) != config_hash(MODEL_479M, TINY)


def test_config_hash_rejects_a_value_that_is_not_a_dataclass_instance():
    with pytest.raises(CheckFailed, match=r"^config_hash needs dataclass instances, got dict$"):
        config_hash({"d_model": 1})


def test_config_hash_rejects_a_dataclass_type_instead_of_an_instance():
    with pytest.raises(CheckFailed, match=r"^config_hash needs dataclass instances, got type$"):
        config_hash(ModelConfig)


def test_config_hash_rejects_no_configs():
    with pytest.raises(CheckFailed, match=r"^config_hash needs at least one config$"):
        config_hash()
