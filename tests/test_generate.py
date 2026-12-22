import pytest
import torch

from packedlm.checks import CheckFailed
from packedlm.config import ModelConfig
from packedlm.generate import generate_greedy
from packedlm.model import Transformer

CONFIG = ModelConfig(vocab_size=32, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=24, rope_theta=10000.0)
PROMPT = [3, 7, 1, 9]


def _model() -> Transformer:
    torch.manual_seed(0)
    return Transformer(CONFIG)


def _uncached_greedy(model: Transformer, prompt: list[int], count: int) -> list[int]:
    """The reference: a full forward pass over everything so far, once per new token."""
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(count):
            logits = model.logits(model(torch.tensor([ids]))[:, -1])
            ids.append(int(logits.argmax(dim=-1)))
    return ids[len(prompt) :]


def test_cached_greedy_equals_a_full_forward_per_token():
    model = _model()

    assert generate_greedy(model, PROMPT, 6, end_id=CONFIG.vocab_size - 1) == _uncached_greedy(model, PROMPT, 6)


def test_a_shorter_request_is_a_prefix_of_a_longer_one():
    model = _model()
    long = generate_greedy(model, PROMPT, 7, end_id=31)

    assert generate_greedy(model, PROMPT, 3, end_id=31) == long[:3]


def test_generation_stops_before_the_end_token_and_leaves_it_out():
    model = _model()
    reference = _uncached_greedy(model, PROMPT, 5)
    end_id = reference[2]
    expected = reference[: reference.index(end_id)]

    assert generate_greedy(model, PROMPT, 5, end_id=end_id) == expected


def test_an_immediate_end_token_gives_an_empty_answer():
    model = _model()
    first = _uncached_greedy(model, PROMPT, 1)[0]

    assert generate_greedy(model, PROMPT, 5, end_id=first) == []


def test_exactly_max_new_tokens_are_produced_when_no_end_token_appears():
    model = _model()
    reference = _uncached_greedy(model, PROMPT, 4)
    end_id = next(t for t in range(CONFIG.vocab_size) if t not in reference)

    assert len(generate_greedy(model, PROMPT, 4, end_id=end_id)) == 4


def test_the_model_and_its_training_flag_are_left_as_they_were():
    model = _model()
    model.train()
    before = [p.clone() for p in model.parameters()]

    generate_greedy(model, PROMPT, 3, end_id=31)

    assert model.training
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize(("prompt", "count"), [([], 3), (PROMPT, 0)])
def test_an_empty_prompt_or_no_new_tokens_is_refused(prompt, count):
    with pytest.raises(CheckFailed, match="at least"):
        generate_greedy(_model(), prompt, count, end_id=31)


def test_a_one_token_prompt_and_a_single_new_token_are_accepted():
    model = _model()

    assert generate_greedy(model, [5], 1, end_id=31) == _uncached_greedy(model, [5], 1)
