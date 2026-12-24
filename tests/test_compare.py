import dataclasses
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given
from hypothesis import strategies as st
from tokenizers import CompiledTokenizer, Tokenizer, models, pre_tokenizers

from packedlm.compare import (
    CompareError,
    compare_weights,
    continuation_logprobs,
    load_teacher,
    main,
    pieces,
    trace_greedy,
)
from packedlm.config import ModelConfig
from packedlm.convert import export_weights
from packedlm.generate import generate_greedy
from packedlm.model import Transformer

CONFIG = ModelConfig(vocab_size=32, d_model=16, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=24, rope_theta=10000.0)
PROMPT = [3, 7, 1, 9]
CPU = torch.device("cpu")


def _model() -> Transformer:
    torch.manual_seed(0)
    return Transformer(CONFIG)


def _log_probs_after(model: Transformer, ids: list[int]) -> torch.Tensor:
    """The reference: next-token log-probabilities from a full forward pass over ``ids``."""
    with torch.no_grad():
        return F.log_softmax(model.logits(model(torch.tensor([ids]))[:, -1]).float(), dim=-1)[0]


# --- trace_greedy --------------------------------------------------------------------------------------------


def test_trace_follows_the_same_tokens_as_greedy_generation():
    model = _model()
    expected = generate_greedy(model, PROMPT, 6, end_id=31)

    trace = trace_greedy(model, PROMPT, 6, end_id=31, top_k=3)

    assert trace.ids == expected


def test_each_step_records_the_log_probability_entropy_and_top_choices_of_a_full_forward_pass():
    model = _model()
    trace = trace_greedy(model, PROMPT, 5, end_id=31, top_k=3)

    ids = list(PROMPT)
    for step, token in enumerate(trace.ids):
        reference = _log_probs_after(model, ids)
        assert trace.logprobs[step] == pytest.approx(float(reference[token]), abs=1e-5)
        entropy = -float((reference.exp() * reference).sum())
        assert trace.entropies[step] == pytest.approx(entropy, abs=1e-5)
        best = reference.topk(3)
        assert [t for t, _ in trace.top[step]] == best.indices.tolist()
        assert [lp for _, lp in trace.top[step]] == pytest.approx(best.values.tolist(), abs=1e-5)
        assert trace.top[step][0][0] == token  # greedy: the chosen token is the most likely one
        ids.append(token)


def test_a_trace_that_meets_the_end_token_is_marked_stopped_and_leaves_it_out():
    model = _model()
    free = trace_greedy(model, PROMPT, 5, end_id=31, top_k=2)
    end_id = free.ids[2]

    trace = trace_greedy(model, PROMPT, 5, end_id=end_id, top_k=2)

    assert trace.stopped
    assert trace.ids == free.ids[: free.ids.index(end_id)]
    assert len(trace.logprobs) == len(trace.entropies) == len(trace.top) == len(trace.ids)


def test_a_trace_cut_at_the_token_limit_is_not_stopped():
    model = _model()
    free = trace_greedy(model, PROMPT, 4, end_id=31, top_k=2)
    unused = next(t for t in range(CONFIG.vocab_size) if t not in free.ids)

    trace = trace_greedy(model, PROMPT, 4, end_id=unused, top_k=2)

    assert not trace.stopped
    assert len(trace.ids) == 4


def test_trace_leaves_the_model_and_its_training_flag_alone():
    model = _model()
    model.train()
    before = [p.clone() for p in model.parameters()]

    trace_greedy(model, PROMPT, 3, end_id=31, top_k=2)

    assert model.training
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))


# --- continuation_logprobs -----------------------------------------------------------------------------------


def test_continuation_log_probabilities_equal_one_full_forward_pass_per_token():
    model = _model()
    continuation = [4, 4, 12, 0]

    scored = continuation_logprobs(model, PROMPT, continuation)

    ids = list(PROMPT)
    for position, token in enumerate(continuation):
        assert scored[position] == pytest.approx(float(_log_probs_after(model, ids)[token]), abs=1e-5)
        ids.append(token)


def test_continuation_of_the_models_own_greedy_answer_scores_what_the_trace_recorded():
    model = _model()
    trace = trace_greedy(model, PROMPT, 5, end_id=31, top_k=1)

    assert continuation_logprobs(model, PROMPT, trace.ids) == pytest.approx(trace.logprobs, abs=1e-5)


def test_continuation_needs_a_context_and_at_least_one_token():
    with pytest.raises(CompareError, match="context"):
        continuation_logprobs(_model(), [], [1])
    with pytest.raises(CompareError, match="continuation"):
        continuation_logprobs(_model(), PROMPT, [])


# --- pieces --------------------------------------------------------------------------------------------------


def _byte_alphabet() -> list[str]:
    """GPT-2's printable stand-in for each byte, which byte-level BPE vocabularies are written in."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extra = iter(range(256, 512))
    return [chr(b) if b in printable else chr(next(extra)) for b in range(256)]


def _byte_level_tokenizer() -> CompiledTokenizer:
    """Single bytes only, so a character of two or more UTF-8 bytes always spans several tokens."""
    spec = {
        "version": "1.0",
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "vocab": {c: i for i, c in enumerate(_byte_alphabet())}, "merges": []},
    }
    return Tokenizer.from_str(json.dumps(spec)).compile()


BYTE_TOKENIZER = _byte_level_tokenizer()


@given(st.text(max_size=40))
def test_pieces_join_to_the_decoded_text_even_when_a_character_spans_tokens(text):
    ids = BYTE_TOKENIZER.encode(text).ids

    parts = pieces(ids, BYTE_TOKENIZER.decode)

    assert len(parts) == len(ids)
    assert "".join(parts) == BYTE_TOKENIZER.decode(ids)


def test_a_character_split_across_tokens_appears_whole_on_its_last_token():
    ids = BYTE_TOKENIZER.encode("é!").ids

    assert pieces(ids, BYTE_TOKENIZER.decode) == ["", "é", "!"]


def test_pieces_refuses_a_decoder_whose_prefixes_do_not_add_up():
    with pytest.raises(CompareError, match="prefix"):
        pieces([1, 2], lambda ids: "xy" if len(ids) == 1 else "z")


# --- load_teacher --------------------------------------------------------------------------------------------


def _teacher_file(path: Path, prompts: list[str], **override: object) -> Path:
    rows = [{"prompt": p, "answer": f"answer {p}", "finish_reason": "stop", "n_tokens": 2} for p in prompts]
    rows[0].update(override)
    path.write_text(json.dumps(rows))
    return path


def test_load_teacher_returns_the_answers_in_prompt_order(tmp_path):
    path = _teacher_file(tmp_path / "t.json", ["a", "b"])

    assert load_teacher(path, ["a", "b"]) == ["answer a", "answer b"]


@pytest.mark.parametrize(
    ("prompts", "override", "match"),
    [
        (["b", "a"], {}, "prompt 0"),
        (["a"], {}, "1 prompts"),
        (["a", "b"], {"finish_reason": "length"}, "did not finish"),
        (["a", "b"], {"answer": "  "}, "empty"),
    ],
)
def test_load_teacher_refuses_a_file_that_does_not_answer_these_prompts_in_full(tmp_path, prompts, override, match):
    path = _teacher_file(tmp_path / "t.json", ["a", "b"], **override)

    with pytest.raises(CompareError, match=match):
        load_teacher(path, prompts)


# --- the result file -----------------------------------------------------------------------------------------

WORDS = ["[UNK]", "[PAD]", *"abcdefghijklmnopqrstuvwxyz"[:20]]
GIT = shutil.which("git") or "git"


def _repo(path: Path) -> Path:
    path.mkdir()
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "first"]):
        subprocess.run(  # noqa: S603 -- fixed argv, tmp repo
            [GIT, "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.com", *args], check=True
        )
    return path


def _weights(directory: Path) -> Path:
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))  # noqa: S106 -- a tokenizer token, not a password
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(directory / "tok.json"))
    model = Transformer(dataclasses.replace(CONFIG, vocab_size=len(WORDS)))
    export_weights(model, directory / "tok.json", directory / "weights")
    return directory / "weights"


def test_result_file_holds_a_trace_and_the_teacher_scores_for_every_prompt(tmp_path):
    prompts = ["a b", "c d"]
    teacher = _teacher_file(tmp_path / "teacher.json", prompts)
    out = tmp_path / "compare.json"

    compare_weights(
        _weights(tmp_path),
        out,
        repo=_repo(tmp_path / "repo"),
        name="sft",
        prompts=prompts,
        teacher_path=teacher,
        allow_dirty=False,
        max_new_tokens=3,
        device=CPU,
    )

    result = json.loads(out.read_text())
    assert result["name"] == "sft"
    assert result["script"] == "python -m packedlm.compare"
    assert result["max_new_tokens"] == 3
    answers = result["answers"]
    assert [a["prompt"] for a in answers] == prompts
    assert all(len(a["tokens"]) == len(a["logprob"]) == len(a["entropy"]) == len(a["top"]) for a in answers)
    assert all("".join(a["tokens"]) == a["answer"] for a in answers)
    assert all(len(a["teacher_logprob"]) == len(a["teacher_tokens"]) + 1 for a in answers)  # and the end token
    assert all(lp <= 0 for a in answers for lp in a["teacher_logprob"])
    teacher_scores = [lp for a in answers for lp in a["teacher_logprob"]]
    assert result["summary"]["teacher_nll"] == pytest.approx(-sum(teacher_scores) / len(teacher_scores), abs=1e-3)
    assert math.isfinite(result["summary"]["mean_entropy"])
    assert result["git_dirty"] is False


def test_main_refuses_a_name_that_is_not_a_plain_label(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "--weights",
                str(tmp_path),
                "--name",
                "../x",
                "--prompts",
                str(tmp_path / "p.json"),
                "--teacher",
                str(tmp_path / "t.json"),
                "--out",
                str(tmp_path / "o.json"),
            ]
        )
