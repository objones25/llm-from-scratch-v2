"""The teacher stage's pure parts: which prompts are used, which answers are kept, and when to stop."""

import json
import time
from pathlib import Path

import pytest

from packedlm.teacher import (
    CHUNK_PROMPTS,
    SOURCES,
    Prompt,
    TeacherError,
    chunk_path,
    done_chunks,
    keep_answer,
    read_answers,
    select_prompts,
    time_for_chunk,
    write_chunk,
)

WILDCHAT = "ai2-adapt-dev/tulu_v3.9_wildchat_100k"
AYA = "ai2-adapt-dev/tulu_v3.9_aya_100k"


def _row(i: int, text: str, source: str = WILDCHAT, role: str = "user") -> tuple[str, str, object]:
    return (f"id-{i}", source, [{"role": role, "content": text}, {"role": "assistant", "content": "old answer"}])


def test_only_the_chosen_sources_are_used() -> None:
    assert WILDCHAT in SOURCES
    assert AYA not in SOURCES
    prompts = select_prompts([_row(0, "Tell me a joke.", AYA), _row(1, "Explain rain.")], exclude=frozenset())
    assert [p.text for p in prompts] == ["Explain rain."]


def test_the_prompt_is_the_first_user_turn_and_a_system_turn_first_is_skipped() -> None:
    rows = [
        (
            "a",
            WILDCHAT,
            [
                {"role": "user", "content": "  First question  "},
                {"role": "assistant", "content": "x"},
                {"role": "user", "content": "Second"},
            ],
        ),
        ("b", WILDCHAT, [{"role": "system", "content": "be terse"}, {"role": "user", "content": "Hi"}]),
    ]
    assert [p.text for p in select_prompts(rows, exclude=frozenset())] == ["First question"]


def test_long_mostly_non_english_excluded_and_duplicate_prompts_are_dropped() -> None:
    rows = [
        _row(0, "x" * 2001),
        _row(1, "这是一个中文问题请回答"),
        _row(6, "je dois faire une piece de theatre, tu dois jouer une personne"),
        _row(2, "What is the capital of France?"),
        _row(3, "Why is the sky blue?"),
        _row(4, "Why is the sky blue?"),
        _row(5, "   "),
    ]
    prompts = select_prompts(rows, exclude=frozenset({"What is the capital of France?"}))
    assert [p.text for p in prompts] == ["Why is the sky blue?"]
    assert prompts[0].id == "id-3"


def test_selection_is_a_seeded_shuffle_that_does_not_depend_on_anything_else() -> None:
    rows = [_row(i, f"Question number {i}?") for i in range(50)]
    first = select_prompts(rows, exclude=frozenset())
    assert first == select_prompts(rows, exclude=frozenset())
    assert sorted(p.id for p in first) == sorted(f"id-{i}" for i in range(50))
    assert [p.id for p in first] != [f"id-{i}" for i in range(50)]


def test_a_malformed_message_list_is_an_error_not_a_skip() -> None:
    with pytest.raises(TeacherError, match="id-0"):
        select_prompts([("id-0", WILDCHAT, "not a list")], exclude=frozenset())


@pytest.mark.parametrize(
    ("text", "finish", "kept"),
    [
        ("Rain forms when water vapour condenses.", "stop", True),
        ("Rain forms when water vapour", "length", False),
        ("   ", "stop", False),
        ("I am OLMo, a model from Ai2.", "stop", False),
        ("I'm Tülu, an assistant.", "stop", False),
        ("The Allen Institute studies brains.", "stop", False),
        ("A tulip is a flower.", "stop", True),
    ],
)
def test_only_finished_answers_that_do_not_name_the_teacher_are_kept(text: str, finish: str, kept: bool) -> None:
    assert keep_answer(text, finish) is kept


def test_the_first_chunk_needs_a_fixed_reserve_and_later_ones_need_the_last_chunk_time_with_margin() -> None:
    assert not time_for_chunk(599.0, None)
    assert time_for_chunk(601.0, None)
    assert time_for_chunk(126.0, 100.0)
    assert not time_for_chunk(124.0, 100.0)


def test_chunks_are_written_whole_and_found_again(tmp_path: Path) -> None:
    prompts = [Prompt("a", WILDCHAT, "Why?"), Prompt("b", WILDCHAT, "How?")]
    write_chunk(tmp_path, 3, prompts, [("Because.", "stop", 2), ("Like this", "length", 1024)])
    assert done_chunks(tmp_path) == {3}
    assert not list(tmp_path.glob("*.tmp"))
    records = [json.loads(line) for line in chunk_path(tmp_path, 3).read_text().splitlines()]
    assert records[1] == {
        "id": "b",
        "source": WILDCHAT,
        "prompt": "How?",
        "answer": "Like this",
        "finish_reason": "length",
        "n_tokens": 1024,
    }


def test_a_chunk_with_a_missing_answer_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TeacherError, match="2 prompts but 1 answers"):
        write_chunk(tmp_path, 0, [Prompt("a", WILDCHAT, "x"), Prompt("b", WILDCHAT, "y")], [("z", "stop", 1)])


def test_read_answers_yields_only_kept_answers_in_chunk_order(tmp_path: Path) -> None:
    write_chunk(tmp_path, 1, [Prompt("c", WILDCHAT, "Third?")], [("Three.", "stop", 2)])
    write_chunk(
        tmp_path,
        0,
        [Prompt("a", WILDCHAT, "First?"), Prompt("b", WILDCHAT, "Second?")],
        [("One.", "stop", 2), ("Tw", "length", 1024)],
    )
    kept = list(read_answers(tmp_path))
    assert [(chunk, row, prompt, answer) for chunk, row, prompt, answer in kept] == [
        (0, 0, "First?", "One."),
        (1, 0, "Third?", "Three."),
    ]


def test_read_answers_refuses_an_empty_folder(tmp_path: Path) -> None:
    with pytest.raises(TeacherError, match="no answer chunks"):
        list(read_answers(tmp_path))


def test_chunk_size_keeps_a_chunk_to_a_few_minutes_of_generation() -> None:
    assert 1024 <= CHUNK_PROMPTS <= 16384


# --- The generation loop, with a fake vLLM ----------------------------------------------------------------------


class _Completion:
    def __init__(self, text: str) -> None:
        self.text = text
        self.finish_reason = "stop"
        self.token_ids = text.split()


class _Output:
    def __init__(self, text: str) -> None:
        self.outputs = [_Completion(text)]


class _FakeVllm:
    """``vllm`` with an ``LLM`` whose ``chat`` answers each prompt with "answer to <prompt>"."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, object]]] = []
        fake = self

        class LLM:
            def __init__(self, **kwargs: object) -> None:
                fake.engine = kwargs

            def chat(self, conversations: list[list[dict[str, str]]], params: dict[str, object], **_: object):
                texts = [c[0]["content"] for c in conversations]
                fake.calls.append((texts, params))
                return [_Output(f"answer to {t}") for t in texts]

        self.LLM = LLM
        self.SamplingParams = dict
        self.engine: dict[str, object] = {}


@pytest.fixture
def fake_teacher(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[_FakeVllm, Path]:
    from packedlm import teacher

    vllm = _FakeVllm()

    def module(name: str) -> object:
        assert name == "vllm", name
        return vllm

    monkeypatch.setattr(teacher, "_module", module)
    monkeypatch.setattr(teacher, "_source_rows", lambda: iter([_row(i, f"Question {i}?") for i in range(10)]))
    monkeypatch.setattr(teacher, "CHUNK_PROMPTS", 4)
    comparison = tmp_path / "comparison_prompts.json"
    comparison.write_text(json.dumps(["Compare me?", "Question 3?"]))
    return vllm, comparison


def test_generate_answers_comparison_prompts_greedily_then_every_chunk(
    fake_teacher: tuple[_FakeVllm, Path], tmp_path: Path
):
    from packedlm import teacher

    vllm, comparison = fake_teacher
    summary = teacher.generate(tmp_path / "out", time.time() + 3600, comparison)

    assert vllm.engine["model"] == teacher.TEACHER_REPO
    assert vllm.engine["revision"] == teacher.TEACHER_REVISION
    first_texts, first_params = vllm.calls[0]
    assert first_texts == ["Compare me?", "Question 3?"]
    assert first_params == pytest.approx({"temperature": 0.0, "max_tokens": teacher.MAX_NEW_TOKENS})
    assert all(params["temperature"] == pytest.approx(teacher.TEMPERATURE) for _, params in vllm.calls[1:])
    comparison_out = json.loads((tmp_path / "out" / "comparison.json").read_text())
    assert comparison_out[0] == {
        "prompt": "Compare me?",
        "answer": "answer to Compare me?",
        "finish_reason": "stop",
        "n_tokens": 4,
    }
    assert done_chunks(tmp_path / "out" / "answers") == {0, 1, 2}
    assert summary["prompts_selected"] == 9  # the comparison prompt "Question 3?" is excluded
    assert summary["answers_kept"] == 9
    assert summary["chunks_done"] == summary["chunks_total"] == 3


def test_generate_resumes_after_the_last_whole_chunk_without_redoing_anything(
    fake_teacher: tuple[_FakeVllm, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from packedlm import teacher

    vllm, comparison = fake_teacher
    teacher.generate(tmp_path / "out", time.time() + 3600, comparison)
    chunk1 = chunk_path(tmp_path / "out" / "answers", 1)
    chunk1.unlink()
    vllm.calls.clear()
    monkeypatch.setattr(teacher, "_source_rows", lambda: pytest.fail("prompts are read from prompts.jsonl on a rerun"))

    summary = teacher.generate(tmp_path / "out", time.time() + 3600, comparison)

    assert len(vllm.calls) == 1  # only chunk 1; the comparison answers and chunks 0 and 2 exist
    assert chunk1.exists()
    assert summary["chunks_done"] == 3


def test_generate_stops_before_a_chunk_that_would_not_fit_and_fails_when_none_was_done(
    fake_teacher: tuple[_FakeVllm, Path], tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    from packedlm import teacher

    vllm, comparison = fake_teacher
    with pytest.raises(TeacherError, match="no chunk was generated before the deadline"):
        teacher.generate(tmp_path / "out", time.time() + 60, comparison)
    assert len(vllm.calls) == 1  # the comparison prompts only

    code = teacher.main(
        [
            "generate",
            "--out",
            str(tmp_path / "out2"),
            "--deadline-epoch",
            str(time.time() + 60),
            "--comparison-prompts",
            str(comparison),
        ]
    )
    assert code == 1
    assert "no chunk was generated" in caplog.text


def test_generate_stops_after_the_chunks_that_fit(
    fake_teacher: tuple[_FakeVllm, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from packedlm import teacher

    _, comparison = fake_teacher
    answers_wanted = iter([True, False])

    def fits(_seconds_left: float, _last_chunk_s: float | None) -> bool:
        return next(answers_wanted)

    monkeypatch.setattr(teacher, "time_for_chunk", fits)

    summary = teacher.generate(tmp_path / "out", time.time() + 3600, comparison)

    assert summary["chunks_done"] == 1
    assert summary["chunks_total"] == 3
    assert summary["answers_kept"] == 4
