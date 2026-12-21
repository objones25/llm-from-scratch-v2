import json
from pathlib import Path

import pytest
from tokenizers import CompiledTokenizer, Tokenizer

from packedlm.chat import Message, encode_conversation, encode_conversations, format_prompt

ROOT = Path(__file__).resolve().parent.parent
END_ID = 1  # [PAD]


@pytest.fixture(scope="module")
def tok() -> CompiledTokenizer:
    return Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json")).compile()


def _ids(tok: CompiledTokenizer, text: str) -> list[int]:
    return tok.encode(text).ids


def test_only_assistant_turns_and_their_end_token_are_targets(tok: CompiledTokenizer):
    messages: list[Message] = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "Bye"},
        {"role": "assistant", "content": "Goodbye"},
    ]
    sys_ids = _ids(tok, "<|system|>\nBe brief.\n")
    user1 = _ids(tok, "<|user|>\nHi\n")
    asst1 = _ids(tok, "<|assistant|>\nHello\n")
    user2 = _ids(tok, "<|user|>\nBye\n")
    asst2 = _ids(tok, "<|assistant|>\nGoodbye\n")

    ids, is_target = encode_conversation(tok, messages, END_ID)

    assert ids == sys_ids + user1 + asst1 + [END_ID] + user2 + asst2 + [END_ID]
    expected_flags = (
        [False] * len(sys_ids + user1) + [True] * (len(asst1) + 1) + [False] * len(user2) + [True] * (len(asst2) + 1)
    )
    assert is_target == expected_flags


def test_assistant_header_is_a_target(tok: CompiledTokenizer):
    ids, is_target = encode_conversation(tok, [{"role": "assistant", "content": "x"}], END_ID)

    header = _ids(tok, "<|assistant|>\n")
    assert ids[: len(header)] == header
    assert is_target[: len(header)] == [True] * len(header)


def test_encoding_matches_the_old_repo_on_a_multi_turn_example(tok: CompiledTokenizer):
    fixture = json.loads((ROOT / "tests" / "fixtures" / "old_chat.json").read_text(encoding="utf-8"))

    ids, is_target = encode_conversation(tok, fixture["messages"], END_ID)

    assert ids == fixture["ids"]
    assert is_target == fixture["is_target"]


def test_conversation_with_no_assistant_turn_has_no_targets(tok: CompiledTokenizer):
    _, is_target = encode_conversation(tok, [{"role": "user", "content": "Hi"}], END_ID)

    assert not any(is_target)


def test_format_prompt_opens_the_assistant_turn():
    assert format_prompt("What?") == "<|user|>\nWhat?\n<|assistant|>\n"


def test_batch_encoding_equals_encoding_each_conversation_alone(tok: CompiledTokenizer):
    fixture = json.loads((ROOT / "tests" / "fixtures" / "old_chat.json").read_text(encoding="utf-8"))
    conversations: list[list[Message]] = [
        fixture["messages"],
        [{"role": "user", "content": "Only a question."}],
        [],
        [{"role": "assistant", "content": "x"}, {"role": "user", "content": "caf\u00e9"}],
    ]

    batch = encode_conversations(tok, conversations, END_ID)

    assert batch == [encode_conversation(tok, messages, END_ID) for messages in conversations]
