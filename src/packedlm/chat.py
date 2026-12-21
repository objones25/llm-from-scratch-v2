"""Chat format and target masks.

The format matches the old run: each turn is ``<|role|>\\n{content}\\n`` and is encoded on its own. Only
assistant turns, their ``<|assistant|>\\n`` header and one end token after each are training targets.
"""

from collections.abc import Sequence
from typing import TypedDict

from tokenizers import CompiledTokenizer

ASSISTANT = "assistant"


class Message(TypedDict):
    role: str
    content: str


def _format_turn(role: str, content: str) -> str:
    return f"<|{role}|>\n{content}\n"


def format_prompt(content: str) -> str:
    return _format_turn("user", content) + f"<|{ASSISTANT}|>\n"


def encode_conversation(
    tok: CompiledTokenizer, messages: Sequence[Message], end_id: int
) -> tuple[list[int], list[bool]]:
    """Return token ids and, for each id, whether it is a training target.

    Nothing is truncated or padded: packing cuts the stream into windows later.
    """
    ids: list[int] = []
    is_target: list[bool] = []
    for message in messages:
        turn_ids = tok.encode(_format_turn(message["role"], message["content"])).ids
        supervised = message["role"] == ASSISTANT
        ids += turn_ids
        is_target += [supervised] * len(turn_ids)
        if supervised:
            ids.append(end_id)
            is_target.append(True)
    return ids, is_target


def encode_conversations(
    tok: CompiledTokenizer, conversations: Sequence[Sequence[Message]], end_id: int
) -> list[tuple[list[int], list[bool]]]:
    """``encode_conversation`` for many conversations, with all their turns tokenized in one parallel call."""
    texts = [_format_turn(m["role"], m["content"]) for messages in conversations for m in messages]
    turns = iter(tok.encode_batch(texts))
    encoded: list[tuple[list[int], list[bool]]] = []
    for messages in conversations:
        ids: list[int] = []
        is_target: list[bool] = []
        for message in messages:
            turn_ids = next(turns).ids
            supervised = message["role"] == ASSISTANT
            ids += turn_ids
            is_target += [supervised] * len(turn_ids)
            if supervised:
                ids.append(end_id)
                is_target.append(True)
        encoded.append((ids, is_target))
    return encoded
