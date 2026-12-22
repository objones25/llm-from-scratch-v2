"""Build tests/fixtures/old_chat.json: the old repo's encoding of a multi-turn conversation.

The new encoder must give the same ids and target flags. The reference run happens here, in a
throwaway environment with the tokenizers version from the old uv.lock (0.22.2), and only its result
is committed. Run it from the repository root, with the old repo cloned at commit b991e01:

    uv run --no-project --with tokenizers==0.22.2 python scripts/make_chat_fixture.py \\
        ~/.cache/packedlm/old-repo artifacts/tokenizer.json

The old chat module imports torch at the top but its encode_chat_example does not use it, so a stub
module stands in for torch here. The old function pads to max_seq_len with filler; the script cuts
the output after the last supervised position, which is the final end token because the example
ends with an assistant turn.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path

from tokenizers import Tokenizer

OUT_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "old_chat.json"
IGNORE_INDEX = -100
PAD_ID = 1
OLD_COMMIT = "b991e01"
# Large enough that nothing is truncated; the filler this adds is cut off below.
MAX_SEQ_LEN = 10_000

MESSAGES = [
    {"role": "system", "content": "You are a careful assistant."},
    {"role": "user", "content": "What is 2 + 2?\nAnswer briefly."},
    {"role": "assistant", "content": "4."},
    {"role": "user", "content": "Now spell it: caf\u00e9 \u2192 ok [PAD] ?"},
    {"role": "assistant", "content": 'Four, written "4".\n\nAnything else?'},
]


def main() -> None:
    old_repo = Path(sys.argv[1]).expanduser()
    tokenizer_path = Path(sys.argv[2])
    torch_stub = types.ModuleType("torch")
    torch_stub.Tensor = object  # type: ignore[attr-defined]  # only used in an annotation
    sys.modules["torch"] = torch_stub
    spec = importlib.util.spec_from_file_location("old_chat", old_repo / "src" / "llmtrain" / "data" / "chat.py")
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load chat.py from {old_repo}")
    old_chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old_chat)

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids, labels = old_chat.encode_chat_example(tokenizer, MESSAGES, PAD_ID, MAX_SEQ_LEN)
    end = max(i for i, label in enumerate(labels) if label != IGNORE_INDEX) + 1
    ids, labels = ids[:end], labels[:end]
    if labels[-1] != PAD_ID:
        raise SystemExit("the example must end with an assistant turn and its end token")
    if not all(label in (IGNORE_INDEX, ids[i]) for i, label in enumerate(labels)):
        raise SystemExit("old labels differ from old ids on a supervised position")
    fixture = {
        "old_commit": OLD_COMMIT,
        "messages": MESSAGES,
        "ids": ids,
        "is_target": [label != IGNORE_INDEX for label in labels],
    }
    OUT_PATH.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PATH} ({len(ids)} tokens)")


if __name__ == "__main__":
    main()
