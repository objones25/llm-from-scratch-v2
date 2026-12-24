"""Teacher answers for distillation, written by a 1B instruct model with vLLM.

    python -m packedlm.teacher check
    python -m packedlm.teacher generate --out DIR --deadline-epoch SECONDS --comparison-prompts FILE

Runs in the teacher's own environment (``teacher/uv.lock``: vLLM pins a torch that differs from the project's), with
``src`` on ``PYTHONPATH``. So this module imports only the standard library at the top; vLLM, pyarrow and the
Hugging Face file system are imported inside the functions that run on the pod. ``prepare distill`` imports
``read_answers`` from here in the project's own environment.

The model has its own 32,768-token tokenizer and no 1B model shares it, so this is sequence-level distillation: the
student trains on the teacher's written answers, not on its token probabilities.

Output in ``DIR``: ``prompts.jsonl`` (the selected prompts, in generation order), ``answers/chunk_NNNNN.jsonl`` (one
record per prompt, every answer whether kept or not), ``comparison.json`` (greedy answers to the comparison prompts)
and ``summary.json``. Chunks are written whole under their final name, so a rerun continues after the last one.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import random
import re
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

__all__ = [
    "CHUNK_PROMPTS",
    "SOURCES",
    "Prompt",
    "TeacherError",
    "answers_digest",
    "chunk_path",
    "done_chunks",
    "generate",
    "keep_answer",
    "read_answers",
    "select_prompts",
    "time_for_chunk",
    "write_chunk",
]

logger = logging.getLogger(__name__)

TEACHER_REPO = "allenai/OLMo-2-0425-1B-Instruct"  # Apache 2.0, ungated
TEACHER_REVISION = "48d788eca847d4d7548f375ad03d3c9312f6139e"
PROMPTS_REPO = "allenai/tulu-3-sft-mixture"  # ODC-BY-1.0 as a collection; each kept subset's license is below
PROMPTS_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
PROMPT_FILES = tuple(f"data/train-{i:05d}-of-00006.parquet" for i in range(6))
# The subsets used, by their `source` value, with their licenses from the dataset card. Left out: the multilingual
# Aya set (the tokenizer is English), the jailbreak and WildGuardMix sets, No Robots (CC-BY-NC), the hard-coded
# identity prompts, FLAN (mixed licenses), and the competition-math, science and table sets.
SOURCES = frozenset(
    {
        "ai2-adapt-dev/tulu_v3.9_wildchat_100k",  # WildChat GPT-4, ODC-BY-1.0
        "ai2-adapt-dev/personahub_ifdata_manual_seed_v3_29980",  # Persona IF, ODC-BY-1.0
        "allenai/tulu-3-sft-personas-math-grade",  # Persona GSM, ODC-BY-1.0
        "ai2-adapt-dev/personahub_code_v2_34999",  # Persona Python, ODC-BY-1.0
        "ai2-adapt-dev/coconot_converted",  # CoCoNot, ODC-BY-1.0
        "ai2-adapt-dev/oasst1_converted",  # OpenAssistant, Apache 2.0
    }
)
MAX_PROMPT_CHARS = 2000  # about 500 tokens, so prompt and answer fit the student's 2,048 positions
MAX_NON_ASCII_SHARE = 0.02  # a cheap English filter: the student's tokenizer is English
MAX_SOURCE_ROWS = 2_000_000  # the mixture has 939,343 rows
SEED = 0
MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.7
TOP_P = 0.95
MAX_MODEL_LEN = 4096
CHUNK_PROMPTS = 4096
FIRST_CHUNK_RESERVE_S = 600.0
CHUNK_MARGIN = 1.25
# Answers that name the teacher or its makers would teach the student a false identity.
_IDENTITY = re.compile(r"\b(olmo|t[uü]lu|ai2|allen institute)\b", re.IGNORECASE)
_CHUNK = re.compile(r"chunk_(\d{5})\.jsonl")


class TeacherError(Exception):
    """The source, a saved file or the options do not allow the run to continue."""


@dataclass(frozen=True)
class Prompt:
    id: str
    source: str
    text: str


def _first_user_turn(row_id: str, messages: object) -> str | None:
    if not isinstance(messages, list) or not messages:
        raise TeacherError(f"row {row_id} has no message list")
    first = cast(list[object], messages)[0]
    if not isinstance(first, dict):
        raise TeacherError(f"row {row_id} holds a message that is not a mapping")
    entry = cast(dict[str, object], first)
    role, content = entry.get("role"), entry.get("content")
    if not isinstance(role, str) or not isinstance(content, str):
        raise TeacherError(f"row {row_id} holds a message without a text role and content")
    return content.strip() if role == "user" else None


# Accent-free French or Spanish passes the non-ASCII check; real English text almost always has one of these.
_ENGLISH_WORDS = frozenset(
    {"the", "a", "an", "is", "are", "to", "and", "of", "you", "i", "in", "what", "how", "for", "it"}
)
_WORD = re.compile(r"[a-z']+")
_WORD_CHECK_MIN = 8  # short commands ("Explain rain.") need none of them


def _is_english_enough(text: str) -> bool:
    if sum(1 for c in text if ord(c) > 127) > MAX_NON_ASCII_SHARE * len(text):
        return False
    words = _WORD.findall(text.lower())
    return len(words) < _WORD_CHECK_MIN or not _ENGLISH_WORDS.isdisjoint(words)


def select_prompts(rows: Iterable[tuple[str, str, object]], *, exclude: frozenset[str]) -> list[Prompt]:
    """The first user turn of each row from ``SOURCES``, filtered and de-duplicated, in a seeded shuffle.

    ``rows`` are ``(id, source, messages)``. A prompt in ``exclude`` (the comparison prompts) is never used.
    """
    seen: set[str] = set()
    prompts: list[Prompt] = []
    for count, (row_id, source, messages) in enumerate(rows, start=1):
        if count > MAX_SOURCE_ROWS:
            raise TeacherError(f"the source has more than {MAX_SOURCE_ROWS} rows")
        if source not in SOURCES:
            continue
        text = _first_user_turn(row_id, messages)
        if not text or len(text) > MAX_PROMPT_CHARS or not _is_english_enough(text):
            continue
        if text in exclude or text in seen:
            continue
        seen.add(text)
        prompts.append(Prompt(row_id, source, text))
    random.Random(SEED).shuffle(prompts)  # noqa: S311 (a reproducible order, not a secret)
    return prompts


def keep_answer(text: str, finish_reason: str) -> bool:
    """A finished, non-empty answer that does not name the teacher."""
    return finish_reason == "stop" and bool(text.strip()) and _IDENTITY.search(text) is None


def time_for_chunk(seconds_left: float, last_chunk_s: float | None) -> bool:
    """Whether another chunk fits before the deadline: a fixed reserve before the first, then the last one's time
    with a margin."""
    if last_chunk_s is None:
        return seconds_left > FIRST_CHUNK_RESERVE_S
    return seconds_left > CHUNK_MARGIN * last_chunk_s


def chunk_path(answers: Path, index: int) -> Path:
    return answers / f"chunk_{index:05d}.jsonl"


def done_chunks(answers: Path) -> set[int]:
    return {int(m.group(1)) for p in answers.glob("chunk_*.jsonl") if (m := _CHUNK.fullmatch(p.name))}


def write_chunk(answers: Path, index: int, prompts: Sequence[Prompt], results: Sequence[tuple[str, str, int]]) -> None:
    """Write one chunk whole: ``results`` are ``(answer, finish_reason, n_tokens)``, one per prompt."""
    if len(prompts) != len(results):
        raise TeacherError(f"chunk {index} has {len(prompts)} prompts but {len(results)} answers")
    answers.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            {"id": p.id, "source": p.source, "prompt": p.text, "answer": a, "finish_reason": f, "n_tokens": n},
            ensure_ascii=False,
        )
        for p, (a, f, n) in zip(prompts, results, strict=True)
    ]
    final = chunk_path(answers, index)
    tmp = final.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, final)


def read_answers(answers: Path) -> Iterator[tuple[int, int, str, str]]:
    """``(chunk, row, prompt, answer)`` for every kept answer, in chunk order."""
    indices = sorted(done_chunks(answers))
    if not indices:
        raise TeacherError(f"{answers} holds no answer chunks")
    for index in indices:
        with chunk_path(answers, index).open(encoding="utf-8") as lines:
            for row, line in enumerate(lines):
                record = json.loads(line)
                if keep_answer(record["answer"], record["finish_reason"]):
                    yield index, row, record["prompt"], record["answer"]


def answers_digest(answers: Path) -> str:
    """SHA-256 over the chunk files in order: names the teacher data the way a dataset revision would."""
    digest = hashlib.sha256()
    for index in sorted(done_chunks(answers)):
        digest.update(chunk_path(answers, index).read_bytes())
    return digest.hexdigest()


# --- On the pod ---------------------------------------------------------------------------------------------------


def _module(name: str) -> Any:
    """A teacher-environment module, typed as ``Any``: pyarrow and vLLM ship no stubs, and the project's own
    environment never imports them."""
    return importlib.import_module(name)


def _source_rows() -> Iterator[tuple[str, str, object]]:
    pa, pc, pq = _module("pyarrow"), _module("pyarrow.compute"), _module("pyarrow.parquet")
    fs: Any = _module("huggingface_hub").HfFileSystem()
    wanted: Any = pa.array(sorted(SOURCES))
    for name in PROMPT_FILES:
        with fs.open(f"datasets/{PROMPTS_REPO}@{PROMPTS_REVISION}/{name}") as handle:
            table: Any = pq.read_table(handle, columns=["id", "source", "messages"])
        table = table.filter(pc.is_in(table.column("source"), value_set=wanted))
        rows: list[dict[str, Any]] = table.to_pylist()
        for row in rows:
            yield str(row["id"]), str(row["source"]), row["messages"]


def _load_prompts(out: Path, exclude: frozenset[str]) -> list[Prompt]:
    path = out / "prompts.jsonl"
    if path.exists():
        return [Prompt(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()]
    prompts = select_prompts(_source_rows(), exclude=exclude)
    if not prompts:
        raise TeacherError("no prompt passed the filters")
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(asdict(p), ensure_ascii=False) for p in prompts) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return prompts


def _comparison_prompts(path: Path) -> list[str]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not all(isinstance(p, str) and p.strip() for p in cast(list[object], raw)):
        raise TeacherError(f"{path} must hold a JSON list of non-empty strings")
    return cast(list[str], raw)


def _generate(llm: Any, texts: Sequence[str], params: Any) -> list[tuple[str, str, int]]:
    conversations = [[{"role": "user", "content": t}] for t in texts]
    outputs: Any = llm.chat(conversations, params, use_tqdm=False)
    results: list[tuple[str, str, int]] = []
    for output in outputs:
        completion = output.outputs[0]
        results.append((str(completion.text), str(completion.finish_reason), len(completion.token_ids)))
    if len(results) != len(texts):
        raise TeacherError(f"vLLM returned {len(results)} answers for {len(texts)} prompts")
    return results


def generate(out: Path, deadline_epoch: float, comparison: Path) -> dict[str, object]:
    """Answer the comparison prompts greedily, then the selected prompts chunk by chunk until the deadline."""
    vllm = _module("vllm")

    out.mkdir(parents=True, exist_ok=True)
    comparison_prompts = _comparison_prompts(comparison)
    prompts = _load_prompts(out, frozenset(p.strip() for p in comparison_prompts))
    logger.info("%d prompts selected", len(prompts))
    llm: Any = vllm.LLM(
        model=TEACHER_REPO, revision=TEACHER_REVISION, dtype="bfloat16", seed=SEED, max_model_len=MAX_MODEL_LEN
    )
    greedy: Any = vllm.SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    sampled: Any = vllm.SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW_TOKENS, seed=SEED)

    comparison_out = out / "comparison.json"
    if not comparison_out.exists():
        rows = _generate(llm, comparison_prompts, greedy)
        records = [
            {"prompt": p, "answer": a, "finish_reason": f, "n_tokens": n}
            for p, (a, f, n) in zip(comparison_prompts, rows, strict=True)
        ]
        tmp = comparison_out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, comparison_out)

    answers = out / "answers"
    n_chunks = -(-len(prompts) // CHUNK_PROMPTS)
    done = done_chunks(answers)
    last_chunk_s: float | None = None
    generated_tokens = 0
    generating_s = 0.0
    for index in range(n_chunks):
        if index in done:
            continue
        if not time_for_chunk(deadline_epoch - time.time(), last_chunk_s):
            logger.info("stopping before chunk %d: not enough time left before the deadline", index)
            break
        chunk = prompts[index * CHUNK_PROMPTS : (index + 1) * CHUNK_PROMPTS]
        started = time.monotonic()
        results = _generate(llm, [p.text for p in chunk], sampled)
        last_chunk_s = time.monotonic() - started
        write_chunk(answers, index, chunk, results)
        done.add(index)
        tokens = sum(n for _, _, n in results)
        generated_tokens += tokens
        generating_s += last_chunk_s
        logger.info(
            "chunk %d of %d: %d tokens in %.0f s (%.0f tokens/s)",
            index + 1,
            n_chunks,
            tokens,
            last_chunk_s,
            tokens / last_chunk_s,
        )
    if not done:
        raise TeacherError("no chunk was generated before the deadline")
    kept = sum(1 for _ in read_answers(answers))
    summary: dict[str, object] = {
        "teacher": TEACHER_REPO,
        "teacher_revision": TEACHER_REVISION,
        "prompts": PROMPTS_REPO,
        "prompts_revision": PROMPTS_REVISION,
        "sources": sorted(SOURCES),
        "sampling": {"temperature": TEMPERATURE, "top_p": TOP_P, "max_new_tokens": MAX_NEW_TOKENS, "seed": SEED},
        "prompts_selected": len(prompts),
        "chunks_done": len(done),
        "chunks_total": n_chunks,
        "answers_kept": kept,
        "generated_tokens_this_run": generated_tokens,
        "generating_s_this_run": round(generating_s, 1),
        "answers_sha256": answers_digest(answers),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def _check() -> None:
    torch = _module("torch")
    if not torch.cuda.is_available():
        raise TeacherError("CUDA is not available to the teacher environment's torch")
    logger.info("teacher environment: torch %s, %s", torch.__version__, torch.cuda.get_device_name(0))


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="python -m packedlm.teacher", description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    generate_args = commands.add_parser("generate")
    generate_args.add_argument("--out", type=Path, required=True)
    generate_args.add_argument("--deadline-epoch", type=float, required=True)
    generate_args.add_argument("--comparison-prompts", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            _check()
        else:
            summary = generate(args.out, args.deadline_epoch, args.comparison_prompts)
            sys.stdout.write(json.dumps(summary) + "\n")
    except TeacherError as error:
        logger.error(
            "%s", error
        )  # obs: allow LOG006 (TeacherError is typed and expected; its message is the explanation)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
