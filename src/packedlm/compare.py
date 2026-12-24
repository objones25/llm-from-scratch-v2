"""Side-by-side behaviour data for the dashboard: each model's greedy answer to the comparison prompts, token by
token, and how likely each model finds the teacher's answer to the same prompt.

For every generated token the record keeps its log-probability (how sure the model was), the entropy of the
whole next-token distribution (how spread out its options were) and the ``TOP_K`` most likely tokens. Every
model also scores the teacher's greedy answer token by token, so the page can show where each model would have
said what the teacher said, and the summary's ``teacher_nll`` measures how teacher-like a model is overall.

    python -m packedlm.compare --weights DIR --name NAME --prompts FILE --teacher FILE --out FILE
"""

import argparse
import hashlib
import json
import logging
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from packedlm.chat import format_prompt
from packedlm.checks import require
from packedlm.convert import load_weights
from packedlm.evaluate import END_TOKEN, default_device, git_state, load_prompts
from packedlm.model import KVCache, Transformer
from packedlm.obslog.setup import configure
from packedlm.shards import sha256_file, write_text_atomic

__all__ = [
    "CompareError",
    "Trace",
    "compare_weights",
    "continuation_logprobs",
    "load_teacher",
    "main",
    "pieces",
    "trace_greedy",
]

logger = logging.getLogger(__name__)

MAX_NEW_TOKENS = 256  # past evaluate's 150, so most answers end on their own; the teacher's median is 134
TOP_K = 3
DIGITS = 3  # log-probabilities and entropies are rounded to this many decimals in the file
_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")


class CompareError(Exception):
    """The inputs cannot give a trustworthy comparison."""


@dataclass(frozen=True)
class Trace:
    """A greedy answer: token ids and, per token, log-probability, entropy and the top choices (id, log-prob)."""

    ids: list[int]
    logprobs: list[float]
    entropies: list[float]
    top: list[list[tuple[int, float]]]
    stopped: bool  # ended on the end token, not at the token limit


def trace_greedy(model: Transformer, ids: Sequence[int], max_new_tokens: int, end_id: int, *, top_k: int) -> Trace:
    """Greedy decoding with the KV cache, recording what the model thought at every step."""
    require(len(ids) >= 1, "the prompt needs at least one token")
    require(max_new_tokens >= 1, f"max_new_tokens must be at least 1, got {max_new_tokens}")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    out = Trace([], [], [], [], stopped=False)
    stopped = False
    try:
        with torch.no_grad():
            cache = KVCache(model.config.n_layers, capacity=len(ids) + max_new_tokens)
            step_input = torch.tensor([list(ids)], dtype=torch.long, device=device)
            for _ in range(max_new_tokens):
                log_probs = F.log_softmax(model.logits(model(step_input, cache)[0, -1]).float(), dim=-1)
                best = log_probs.topk(top_k)
                token = int(best.indices[0])
                if token == end_id:
                    stopped = True
                    break
                entropy = -float((log_probs.exp() * log_probs).sum())
                require(math.isfinite(entropy), "the next-token distribution is not finite")
                out.ids.append(token)
                out.logprobs.append(float(best.values[0]))
                out.entropies.append(entropy)
                out.top.append(list(zip(_ints(best.indices), _floats(best.values), strict=True)))
                step_input = torch.tensor([[token]], dtype=torch.long, device=device)
    finally:
        model.train(was_training)
    return Trace(out.ids, out.logprobs, out.entropies, out.top, stopped=stopped)


def _floats(values: torch.Tensor) -> list[float]:
    return cast(list[float], values.tolist())  # pyright: ignore[reportUnknownMemberType] -- torch stubs


def _ints(values: torch.Tensor) -> list[int]:
    return cast(list[int], values.tolist())  # pyright: ignore[reportUnknownMemberType] -- torch stubs


def continuation_logprobs(model: Transformer, context: Sequence[int], continuation: Sequence[int]) -> list[float]:
    """Log-probability of each continuation token given the context and the tokens before it (one pass)."""
    if not context:
        raise CompareError("the context needs at least one token")
    if not continuation:
        raise CompareError("the continuation needs at least one token")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            ids = torch.tensor([[*context, *continuation]], dtype=torch.long, device=device)
            hidden = model(ids)[0, len(context) - 1 : -1]
            log_probs = F.log_softmax(model.logits(hidden).float(), dim=-1)
            targets = torch.tensor(continuation, dtype=torch.long, device=device)
            scored = _floats(log_probs.gather(1, targets[:, None])[:, 0])
    finally:
        model.train(was_training)
    if not all(math.isfinite(x) for x in scored):
        raise CompareError("a continuation log-probability is not finite")
    return scored


def pieces(ids: Sequence[int], decode: Callable[[list[int]], str]) -> list[str]:
    """The text each token adds, such that the pieces join to ``decode(ids)``.

    With byte-level BPE a character can span tokens; its earlier tokens get "" and the last one the character.
    """
    parts: list[str] = []
    shown = ""
    for end in range(1, len(ids) + 1):
        text = decode(list(ids[:end]))
        if end < len(ids) and text.endswith("\ufffd"):  # an unfinished character: wait for its last byte
            parts.append("")
            continue
        if not text.startswith(shown):
            raise CompareError(f"decoding is not prefix-stable at token {end - 1}: {shown!r} then {text!r}")
        parts.append(text[len(shown) :])
        shown = text
    return parts


def load_teacher(path: Path, prompts: Sequence[str]) -> list[str]:
    """The teacher's finished answers from ``comparison.json``, checked against the prompts and their order."""
    raw = cast(list[dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))
    if len(raw) != len(prompts):
        raise CompareError(f"{path} answers {len(raw)} prompts, expected {len(prompts)} prompts")
    answers: list[str] = []
    for i, (row, prompt) in enumerate(zip(raw, prompts, strict=True)):
        if row["prompt"] != prompt:
            raise CompareError(f"{path}: prompt {i} is not the comparison prompt in that position")
        if row["finish_reason"] != "stop":
            raise CompareError(f"{path}: the answer to prompt {i} did not finish ({row['finish_reason']})")
        if not str(row["answer"]).strip():
            raise CompareError(f"{path}: the answer to prompt {i} is empty")
        answers.append(str(row["answer"]))
    return answers


def _r(x: float) -> float:
    return round(x, DIGITS)


def compare_weights(
    weights: Path,
    out: Path,
    *,
    repo: Path,
    name: str,
    prompts: Sequence[str],
    teacher_path: Path,
    allow_dirty: bool,
    max_new_tokens: int = MAX_NEW_TOKENS,
    top_k: int = TOP_K,
    device: torch.device | None = None,
) -> None:
    """Trace the model in ``weights`` on every prompt, score the teacher's answers, and write ``out`` atomically."""
    git = git_state(repo, allow_dirty=allow_dirty)  # first: a dirty tree should cost no compute
    teacher = load_teacher(teacher_path, prompts)
    device = device or default_device()
    model = load_weights(weights).to(device)
    tokenizer = Tokenizer.from_file(str(weights / "tokenizer.json")).compile()
    end_id = tokenizer.token_to_id(END_TOKEN)
    require(end_id is not None, f"the tokenizer has no {END_TOKEN} token")
    end = cast(int, end_id)

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids)

    def label(token: int) -> str | None:  # None marks the end token among the top choices
        return None if token == end else decode([token])

    answers: list[dict[str, Any]] = []
    for i, (prompt, teacher_answer) in enumerate(zip(prompts, teacher, strict=True)):
        context = tokenizer.encode(format_prompt(prompt)).ids
        trace = trace_greedy(model, context, max_new_tokens, end, top_k=top_k)
        tokens = pieces(trace.ids, decode)
        teacher_ids = tokenizer.encode(teacher_answer + "\n").ids  # the model's own answers end "\n" then the end
        answers.append(
            {
                "prompt": prompt,
                "answer": "".join(tokens),
                "stopped": trace.stopped,
                "tokens": tokens,
                "logprob": [_r(x) for x in trace.logprobs],
                "entropy": [_r(x) for x in trace.entropies],
                "top": [[[label(t), _r(lp)] for t, lp in step] for step in trace.top],
                "teacher_tokens": pieces(teacher_ids, decode),
                "teacher_logprob": [_r(x) for x in continuation_logprobs(model, context, [*teacher_ids, end])],
            }
        )
        if i % 20 == 0:
            logger.info("traced prompt %d of %d", i + 1, len(prompts))
    own = [lp for a in answers for lp in a["logprob"]]
    entropies = [h for a in answers for h in a["entropy"]]
    teacher_scores = [lp for a in answers for lp in a["teacher_logprob"]]
    record = {
        "name": name,
        "script": "python -m packedlm.compare",
        "weights_sha256": sha256_file(weights / "model.safetensors"),
        "tokenizer_sha256": sha256_file(weights / "tokenizer.json"),
        "git_commit": git.commit,
        "git_dirty": git.dirty,
        "device": device.type,
        "dtype": str(next(model.parameters()).dtype).removeprefix("torch."),
        "max_new_tokens": max_new_tokens,
        "top_k": top_k,
        "prompts_sha256": hashlib.sha256(json.dumps(list(prompts)).encode()).hexdigest(),
        "teacher_sha256": sha256_file(teacher_path),
        "summary": {
            "stopped": sum(a["stopped"] for a in answers),
            "answers": len(answers),
            "mean_answer_tokens": len(own) / len(answers),
            "mean_logprob": sum(own) / max(len(own), 1),
            "mean_entropy": sum(entropies) / max(len(entropies), 1),
            "teacher_nll": -sum(teacher_scores) / len(teacher_scores),  # per token, the end token included
        },
        "answers": answers,
    }
    write_text_atomic(out, json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    logger.info("wrote %s", out)


def _name(value: str) -> str:
    if not _NAME.fullmatch(value):
        raise argparse.ArgumentTypeError(f"{value!r} is not a label of lowercase letters, digits and dashes")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m packedlm.compare", description="Trace a model on the comparison prompts."
    )
    parser.add_argument("--weights", type=Path, required=True, help="directory written by export_weights")
    parser.add_argument("--name", type=_name, required=True, help="the model's label on the dashboard, e.g. sft")
    parser.add_argument("--prompts", type=Path, required=True, help="JSON list of the 200 comparison prompts")
    parser.add_argument("--teacher", type=Path, required=True, help="the teacher stage's comparison.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--device", default=None, help="torch device; default: the accelerator if any, else cpu")
    parser.add_argument("--allow-dirty", action="store_true", help="run on a tree with uncommitted changes")
    args = parser.parse_args(argv)
    configure(level="INFO", fmt="json", service="packedlm-compare")
    try:
        compare_weights(
            args.weights,
            args.out,
            repo=Path(__file__).resolve().parents[2],
            name=args.name,
            prompts=load_prompts(args.prompts),
            teacher_path=args.teacher,
            allow_dirty=args.allow_dirty,
            max_new_tokens=args.max_new_tokens,
            device=torch.device(args.device) if args.device else None,
        )
    except CompareError as error:
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
