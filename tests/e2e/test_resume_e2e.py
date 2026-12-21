"""kill -9 in the middle of a run, resume, and compare with a run that was never stopped.

The data is real text already in this repository (the design documents), tokenized with the real tokenizer and
packed through ShardWriter. Nothing is downloaded.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from packedlm.shards import PRETRAIN, ShardWriter

ROOT = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).resolve().parent / "driver.py"
END_ID = 1
KILL_AT = 15  # steps completed when the process is killed; the last checkpoint is at step 10


def _paragraphs() -> list[str]:
    texts = [p.read_text(encoding="utf-8") for p in sorted((ROOT / "docs").rglob("*.md"))]
    texts.append((ROOT / "CLAUDE.md").read_text(encoding="utf-8"))
    return [part for text in texts for part in text.split("\n\n") if len(part) >= 200]


def _store(directory: Path, texts: list[str], tok) -> None:
    with ShardWriter(
        directory, kind=PRETRAIN, vocab_size=32768, end_id=END_ID, source_revision="local", tokenizer_sha256="local"
    ) as writer:
        for encoding in tok.encode_batch(texts):
            writer.add(encoding.ids)


def _make_data(root: Path) -> tuple[Path, Path]:
    import numpy as np

    tok = Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json")).compile()
    paragraphs = _paragraphs()
    held_out = paragraphs[::5]
    training = [p for i, p in enumerate(paragraphs) if i % 5 != 0]
    _store(root / "data", training, tok)
    validation = root / "validation"
    _store(validation / "packed", held_out, tok)
    ids = [e.ids for e in tok.encode_batch(held_out[:8])]
    np.savez(
        validation / "unpacked.npz",
        ids=np.array([str(i) for i in range(len(ids))]),
        tokens=np.array([t for doc in ids for t in doc], dtype=np.uint16),
        offsets=np.concatenate(([0], np.cumsum([len(doc) for doc in ids]))).astype(np.int64),
    )
    return root / "data", validation


def _run(data: Path, validation: Path, checkpoints: Path, metrics: Path, kill_at: int | None = None) -> int:
    command = [
        sys.executable,
        str(DRIVER),
        "--data",
        str(data),
        "--checkpoints",
        str(checkpoints),
        "--validation",
        str(validation),
        "--metrics",
        str(metrics),
    ]
    if kill_at is not None:
        command += ["--kill-at", str(kill_at)]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "WANDB_MODE": "offline"}
    return subprocess.run(command, env=env, cwd=ROOT, check=False, timeout=600).returncode  # noqa: S603


def _losses(metrics: Path, lines_range: slice = slice(None)) -> dict[int, float]:
    lines = metrics.read_text().splitlines()[lines_range]
    return {int(m["step"]): m["train/loss"] for m in map(json.loads, lines) if "train/loss" in m}


def test_killed_and_resumed_run_matches_a_clean_run_step_for_step(tmp_path, capsys):
    data, validation = _make_data(tmp_path)

    clean_code = _run(data, validation, tmp_path / "clean", tmp_path / "clean.jsonl")
    killed_code = _run(data, validation, tmp_path / "broken", tmp_path / "broken.jsonl", kill_at=KILL_AT)
    lines_before_resume = len((tmp_path / "broken.jsonl").read_text().splitlines())
    resumed_code = _run(data, validation, tmp_path / "broken", tmp_path / "broken.jsonl")

    clean = _losses(tmp_path / "clean.jsonl")
    before_kill = _losses(tmp_path / "broken.jsonl", slice(None, lines_before_resume))
    after_resume = _losses(tmp_path / "broken.jsonl", slice(lines_before_resume, None))
    rows = [f"exit codes: clean={clean_code} killed={killed_code} resumed={resumed_code}"]
    rows.append("step  clean_loss          resumed_loss        equal")
    rows += [
        f"{step:>4}  {clean[step]:<18.12f}  {after_resume[step]:<18.12f}  {clean[step] == after_resume[step]}"
        for step in sorted(after_resume)
    ]
    with capsys.disabled():
        sys.stdout.write("\n" + "\n".join(rows) + "\n")
    assert (clean_code, resumed_code) == (0, 0)
    assert killed_code == -9
    assert sorted(clean) == list(range(1, 31))
    assert sorted(before_kill) == list(range(1, KILL_AT + 1))
    assert sorted(after_resume) == list(range(11, 31))  # resumed from the checkpoint at step 10
    assert all(after_resume[step] == clean[step] for step in after_resume)
    assert all(before_kill[step] == clean[step] for step in before_kill)
    whole = load_file(tmp_path / "clean" / "final" / "model.safetensors")
    resumed = load_file(tmp_path / "broken" / "final" / "model.safetensors")
    assert all(torch.equal(whole[name], resumed[name]) for name in whole)
    samples = [json.loads(line)["step"] for line in (tmp_path / "broken" / "samples.jsonl").read_text().splitlines()]
    assert samples == [10, 20, 30]
    assert json.loads((tmp_path / "broken" / "DONE.json").read_text())["step"] == 30


pytestmark = pytest.mark.e2e
