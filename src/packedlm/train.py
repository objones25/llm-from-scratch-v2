"""The training loop for both stages, with exact resume.

    python -m packedlm.train {pretrain,sft} --data DIR --checkpoints DIR --validation DIR [--init WEIGHTS_DIR]
        [--stop-after-step N] [--throughput-baseline TOKENS_PER_S] [--dollars-per-hour USD]
        [--validate-every N] [--sample-every N] [--wandb-name NAME] [--wandb-tag TAG]...

A batch is a pure function of the step (``BatchPlan.step``), so the loader thread only prefetches, and a run
resumed from a checkpoint sees the same batches, weights, optimizer state and RNG state as one never stopped.
"Step N" everywhere (metric x-axis, checkpoint names, samples) means N optimizer steps have completed.

``checkpoints`` is the run directory: it holds the checkpoints, ``samples.jsonl``, ``train.log.jsonl``, the
exported ``final/`` weights and, once the last step is done, ``DONE.json``. A run directory with ``DONE.json``
refuses to train again.

Exit status of ``main``: 0 after a finished run or a SIGTERM stop, 3 after a non-finite loss or gradient (a restart
would only repeat it, so ``scripts/pod_entry.sh`` does not restart on 3). Other errors raise, which exits 1.
"""

import argparse
import contextlib
import dataclasses
import json
import logging
import math
import os
import queue
import signal
import threading
import time
import uuid
from collections.abc import Generator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from tokenizers import CompiledTokenizer, Tokenizer
from torch import Tensor

from packedlm.batches import IGNORE_INDEX, BatchPlan
from packedlm.chat import format_prompt
from packedlm.checkpoint import CheckpointStore, TrainState
from packedlm.checks import CheckFailed, bounded, expect, require
from packedlm.config import MODEL_479M, ModelConfig, config_hash
from packedlm.convert import export_weights, load_weights
from packedlm.evaluate import old_protocol_loss, packed_loss
from packedlm.generate import generate_greedy
from packedlm.metrics import block_health, gradient_health
from packedlm.model import Transformer
from packedlm.obslog.setup import configure
from packedlm.obslog.wandb_run import MetricSink, start_run
from packedlm.optim import PRETRAIN_CONFIG, TrainConfig, make_optimizer, sft_config, training_step
from packedlm.shards import PRETRAIN, SFT, TokenStore, write_text_atomic

__all__ = ["PREFETCH_DEPTH", "RunAlreadyFinished", "RunOptions", "TrainPaths", "main", "train"]

logger = logging.getLogger(__name__)

ARTIFACTS = Path(__file__).resolve().parents[2] / "artifacts"
WANDB_PROJECT = "llm-from-scratch-v2"
DONE_NAME = "DONE.json"
SAMPLES_NAME = "samples.jsonl"
FINAL_DIR = "final"
REAL_TOKEN_SHARE_MIN = 0.99
PREFETCH_DEPTH = 2
THROUGHPUT_ALERT_SHARE = 0.7
THROUGHPUT_WARMUP_STEPS = 3  # the first steps after a start include compilation and cold caches
ATTENTION_LOGIT_ALERT = 1000.0
CLIP_EPSILON = 1e-6  # the constant torch's clip_grad_norm_ adds to the norm
N_PROGRESS_PROMPTS = 8
LOADER_POLL_S = 1.0
LOADER_WAIT_S_MAX = 600  # polls of LOADER_POLL_S: a batch is a few memory-mapped reads, ten minutes means stuck
LOADER_JOIN_S_MAX = 30
EXIT_NON_FINITE = 3
EVALUATION_INTERVAL_DEFAULT = 500  # steps between validations, and between sample generations


class RunAlreadyFinished(Exception):
    """The run directory holds DONE.json: its last step, final weights and export are all complete."""


@dataclass(frozen=True)
class TrainPaths:
    data: Path
    checkpoints: Path
    validation: Path
    init: Path | None = None


@dataclass(frozen=True)
class RunOptions:
    """Intervals and optional inputs. The defaults are the design's: the fields exist so tests can shrink them."""

    checkpoint_every: int = 100
    validate_every: int = EVALUATION_INTERVAL_DEFAULT
    health_every: int = 100
    sample_every: int = EVALUATION_INTERVAL_DEFAULT
    probe_rows: int = 2
    sample_tokens: int = 64
    old_seq_len: int = 2048  # the old run's validation protocol
    old_batch_size: int = 32
    throughput_baseline: float | None = None  # tokens per second from the smoke run
    dollars_per_hour: float | None = None
    require_cuda: bool = False  # a paid GPU run must not quietly fall back to the CPU
    wandb_name: str | None = (
        None  # default: the stage's name; the smoke run sets its own so it is never taken for pretraining
    )
    wandb_tags: tuple[str, ...] = ()
    tokenizer_path: Path = ARTIFACTS / "tokenizer.json"
    prompts_path: Path = ARTIFACTS / "progress_prompts.json"


# --- loader thread ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Batch:
    step: int
    ids: Tensor
    targets: Tensor
    n_targets: int
    real_token_share: float


def _real_token_share(ids: Tensor, end_id: int) -> float:
    """One minus the share of positions that are filler: an end token straight after another end token.

    A document boundary is a single end token, so a run of them can only be padding. Approximate at a row's
    first position, whose predecessor is in another row.
    """
    is_end = ids == end_id
    filler = int((is_end[:, 1:] & is_end[:, :-1]).sum())
    return 1.0 - filler / ids.numel()


class _Prefetcher:
    """Loads batches ``first`` to ``last - 1`` in a thread, at most ``PREFETCH_DEPTH`` ahead of the consumer.

    An exception in the thread is handed to ``get``, which raises it. ``close`` stops and joins the thread.
    """

    def __init__(self, plan: BatchPlan, first: int, last: int, end_id: int) -> None:
        require(0 <= first < last, f"batch range {first}..{last} is empty")
        self._plan = plan
        self._first, self._last, self._end_id = first, last, end_id
        self._queue: queue.Queue[_Batch | Exception] = queue.Queue(maxsize=PREFETCH_DEPTH)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._produce, name="batch-prefetch", daemon=True)
        self._thread.start()

    def _produce(self) -> None:
        try:
            for step in range(self._first, self._last):
                ids, targets = self._plan.step(step)
                batch = _Batch(
                    step=step,
                    ids=ids,
                    targets=targets,
                    n_targets=int((targets != IGNORE_INDEX).sum()),  # counted here, on the CPU batch
                    real_token_share=_real_token_share(ids, self._end_id),
                )
                if not self._put(batch):
                    return
        except Exception as error:  # obs: allow LOG007 (handed to the consumer, which raises it)
            self._put(error)

    def _put(self, item: _Batch | Exception) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
            except queue.Full:  # nsp: ignore NSP007 consumer behind; retry  # obs: allow LOG007
                continue
            return True
        return False

    def get(self) -> _Batch:
        for _ in range(LOADER_WAIT_S_MAX):
            try:
                item = self._queue.get(timeout=LOADER_POLL_S)
            except queue.Empty:  # obs: allow LOG007 (waiting for the producer; a dead thread is raised below)
                if not self._thread.is_alive():
                    raise RuntimeError("the loader thread ended without a batch") from None
                continue
            if isinstance(item, Exception):
                raise item
            return item
        raise TimeoutError(f"no batch from the loader thread in {LOADER_WAIT_S_MAX} s")

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=LOADER_JOIN_S_MAX)
        require(not self._thread.is_alive(), "the loader thread did not stop")


# --- samples.jsonl ---------------------------------------------------------------------------------------------


def _append_sample(path: Path, step: int, answers: list[dict[str, str]]) -> None:
    """One line per sampled step, flushed to disk before the checkpoint of that step is written."""
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({"step": step, "answers": answers}) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _trim_samples(path: Path, resumed_step: int) -> None:
    """Drop lines of steps after ``resumed_step`` (they are redone) and a torn last line, atomically."""
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    kept: list[str] = []
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            logger.warning(  # obs: allow LOG006 (a torn last line is expected; the message names the file)
                "dropping an unreadable line from %s (a write cut short by a kill)", path.name
            )
            continue
        if isinstance(record, dict) and isinstance(record.get("step"), int) and record["step"] <= resumed_step:  # pyright: ignore[reportUnknownMemberType]
            kept.append(line + "\n")
    if "".join(kept) != text:
        write_text_atomic(path, "".join(kept))


# --- the run ---------------------------------------------------------------------------------------------------


def _check_request(cfg: TrainConfig, paths: TrainPaths, stop_after_step: int | None) -> None:
    if (paths.checkpoints / DONE_NAME).exists():
        raise RunAlreadyFinished(f"{paths.checkpoints} has a {DONE_NAME}: this run is finished")
    if cfg.stage == "sft" and paths.init is None:
        raise ValueError("the sft stage needs initial weights: pass --init")
    if cfg.stage == "pretrain" and paths.init is not None:
        raise ValueError("initial weights were given, but only the sft stage takes them")
    if stop_after_step is not None and stop_after_step < 1:
        raise ValueError(f"stop_after_step must be at least 1, got {stop_after_step}")


def _check_store(store: TokenStore, cfg: TrainConfig, model_cfg: ModelConfig) -> None:
    manifest = store.manifest
    if manifest.kind != cfg.stage:
        raise ValueError(f"the {cfg.stage} stage was given {manifest.kind} data")
    if manifest.vocab_size != model_cfg.vocab_size:
        raise ValueError(f"the data has vocabulary {manifest.vocab_size}, the model {model_cfg.vocab_size}")
    if cfg.stage == PRETRAIN:
        filler = manifest.n_end_tokens - manifest.n_documents  # one end token per document is real
        share = 1.0 - filler / manifest.n_tokens
        if share < REAL_TOKEN_SHARE_MIN:
            raise ValueError(
                f"the real-token share is {share:.4f}, below {REAL_TOKEN_SHARE_MIN}: the data holds filler"
            )


def _load_prompts(path: Path) -> list[str]:
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    prompts = cast(list[object], raw) if isinstance(raw, list) else []
    if len(prompts) != N_PROGRESS_PROMPTS or not all(isinstance(prompt, str) for prompt in prompts):
        raise ValueError(f"{path} must hold a list of {N_PROGRESS_PROMPTS} strings")
    return cast(list[str], prompts)


@contextmanager
def _stop_on_sigterm() -> Generator[threading.Event]:
    """Yield an event that SIGTERM sets; the previous handler is put back afterwards."""
    stop = threading.Event()
    if threading.current_thread() is not threading.main_thread():
        yield stop  # signal handlers can only be installed from the main thread
        return
    previous = signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.set())
    try:
        yield stop
    finally:
        signal.signal(signal.SIGTERM, previous)


class _Trainer:
    """Everything one run needs, built from the arguments and the newest valid checkpoint."""

    def __init__(
        self,
        cfg: TrainConfig,
        model_cfg: ModelConfig,
        paths: TrainPaths,
        options: RunOptions,
        stop_after_step: int | None,
    ) -> None:
        self.cfg, self.model_cfg, self.paths, self.options = cfg, model_cfg, paths, options
        self.stop_after_step = stop_after_step
        require(
            torch.cuda.is_available() or not options.require_cuda, "--require-cuda was given but CUDA is not available"
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.store = TokenStore(paths.data, verify_hashes=True)
        _check_store(self.store, cfg, model_cfg)
        self.end_id = self.store.manifest.end_id
        self.plan = BatchPlan(self.store, cfg.seq_len, cfg.micro_batches * cfg.rows_per_micro_batch, cfg.seed)
        if cfg.steps > self.plan.steps_per_pass:
            raise ValueError(
                f"{cfg.steps} steps need more than one pass of the data ({self.plan.steps_per_pass} steps)"
            )
        self.validation_store = self._open_validation()
        self.prompts = _load_prompts(options.prompts_path)
        self.tokenizer: CompiledTokenizer = Tokenizer.from_file(str(options.tokenizer_path)).compile()

        paths.checkpoints.mkdir(parents=True, exist_ok=True)
        self.config_hash = config_hash(cfg, model_cfg)
        self.data_digest = self.store.manifest.digest()
        self.checkpoints = CheckpointStore(paths.checkpoints)
        torch.manual_seed(cfg.seed)  # pyright: ignore[reportUnknownMemberType] -- torch stubs
        self.model = Transformer(model_cfg).to(self.device)
        self.optimizer = make_optimizer(self.model, cfg)
        saved = self.checkpoints.load_newest(
            self.model, self.optimizer, config_hash=self.config_hash, data_digest=self.data_digest
        )
        if saved is None:
            self.step, self.best_val_loss, self.run_id = 0, math.inf, uuid.uuid4().hex[:8]
            self.prior_wall_s = 0.0
            if paths.init is not None:
                self._load_initial_weights(paths.init)
        else:
            self.step, self.best_val_loss, self.run_id = saved.step, saved.best_val_loss, saved.wandb_run_id
            self.prior_wall_s = saved.wall_seconds
            logger.info("resumed at step %d with W&B run %s", self.step, self.run_id)
        _trim_samples(paths.checkpoints / SAMPLES_NAME, self.step)

        self.train_model: Transformer = self._compiled(self.model)
        self.probe_ids = self._probe_ids()
        self.sink: MetricSink | None = None
        self.final_val_loss: float | None = None
        self.last_saved_step = self.step if saved is not None else -1
        self.low_throughput = False
        self.alerts_sent: set[str] = set()
        self.first_step = self.step
        self.started_s = time.perf_counter()

    # --- setup ---

    def _open_validation(self) -> TokenStore:
        name = "packed" if self.cfg.stage == PRETRAIN else SFT
        store = TokenStore(self.paths.validation / name, verify_hashes=True)
        if (
            store.manifest.end_id != self.store.manifest.end_id
            or store.manifest.vocab_size != self.model_cfg.vocab_size
        ):
            raise ValueError(f"the validation store {name} does not share the training end token and vocabulary")
        return store

    def _load_initial_weights(self, directory: Path) -> None:
        initial = load_weights(directory)
        if initial.config != self.model_cfg:
            raise ValueError(f"the initial weights in {directory} are for a different model configuration")
        self.model.load_state_dict(initial.state_dict())
        logger.info("started from the weights in %s", directory)

    def _compiled(self, model: Transformer) -> Transformer:
        if self.device.type != "cuda":
            return model
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.compile(model)  # pyright: ignore[reportReturnType] -- the wrapper forwards attribute access

    def _probe_ids(self) -> Tensor:
        """A fixed batch from the packed validation text, the same for every health measurement."""
        rows = [self.validation_store.window(i, self.cfg.seq_len)[0][:-1] for i in range(self.options.probe_rows)]
        return torch.as_tensor(np.stack(rows).astype(np.int64)).to(self.device)

    # --- the loop ---

    def run(self, sink: MetricSink) -> TrainState:
        self.sink = sink
        end = self.cfg.steps if self.stop_after_step is None else min(self.cfg.steps, self.stop_after_step)
        with _stop_on_sigterm() as stop:
            if self.step < end:
                self._loop(end, stop)
        if self.step == self.cfg.steps:
            self._finish()
        return self._state()

    def _loop(self, end: int, stop: threading.Event) -> None:
        loader = _Prefetcher(self.plan, self.step, end, self.end_id)
        try:
            self._run_steps(end, stop, loader)
        except BaseException:
            _close_after_error(loader)
            raise
        loader.close()

    def _run_steps(self, end: int, stop: threading.Event, loader: _Prefetcher) -> None:
        try:
            for index in bounded(range(self.step, end), self.cfg.steps, "training steps"):
                self._train_step(index, loader)
                completed = index + 1
                self._after_step(completed, last=completed == end or stop.is_set())
                if stop.is_set():
                    if self.last_saved_step != completed:  # the signal came after _after_step chose to save or not
                        self._save(is_best=False)
                    logger.warning("SIGTERM: stopped after step %d with a checkpoint saved", completed)
                    break
        except FloatingPointError:
            logger.exception("stopping at step %d: a non-finite loss or gradient", self.step + 1)
            self._alert("non_finite", "Training stopped: non-finite value", f"step {self.step + 1}", "ERROR")
            raise

    def _train_step(self, index: int, loader: _Prefetcher) -> None:
        started_s = time.perf_counter()
        batch = loader.get()
        data_wait_s = time.perf_counter() - started_s
        require(batch.step == index, f"the loader gave step {batch.step}, expected {index}")
        completed = index + 1
        health_due = completed % self.options.health_every == 0
        before = _block_weights(self.model) if health_due else None
        with self._autocast():
            result = training_step(
                self.train_model,
                self.optimizer,
                batch.ids.to(self.device),
                batch.targets.to(self.device),
                index,
                self.cfg,
                n_targets=batch.n_targets,
            )
        step_time_s = time.perf_counter() - started_s
        tokens_per_s = batch.ids.numel() / step_time_s
        metrics = {
            "step": float(completed),
            "train/loss": result.loss,
            "train/lr": result.lr,
            "train/grad_norm": result.grad_norm,
            "train/tokens_per_s": tokens_per_s,
            "train/step_time_s": step_time_s,
            "train/data_wait_s": data_wait_s,
            "train/real_token_share": batch.real_token_share,
        }
        if self.device.type == "cuda":
            metrics["train/gpu_peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
        if self.options.dollars_per_hour is not None:
            metrics["train/spend_usd"] = self.options.dollars_per_hour * self._wall_s() / 3600
        self._log(metrics)
        # The JSON log gets the same numbers, so the launcher's smoke stage can compare two runs' losses and read
        # the throughput without W&B. It is a log record, not a second W&B call.
        logger.info(
            "step",
            extra={
                "step": completed,
                "loss": result.loss,
                "lr": result.lr,
                "grad_norm": result.grad_norm,
                "tokens_per_s": tokens_per_s,
                "step_time_s": step_time_s,
                "data_wait_s": data_wait_s,
            },
        )
        self._check_throughput(completed, tokens_per_s)
        if before is not None:
            # clip_grad_norm_ multiplied the gradients by this; undo it so block norms are the pre-clip ones
            clip_scale = min(1.0, self.cfg.grad_clip_norm / (result.grad_norm + CLIP_EPSILON))
            self._log_health(completed, before, clip_scale)

    def _autocast(self) -> AbstractContextManager[Any]:
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    # --- after each step ---

    def _check_throughput(self, completed: int, tokens_per_s: float) -> None:
        baseline = self.options.throughput_baseline
        if baseline is None or completed - self.first_step <= THROUGHPUT_WARMUP_STEPS:
            return
        low = _throughput_is_low(tokens_per_s, baseline)
        event = _throughput_event(self.low_throughput, low)
        if event == "low":
            logger.warning(
                "throughput %.0f tokens/s at step %d is below 70%% of the baseline %.0f",
                tokens_per_s,
                completed,
                baseline,
            )
            self._alert("low_throughput", "Throughput below 70% of the baseline", f"step {completed}", "WARN")
        elif event == "recovered":
            logger.info("throughput is back above 70%% of the baseline at step %d", completed)
        self.low_throughput = low
        self._log({"step": float(completed), "alert/low_throughput": float(low)})

    def _log_health(self, completed: int, before: dict[str, Tensor], clip_scale: float) -> None:
        health = block_health(self.model, self.probe_ids)
        health.update(gradient_health(self.model, before, grad_scale=clip_scale))
        high = {
            key: value
            for key, value in health.items()
            if key.endswith("max_attention_logit") and value > ATTENTION_LOGIT_ALERT
        }
        self._log({"step": float(completed), **health, "alert/attention_logit": float(bool(high))})
        for key, value in high.items():
            logger.warning(
                "attention logit %.0f at step %d passes %.0f (%s)", value, completed, ATTENTION_LOGIT_ALERT, key
            )
        if high:
            self._alert("attention_logit", "Attention logit past 1000", f"step {completed}: {high}", "WARN")

    def _alert(self, kind: str, title: str, text: str, level: str) -> None:
        """One W&B alert per kind per process; the metrics keep the full history."""
        if kind in self.alerts_sent:
            return
        self.alerts_sent.add(kind)
        expect(self.sink, "an alert was sent before the run started").alert(title, text, level=level)

    def _after_step(self, completed: int, *, last: bool) -> None:
        """Validation, samples and the checkpoint, in this order: a checkpoint never names a step whose
        samples were not yet written, and a best flag is decided before the file that carries it."""
        self.step = completed
        o = self.options
        improved = False
        validated = completed % o.validate_every == 0 or completed == self.cfg.steps
        sampled = completed % o.sample_every == 0
        validate_s = sample_s = 0.0
        if validated:
            started_s = time.perf_counter()
            loss = self._validate(completed)
            validate_s = time.perf_counter() - started_s
            improved = loss < self.best_val_loss
            if improved:
                self.best_val_loss = loss
            if completed == self.cfg.steps:
                self.final_val_loss = loss
        if sampled:
            started_s = time.perf_counter()
            self._sample(completed)
            sample_s = time.perf_counter() - started_s
        if validated or sampled:
            # The smoke stage projects the real run's validation cost from these (ruling R37).
            logger.info("evaluation", extra={"step": completed, "validate_s": validate_s, "sample_s": sample_s})
        if completed % o.checkpoint_every == 0 or last or improved:
            self._save(is_best=improved)

    def _validate(self, completed: int) -> float:
        """Log the validation losses of this stage and return the one that decides ``best``."""
        o = self.options
        with self._autocast():
            if self.cfg.stage == PRETRAIN:
                packed = packed_loss(
                    self.model,
                    self.validation_store,
                    seq_len=self.cfg.seq_len,
                    rows_per_batch=self.cfg.rows_per_micro_batch,
                )
                old = old_protocol_loss(
                    self.model,
                    self.paths.validation / "unpacked.npz",
                    end_id=self.end_id,
                    seq_len=o.old_seq_len,
                    batch_size=o.old_batch_size,
                )
                self._log({"step": float(completed), "val/packed_loss": packed, "val/old_protocol_loss": old})
                return packed
            chat = packed_loss(
                self.model,
                self.validation_store,
                seq_len=self.cfg.seq_len,
                rows_per_batch=self.cfg.rows_per_micro_batch,
            )
        self._log({"step": float(completed), "val/smoltalk_loss": chat})
        return chat

    def _sample(self, completed: int) -> None:
        answers: list[dict[str, str]] = []
        with self._autocast():
            for prompt in self.prompts:
                text = prompt if self.cfg.stage == PRETRAIN else format_prompt(prompt)
                ids = self.tokenizer.encode(text).ids
                new_ids = generate_greedy(self.model, ids, self.options.sample_tokens, self.end_id)
                answers.append({"prompt": prompt, "answer": self.tokenizer.decode(new_ids)})
        _append_sample(self.paths.checkpoints / SAMPLES_NAME, completed, answers)

    def _save(self, *, is_best: bool) -> None:
        self.checkpoints.save(self._state(), self.model, self.optimizer, is_best=is_best)
        self.last_saved_step = self.step

    def _state(self) -> TrainState:
        return TrainState(
            step=self.step,
            best_val_loss=self.best_val_loss,
            config_hash=self.config_hash,
            data_digest=self.data_digest,
            wandb_run_id=self.run_id,
            wall_seconds=self._wall_s(),
        )

    def _wall_s(self) -> float:
        """Seconds this run has trained, over all its starts."""
        return self.prior_wall_s + time.perf_counter() - self.started_s

    def _log(self, metrics: dict[str, float]) -> None:
        expect(self.sink, "metrics were logged before the run started").log(metrics)

    # --- the end ---

    def _finish(self) -> None:
        """Export the final weights, then write DONE.json, so DONE.json means everything before it exists."""
        if self.final_val_loss is None:  # resumed from the final checkpoint: the last iteration did not run
            self.final_val_loss = self._validate(self.step)
        require(self.last_saved_step == self.cfg.steps, "the final checkpoint was not saved before the export")
        self.model.to("cpu")
        export_weights(self.model, self.options.tokenizer_path, self.paths.checkpoints / FINAL_DIR)
        done = {
            "step": self.step,
            "final_val_loss": self.final_val_loss,
            "best_val_loss": self.best_val_loss,
            "wandb_run_id": self.run_id,
        }
        write_text_atomic(self.paths.checkpoints / DONE_NAME, json.dumps(done, sort_keys=True))
        logger.info("run finished: %s", done)


def _throughput_is_low(tokens_per_s: float, baseline: float) -> bool:
    return tokens_per_s < THROUGHPUT_ALERT_SHARE * baseline


def _throughput_event(was_low: bool, low: bool) -> str | None:
    """Alert on the way into low throughput and say so on the way out, not at every step in between."""
    if low and not was_low:
        return "low"
    if was_low and not low:
        return "recovered"
    return None


def _close_after_error(loader: _Prefetcher) -> None:
    """Stop the loader while another error is propagating; a failure to stop it must not replace that error."""
    try:
        loader.close()
    except CheckFailed:
        logger.exception("could not close the loader thread while handling another error")


def _block_weights(model: Transformer) -> dict[str, Tensor]:
    return {name: p.detach().clone() for name, p in model.named_parameters() if name.startswith("blocks.")}


def train(
    cfg: TrainConfig,
    model_cfg: ModelConfig,
    paths: TrainPaths,
    *,
    stop_after_step: int | None = None,
    options: RunOptions = RunOptions(),
) -> TrainState:
    """Run ``cfg`` to its last step, or to ``stop_after_step``, resuming from the newest valid checkpoint.

    Returns the state at the point the run stopped. A non-finite loss or gradient raises FloatingPointError
    after the W&B run is marked failed; the last good checkpoint is left as it was. SIGTERM finishes the
    current step, saves a checkpoint and returns.
    """
    _check_request(cfg, paths, stop_after_step)
    trainer = _Trainer(cfg, model_cfg, paths, options, stop_after_step)
    config: dict[str, Any] = {
        "train": dataclasses.asdict(cfg),
        "model": dataclasses.asdict(model_cfg),
        "data_digest": trainer.data_digest,
        "throughput_baseline": options.throughput_baseline,
        "dollars_per_hour": options.dollars_per_hour,
    }
    val_goal = {"val/packed_loss": "min"} if cfg.stage == PRETRAIN else {"val/smoltalk_loss": "min"}
    with start_run(
        project=WANDB_PROJECT,
        config=config,
        name=options.wandb_name or cfg.stage,
        tags=list(options.wandb_tags) or None,
        job_type=cfg.stage,
        run_id=trainer.run_id,
        resume="allow",
        dir=str(paths.checkpoints),
        step_metrics={"train/*": "step", "val/*": "step", "health/*": "step", "alert/*": "step"},
        summary_goals=val_goal,
    ) as run:
        return trainer.run(MetricSink(run))


# --- command line ----------------------------------------------------------------------------------------------


def _interval(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m packedlm.train", description="Train one stage.")
    stages = parser.add_subparsers(dest="stage", required=True)
    for name in ("pretrain", "sft"):
        stage = stages.add_parser(name)
        stage.add_argument("--data", type=Path, required=True)
        stage.add_argument("--checkpoints", type=Path, required=True)
        stage.add_argument("--validation", type=Path, required=True)
        stage.add_argument("--init", type=Path, default=None)
        stage.add_argument("--stop-after-step", type=int, default=None)
        stage.add_argument("--throughput-baseline", type=float, default=None)
        stage.add_argument("--dollars-per-hour", type=float, default=None)
        stage.add_argument("--require-cuda", action="store_true", help="fail instead of training on the CPU")
        stage.add_argument("--wandb-name", default=None, help="name of the W&B run (default: the stage)")
        stage.add_argument("--wandb-tag", action="append", default=[], help="a W&B tag; repeatable")
        stage.add_argument("--validate-every", type=_interval, default=EVALUATION_INTERVAL_DEFAULT)
        stage.add_argument("--sample-every", type=_interval, default=EVALUATION_INTERVAL_DEFAULT)
    return parser


def _config_for(stage: str, data: Path) -> TrainConfig:
    """Pretraining is fixed; SFT is one pass over its data, so its length comes from the data."""
    if stage == PRETRAIN:
        return PRETRAIN_CONFIG
    base = PRETRAIN_CONFIG
    plan = BatchPlan(
        TokenStore(data, verify_hashes=False), base.seq_len, base.micro_batches * base.rows_per_micro_batch, base.seed
    )
    return sft_config(plan.steps_per_pass)


def main(argv: Sequence[str] | None = None) -> int:
    """0 after a finished run or a SIGTERM stop; ``EXIT_NON_FINITE`` after a non-finite loss. Other errors raise."""
    args = _build_parser().parse_args(argv)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    configure(level="INFO", fmt="json", service="packedlm-train", log_file=str(args.checkpoints / "train.log.jsonl"))
    options = RunOptions(
        throughput_baseline=args.throughput_baseline,
        dollars_per_hour=args.dollars_per_hour,
        require_cuda=args.require_cuda,
        wandb_name=args.wandb_name,
        wandb_tags=tuple(args.wandb_tag),
        validate_every=args.validate_every,
        sample_every=args.sample_every,
    )
    paths = TrainPaths(data=args.data, checkpoints=args.checkpoints, validation=args.validation, init=args.init)
    try:
        train(
            _config_for(args.stage, args.data), MODEL_479M, paths, stop_after_step=args.stop_after_step, options=options
        )
    except FloatingPointError:
        logger.error(  # obs: allow LOG006 (the traceback was logged where it was raised, in _run_steps)
            "training stopped: non-finite value; the traceback is in the log above"
        )
        return EXIT_NON_FINITE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
