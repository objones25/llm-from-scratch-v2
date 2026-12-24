"""Training-health and old-vs-new data for the dashboard artifact, from W&B.

Three subcommands, run from the repository root:

    uv run python scripts/health_report.py fetch [--run ENTITY/PROJECT/ID] [--sft ENTITY/PROJECT/ID] [--dir DIR]
    uv run python scripts/health_report.py build [--dir DIR]
    uv run python scripts/health_report.py docs --blobs BLOBS.json [--dir DIR]

``fetch`` downloads the new pretraining run, the old run named in artifacts/old_run.json, and both SFT runs
(history, system metrics, config, GPU) into DIR (default .health_report, git-ignored). ``build`` turns them into one ``{rows, meta}`` JSON file
per dataset in DIR/out. ``docs`` takes the uploaded files' blob URLs ({dataset: "/_blob/..."}) and writes the
dashboard's dataset documents and page to DIR/docs, ready for db_write_files. The page is
scripts/health_report.html. The calculations are plain functions of DataFrames, tested in
tests/test_health_report.py.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import math
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "BEHAVIOUR_DATASETS",
    "DATASETS",
    "STORY_DATASETS",
    "Runs",
    "SftRuns",
    "backtest",
    "behaviour",
    "build",
    "cross_step",
    "crosschecks",
    "dataset_documents",
    "forecast",
    "ledger",
    "loss_spikes",
    "non_embedding_parameters",
    "repeats_itself",
    "scan",
    "sig",
    "site_page",
    "stalls",
    "story",
    "thin",
    "write_site",
]

REPO = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_suffix(".html")
OLD_RUN_RECORD = REPO / "artifacts" / "old_run.json"
OLD_PROJECT = "objones25/llm-training"  # the project artifacts/old_run.json names in its source
DEFAULT_RUN = "objones25/llm-from-scratch-v2/4604b39f"
DEFAULT_SFT_RUN = "objones25/llm-from-scratch-v2/cb2b1986"
DEFAULT_DISTILL_RUN = "objones25/llm-from-scratch-v2/4216db07"
# The old run's SFT: 12,000 steps from its pretrained weights, LR 3e-5 to 3e-6 after 300 warmup steps (its W&B config).
OLD_SFT_RUN = "objones25/llm-training/0bcu0prs"
DEFAULT_DIR = REPO / ".health_report"  # inside the repo so the artifact upload tool may attach its files
DASHBOARD_TITLE = "Packed-data rerun: health and old vs new"

OLD_FILL = 0.3905  # docs/old-model.md: mean fill of the old rows, measured with the recovered tokenizer
OLD_SFT_FILL = 0.43  # design doc findings: the old SFT rows were 43% full
SFT_VAL = "val/smoltalk_loss"
SFT_WARMUP_END = 200  # 50 warmup steps; the loss falls steeply until about step 200
# Dense BF16 tensor peak, TFLOP/s. nvidia.com/en-us/data-center/h100 lists 1,979 for H100 SXM with sparsity.
PEAK_TFLOPS = {"NVIDIA H100 80GB HBM3": 1979 / 2}
GPU_MEMORY_GB = {"NVIDIA H100 80GB HBM3": 80.0}
FINISHED_BACKTEST_HORIZON = 1000  # once a run ends: the horizon of its last mid-run forecasts, from step 17,500
BACKTEST_FIRST = 4000  # earlier forecasts span the steep part of the curve and say little about the end
WARMUP_END = 2000  # loss, clipping and the scan settle after this step
STALL_FACTOR = 3.0  # a gap over this many median steps is a stall
ATTENTION_LOGIT_ALERT = 1000.0  # train.py ATTENTION_LOGIT_ALERT
REAL_TOKEN_SHARE_MIN = 0.99  # train.py REAL_TOKEN_SHARE_MIN
THROUGHPUT_ALERT_SHARE = 0.7  # train.py THROUGHPUT_ALERT_SHARE
HEALTH_METRICS = (
    "residual_norm",
    "input_output_cosine",
    "max_attention_logit",
    "attention_entropy",
    "q_proj_output_norm",
    "k_proj_output_norm",
    "v_proj_output_norm",
    "out_proj_output_norm",
    "w_down_output_norm",
    "grad_norm",
    "update_to_weight",
)
SCANNED_TRAIN = (
    "train/loss",
    "train/grad_norm",
    "train/tokens_per_s",
    "train/step_time_s",
    "train/data_wait_s",
    "train/gpu_peak_mem_gb",
)
RISKY_UP = ("norm", "logit", "update_to_weight", "step_time", "data_wait")
RISKY_DOWN = ("entropy", "tokens_per_s")

# name -> (title, description, what a row is). The page reads these names.
DATASETS: dict[str, tuple[str, str, str]] = {
    "headline": (
        "Headline comparison numbers",
        "Old vs new at the latest validation step, the crossing step, forecast, utilization and scan counts.",
        "one row",
    ),
    "compare_val": (
        "Old vs new validation loss",
        "Old run val_loss and new run old-protocol and packed losses at each validation, with real tokens seen.",
        f"old_real_tokens_b is an estimate: step x positions per step x mean fill {OLD_FILL} (docs/old-model.md)",
    ),
    "compare_train": (
        "Old vs new grad norm and step time",
        "Both runs' grad norm before clipping and seconds per step, in 100-step bins.",
        "100-step bins: mean grad norm, median seconds per step",
    ),
    "forecast": (
        "Forecast of the final loss",
        "New run's old-protocol loss to the last step, projected from the old run's curve shape, with a band.",
        "band: plus or minus 2 x backtest RMSE, scaled by distance",
    ),
    "backtest": (
        "Forecast backtest",
        "The forecast method run from earlier steps and checked against what followed.",
        "predict the loss `horizon` steps ahead: the new run's drop over the previous `horizon` steps times the old run's next drop over its previous drop",
    ),
    "efficiency": (
        "Throughput, utilization and cost",
        "Seconds per step, FLOP utilization, real tokens per second and dollars per billion real tokens for both runs.",
        "6 FLOPs per non-embedding parameter per position, attention not counted; dollars at the new run's rate for both runs",
    ),
    "anomalies": (
        "Anomaly scan by metric",
        "Jumps and late drifts found across all train and health series, grouped by metric.",
        "after the warmup end: a jump is a step-to-step change over 12 robust SDs (6 for per-probe series); a late drift is a rank correlation with time above 0.9 over the last quarter with a change over 5% of the median; risky means growth in norms, logits or update sizes, or a fall in entropy or throughput, that the LR schedule does not explain",
    ),
    "anomaly_series": (
        "Anomaly scan series",
        "Every series of each flagged metric after the warmup end, thinned.",
        "about 60 points per series",
    ),
    "depth_profile": (
        "Health by block at five steps",
        "Per-block health metrics at steps 500, 2,000, 5,000, 10,000 and the latest probe.",
        "one row per block and step",
    ),
    "checks": (
        "Health checks and verdicts",
        "Each check's value, pass rule and verdict, worked out from the run's W&B history.",
        "thresholds are in each row's rule column",
    ),
    "summary": ("Run summary at snapshot", "Latest step, validation loss, spend and projected finish.", "one row"),
    "train": (
        "Train metrics, 25-step bins",
        "train/loss, grad norm, learning rate and throughput from W&B, averaged over 25 steps.",
        "25-step bins, max where named",
    ),
    "val": (
        "Validation loss at each validation",
        "val/packed_loss and val/old_protocol_loss from W&B, with mean train loss over 100 steps.",
        "train_ma100: mean train/loss over the 100 steps ending at the step",
    ),
    "health": (
        "Per-block health probes",
        "health/block_NN/* from W&B at each probe, one row per block and probe.",
        "probe batch from the validation text",
    ),
    "final_norm": (
        "Final norm output size",
        "health/final_norm_output from W&B at each probe.",
        "mean token norm after the final RMSNorm",
    ),
    "system": (
        "GPU and host metrics, 5-minute bins",
        "W&B system metrics: GPU utilization, power, temperature, clock and memory.",
        "5-minute bins, temperature is the max",
    ),
    "stalls": (
        "Stalls between steps",
        "Steps followed by a wall-clock gap over 3x the median step time.",
        "step is the step before the gap",
    ),
    "sft_summary": (
        "SFT: old vs new summary",
        "Both SFT runs' steps, final validation loss, real tokens, hours, cost and FLOP utilization.",
        f"one row; old real tokens assume rows {OLD_SFT_FILL:.0%} full (design doc), an estimate",
    ),
    "sft_compare_val": (
        "SFT: validation loss by real tokens, old and new",
        "Old run val_loss and new run val/smoltalk_loss at each validation. Each run used its own validation code, so compare each run with itself.",
        f"one row per run and validation; old real tokens = step x positions per step x {OLD_SFT_FILL}",
    ),
    "sft_checks": (
        "SFT: health checks and verdicts",
        "The pretraining checks run on the SFT run's W&B history, validation on val/smoltalk_loss.",
        "thresholds are in each row's rule column",
    ),
    "sft_train": (
        "SFT: train metrics, 10-step bins",
        "train/loss, grad norm, learning rate and throughput from W&B, averaged over 10 steps.",
        "10-step bins, max where named",
    ),
    "sft_val": (
        "SFT: validation loss at each validation",
        "val/smoltalk_loss from W&B, with mean train loss over 100 steps.",
        "train_ma100: mean train/loss over the 100 steps ending at the step",
    ),
    "sft_depth_profile": (
        "SFT: health by block at three steps",
        "Per-block health metrics at the first, middle and last probe of SFT.",
        "one row per block and step",
    ),
    "sft_anomalies": (
        "SFT: anomaly scan by metric",
        "Jumps and late drifts in the SFT run's series, grouped by metric. Same rules as the pretraining scan.",
        f"after step {SFT_WARMUP_END}; series with fewer than 20 points there (the health probes) are not scanned",
    ),
    "sft_anomaly_series": (
        "SFT: anomaly scan series",
        "Every series of each flagged SFT metric, thinned.",
        "about 60 points per series",
    ),
    "sft_system": (
        "SFT: GPU and host metrics, 5-minute bins",
        "W&B system metrics for the SFT run: GPU utilization, power, temperature, clock and memory.",
        "5-minute bins, temperature is the max",
    ),
}

Rows = list[dict[str, Any]]


@dataclass(frozen=True)
class Runs:
    """What ``fetch`` downloads. ``old_segments`` are the old run's W&B runs in order; each later one resumed from
    a checkpoint, so it may repeat steps the one before it logged, and owns everything from its first step on."""

    new_history: pd.DataFrame
    new_system: pd.DataFrame
    new_config: Mapping[str, Any]
    new_gpu: str
    old_segments: list[pd.DataFrame]
    old_gpu: str
    sft: SftRuns


@dataclass(frozen=True)
class SftRuns:
    """The new SFT run and the old run's SFT, which ran in one W&B run."""

    history: pd.DataFrame
    system: pd.DataFrame
    config: Mapping[str, Any]
    gpu: str
    old_history: pd.DataFrame
    old_gpu: str


def sig(x: Any, n: int = 5) -> float | None:
    """``x`` to ``n`` significant figures, or None for a missing or non-finite value, so the JSON stays strict."""
    if x is None:
        return None
    x = float(x)
    return float(f"{x:.{n}g}") if math.isfinite(x) else None


def non_embedding_parameters(model: Mapping[str, Any]) -> int:
    """Parameters outside the tied embedding: attention, SwiGLU MLP and the two norms per block, plus the final
    norm."""
    d, d_ff, layers = int(model["d_model"]), int(model["d_ff"]), int(model["n_layers"])
    kv = d // int(model["n_heads"]) * int(model["n_kv_heads"])
    block = 2 * d * d + 2 * d * kv + 3 * d * d_ff + 2 * d
    return layers * block + d


def stalls(runtime: pd.Series, *, val_every: int) -> pd.DataFrame:
    """Steps followed by a wall-clock gap over STALL_FACTOR median steps. ``runtime`` is indexed by step; a gap
    shows on the step after the one that caused it, so ``step`` is the step before the gap."""
    gap = runtime.diff().dropna()
    gap = gap[gap > 0]
    med = float(gap.median())
    found = gap[gap > STALL_FACTOR * med]
    steps = found.index.to_numpy() - 1
    return pd.DataFrame({"step": steps, "gap_s": found.to_numpy(), "with_validation": steps % val_every == 0})


def _time_split(runtime: pd.Series, *, val_every: int) -> dict[str, float]:
    gap = runtime.diff().dropna()
    gap = gap[gap > 0]
    med = float(gap.median())
    stall = gap[gap > STALL_FACTOR * med]
    with_val = (stall.index.to_numpy() - 1) % val_every == 0
    return {
        "step_s": med,
        "compute_h": float(gap[gap <= STALL_FACTOR * med].sum()) / 3600,
        "eval_and_checkpoint_h": float((stall[with_val] - med).sum()) / 3600,
        "checkpoint_only_h": float((stall[~with_val] - med).sum()) / 3600,
        "stalls": float(len(stall)),
        "stall_median_s": float(stall[~with_val].median()) if (~with_val).any() else 0.0,
        "steps": float(len(gap)),
    }


def cross_step(curve: pd.Series, target: float) -> float | None:
    """First step at which ``curve`` (indexed by step) falls below ``target``, interpolated linearly between
    points; None if it never does."""
    below = curve[curve < target]
    if below.empty:
        return None
    s1 = below.index.min()
    i = curve.index.get_loc(s1)
    if i == 0:
        return float(s1)
    s0 = curve.index[i - 1]
    return float(s0 + (s1 - s0) * (curve[s0] - target) / (curve[s0] - curve[s1]))


def forecast(new: pd.Series, old: pd.Series, *, at: int, horizon: int) -> tuple[float, float]:
    """The new curve at ``at + horizon``: its drop over the ``horizon`` steps before ``at``, scaled by the old
    run's next drop over its previous one. Both runs share the LR schedule, which shapes the drops."""
    for step, curve, name in (
        (at - horizon, new, "new"),
        (at, new, "new"),
        (at - horizon, old, "old"),
        (at, old, "old"),
        (at + horizon, old, "old"),
    ):
        if step not in curve.index:
            raise ValueError(f"forecast from {at} over {horizon} needs the {name} run at step {step}")
    ratio = float((new[at - horizon] - new[at]) / (old[at - horizon] - old[at]))
    return float(new[at] - ratio * (old[at] - old[at + horizon])), ratio


def backtest(new: pd.Series, old: pd.Series, *, horizon: int, first: int, val_every: int) -> Rows:
    """``forecast`` run from every validation step from ``first`` on (and at least ``horizon`` in) that has a
    known answer ``horizon`` steps later, with its error against that answer."""
    last = int(new.index.max())
    rows: Rows = []
    for at in range(max(first, horizon + val_every), last - horizon + 1, val_every):
        pred, ratio = forecast(new, old, at=at, horizon=horizon)
        actual = float(new[at + horizon])
        rows.append(
            {
                "from_step": at,
                "to_step": at + horizon,
                "predicted": sig(pred),
                "actual": sig(actual),
                "error": sig(pred - actual, 3),
                "ratio": sig(ratio, 3),
            }
        )
    return rows


def loss_spikes(loss: pd.Series, *, window: int = 201, sds: float = 8.0) -> list[int]:
    """Steps whose loss is more than ``sds`` robust SDs above its rolling median."""
    med = loss.rolling(window, center=True, min_periods=window // 4).median()
    mad = (loss - med).abs().rolling(window, center=True, min_periods=window // 4).median() * 1.4826
    return [int(s) for s in loss.index[(loss - med) > sds * mad]]


def thin(sr: pd.Series, *, points: int) -> pd.Series:
    """About ``points`` evenly spaced values of ``sr``, plus both sides of its largest step-to-step change, so a
    flagged jump stays visible in a sparkline."""
    keep = set(sr.index[:: max(1, math.ceil(len(sr) / points))])
    d = sr.diff().abs()
    if d.notna().any():
        at = d.idxmax()
        keep |= {at, sr.index[sr.index.get_loc(at) - 1]}
    return sr.loc[sorted(keep)]


def _family(name: str) -> str:
    return name.split("/", 2)[-1] if name.startswith("health/block_") else name


def scan(series: Mapping[str, pd.Series], lr: pd.Series, *, warmup_end: int) -> tuple[Rows, Rows]:
    """Jumps and late drifts in each series after ``warmup_end``, then the flags grouped by metric family (one
    metric across all blocks). Returns (flagged series, families, riskiest first)."""
    flagged: Rows = []
    for name, full in series.items():
        sr = full.loc[warmup_end:].dropna()
        if len(sr) < 20 or sr.std() == 0:
            continue
        d = sr.diff().dropna()
        mad = float((d - d.median()).abs().median()) * 1.4826
        jump_z = float((d - d.median()).abs().max() / mad) if mad > 0 else 0.0
        if name == "train/data_wait_s" and sr.max() < 0.1:  # sub-0.1 s waits are timer noise, not a slow loader
            jump_z = 0.0
        tail = sr.iloc[int(len(sr) * 0.75) :]
        trend = float(pd.Series(tail.to_numpy()).rank().corr(pd.Series(np.arange(len(tail)), dtype=float)))
        change = float((tail.iloc[-1] - tail.iloc[0]) / (abs(sr).median() or 1.0))
        follows_lr = abs(float(sr.rank().corr(lr.reindex(sr.index).rank()))) > 0.9
        per_step = len(sr) > 100
        kinds = []
        if jump_z > (12 if per_step else 6):
            kinds.append("jump")
        if abs(trend) > 0.9 and abs(change) > 0.05:
            kinds.append("late drift")
        if not kinds:
            continue
        score = max(jump_z / (12 if per_step else 6), abs(change) / 0.05 * abs(trend))
        if follows_lr and kinds == ["late drift"]:
            score *= 0.25  # a drift that follows the LR schedule is expected; rank it below unexplained ones
        flagged.append(
            {
                "name": name,
                "series": name.replace("health/", ""),
                "kinds": kinds,
                "score": score,
                "jump_step": int(d.sub(d.median()).abs().idxmax()),
                "late_change": change,
                "follows_lr": follows_lr,
            }
        )

    families: Rows = []
    for fam in dict.fromkeys(_family(f["name"]) for f in flagged):
        rows = [f for f in flagged if _family(f["name"]) == fam]
        drift = [f for f in rows if "late drift" in f["kinds"]]
        grow = [f for f in drift if f["late_change"] > 0]
        shrink = [f for f in drift if f["late_change"] < 0]
        jumps = [f for f in rows if "jump" in f["kinds"]]
        lr_share = sum(f["follows_lr"] for f in rows) / len(rows)
        risky = (any(k in fam for k in RISKY_UP) and any(not f["follows_lr"] for f in grow)) or (
            any(k in fam for k in RISKY_DOWN) and any(not f["follows_lr"] for f in shrink)
        )
        if risky:
            verdict, rank = "watch: moving in the risky direction", 0
        elif lr_share > 0.5 and not jumps:
            verdict, rank = "expected: follows the LR schedule", 3
        elif jumps and not drift:
            verdict, rank = "isolated jump: one step-to-step change, no lasting trend", 1
        else:
            verdict, rank = "benign direction: moving the safe way", 2
        worst = max(rows, key=lambda f: f["score"])
        families.append(
            {
                "family": fam,
                "flagged": len(rows),
                "of": sum(1 for n in series if _family(n) == fam),
                "growing": len(grow),
                "shrinking": len(shrink),
                "jumps": len(jumps),
                "median_late_change": sig(np.median([f["late_change"] for f in rows]), 3),
                "worst": worst["series"],
                "worst_jump_step": worst["jump_step"] if "jump" in worst["kinds"] else None,
                "follows_lr_share": sig(lr_share, 3),
                "verdict": verdict,
                "rank": rank,
                "score": sig(max(f["score"] for f in rows), 3),
            }
        )
    families.sort(key=lambda f: (f["rank"], -f["score"]))
    return flagged, families


# ---------------------------------------------------------------------------------------------------- the build


@dataclass(frozen=True)
class _Prepared:
    t: pd.DataFrame  # new run, one row per step
    v: pd.DataFrame  # new run, one row per validation
    h: pd.DataFrame  # new run, one row per health probe
    s: pd.DataFrame  # new run, system metrics by time
    ot: pd.DataFrame  # old run, one row per step, segments joined
    ov: pd.Series  # old run validation loss by step
    old_runtimes: list[pd.Series]  # each segment's _runtime by step, the steps it owns


def _by_step(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    out = frame[frame[column].notna()].set_index("step").sort_index()
    out.index = out.index.astype(int)
    if out.index.duplicated().any():
        raise ValueError(f"{column} is logged twice for some step")
    return out


def _prepare(runs: Runs) -> _Prepared:
    hist = runs.new_history
    t, v = _by_step(hist, "train/loss"), _by_step(hist, "val/packed_loss")
    h = _by_step(hist, "health/block_00/grad_norm")
    if not np.isfinite(t["train/loss"]).all() or not np.isfinite(t["train/grad_norm"]).all():
        raise ValueError("the new run logged a non-finite loss or gradient norm")
    owned, runtimes = [], []
    for i, seg in enumerate(runs.old_segments):
        end = runs.old_segments[i + 1]["_step"].min() if i + 1 < len(runs.old_segments) else math.inf
        own = seg[seg["_step"] < end]
        owned.append(own)
        runtimes.append(own[own["loss"].notna()].set_index("_step")["_runtime"].sort_index())
    old = pd.concat(owned)
    ot = old[old["loss"].notna()].set_index("_step").sort_index()
    ov = old[old["val_loss"].notna()].set_index("_step")["val_loss"].sort_index()
    if ot.index.duplicated().any() or ov.index.duplicated().any():
        raise ValueError("the old run's segments overlap after joining")
    return _Prepared(t=t, v=v, h=h, s=runs.new_system.sort_values("_runtime"), ot=ot, ov=ov, old_runtimes=runtimes)


def _block_cols(h: pd.DataFrame, metric: str) -> pd.DataFrame:
    cols = sorted(c for c in h.columns if c.startswith("health/block_") and c.endswith("/" + metric))
    return h[cols]


def _check(rows: Rows, area: str, name: str, status: str, value: str, rule: str, detail: str) -> None:
    if status not in ("ok", "watch", "problem"):
        raise ValueError(f"status {status!r}")
    rows.append({"area": area, "check": name, "status": status, "value": value, "rule": rule, "detail": detail})


def _checks(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame],
    cfg: Mapping[str, Any],
    gpu: str,
    stall_rows: pd.DataFrame,
    *,
    val_col: str,
    warmup_end: int,
) -> Rows:
    """Health checks on one run. ``frames`` are its steps, validations, health probes and system metrics."""
    t, v, h, s = frames
    tr = cfg["train"]
    out: Rows = []
    post = t.loc[warmup_end:]
    train_ma = t["train/loss"].rolling(100).mean()
    last_step = int(t.index.max())

    spikes = loss_spikes(post["train/loss"])
    _check(
        out,
        "Loss",
        "Loss spikes",
        "ok" if not spikes else "problem",
        str(len(spikes)),
        f"0 steps more than 8 robust SD above the rolling 201-step median, after step {warmup_end}",
        "No step after warmup jumps above its neighbourhood." if not spikes else f"Spikes at steps {spikes[:5]}.",
    )
    gap = float(v[val_col].iloc[-1] - train_ma.loc[v.index[-1]])
    _check(
        out,
        "Loss",
        "Validation minus train loss",
        "ok" if gap < 0.05 else "watch",
        f"{gap:+.3f}",
        f"under 0.05 nats ({val_col} minus mean train loss over 100 steps)",
        "Validation tracks training: no sign of overfitting.",
    )
    if len(v) >= 3:
        dv = float(v[val_col].iloc[-1] - v[val_col].iloc[-3])
        span = int(v.index[-1] - v.index[-3])
        _check(
            out,
            "Loss",
            "Validation still improving",
            "ok" if dv < 0 else "watch",
            f"{dv:+.4f} over last {span} steps",
            f"{val_col} lower than {span} steps ago",
            "Validation loss is still falling." if dv < 0 else "Validation loss has stopped falling.",
        )

    clip_norm = float(tr["grad_clip_norm"])
    clip = float((post["train/grad_norm"] > clip_norm).mean())
    early = float((t.loc[:warmup_end, "train/grad_norm"] > clip_norm).mean())
    _check(
        out,
        "Optimizer",
        "Gradient clipping after warmup",
        "ok" if clip < 0.01 else "watch",
        f"{clip:.1%} of steps",
        f"under 1% of steps past grad_clip_norm {clip_norm} after step {warmup_end}",
        f"Before step {warmup_end}, {early:.0%} of steps clipped, as expected early on.",
    )
    gmed = post["train/grad_norm"].rolling(201, center=True, min_periods=50).median()
    gspikes = [int(x) for x in post.index[post["train/grad_norm"] > 4 * gmed]]
    _check(
        out,
        "Optimizer",
        "Gradient spikes after warmup",
        "ok" if not gspikes else "watch",
        f"{len(gspikes)} at steps {', '.join(map(str, gspikes[:5]))}" if gspikes else "0",
        "no step with grad norm over 4x its rolling 201-step median after warmup",
        "Isolated spikes with no loss spike after them, so clipping absorbed them."
        if not spikes
        else "At least one gradient spike came with a loss spike.",
    )
    if last_step - 5000 > warmup_end:
        gn_a = float(t.loc[last_step - 5000 : last_step - 4000, "train/grad_norm"].median())
        gn_b = float(t.loc[last_step - 1000 :, "train/grad_norm"].median())
        _check(
            out,
            "Optimizer",
            "Gradient norm trend",
            "ok" if gn_b / gn_a < 1.25 else "watch",
            f"{gn_a:.3f} to {gn_b:.3f}",
            "median grad norm up less than 25% over the last 5000 steps",
            "A slow rise while the learning rate decays is common late in a cosine schedule.",
        )
    utw = _block_cols(h, "update_to_weight")
    _check(
        out,
        "Optimizer",
        "Update-to-weight ratio",
        "ok" if utw.to_numpy().max() < 1e-2 else "watch",
        f"peak {utw.to_numpy().max():.1e}, now {utw.iloc[-1].max():.1e}",
        "under 1e-2 in every block",
        "Tracks the learning rate and is even across depth.",
    )

    logit = _block_cols(h, "max_attention_logit")
    _check(
        out,
        "Attention",
        "Largest attention logit",
        "ok" if logit.to_numpy().max() < 100 else "watch",
        f"{logit.to_numpy().max():.1f}",
        f"under 100 (the run's alert fires at {ATTENTION_LOGIT_ALERT:.0f})",
        "Nothing near the range where softmax saturates.",
    )
    ent = _block_cols(h, "attention_entropy").iloc[-1]
    _check(
        out,
        "Attention",
        "Attention entropy collapse",
        "ok" if ent.min() > 1.0 else "problem",
        f"min {ent.min():.2f} nats ({ent.idxmin().split('/')[1]})",
        "every block above 1.0 nat",
        "No block's attention has collapsed onto one token.",
    )
    out_now = _block_cols(h, "out_proj_output_norm").iloc[-1]
    quiet = out_now.idxmin().split("/")[1]
    quiet_share = float(out_now.min() / out_now.median())
    _check(
        out,
        "Attention",
        "Quietest attention block",
        "watch" if quiet_share < 0.2 else "ok",
        f"{quiet}: output {out_now.min():.2f}, {quiet_share:.0%} of the median block",
        "every block's attention output at least 20% of the median block's",
        "An attention layer that writes this little costs capacity, not stability.",
    )

    dead = _block_cols(h, "inactive_gate_share") if any(c.endswith("inactive_gate_share") for c in h.columns) else None
    if dead is not None:
        _check(
            out,
            "MLP",
            "Dead SwiGLU gates",
            "ok" if dead.to_numpy().max() == 0 else "watch",
            f"{dead.to_numpy().max():.1%}",
            "0% of gates inactive on every probe token",
            "No dead units in any block at any point." if dead.to_numpy().max() == 0 else "Some units never fire.",
        )

    growth = []
    for m in ("q_proj", "k_proj", "v_proj", "out_proj", "w_down"):
        for col in _block_cols(h, f"{m}_output_norm").columns:
            sr = h[col].loc[warmup_end:]
            recent_from = sr.index[max(0, len(sr) - 21)]
            growth.append((float(sr.max() / sr.iloc[0]), col, int(sr.idxmax()), float(sr.iloc[-1] / sr[recent_from])))
    g_max, g_col, g_peak, g_recent = max(growth)
    rising = [g for g in growth if g[0] >= 2 and g[3] > 1.05]
    _check(
        out,
        "Stability",
        "Projection output growth",
        "problem" if rising else ("watch" if g_max >= 2 else "ok"),
        f"{g_max:.2f}x ({g_col.removeprefix('health/')})",
        f"no projection output above 2x its step-{warmup_end} size and still rising",
        f"Peaked at step {g_peak} and changed {g_recent - 1:+.0%} over the last 20 probes. "
        f"{len(rising)} projections are past 2x and still rising.",
    )
    fn = h["health/final_norm_output"]
    fn_change = float(fn.iloc[-1] / fn.iloc[max(0, len(fn) - 21)] - 1)
    _check(
        out,
        "Stability",
        "Final-norm output trend",
        "watch" if fn_change > 0.02 else "ok",
        f"{fn.iloc[0]:.1f} to {fn.iloc[-1]:.1f}",
        "changed under 2% over the last 20 probes",
        f"{fn_change:+.1%} over the last 20 probes: when rising, the final RMSNorm gain keeps growing and logits "
        "keep sharpening.",
    )

    step_s = float(t["_runtime"].diff().median())
    stall_h = float((stall_rows["gap_s"] - step_s).sum() / 3600)
    wall_h = float(t["_runtime"].max() / 3600)
    share = stall_h / wall_h
    rate = float(cfg["dollars_per_hour"])
    plain = stall_rows.loc[~stall_rows["with_validation"], "gap_s"]
    _check(
        out,
        "Efficiency",
        "Stall every 100 steps",
        "problem" if share > 0.02 else "ok",
        f"{len(stall_rows)} stalls, {stall_h:.2f} h ({share:.0%} of wall time)",
        "stalls under 2% of wall time",
        f"Each checkpoint stops the GPU for about {float(plain.median()) if len(plain) else 0:.0f} s, about "
        f"${stall_h * rate:.0f} at ${rate}/h so far. The checkpoint writes, fsyncs and re-reads the model and "
        "optimizer state to hash it (checkpoint.py).",
    )
    if cfg.get("throughput_baseline") is not None:  # SFT runs have no smoke-run baseline
        base = float(cfg["throughput_baseline"])
        tps = float(t["train/tokens_per_s"].iloc[-500:].median())
        _check(
            out,
            "Efficiency",
            "Throughput",
            "ok" if tps > THROUGHPUT_ALERT_SHARE * base else "problem",
            f"{tps / 1000:.1f}k tokens/s",
            f"above {THROUGHPUT_ALERT_SHARE:.0%} of the {base / 1000:.1f}k baseline",
            f"{tps / base:.0%} of baseline; max data wait after step 1: {t['train/data_wait_s'].iloc[1:].max():.2f} s.",
        )
    mem, card = float(t["train/gpu_peak_mem_gb"].max()), GPU_MEMORY_GB[gpu]
    _check(
        out,
        "System",
        "GPU memory",
        "ok" if mem / card < 0.95 else "watch",
        f"{mem:.1f} of {card:.0f} GB",
        "peak under 95% of the card",
        "Peak allocation stays below the card's memory.",
    )
    rss0 = float(s["system.proc.memory.rssMB"].iloc[:20].median() / 1024)
    rss1 = float(s["system.proc.memory.rssMB"].iloc[-20:].median() / 1024)
    positions = int(tr["micro_batches"]) * int(tr["rows_per_micro_batch"]) * int(tr["seq_len"])
    _check(
        out,
        "System",
        "Process memory growth",
        "watch" if rss1 > 2 * rss0 else "ok",
        f"{rss0:.1f} to {rss1:.1f} GB",
        "process memory at most double its start",
        f"Host memory in use is {float(s['system.memory_percent'].iloc[-20:].median()):.0f}%. Memory-mapped token "
        f"shards being paged in would look like this: the full run reads about "
        f"{int(tr['steps']) * positions * 2 / 1e9:.1f} GB of uint16 tokens. An inference, not a measurement.",
    )
    temp = float(s["system.gpu.0.temp"].max())
    ecc = int(s["system.gpu.0.uncorrectedMemoryErrors"].max() + s["system.gpu.0.correctedMemoryErrors"].max())
    ooms = int(s["system.proc.memory.oomKills"].max())
    _check(
        out,
        "System",
        "GPU temperature and errors",
        "ok" if temp < 85 and ecc == 0 and ooms == 0 else "problem",
        f"max {temp:.0f} C, {ecc} ECC errors, {ooms} OOM kills",
        "under 85 C, no ECC errors, no OOM kills",
        f"Power cap {s['system.gpu.0.enforcedPowerLimitWatts'].max():.0f} W; median SM clock "
        f"{s['system.gpu.0.smClock'].median():.0f} MHz.",
    )
    share_min = float(t["train/real_token_share"].min())
    _check(
        out,
        "Data",
        "Real-token share",
        "ok" if share_min >= REAL_TOKEN_SHARE_MIN else "problem",
        f"min {share_min:.3f}",
        f"at least {REAL_TOKEN_SHARE_MIN} (train.py REAL_TOKEN_SHARE_MIN)",
        "Packed rows carry no padding.",
    )
    order = {"problem": 0, "watch": 1, "ok": 2}
    return sorted(out, key=lambda c: order[c["status"]])


def _blocks(h: pd.DataFrame) -> list[str]:
    return sorted({c.split("/")[1] for c in h.columns if c.startswith("health/block_")})


def _train_rows(t: pd.DataFrame, *, width: int) -> Rows:
    return [
        {
            "step": int(g.index.max()),
            "loss": sig(g["train/loss"].mean()),
            "loss_max": sig(g["train/loss"].max()),
            "grad_norm": sig(g["train/grad_norm"].mean()),
            "grad_norm_max": sig(g["train/grad_norm"].max()),
            "lr": sig(g["train/lr"].mean()),
            "tokens_per_s": sig(g["train/tokens_per_s"].median()),
        }
        for _, g in t.groupby((t.index - 1) // width)
    ]


def _system_rows(s: pd.DataFrame) -> Rows:
    s5 = s.assign(bin=(s["_runtime"] // 300).astype(int))
    return [
        {
            "hours": sig(g["_runtime"].mean() / 3600, 4),
            "gpu_util": sig(g["system.gpu.0.gpu"].mean(), 3),
            "gpu_temp_c": sig(g["system.gpu.0.temp"].max(), 3),
            "gpu_power_w": sig(g["system.gpu.0.powerWatts"].mean(), 4),
            "sm_clock_mhz": sig(g["system.gpu.0.smClock"].median(), 4),
            "proc_rss_gb": sig(g["system.proc.memory.rssMB"].mean() / 1024, 4),
            "host_mem_pct": sig(g["system.memory_percent"].mean(), 3),
        }
        for _, g in s5.groupby("bin")
    ]


def _depth_rows(h: pd.DataFrame, steps: list[int]) -> Rows:
    return [
        {"step": x, "block": int(b.split("_")[1]), **{m: sig(h.loc[x, f"health/{b}/{m}"]) for m in HEALTH_METRICS}}
        for x in steps
        for b in _blocks(h)
    ]


def _scan_rows(h: pd.DataFrame, t: pd.DataFrame, *, warmup_end: int) -> tuple[dict[str, pd.Series], Rows, Rows, Rows]:
    """The anomaly scan over every health and scanned train series: (series, flagged, families, sparkline rows)."""
    series = {
        c: h[c].astype(float) for c in h.columns if c.startswith("health/block_") or c == "health/final_norm_output"
    }
    series |= {c: t[c].astype(float) for c in SCANNED_TRAIN}
    flagged, families = scan(series, t["train/lr"], warmup_end=warmup_end)
    spark: Rows = []
    for fam in (f["family"] for f in families):
        for name in (n for n in series if _family(n) == fam):
            sr = series[name].loc[warmup_end:].dropna()
            blk = int(name.split("/")[1].split("_")[1]) if name.startswith("health/block_") else -1
            spark += [
                {"family": fam, "block": blk, "step": int(k), "value": sig(x, 4)}
                for k, x in thin(sr, points=60).items()
            ]
    return (
        series,
        flagged,
        families or [{"family": None, "verdict": "none flagged"}],
        spark or [{"family": None, "block": None, "step": None, "value": None}],
    )


def _useful_mfu(step_s: float, *, positions: int, params: int, share: float, peak_tflops: float) -> tuple[float, float]:
    """(FLOP utilization, utilization counting real tokens only) for one optimizer step of ``positions``."""
    mfu = 6 * params * positions / step_s / 1e12 / peak_tflops
    return mfu, mfu * share


def _sft(sft: SftRuns) -> dict[str, Rows]:
    """The SFT datasets: the new SFT run's health, and its validation loss beside the old run's SFT."""
    cfg, tr = sft.config, sft.config["train"]
    peak = PEAK_TFLOPS[sft.gpu]
    if PEAK_TFLOPS[sft.old_gpu] != peak:
        raise ValueError(f"old SFT on {sft.old_gpu}, new on {sft.gpu}: utilizations would not compare")
    hist = sft.history
    t, v, h = _by_step(hist, "train/loss"), _by_step(hist, SFT_VAL), _by_step(hist, "health/block_00/grad_norm")
    if not np.isfinite(t["train/loss"]).all() or not np.isfinite(t["train/grad_norm"]).all():
        raise ValueError("the SFT run logged a non-finite loss or gradient norm")
    s = sft.system.sort_values("_runtime")
    old = sft.old_history
    ot = old[old["loss"].notna()].set_index("_step").sort_index()
    ov = old[old["val_loss"].notna()].set_index("_step")["val_loss"].sort_index()
    positions = int(tr["micro_batches"]) * int(tr["rows_per_micro_batch"]) * int(tr["seq_len"])
    params = non_embedding_parameters(cfg["model"])
    val_every = int(pd.Series(v.index).diff().median())
    share = float(t["train/real_token_share"].mean())
    train_ma = t["train/loss"].rolling(100).mean()
    out: dict[str, Rows] = {}

    out["sft_train"] = _train_rows(t, width=10)
    out["sft_val"] = [
        {"step": int(k), "val": sig(r[SFT_VAL]), "train_ma100": sig(train_ma.get(k))} for k, r in v.iterrows()
    ]
    out["sft_compare_val"] = [
        {"run": "old", "step": int(k), "real_tokens_b": sig(k * positions * OLD_SFT_FILL / 1e9, 4), "val_loss": sig(x)}
        for k, x in ov.items()
    ] + [
        {"run": "new", "step": int(k), "real_tokens_b": sig(k * positions * share / 1e9, 4), "val_loss": sig(x)}
        for k, x in v[SFT_VAL].items()
    ]
    out["sft_system"] = _system_rows(s)
    stall_rows = stalls(t["_runtime"], val_every=val_every)
    out["sft_checks"] = _checks((t, v, h, s), cfg, sft.gpu, stall_rows, val_col=SFT_VAL, warmup_end=SFT_WARMUP_END)
    probes = [int(x) for x in h.index]
    out["sft_depth_profile"] = _depth_rows(h, sorted({probes[0], probes[len(probes) // 2], probes[-1]}))
    series, flagged, out["sft_anomalies"], out["sft_anomaly_series"] = _scan_rows(h, t, warmup_end=SFT_WARMUP_END)

    new_step_s = float(t["_runtime"].diff().median())
    old_step_s = float(ot["_runtime"].diff().median())
    new_mfu, new_useful = _useful_mfu(new_step_s, positions=positions, params=params, share=share, peak_tflops=peak)
    old_mfu, old_useful = _useful_mfu(
        old_step_s, positions=positions, params=params, share=OLD_SFT_FILL, peak_tflops=peak
    )
    rate = float(cfg["dollars_per_hour"])
    old_hours = float(ot["_runtime"].max()) / 3600
    last_step = int(t.index.max())
    old_last = int(max(ot.index.max(), ov.index.max()))  # its last validation follows its last logged train step
    new_tokens = last_step * positions * share
    old_tokens = ov.index.to_numpy() * positions * OLD_SFT_FILL
    # Each run against itself: where the old run stood when it had seen as many real tokens as the new run's total.
    old_at_new = (
        float(np.interp(new_tokens, old_tokens, ov.to_numpy()))
        if old_tokens[0] <= new_tokens <= old_tokens[-1]
        else None
    )
    statuses = [c["status"] for c in out["sft_checks"]]
    out["sft_summary"] = [
        {
            "step": last_step,
            "steps_planned": int(tr["steps"]),
            "val_final": sig(v[SFT_VAL].iloc[-1]),
            "val_first": sig(v[SFT_VAL].iloc[0]),
            "val_first_step": int(v.index[0]),
            "train_loss_ma100": sig(train_ma.iloc[-1]),
            "real_tokens_b": sig(new_tokens / 1e9, 4),
            "hours": sig(float(t["_runtime"].max()) / 3600, 4),
            "spend_usd": sig(t["train/spend_usd"].iloc[-1], 4),
            "step_s": sig(new_step_s, 4),
            "mfu": sig(new_mfu, 3),
            "useful_mfu": sig(new_useful, 3),
            "old_steps": old_last,
            "old_val_final": sig(ov.iloc[-1]),
            "old_val_first": sig(ov.iloc[0]),
            "old_val_first_step": int(ov.index[0]),
            "old_val_at_new_tokens": sig(old_at_new),
            "old_gain_after_new_tokens": sig(old_at_new - float(ov.iloc[-1])) if old_at_new is not None else None,
            "old_real_tokens_b": sig(old_last * positions * OLD_SFT_FILL / 1e9, 4),
            "old_hours": sig(old_hours, 4),
            "old_usd_at_new_rate": sig(old_hours * rate, 4),
            "old_step_s": sig(old_step_s, 4),
            "old_mfu": sig(old_mfu, 3),
            "old_useful_mfu": sig(old_useful, 3),
            "problems": statuses.count("problem"),
            "watches": statuses.count("watch"),
            "oks": statuses.count("ok"),
            "scanned": len(series),
            "flagged": len(flagged),
            "snapshot": dt.datetime.fromtimestamp(float(hist["_timestamp"].max()), dt.UTC).isoformat(
                timespec="seconds"
            ),
        }
    ]
    return out


def build(runs: Runs) -> dict[str, Rows]:
    """Every dataset the page reads, as rows of plain JSON values."""
    cfg, tr = runs.new_config, runs.new_config["train"]
    peak = PEAK_TFLOPS[runs.new_gpu]
    if PEAK_TFLOPS[runs.old_gpu] != peak:
        raise ValueError(f"old run on {runs.old_gpu}, new on {runs.new_gpu}: utilizations would not compare")
    p = _prepare(runs)
    t, v, h, s, ot, ov = p.t, p.v, p.h, p.s, p.ot, p.ov
    steps_planned = int(tr["steps"])
    positions = int(tr["micro_batches"]) * int(tr["rows_per_micro_batch"]) * int(tr["seq_len"])
    params = non_embedding_parameters(cfg["model"])
    val_every = int(pd.Series(v.index).diff().median())
    last_step = int(t.index.max())
    train_ma = t["train/loss"].rolling(100).mean()
    out: dict[str, Rows] = {}

    # ---- new run series
    out["train"] = _train_rows(t, width=25)
    out["val"] = [
        {
            "step": int(k),
            "val_packed": sig(r["val/packed_loss"]),
            "val_old_protocol": sig(r["val/old_protocol_loss"]),
            "train_ma100": sig(train_ma.get(k)),
        }
        for k, r in v.iterrows()
    ]
    blocks = _blocks(h)
    out["health"] = [
        {
            "step": int(k),
            "block": int(b.split("_")[1]),
            **{m: sig(r.get(f"health/{b}/{m}")) for m in (*HEALTH_METRICS, "inactive_gate_share")},
        }
        for k, r in h.iterrows()
        for b in blocks
    ]
    out["final_norm"] = [
        {"step": int(k), "final_norm_output": sig(x)} for k, x in h["health/final_norm_output"].items()
    ]
    out["system"] = _system_rows(s)
    stall_rows = stalls(t["_runtime"], val_every=val_every)
    out["stalls"] = [
        {"step": int(r.step), "gap_s": sig(r.gap_s, 4), "with_validation": bool(r.with_validation)}
        for r in stall_rows.itertuples()
    ]
    out["checks"] = _checks(
        (t, v, h, s), cfg, runs.new_gpu, stall_rows, val_col="val/packed_loss", warmup_end=WARMUP_END
    )

    # ---- old vs new validation
    new_op = v["val/old_protocol_loss"]
    old_final = float(ov.loc[ov.index.max()])
    out["compare_val"] = [
        {
            "step": int(k),
            "old": sig(ov.get(k)),
            "new_old_protocol": sig(new_op.get(k)),
            "new_packed": sig(v["val/packed_loss"].get(k)),
            "difference": sig(new_op[k] - ov[k]) if k in new_op.index and k in ov.index else None,
            "old_real_tokens_b": sig(k * positions * OLD_FILL / 1e9, 4),
            "new_real_tokens_b": sig(k * positions / 1e9, 4),
        }
        for k in sorted(set(ov.index) | set(new_op.index))
    ]
    crossed = cross_step(new_op, old_final)
    old_total_tokens = steps_planned * positions * OLD_FILL
    new_at_equal_tokens = float(np.interp(old_total_tokens / positions, new_op.index, new_op.to_numpy()))

    # ---- forecast, backtested
    last_val = int(new_op.index.max())
    horizon = steps_planned - last_val
    back_horizon = horizon if horizon > 0 else FINISHED_BACKTEST_HORIZON
    back = backtest(new_op, ov, horizon=back_horizon, first=BACKTEST_FIRST, val_every=val_every)
    errors = np.array([b["error"] for b in back], dtype=float)
    rmse = float(np.sqrt((errors**2).mean())) if len(back) else math.nan
    if horizon > 0:
        final_pred, _ = forecast(new_op, ov, at=last_val, horizon=horizon)
        out["forecast"] = [
            {
                "step": last_val,
                "forecast": sig(new_op[last_val]),
                "low": sig(new_op[last_val]),
                "high": sig(new_op[last_val]),
            }
        ]
        for step in range(last_val + val_every, steps_planned + 1, val_every):
            pred, _ = forecast(new_op, ov, at=last_val, horizon=step - last_val)
            spread = 2 * rmse * (step - last_val) / horizon
            out["forecast"].append(
                {"step": step, "forecast": sig(pred), "low": sig(pred - spread), "high": sig(pred + spread)}
            )
    else:  # the run is finished: nothing to forecast, the last point is the answer
        final_pred = float(new_op[last_val])
        out["forecast"] = [
            {"step": last_val, "forecast": sig(final_pred), "low": sig(final_pred), "high": sig(final_pred)}
        ]
    out["backtest"] = back or [
        {"from_step": None, "to_step": None, "predicted": None, "actual": None, "error": None, "ratio": None}
    ]

    # ---- train-side comparison and time split
    def bins(frame: pd.DataFrame, col: str, how: str) -> pd.Series:
        return getattr(frame[col].groupby((frame.index // 100) * 100 + 100), how)()

    ostep = pd.concat([rt.diff() for rt in p.old_runtimes]).where(lambda x: x > 0)
    nstep = t["_runtime"].diff()
    ob_g, nb_g = bins(ot, "grad_norm", "mean"), bins(t, "train/grad_norm", "mean")
    ob_s = ostep.groupby((ostep.index // 100) * 100 + 100).median()
    nb_s = nstep.groupby((nstep.index // 100) * 100 + 100).median()
    out["compare_train"] = [
        {
            "step": int(k),
            "old_grad_norm": sig(ob_g.get(k)),
            "new_grad_norm": sig(nb_g.get(k)),
            "old_step_s": sig(ob_s.get(k), 4),
            "new_step_s": sig(nb_s.get(k), 4),
        }
        for k in sorted(set(ob_g.index) | set(nb_g.index))
    ]
    parts = [_time_split(rt, val_every=val_every) for rt in p.old_runtimes]
    t_old = {k: (parts[0][k] if k in ("step_s", "stall_median_s") else sum(x[k] for x in parts)) for k in parts[0]}
    t_new = _time_split(t["_runtime"], val_every=val_every)
    eff: Rows = []
    for label, tm, share in (("old", t_old, OLD_FILL), ("new", t_new, 1.0)):
        total_h = tm["compute_h"] + tm["eval_and_checkpoint_h"] + tm["checkpoint_only_h"]
        per_1000_h = total_h / tm["steps"] * 1000
        positions_s = positions / tm["step_s"]
        tflops = 6 * params * positions_s / 1e12
        eff.append(
            {
                "run": label,
                "gpu": runs.old_gpu if label == "old" else runs.new_gpu,
                "step_s": sig(tm["step_s"], 4),
                "positions_per_s": sig(positions_s, 4),
                "model_tflops": sig(tflops, 4),
                "mfu": sig(tflops / peak, 3),
                "real_token_share": sig(share, 3),
                "useful_mfu": sig(tflops * share / peak, 3),
                "real_tokens_per_s": sig(positions_s * share, 4),
                "hours_per_1000_steps": sig(per_1000_h, 4),
                "usd_per_billion_real_tokens": sig(
                    per_1000_h * float(cfg["dollars_per_hour"]) / (1000 * positions * share / 1e9), 4
                ),
                "compute_h": sig(tm["compute_h"], 4),
                "eval_and_checkpoint_h": sig(tm["eval_and_checkpoint_h"], 4),
                "checkpoint_only_h": sig(tm["checkpoint_only_h"], 4),
                "stalls": int(tm["stalls"]),
                "stall_median_s": sig(tm["stall_median_s"], 3),
                "steps": int(tm["steps"]),
                "total_h": sig(total_h, 4),
            }
        )
    out["efficiency"] = eff

    # ---- depth profile and scan
    pick = [x for x in (500, 2000, 5000, 10000) if x in h.index and x < int(h.index.max())] + [int(h.index.max())]
    out["depth_profile"] = _depth_rows(h, pick)
    series, flagged, out["anomalies"], out["anomaly_series"] = _scan_rows(h, t, warmup_end=WARMUP_END)

    # ---- one-row summaries
    gap_mean = float(t["_runtime"].diff().iloc[-2000:].mean())
    eta_h = (steps_planned - last_step) * gap_mean / 3600
    spend = float(t["train/spend_usd"].iloc[-1])
    statuses = [c["status"] for c in out["checks"]]
    snapshot = dt.datetime.fromtimestamp(float(runs.new_history["_timestamp"].max()), dt.UTC).isoformat(
        timespec="seconds"
    )
    out["summary"] = [
        {
            "step": last_step,
            "steps_planned": steps_planned,
            "val_packed": sig(v["val/packed_loss"].iloc[-1]),
            "train_loss_ma100": sig(train_ma.iloc[-1]),
            "spend_usd": sig(spend, 4),
            "eta_h": sig(eta_h, 3),
            "spend_projected_usd": sig(spend + eta_h * float(cfg["dollars_per_hour"]), 4),
            "problems": statuses.count("problem"),
            "watches": statuses.count("watch"),
            "oks": statuses.count("ok"),
            "snapshot": snapshot,
        }
    ]
    stall_share = (t_new["checkpoint_only_h"] + t_new["eval_and_checkpoint_h"]) / (
        t_new["compute_h"] + t_new["checkpoint_only_h"] + t_new["eval_and_checkpoint_h"]
    )
    out["headline"] = [
        {
            "step": last_step,
            "steps_planned": steps_planned,
            "last_val_step": last_val,
            "new_old_protocol": sig(new_op[last_val]),
            "old_at_same_step": sig(ov.get(last_val)),
            "difference_now": sig(new_op[last_val] - ov[last_val]) if last_val in ov.index else None,
            "old_final": sig(old_final),
            "cross_step": sig(crossed, 5),
            "cross_share": sig(crossed / steps_planned, 3) if crossed is not None else None,
            "forecast_final": sig(final_pred),
            "forecast_low": sig(final_pred - 2 * rmse) if horizon > 0 else sig(final_pred),
            "forecast_high": sig(final_pred + 2 * rmse) if horizon > 0 else sig(final_pred),
            "forecast_horizon": horizon,
            "backtest_horizon": back_horizon,
            "forecast_gain": sig(final_pred - old_final),
            "backtest_rmse": sig(rmse, 3),
            "backtest_max_error": sig(np.abs(errors).max(), 3) if len(back) else None,
            "backtest_n": len(back),
            "equal_tokens_step": sig(old_total_tokens / positions, 5),
            "new_at_equal_tokens": sig(new_at_equal_tokens),
            "old_total_real_tokens_b": sig(old_total_tokens / 1e9, 3),
            "new_mfu": eff[1]["mfu"],
            "old_mfu": eff[0]["mfu"],
            "new_useful_mfu": eff[1]["useful_mfu"],
            "old_useful_mfu": eff[0]["useful_mfu"],
            "slowdown": sig(t_new["step_s"] / t_old["step_s"] - 1, 3),
            "new_stall_share": sig(stall_share, 3),
            "scanned": len(series),
            "flagged": len(flagged),
            "families_watch": sum(1 for f in out["anomalies"] if str(f["verdict"]).startswith("watch")),
            "families_flagged": sum(1 for f in out["anomalies"] if f["family"] is not None),
            "snapshot": snapshot,
        }
    ]
    out |= _sft(runs.sft)
    missing = set(DATASETS) - set(out)
    if missing:
        raise AssertionError(f"build made no rows for {sorted(missing)}")
    return out


def dataset_documents(blobs: Mapping[str, str], *, updated_at: str) -> dict[str, dict[str, Any]]:
    """The dashboard's ``datasets/<name>`` documents, each pointing at its uploaded file."""
    all_sets = DATASETS | BEHAVIOUR_DATASETS | STORY_DATASETS
    missing = [name for name in all_sets if name not in blobs]
    if missing:
        raise KeyError(f"no uploaded file for datasets {', '.join(missing)}")
    docs = {}
    for name, (title, description, _) in all_sets.items():
        docs[f"datasets/{name}"] = {
            "title": title,
            "description": description,
            "source": {"kind": "file", "url": blobs[name], "name": f"{name}.json", "format": "json"},
            "updated": {"at": updated_at, "by": "scripts/health_report.py"},
            "fixed": True,
        }
    return docs


# ---------------------------------------------------------------------------------------------------- I/O


def _fetch_distill(path: str, directory: Path) -> None:
    import wandb  # only fetch needs it

    run = wandb.Api(timeout=120).run(path)
    run.history(samples=1_000_000, pandas=True).to_parquet(directory / "distill_history.parquet")
    print(f"fetched the distill run {path} ({run.state}) into {directory}")


def _fetch(run_path: str, sft_path: str, directory: Path, distill_path: str = DEFAULT_DISTILL_RUN) -> None:
    import wandb  # only fetch needs it

    api = wandb.Api(timeout=120)
    directory.mkdir(parents=True, exist_ok=True)
    record = json.loads(OLD_RUN_RECORD.read_text())
    old_ids = [record["resumes"]["id"], record["run"]["id"]]
    manifest: dict[str, Any] = {
        "new": run_path,
        "old": [f"{OLD_PROJECT}/{i}" for i in old_ids],
        "fetched_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    new = api.run(run_path)
    new.history(samples=1_000_000, pandas=True).to_parquet(directory / "new_history.parquet")
    new.history(stream="system", samples=1_000_000, pandas=True).to_parquet(directory / "new_system.parquet")
    manifest["new_config"] = dict(new.config)
    manifest["new_gpu"] = (new.metadata or {}).get("gpu")
    manifest["new_state"] = new.state
    gpus = []
    for i, path in enumerate(manifest["old"]):
        old = api.run(path)
        old.history(samples=1_000_000, pandas=True).to_parquet(directory / f"old_{i}.parquet")
        gpus.append((old.metadata or {}).get("gpu"))
    if len(set(gpus)) != 1:
        raise ValueError(f"the old run's segments ran on different GPUs: {gpus}")
    manifest["old_gpu"] = gpus[0]
    sft = api.run(sft_path)
    sft.history(samples=1_000_000, pandas=True).to_parquet(directory / "sft_history.parquet")
    sft.history(stream="system", samples=1_000_000, pandas=True).to_parquet(directory / "sft_system.parquet")
    old_sft = api.run(OLD_SFT_RUN)
    old_sft.history(samples=1_000_000, pandas=True).to_parquet(directory / "old_sft.parquet")
    manifest |= {
        "sft": sft_path,
        "sft_config": dict(sft.config),
        "sft_gpu": (sft.metadata or {}).get("gpu"),
        "sft_state": sft.state,
        "old_sft": OLD_SFT_RUN,
        "old_sft_gpu": (old_sft.metadata or {}).get("gpu"),
    }
    manifest["distill"] = distill_path
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    _fetch_distill(distill_path, directory)
    print(
        f"fetched {run_path} ({new.state}), {len(old_ids)} old segments, SFT {sft_path} ({sft.state}) and old SFT "
        f"{OLD_SFT_RUN} into {directory}"
    )


# ------------------------------------------------------------------------------------------- behaviour

# The models traced by `python -m packedlm.compare`, in column order: (name, label, chat evaluation file).
# The distilled model is optional so the view can be built before the compare stage has run on it.
STUDENTS = (
    ("old", "Old model (v1)", "chat-old.json"),
    ("sft", "New SFT", "chat.json"),
    ("distill", "Distilled", "chat-distill.json"),
)
REQUIRED_STUDENTS = ("old", "sft")
TEACHER_LABEL = "OLMo 2 1B Instruct (teacher)"
BENCHMARK_NAMES = ("arc_easy", "hellaswag", "piqa")

BEHAVIOUR_DATASETS: dict[str, tuple[str, str, str]] = {
    "behaviour_models": (
        "Models side by side: scores and behaviour",
        "Benchmarks and SmolTalk loss (python -m packedlm.evaluate) and the trace summary (python -m packedlm.compare).",
        "one row per model, the teacher last",
    ),
    "behaviour_prompts": (
        "Comparison prompts: per-model summary",
        "Per prompt and model: teacher-answer loss per token, tokens agreeing with the teacher, answer length.",
        "one row per comparison prompt",
    ),
    "behaviour_tokens": (
        "Comparison answers token by token",
        "Each model's greedy answer with log-probability, entropy and runner-up tokens, and the teacher's answer.",
        "one row per prompt and model; tlp is the teacher's answer scored by that model, end token last",
    ),
}


LOOP_TOKENS = 8  # an answer "repeats itself" when some run of this many tokens appears LOOP_TIMES times or more
LOOP_TIMES = 3


def repeats_itself(tokens: list[str]) -> bool:
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(tokens) - LOOP_TOKENS + 1):
        run = tuple(tokens[i : i + LOOP_TOKENS])
        counts[run] = counts.get(run, 0) + 1
        if counts[run] >= LOOP_TIMES:
            return True
    return False


def _agreeing_prefix(student: list[str], teacher: list[str]) -> int:
    n = 0
    for a, b in zip(student, teacher, strict=False):
        if a != b:
            break
        n += 1
    return n


def behaviour(directory: Path) -> dict[str, Rows]:
    """The side-by-side datasets from DIR/eval (compare-*.json, chat*.json) and DIR/teacher/comparison.json."""
    teacher_path = directory / "teacher" / "comparison.json"
    teacher = json.loads(teacher_path.read_text())
    teacher_sha = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    students: list[tuple[str, str, str, dict[str, Any], dict[str, Any]]] = []
    for name, label, chat_file in STUDENTS:
        path = directory / "eval" / f"compare-{name}.json"
        if not path.exists():
            if name in REQUIRED_STUDENTS:
                raise FileNotFoundError(f"{path} is missing")
            continue
        trace = json.loads(path.read_text())
        chat = json.loads((directory / "eval" / chat_file).read_text())
        if trace["teacher_sha256"] != teacher_sha:
            raise ValueError(f"{path} was traced against another teacher file than {teacher_path}")
        students.append((name, label, chat_file, trace, chat))
    for field in ("prompts_sha256", "tokenizer_sha256"):
        if len({s[3][field] for s in students}) != 1:
            raise ValueError(f"the compare files disagree on {field}")
    prompts = [a["prompt"] for a in students[0][3]["answers"]]
    if [t["prompt"] for t in teacher] != prompts or any(
        [a["prompt"] for a in s[3]["answers"]] != prompts for s in students
    ):
        raise ValueError("the compare files and the teacher file do not hold the same prompts in the same order")

    models: Rows = []
    for name, label, chat_file, trace, chat in students:
        row: dict[str, Any] = {"model": name, "label": label}
        for bench in BENCHMARK_NAMES:
            b = chat["benchmarks"][bench]
            row |= {
                bench: b["score"],
                f"{bench}_lo": b["interval"][0],
                f"{bench}_hi": b["interval"][1],
                f"{bench}_chance": b["chance"],
            }
        row |= {
            "smoltalk_loss": chat["losses"]["smoltalk_loss"]["value"],
            "teacher_nll": trace["summary"]["teacher_nll"],
            "finished": trace["summary"]["stopped"],
            "answers": len(trace["answers"]),
            "mean_tokens": sig(np.mean([len(a["tokens"]) for a in trace["answers"]]), 4),
            "mean_entropy": trace["summary"]["mean_entropy"],
            "max_new_tokens": trace["max_new_tokens"],
            "repeats": sum(repeats_itself(a["tokens"]) for a in trace["answers"]),
            "cut_looping": sum(not a["stopped"] and repeats_itself(a["tokens"]) for a in trace["answers"]),
            "weights_sha256": trace["weights_sha256"],
            "git_commit": trace["git_commit"],
            "source": f"eval/compare-{name}.json, eval/{chat_file}",
        }
        models.append(row)
    teacher_tokens = [a["teacher_tokens"] for a in students[0][3]["answers"]]
    limit = students[0][3]["max_new_tokens"]
    if any(s[3]["max_new_tokens"] != limit for s in students):
        raise ValueError("the compare files were traced with different token limits")
    models.append(
        {
            "model": "teacher",
            "label": TEACHER_LABEL,
            **{b: None for b in BENCHMARK_NAMES},
            "smoltalk_loss": None,
            "teacher_nll": None,
            # Like for like: the teacher could write 1,024 of its own tokens; count only answers within the students' limit.
            "finished": sum(len(t) <= limit for t in teacher_tokens),
            "max_new_tokens": limit,
            "repeats": sum(repeats_itself(t) for t in teacher_tokens),
            "cut_looping": sum(len(t) > limit and repeats_itself(t[:limit]) for t in teacher_tokens),
            "answers": len(teacher),
            "mean_tokens": sig(np.mean([len(t) for t in teacher_tokens]), 4),
            "mean_entropy": None,
            "source": "teacher/comparison.json (python -m packedlm.teacher, greedy)",
        }
    )

    prompt_rows: Rows = []
    token_rows: Rows = []
    for i, prompt in enumerate(prompts):
        row = {"i": i, "prompt": prompt, "teacher_tokens": len(teacher_tokens[i])}
        for name, _, _, trace, _ in students:
            a = trace["answers"][i]
            scores = a["teacher_logprob"]
            row |= {
                f"{name}_nll": sig(-sum(scores) / len(scores), 4),
                f"{name}_agree": _agreeing_prefix(a["tokens"], teacher_tokens[i]),
                f"{name}_tokens": len(a["tokens"]),
                f"{name}_stopped": a["stopped"],
            }
            token_rows.append(
                {
                    "i": i,
                    "model": name,
                    "t": a["tokens"],
                    "lp": [round(x, 2) for x in a["logprob"]],
                    "h": [round(x, 2) for x in a["entropy"]],
                    "alt": [[[t, round(lp, 2)] for t, lp in step[1:]] for step in a["top"]],
                    "stop": a["stopped"],
                    "tlp": [round(x, 2) for x in scores],
                }
            )
        token_rows.append({"i": i, "model": "teacher", "t": teacher_tokens[i]})
        prompt_rows.append(row)
    return {"behaviour_models": models, "behaviour_prompts": prompt_rows, "behaviour_tokens": token_rows}


# ------------------------------------------------------------------------------------------------ story

# Which chapter of the page each launcher stage belongs to.
CHAPTERS = {
    "prepare": "pretraining",
    "smoke": "pretraining",
    "pretrain": "pretraining",
    "sft": "sft",
    "evaluate": "evaluation",
    "teacher": "distillation",
    "distill": "distillation",
    "compare": "comparison",
}

STORY_DATASETS: dict[str, tuple[str, str, str]] = {
    "story_ledger": (
        "Where the money went, stage by stage",
        "Every pod the launcher started (.launches.jsonl), with the hours and dollars RunPod billed for it.",
        "one row per stage, then pods missing from the ledger and volume storage; usd is blank if not billed yet",
    ),
    "story_checks": (
        "Evaluation cross-checks",
        "The evaluate stage's losses against what training logged to W&B, and why the old checkpoint is not comparable.",
        "one row per check",
    ),
    "story_distill": (
        "The distillation experiment in numbers",
        "Teacher generation (teacher/summary.json) and the distill run (W&B), before and after.",
        "one row",
    ),
    "distill_train": (
        "Distill run: training loss",
        "train/loss and train/lr per step of the distill run, from W&B.",
        "one row per step",
    ),
}


def _hours(start: str, end: str) -> float:
    a = dt.datetime.fromisoformat(start.replace("Z", "+00:00"))
    b = dt.datetime.fromisoformat(end.replace("Z", "+00:00"))
    return (b - a).total_seconds() / 3600


def ledger(launches_path: Path, billing_path: Path) -> Rows:
    """One row per launcher stage: attempts, first start, last end, wall and billed hours, billed dollars."""
    events = [json.loads(line) for line in launches_path.read_text().splitlines() if line.strip()]
    billing = json.loads(billing_path.read_text())
    billed: dict[str, list[float]] = {}
    for rec in billing["pods"]:
        ms_usd = billed.setdefault(rec["pod_id"], [0.0, 0.0])
        ms_usd[0] += rec["time_billed_ms"]
        ms_usd[1] += rec["usd"]
    launches = {e["pod_id"]: e for e in events if e["event"] == "launch"}
    ends = {e["pod_id"]: e["at"] for e in events if e["event"] == "outcome"}
    stages: dict[str, dict[str, Any]] = {}
    for pod, launch in launches.items():
        stage = launch["stage"]
        row = stages.setdefault(
            stage,
            {
                "stage": stage,
                "chapter": CHAPTERS.get(stage, "other"),
                "attempts": 0,
                "pods": [],
                "started_at": None,
                "ended_at": None,
                "wall_h": 0.0,
                "billed_h": 0.0,
                "usd": 0.0,
                "unbilled": 0,
            },
        )
        row["attempts"] += 1
        row["pods"].append(pod)
        row["started_at"] = min(filter(None, [row["started_at"], launch["started_at"]]))
        if pod in ends:
            row["ended_at"] = max(filter(None, [row["ended_at"], ends[pod]]))
            row["wall_h"] += _hours(launch["started_at"], ends[pod])
        if pod in billed:
            row["billed_h"] += billed[pod][0] / 3_600_000
            row["usd"] += billed[pod][1]
        else:
            row["unbilled"] += 1
    rows: Rows = []
    for row in sorted(stages.values(), key=lambda r: r["started_at"]):
        if row["unbilled"] == row["attempts"]:
            row["usd"] = row["billed_h"] = None  # launched after the billing snapshot was read
        row["pods"] = ", ".join(row["pods"])
        row["usd"] = None if row["usd"] is None else round(row["usd"], 4)  # cents must add up to the bill
        row["billed_h"] = None if row["billed_h"] is None else sig(row["billed_h"], 4)
        row["wall_h"] = sig(row["wall_h"], 4)
        rows.append(row)
    stray = [p for p in billed if p not in launches]
    rows.append(
        {
            "stage": "unlisted pods",
            "chapter": "other",
            "attempts": len(stray),
            "pods": ", ".join(stray),
            "usd": round(sum(billed[p][1] for p in stray), 4),
            "billed_h": sig(sum(billed[p][0] for p in stray) / 3_600_000, 4),
        }
    )
    rows.append({"stage": "storage", "chapter": "other", "usd": round(billing["storage_usd"], 4)})
    for r in rows:
        r["billing_read_at"] = billing["read_at"]
    return rows


AGREE_NATS = 1e-3  # the design's cross-check tolerance is 1e-4 for the same code and data; 1e-3 allows bf16 rounding


def crosschecks(directory: Path, *, logged_old_protocol: float, logged_packed: float, old_final: float) -> Rows:
    """The evaluate stage's numbers against the training logs: the comparison rests on these agreeing."""

    def loss(name: str, key: str) -> float:
        return float(json.loads((directory / "eval" / f"{name}.json").read_text())["losses"][key]["value"])

    fp32 = loss("old-protocol-new-fp32", "old_protocol_loss")
    bf16 = loss("old-protocol-new-bf16", "old_protocol_loss")
    packed = loss("base", "packed_loss")
    old = loss("old-protocol-old-fp32", "old_protocol_loss")

    def row(check: str, measured: float, reference: float, source: str, verdict: str | None = None) -> dict[str, Any]:
        diff = measured - reference
        return {
            "check": check,
            "measured": sig(measured, 6),
            "reference": sig(reference, 6),
            "difference": sig(diff, 3),
            "verdict": verdict or ("agrees" if abs(diff) < AGREE_NATS else "differs"),
            "source": source,
        }

    return [
        row(
            "new base model, old protocol: evaluate against W&B",
            fp32,
            logged_old_protocol,
            "eval/old-protocol-new-fp32.json; W&B 4604b39f val/old_protocol_loss at step 18,500",
        ),
        row(
            "new base model, bf16 against fp32",
            bf16,
            fp32,
            "eval/old-protocol-new-bf16.json; eval/old-protocol-new-fp32.json",
        ),
        row(
            "new base model, packed loss: evaluate against W&B",
            packed,
            logged_packed,
            "eval/base.json; W&B 4604b39f val/packed_loss at step 18,500",
        ),
        row(
            "old published checkpoint, old protocol",
            old,
            old_final,
            "eval/old-protocol-old-fp32.json; artifacts/old_run.json (run n1n3wbq5, step 18,500)",
            "not comparable",
        ),
    ]


def story(directory: Path, *, built: Mapping[str, Rows], behaviour_rows: Mapping[str, Rows]) -> dict[str, Rows]:
    """The datasets that tie the chapters together: costs, cross-checks and the distillation experiment."""
    hist = pd.read_parquet(directory / "new_history.parquet")
    last = hist[hist["val/old_protocol_loss"].notna()].iloc[-1]
    checks = crosschecks(
        directory,
        logged_old_protocol=float(last["val/old_protocol_loss"]),
        logged_packed=float(last["val/packed_loss"]),
        old_final=float(built["headline"][0]["old_final"]),
    )
    teacher = json.loads((directory / "teacher" / "summary.json").read_text())
    distill = pd.read_parquet(directory / "distill_history.parquet")
    train = distill[distill["train/loss"].notna()]
    models = {m["model"]: m for m in behaviour_rows["behaviour_models"]}
    before, after = models["sft"], models.get("distill")
    if after is None:
        raise FileNotFoundError("the distillation story needs eval/compare-distill.json")
    val = distill["val/smoltalk_loss"].dropna()
    summary = {
        "teacher_prompts": teacher["prompts_selected"],
        "teacher_kept": teacher["answers_kept"],
        "teacher_tokens_m": sig(teacher["generated_tokens_this_run"] / 1e6, 3),
        "teacher_minutes": sig(teacher["generating_s_this_run"] / 60, 3),
        "distill_steps": int(train["step"].max()) + 1,
        "distill_minutes": sig(float(distill["_runtime"].max()) / 60, 3),
        "distill_spend_usd": sig(float(train["train/spend_usd"].max()), 3),
        "distill_loss_first": sig(float(train["train/loss"].iloc[0]), 4),
        "distill_loss_last": sig(float(train["train/loss"].iloc[-1]), 4),
        "smoltalk_before": before["smoltalk_loss"],
        "smoltalk_after": float(val.iloc[-1]),
        "source": "teacher/summary.json; W&B " + DEFAULT_DISTILL_RUN.rsplit("/", 1)[1],
    }
    for key in ("teacher_nll", "finished", "repeats", "arc_easy", "hellaswag", "piqa", "mean_tokens"):
        summary[f"{key}_before"], summary[f"{key}_after"] = before[key], after[key]
    series = [
        {"step": int(r["step"]), "loss": sig(float(r["train/loss"]), 5), "lr": float(r["train/lr"])}
        for _, r in train.iterrows()
    ]
    return {
        "story_ledger": ledger(directory / "launches.jsonl", directory / "billing.json"),
        "story_checks": checks,
        "story_distill": [summary],
        "distill_train": series,
    }


def _load(directory: Path) -> tuple[Runs, dict[str, Any]]:
    manifest = json.loads((directory / "manifest.json").read_text())
    runs = Runs(
        new_history=pd.read_parquet(directory / "new_history.parquet"),
        new_system=pd.read_parquet(directory / "new_system.parquet"),
        new_config=manifest["new_config"],
        new_gpu=manifest["new_gpu"],
        old_segments=[pd.read_parquet(directory / f"old_{i}.parquet") for i in range(len(manifest["old"]))],
        old_gpu=manifest["old_gpu"],
        sft=SftRuns(
            history=pd.read_parquet(directory / "sft_history.parquet"),
            system=pd.read_parquet(directory / "sft_system.parquet"),
            config=manifest["sft_config"],
            gpu=manifest["sft_gpu"],
            old_history=pd.read_parquet(directory / "old_sft.parquet"),
            old_gpu=manifest["old_sft_gpu"],
        ),
    )
    return runs, manifest


def _build(directory: Path) -> None:
    runs, manifest = _load(directory)
    data = build(runs)
    out = directory / "out"
    out.mkdir(exist_ok=True)
    code = Path(__file__).read_text()
    snapshot = data["summary"][0]["snapshot"]
    behaviour_rows = behaviour(directory)
    story_rows = story(directory, built=data, behaviour_rows=behaviour_rows)
    for name, rows in story_rows.items():
        meta = [
            {
                "label": "Sources",
                "value": "; ".join(sorted({str(r["source"]) for r in rows if "source" in r}))
                or STORY_DATASETS[name][1],
            },
            {"label": "Rows", "value": STORY_DATASETS[name][2]},
            {"label": "health_report.py", "value": code, "type": "code", "lang": "python"},
        ]
        (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False, ensure_ascii=False))
    for name, rows in behaviour_rows.items():
        meta = [
            {
                "label": "Files",
                "value": ", ".join(
                    sorted({str(r["source"]) for r in rows if "source" in r}) or ["eval/compare-*.json"]
                ),
            },
            {"label": "Rows", "value": BEHAVIOUR_DATASETS[name][2]},
            {"label": "health_report.py", "value": code, "type": "code", "lang": "python"},
        ]
        (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False, ensure_ascii=False))
    for name, rows in data.items():
        sft_set = name.startswith("sft_")
        meta = [
            {"label": "New run", "value": manifest["sft"] if sft_set else manifest["new"]},
            {"label": "Old run", "value": manifest["old_sft"] if sft_set else " + ".join(manifest["old"])},
            {"label": "Rows", "value": DATASETS[name][2]},
            {"label": "Snapshot", "value": snapshot},
            {"label": "health_report.py", "value": code, "type": "code", "lang": "python"},
        ]
        (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}, allow_nan=False))
    head = data["headline"][0]
    print(
        f"wrote {len(data) + len(behaviour_rows) + len(story_rows)} datasets to {out}; run {manifest['new_state']} at step {head['step']}, "
        f"checks {data['summary'][0]['problems']} problem / {data['summary'][0]['watches']} watch; "
        f"SFT {manifest['sft_state']} at step {data['sft_summary'][0]['step']}, "
        f"checks {data['sft_summary'][0]['problems']} problem / {data['sft_summary'][0]['watches']} watch"
    )


def _docs(directory: Path, blobs_path: Path) -> None:
    blobs = json.loads(blobs_path.read_text())
    docs = directory / "docs"
    docs.mkdir(exist_ok=True)
    now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    for path, doc in dataset_documents(blobs, updated_at=now).items():
        (docs / f"{path.replace('/', '__')}.json").write_text(json.dumps(doc))
    (docs / "dash__meta.json").write_text(json.dumps({"title": DASHBOARD_TITLE}))
    (docs / "files__index.html.json").write_text(json.dumps({"text": PAGE.read_text()}))
    print(
        f"wrote {len(DATASETS) + len(BEHAVIOUR_DATASETS) + len(STORY_DATASETS) + 2} documents to {docs}; file names are document paths with / as __"
    )


# ------------------------------------------------------------------------------------------------ GitHub Pages

SITE = REPO / "site"  # served by .github/workflows/pages.yml; dash.js and theme.css there are hand-written
D3_URL = "https://cdn.jsdelivr.net/npm/d3@7.9.2/dist/d3.min.js"  # the artifact runtime also gives pages d3 v7
SCRIPT_URL = "https://github.com/objones25/llm-from-scratch-v2/blob/{commit}/scripts/health_report.py"


def site_page(
    page: str, datasets: Mapping[str, tuple[str, str, str]], sources: Mapping[str, str], *, commit: str
) -> str:
    """The dashboard page as a standalone document, with a footer naming where every dataset came from."""
    body = "\n".join(line for line in page.splitlines() if not line.startswith('<meta name="dash-'))
    script = html.escape(SCRIPT_URL.format(commit=commit))
    rows = "\n".join(
        f'<tr><td><a href="data/{html.escape(name)}.json">{html.escape(title)}</a></td>'
        f"<td>{html.escape(description)}</td><td>{html.escape(sources.get(name, ''))}</td></tr>"
        for name, (title, description, _) in datasets.items()
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(DASHBOARD_TITLE)}</title>
<link rel="stylesheet" href="theme.css">
<script src="{D3_URL}"></script>
<script src="dash.js"></script>
</head>
<body>
<div id="dash-root">
{body}
<details class="site-sources">
<summary>Where every number comes from</summary>
<p>Each dataset below is a JSON file made by <a href="{script}">scripts/health_report.py</a> (commit <code>{commit[:12]}</code>) from the W&amp;B runs, evaluation files and billing records it names.</p>
<table><thead><tr><th>Dataset</th><th>What it holds</th><th>Sources</th></tr></thead>
<tbody>
{rows}
</tbody></table>
</details>
</div>
</body>
</html>
"""


def write_site(directory: Path, site: Path, *, commit: str) -> None:
    """Copy every built dataset into site/data (without the embedded script) and write site/index.html."""
    sets = DATASETS | BEHAVIOUR_DATASETS | STORY_DATASETS
    out = directory / "out"
    missing = [name for name in sets if not (out / f"{name}.json").exists()]
    if missing:
        raise FileNotFoundError(f"run build first; {out} lacks datasets: {', '.join(missing)}")
    (site / "data").mkdir(parents=True, exist_ok=True)
    sources = {}
    for name in sets:
        body = json.loads((out / f"{name}.json").read_text())
        # The page links the script once instead; each file would otherwise carry its 80 KB of source.
        body["meta"] = [m for m in body["meta"] if m.get("type") != "code"]
        sources[name] = next((str(m["value"]) for m in body["meta"] if m["label"] == "Sources"), "")
        (site / "data" / f"{name}.json").write_text(
            json.dumps(body, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        )
    (site / "data" / "index.json").write_text(json.dumps(list(sets)))
    (site / "index.html").write_text(site_page(PAGE.read_text(), sets, sources, commit=commit))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "build", "docs", "site"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--dir", type=Path, default=DEFAULT_DIR)
        if name == "fetch":
            cmd.add_argument("--run", default=DEFAULT_RUN, help="the new pretraining run, entity/project/id")
            cmd.add_argument("--sft", default=DEFAULT_SFT_RUN, help="the new SFT run, entity/project/id")
            cmd.add_argument("--distill", default=DEFAULT_DISTILL_RUN, help="the distill run, entity/project/id")
        if name == "site":
            cmd.add_argument("--out", type=Path, default=SITE, help="the folder GitHub Pages serves")
        if name == "docs":
            cmd.add_argument("--blobs", type=Path, required=True, help='JSON object {dataset: "/_blob/..."}')
    args = parser.parse_args(argv)
    if args.command == "fetch":
        _fetch(args.run, args.sft, args.dir, args.distill)
    elif args.command == "build":
        _build(args.dir)
    elif args.command == "site":
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, check=True, capture_output=True, text=True
        ).stdout.strip()
        write_site(args.dir, args.out, commit=commit)
        print(f"wrote {args.out}/index.html and its datasets from commit {commit[:12]}")
    else:
        _docs(args.dir, args.blobs)


if __name__ == "__main__":
    main()
