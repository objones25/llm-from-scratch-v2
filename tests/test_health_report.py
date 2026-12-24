"""Tests for scripts/health_report.py on small synthetic runs: no W&B, no network."""

import dataclasses
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "health_report.py"
_spec = importlib.util.spec_from_file_location("health_report", _PATH)
assert _spec is not None
assert _spec.loader is not None
hr = importlib.util.module_from_spec(_spec)
sys.modules["health_report"] = hr
_spec.loader.exec_module(hr)

STEPS = 3000
VAL_EVERY = 500
HEALTH_EVERY = 100
N_BLOCKS = 2
CONFIG = {
    "dollars_per_hour": 4.0,
    "throughput_baseline": 100_000.0,
    "model": {"d_ff": 3840, "d_model": 1440, "n_heads": 20, "n_kv_heads": 4, "n_layers": 20, "vocab_size": 32768},
    "train": {
        "steps": STEPS,
        "micro_batches": 8,
        "rows_per_micro_batch": 32,
        "seq_len": 2048,
        "warmup_steps": 200,
        "grad_clip_norm": 1.0,
    },
}
GPU = "NVIDIA H100 80GB HBM3"


def _val_curve(steps: np.ndarray, offset: float) -> np.ndarray:
    return 2.5 + offset + 2.0 / np.sqrt(steps / 100.0)


def _new_history(*, stall_s: float = 60.0) -> pd.DataFrame:
    steps = np.arange(1, STEPS + 1)
    step_s = np.full(STEPS, 4.6)
    step_s[np.flatnonzero(steps % HEALTH_EVERY == 1)[1:]] += stall_s  # the gap shows on the step after a checkpoint
    lr = 3e-4 * (0.1 + 0.9 * (1 - steps / STEPS))
    rng = np.random.default_rng(0)
    train = pd.DataFrame(
        {
            "step": steps.astype(float),
            "_runtime": np.cumsum(step_s),
            "_timestamp": 1.8e9 + np.cumsum(step_s),
            "train/loss": 3.0 - 0.1 * steps / STEPS + rng.normal(0, 0.01, STEPS),
            "train/grad_norm": 0.2 + rng.normal(0, 0.002, STEPS),
            "train/lr": lr,
            "train/tokens_per_s": np.full(STEPS, 110_000.0),
            "train/step_time_s": step_s,
            "train/data_wait_s": np.zeros(STEPS),
            "train/gpu_peak_mem_gb": np.full(STEPS, 70.0),
            "train/real_token_share": np.ones(STEPS),
            "train/spend_usd": np.cumsum(step_s) / 3600 * 4.0,
        }
    )
    val_steps = np.arange(VAL_EVERY, STEPS + 1, VAL_EVERY)
    val = pd.DataFrame(
        {
            "step": val_steps.astype(float),
            "_runtime": train.set_index("step").loc[val_steps.astype(float), "_runtime"].to_numpy(),
            "_timestamp": 1.8e9,
            "val/packed_loss": _val_curve(val_steps, 0.0),
            "val/old_protocol_loss": _val_curve(val_steps, -0.05),
        }
    )
    probe_steps = np.arange(HEALTH_EVERY, STEPS + 1, HEALTH_EVERY)
    health: dict[str, np.ndarray] = {"step": probe_steps.astype(float)}
    for b in range(N_BLOCKS):
        for m in hr.HEALTH_METRICS:
            health[f"health/block_{b:02d}/{m}"] = np.full(len(probe_steps), 1.0 + b)
        health[f"health/block_{b:02d}/update_to_weight"] = 1e-3 * (1 - probe_steps / STEPS) + 1e-5
        health[f"health/block_{b:02d}/inactive_gate_share"] = np.zeros(len(probe_steps))
    health["health/final_norm_output"] = np.linspace(40, 50, len(probe_steps))
    health["alert/attention_logit"] = np.zeros(len(probe_steps))
    h = pd.DataFrame(health)
    h["_runtime"] = 0.0
    h["_timestamp"] = 1.8e9
    return pd.concat([train, val, h], ignore_index=True)


def _old_segments() -> list[pd.DataFrame]:
    steps = np.arange(0, STEPS)
    full = pd.DataFrame(
        {
            "_step": steps,
            "_runtime": np.cumsum(np.full(STEPS, 4.3)),
            "loss": 3.1 - 0.1 * steps / STEPS,
            "grad_norm": np.full(STEPS, 0.25),
            "lr": 3e-4 * (0.1 + 0.9 * (1 - steps / STEPS)),
            "val_loss": np.nan,
        }
    )
    val_steps = np.arange(VAL_EVERY, STEPS + 1, VAL_EVERY)
    val = pd.DataFrame({"_step": val_steps, "_runtime": 0.0, "val_loss": _val_curve(val_steps, 0.04)})
    a = pd.concat([full[full["_step"] < 1700], val[val["_step"] < 1500]], ignore_index=True)
    # The resumed segment repeats steps 1500-1699, as the real old run repeated 13,750-13,897.
    b = full[full["_step"] >= 1500].copy()
    b["_runtime"] = np.cumsum(np.full(len(b), 4.3))
    b = pd.concat([b, val[val["_step"] >= 1500]], ignore_index=True)
    return [a, b]


def _system() -> pd.DataFrame:
    n = 200
    return pd.DataFrame(
        {
            "_runtime": np.arange(n) * 15.0,
            "_timestamp": 1.8e9 + np.arange(n) * 15.0,
            "system.gpu.0.gpu": np.full(n, 100.0),
            "system.gpu.0.temp": np.full(n, 64.0),
            "system.gpu.0.powerWatts": np.full(n, 690.0),
            "system.gpu.0.enforcedPowerLimitWatts": np.full(n, 700.0),
            "system.gpu.0.smClock": np.full(n, 1665.0),
            "system.gpu.0.correctedMemoryErrors": np.zeros(n),
            "system.gpu.0.uncorrectedMemoryErrors": np.zeros(n),
            "system.proc.memory.oomKills": np.zeros(n),
            "system.proc.memory.rssMB": np.linspace(2000, 20000, n),
            "system.memory_percent": np.full(n, 15.0),
        }
    )


SFT_CONFIG = {**CONFIG, "throughput_baseline": None, "train": {**CONFIG["train"], "stage": "sft", "warmup_steps": 50}}
OLD_SFT_STEPS = 8000  # long enough to pass the new run's real-token total at the old fill


def _sft() -> "hr.SftRuns":
    """The pretraining fixture relabelled as SFT: same steps, stalls and probes, validated on SmolTalk."""
    hist = _new_history().drop(columns="val/old_protocol_loss").rename(columns={"val/packed_loss": "val/smoltalk_loss"})
    steps = np.arange(1, OLD_SFT_STEPS + 1)
    old = pd.DataFrame(
        {
            "_step": steps,
            "_runtime": np.cumsum(np.full(OLD_SFT_STEPS, 4.5)),
            "loss": 1.5 - 0.3 * steps / OLD_SFT_STEPS,
            "grad_norm": np.full(OLD_SFT_STEPS, 0.4),
            "lr": np.full(OLD_SFT_STEPS, 3e-5),
            "val_loss": np.where(steps % VAL_EVERY == 0, 1.3 - 0.2 * steps / OLD_SFT_STEPS, np.nan),
        }
    )
    return hr.SftRuns(history=hist, system=_system(), config=SFT_CONFIG, gpu=GPU, old_history=old, old_gpu=GPU)


@pytest.fixture(scope="module")
def runs() -> "hr.Runs":
    return hr.Runs(
        new_history=_new_history(),
        new_system=_system(),
        new_config=CONFIG,
        new_gpu=GPU,
        old_segments=_old_segments(),
        old_gpu=GPU,
        sft=_sft(),
    )


@pytest.fixture(scope="module")
def built(runs: "hr.Runs") -> dict[str, list[dict[str, object]]]:
    return hr.build(runs)


# ---------------------------------------------------------------- building blocks


def test_non_embedding_parameters_match_the_old_checkpoint() -> None:
    # docs/old-model.md: 478,553,760 parameters counted once, minus the 32768 x 1440 tied embedding.
    assert hr.non_embedding_parameters(CONFIG["model"]) == 478_553_760 - 32768 * 1440


def test_stalls_finds_gaps_over_three_median_steps_and_marks_validation() -> None:
    runtime = pd.Series(np.cumsum([4.0] * 10 + [50.0] + [4.0] * 9), index=np.arange(1, 21))
    found = hr.stalls(runtime, val_every=10)
    assert list(found["step"]) == [10]
    assert found["gap_s"].iloc[0] == pytest.approx(50.0)
    assert bool(found["with_validation"].iloc[0])


def test_cross_step_interpolates_between_validation_points() -> None:
    curve = pd.Series([3.0, 2.0, 1.0], index=[0, 100, 200])
    assert hr.cross_step(curve, 1.5) == pytest.approx(150.0)
    assert hr.cross_step(curve, 0.5) is None


def test_forecast_is_exact_when_the_new_curve_is_the_old_shifted() -> None:
    steps = np.arange(500, 5001, 500)
    old = pd.Series(_val_curve(steps, 0.0), index=steps)
    new = old - 0.1
    predicted, ratio = hr.forecast(new, old, at=3500, horizon=1500)
    assert ratio == pytest.approx(1.0)
    assert predicted == pytest.approx(new[5000])


def test_forecast_refuses_a_horizon_it_cannot_see() -> None:
    steps = np.arange(500, 3001, 500)
    curve = pd.Series(_val_curve(steps, 0.0), index=steps)
    with pytest.raises(ValueError, match="needs the old run at step"):
        hr.forecast(curve, curve, at=2500, horizon=1000)


def test_loss_spikes_are_found_and_smooth_loss_has_none() -> None:
    rng = np.random.default_rng(1)
    smooth = pd.Series(3.0 + rng.normal(0, 0.01, 1000), index=np.arange(1000))
    assert hr.loss_spikes(smooth) == []
    spiked = smooth.copy()
    spiked[600] += 1.0
    assert hr.loss_spikes(spiked) == [600]


def test_scan_flags_a_jump_and_calls_an_lr_drift_expected() -> None:
    idx = np.arange(2000, 4000, 100)
    lr = pd.Series(np.linspace(3e-4, 3e-5, len(idx)), index=idx)
    flat = pd.Series(np.full(len(idx), 1.0) + np.random.default_rng(2).normal(0, 1e-3, len(idx)), index=idx)
    jumped = flat.copy()
    jumped.iloc[10:] += 1.0
    follows = pd.Series(lr.to_numpy() * 10, index=idx)
    series = {
        "health/block_00/grad_norm": jumped,
        "health/block_00/update_to_weight": follows,
        "health/block_00/residual_norm": flat,
    }
    families = {f["family"]: f for f in hr.scan(series, lr, warmup_end=2000)[1]}
    assert families["grad_norm"]["jumps"] == 1
    assert families["update_to_weight"]["verdict"].startswith("expected")
    assert "residual_norm" not in families


def test_scan_watches_a_norm_that_grows_against_the_schedule() -> None:
    idx = np.arange(2000, 6000, 100)
    lr = pd.Series(np.linspace(3e-4, 3e-5, len(idx)), index=idx)
    # Flat, then a late climb: the LR falls throughout, so the rank correlation with it stays weak.
    growing = pd.Series(np.r_[np.full(30, 10.0), np.linspace(10.0, 14.0, 10)], index=idx)
    family = hr.scan({"health/block_03/w_down_output_norm": growing}, lr, warmup_end=2000)[1][0]
    assert family["growing"] == 1
    assert family["verdict"].startswith("watch")


# ---------------------------------------------------------------- the whole build


def test_build_writes_every_dataset_as_strict_json(built: dict[str, list[dict[str, object]]]) -> None:
    assert set(built) == set(hr.DATASETS)
    for name, rows in built.items():
        assert rows, name
        json.dumps(rows, allow_nan=False)


def test_build_finds_the_checkpoint_stall_problem(built: dict[str, list[dict[str, object]]]) -> None:
    stall = next(c for c in built["checks"] if c["check"] == "Stall every 100 steps")
    assert stall["status"] == "problem"
    assert built["checks"][0]["status"] == "problem"  # worst first


def test_build_reports_no_stall_problem_without_stalls(runs: "hr.Runs") -> None:
    quiet = dataclasses.replace(runs, new_history=_new_history(stall_s=0.0))
    stall = next(c for c in hr.build(quiet)["checks"] if c["check"] == "Stall every 100 steps")
    assert stall["status"] == "ok"


def test_build_joins_the_resumed_old_run_without_repeats(built: dict[str, list[dict[str, object]]]) -> None:
    old_steps = [r["step"] for r in built["compare_val"] if r["old"] is not None]
    assert old_steps == list(range(VAL_EVERY, STEPS + 1, VAL_EVERY))
    old_time = next(r for r in built["efficiency"] if r["run"] == "old")
    assert old_time["steps"] == STEPS - 2  # 0..2999 has 2999 gaps, and the join itself is not one


def test_build_headline_compares_at_the_last_validation_step(built: dict[str, list[dict[str, object]]]) -> None:
    head = built["headline"][0]
    assert head["last_val_step"] == STEPS
    assert head["difference_now"] == pytest.approx(-0.09, abs=1e-6)
    assert head["cross_step"] is not None
    assert head["cross_step"] < STEPS


def test_build_refuses_an_unknown_gpu(runs: "hr.Runs") -> None:
    odd = dataclasses.replace(runs, new_gpu="Tesla T4")
    with pytest.raises(KeyError, match="Tesla T4"):
        hr.build(odd)


def test_dataset_documents_point_at_their_uploads(tmp_path: Path) -> None:
    every = hr.DATASETS | hr.BEHAVIOUR_DATASETS | hr.STORY_DATASETS
    blobs = {name: f"/_blob/{i:032x}" for i, name in enumerate(every)}
    docs = hr.dataset_documents(blobs, updated_at="2026-12-23T20:00:00+00:00")
    assert set(docs) == {f"datasets/{n}" for n in every}
    for name, doc in docs.items():
        src = doc["source"]
        assert src["url"] == blobs[name.split("/")[1]]
        assert src["format"] == "json"
        assert doc["fixed"] is True
        assert doc["title"]


def test_dataset_documents_refuse_a_missing_upload() -> None:
    with pytest.raises(KeyError, match="checks"):
        hr.dataset_documents({}, updated_at="2026-12-23T20:00:00+00:00")


def test_rounding_keeps_json_strict() -> None:
    assert hr.sig(math.nan) is None
    assert hr.sig(1.234567, 3) == pytest.approx(1.23)


def test_thinning_keeps_the_biggest_jump() -> None:
    sr = pd.Series(np.ones(1000), index=np.arange(1000))
    sr[537] = 5.0
    kept = hr.thin(sr, points=60)
    assert 537 in kept.index
    assert 536 in kept.index
    assert len(kept) <= 63


def test_scan_includes_the_final_norm(built: dict[str, list[dict[str, object]]]) -> None:
    # 2 blocks x 11 metrics + inactive_gate_share, plus final_norm_output and the 6 train series
    assert built["headline"][0]["scanned"] == N_BLOCKS * (len(hr.HEALTH_METRICS) + 1) + 1 + len(hr.SCANNED_TRAIN)


def test_backtest_scores_each_forecast_against_what_followed() -> None:
    steps = np.arange(500, 6001, 500)
    old = pd.Series(3.0 - 0.1 * np.log(steps), index=steps)
    new = old - 0.05
    rows = hr.backtest(new, old, horizon=1000, first=2000, val_every=500)
    assert [r["from_step"] for r in rows] == list(range(2000, 5001, 500))
    assert rows[-1]["to_step"] == 6000
    # parallel curves: the new run's drops equal the old run's, so every forecast is exact
    assert all(r["error"] == pytest.approx(0.0, abs=1e-9) for r in rows)
    assert all(r["ratio"] == pytest.approx(1.0) for r in rows)


def test_finished_run_still_has_a_backtest(built: dict[str, list[dict[str, object]]]) -> None:
    head = built["headline"][0]
    assert head["forecast_horizon"] == 0
    assert head["backtest_horizon"] == hr.FINISHED_BACKTEST_HORIZON


# ---------------------------------------------------------------- SFT


def test_sft_checks_judge_the_chat_validation_loss(built: dict[str, list[dict[str, object]]]) -> None:
    checks = {c["check"]: c for c in built["sft_checks"]}
    assert "val/smoltalk_loss" in str(checks["Validation still improving"]["rule"])
    assert "Throughput" not in checks  # no smoke-run baseline for SFT
    assert checks["Stall every 100 steps"]["status"] == "problem"


def test_sft_compares_old_and_new_by_real_tokens(built: dict[str, list[dict[str, object]]]) -> None:
    positions = 8 * 32 * 2048
    rows = built["sft_compare_val"]
    old = [r for r in rows if r["run"] == "old"]
    new = [r for r in rows if r["run"] == "new"]
    assert [r["step"] for r in old] == list(range(VAL_EVERY, OLD_SFT_STEPS + 1, VAL_EVERY))
    assert [r["step"] for r in new] == list(range(VAL_EVERY, STEPS + 1, VAL_EVERY))
    assert old[0]["real_tokens_b"] == pytest.approx(
        VAL_EVERY * positions * hr.OLD_SFT_FILL / 1e9, rel=1e-3
    )  # rounded to 4 figures
    assert new[0]["real_tokens_b"] == pytest.approx(VAL_EVERY * positions / 1e9, rel=1e-3)


def test_sft_summary_gives_both_runs_final_numbers(built: dict[str, list[dict[str, object]]]) -> None:
    row = built["sft_summary"][0]
    assert row["step"] == STEPS
    assert row["val_final"] == pytest.approx(float(_val_curve(np.array([STEPS]), 0.0)[0]), rel=1e-4)
    assert row["old_val_final"] == pytest.approx(1.1, rel=1e-4)
    assert row["old_steps"] == OLD_SFT_STEPS
    assert row["old_useful_mfu"] == pytest.approx(row["old_mfu"] * hr.OLD_SFT_FILL, rel=1e-2)
    assert row["problems"] >= 1


def test_sft_summary_reads_the_old_run_where_the_new_one_stopped(built: dict[str, list[dict[str, object]]]) -> None:
    row = built["sft_summary"][0]
    old_step = STEPS / hr.OLD_SFT_FILL  # same real tokens as the new run's last step
    expected = 1.3 - 0.2 * old_step / OLD_SFT_STEPS  # the fixture's old curve is linear in step
    assert row["old_val_at_new_tokens"] == pytest.approx(expected, rel=1e-4)
    assert row["old_gain_after_new_tokens"] == pytest.approx(expected - 1.1, rel=1e-3)
    assert row["old_val_first"] == pytest.approx(1.3 - 0.2 * VAL_EVERY / OLD_SFT_STEPS, rel=1e-4)


def test_sft_old_point_is_missing_when_the_old_run_saw_fewer_tokens(runs: "hr.Runs") -> None:
    short = runs.sft.old_history[runs.sft.old_history["_step"] <= 2000]
    row = hr.build(dataclasses.replace(runs, sft=dataclasses.replace(runs.sft, old_history=short)))["sft_summary"][0]
    assert row["old_val_at_new_tokens"] is None
    assert row["old_gain_after_new_tokens"] is None


# --- behaviour: the side-by-side comparison --------------------------------------------------------------------

B_PROMPTS = ["Say hi.", "Count to two."]


def _compare_file(
    name: str, answers: list[tuple[list[str], bool]], *, teacher_sha: str = "t" * 64
) -> dict[str, object]:
    rows = []
    for prompt, (tokens, stopped) in zip(B_PROMPTS, answers, strict=True):
        rows.append(
            {
                "prompt": prompt,
                "answer": "".join(tokens),
                "stopped": stopped,
                "tokens": tokens,
                "logprob": [-0.1234] * len(tokens),
                "entropy": [0.5] * len(tokens),
                "top": [[[t, -0.1234], ["x", -3.0], [None, -4.0]] for t in tokens],
                "teacher_tokens": ["Hi", "!", "\n"],
                "teacher_logprob": [-1.0, -2.0, -0.5, -0.25],
            }
        )
    return {
        "name": name,
        "weights_sha256": name * 4,
        "tokenizer_sha256": "k" * 64,
        "git_commit": "c" * 40,
        "prompts_sha256": "p" * 64,
        "teacher_sha256": teacher_sha,
        "max_new_tokens": 256,
        "summary": {"teacher_nll": 0.9375, "stopped": sum(s for _, s in answers), "mean_entropy": 0.5},
        "answers": rows,
    }


def _chat_file(arc: float) -> dict[str, object]:
    bench = {"score": arc, "interval": [arc - 0.02, arc + 0.02], "chance": 0.25, "n": 100}
    return {
        "benchmarks": {"arc_easy": bench, "hellaswag": bench, "piqa": bench},
        "losses": {"smoltalk_loss": {"value": 1.1}},
        "weights_sha256": "w" * 64,
    }


@pytest.fixture
def behaviour_dir(tmp_path: Path) -> Path:
    (tmp_path / "eval").mkdir()
    (tmp_path / "teacher").mkdir()
    teacher = [{"prompt": p, "answer": "Hi!", "finish_reason": "stop", "n_tokens": 2} for p in B_PROMPTS]
    (tmp_path / "teacher" / "comparison.json").write_text(json.dumps(teacher))
    sha = hr.hashlib.sha256((tmp_path / "teacher" / "comparison.json").read_bytes()).hexdigest()
    files = {
        "old": _compare_file("old", [(["Hello", " there"], True), (["one", " one", " one"], False)], teacher_sha=sha),
        "sft": _compare_file("sft", [(["Hi", " there"], True), (["one", ",", " two"], True)], teacher_sha=sha),
    }
    for name, body in files.items():
        (tmp_path / "eval" / f"compare-{name}.json").write_text(json.dumps(body))
    (tmp_path / "eval" / "chat-old.json").write_text(json.dumps(_chat_file(0.44)))
    (tmp_path / "eval" / "chat.json").write_text(json.dumps(_chat_file(0.48)))
    return tmp_path


def test_behaviour_has_a_row_per_model_with_its_benchmarks_and_the_teacher_last(behaviour_dir: Path) -> None:
    data = hr.behaviour(behaviour_dir)

    models = data["behaviour_models"]
    assert [m["model"] for m in models] == ["old", "sft", "teacher"]
    old = models[0]
    assert old["arc_easy"] == pytest.approx(0.44)
    assert old["arc_easy_lo"] == pytest.approx(0.42)
    assert old["arc_easy_chance"] == pytest.approx(0.25)
    assert old["smoltalk_loss"] == pytest.approx(1.1)
    assert old["teacher_nll"] == pytest.approx(0.9375)
    assert old["finished"] == 1
    assert old["source"] == "eval/compare-old.json, eval/chat-old.json"
    assert models[2]["finished"] == 2
    assert models[2]["arc_easy"] is None


def test_behaviour_measures_how_long_each_answer_agrees_with_the_teachers(behaviour_dir: Path) -> None:
    prompts = hr.behaviour(behaviour_dir)["behaviour_prompts"]

    assert [p["i"] for p in prompts] == [0, 1]
    assert prompts[0]["old_agree"] == 0
    assert prompts[0]["sft_agree"] == 1  # "Hi" matches, then " there" differs from "!"
    assert prompts[0]["old_nll"] == pytest.approx(0.9375)
    assert prompts[1]["old_stopped"] is False
    assert prompts[1]["teacher_tokens"] == 3


def test_behaviour_tokens_keep_each_answer_and_the_teacher_scored_by_each_model(behaviour_dir: Path) -> None:
    tokens = hr.behaviour(behaviour_dir)["behaviour_tokens"]

    assert [(r["i"], r["model"]) for r in tokens] == [
        (0, "old"),
        (0, "sft"),
        (0, "teacher"),
        (1, "old"),
        (1, "sft"),
        (1, "teacher"),
    ]
    old = tokens[0]
    assert old["t"] == ["Hello", " there"]
    assert old["lp"] == pytest.approx([-0.12, -0.12])
    assert [t for t, _ in old["alt"][0]] == ["x", None]  # the chosen token is not repeated
    assert [lp for _, lp in old["alt"][0]] == pytest.approx([-3.0, -4.0])
    assert old["tlp"] == pytest.approx([-1.0, -2.0, -0.5, -0.25])
    assert tokens[2]["t"] == ["Hi", "!", "\n"]


def test_behaviour_refuses_files_made_from_a_different_teacher_file(behaviour_dir: Path) -> None:
    path = behaviour_dir / "eval" / "compare-sft.json"
    body = json.loads(path.read_text())
    body["teacher_sha256"] = "0" * 64
    path.write_text(json.dumps(body))

    with pytest.raises(ValueError, match="teacher"):
        hr.behaviour(behaviour_dir)


def test_behaviour_needs_the_old_and_new_models(behaviour_dir: Path) -> None:
    (behaviour_dir / "eval" / "compare-sft.json").unlink()

    with pytest.raises(FileNotFoundError, match="compare-sft"):
        hr.behaviour(behaviour_dir)


def test_repeats_counts_an_answer_with_an_eight_token_run_seen_three_times() -> None:
    loop = ["a", "b", "c", "d", "e", "f", "g", "h"] * 3
    assert hr.repeats_itself(loop) is True
    assert hr.repeats_itself(loop[:16]) is False  # twice is not yet a loop
    assert hr.repeats_itself([str(i) for i in range(40)]) is False


def test_behaviour_counts_the_teacher_finished_only_within_the_students_token_limit(behaviour_dir: Path) -> None:
    paths = [behaviour_dir / "eval" / f"compare-{name}.json" for name in ("old", "sft")]
    [p.write_text(json.dumps(json.loads(p.read_text()) | {"max_new_tokens": 2})) for p in paths]

    teacher = hr.behaviour(behaviour_dir)["behaviour_models"][-1]

    assert teacher["finished"] == 0  # its answers are 3 tokens here, past the students' limit of 2
    assert teacher["max_new_tokens"] == 2


def test_behaviour_reports_how_many_answers_repeat_themselves(behaviour_dir: Path) -> None:
    path = behaviour_dir / "eval" / "compare-old.json"
    body = json.loads(path.read_text())
    body["answers"][0]["tokens"] = ["x", "y", "z", "w", "v", "u", "t", "s"] * 3
    body["answers"][0]["stopped"] = True
    body["answers"][1]["tokens"] = ["x", "y", "z", "w", "v", "u", "t", "s"] * 3
    body["answers"][1]["stopped"] = False
    path.write_text(json.dumps(body))

    models = hr.behaviour(behaviour_dir)["behaviour_models"]

    assert [m["repeats"] for m in models] == [2, 0, 0]
    assert [m["cut_looping"] for m in models] == [1, 0, 0]  # the looping answer that ended on its own is not cut


# --- the story: costs, evaluation cross-checks and the distillation experiment ----------------------------------


def _launch(stage: str, pod: str, start: str, end: str, outcome: str = "finished") -> list[dict[str, object]]:
    return [
        {"event": "intent", "stage": stage, "started_at": start, "max_cost_usd": 1.0},
        {"event": "launch", "stage": stage, "pod_id": pod, "started_at": start, "price_usd_per_hour": 4.0},
        {"event": "outcome", "pod_id": pod, "at": end, "outcome": outcome},
    ]


@pytest.fixture
def story_dir(behaviour_dir: Path) -> Path:
    d = behaviour_dir
    rows = [
        *_launch("prepare", "p1", "2026-12-22T10:00:00Z", "2026-12-22T11:00:00Z", "gone"),
        *_launch("prepare", "p2", "2026-12-22T11:00:00Z", "2026-12-22T12:00:00Z"),
        *_launch("pretrain", "t1", "2026-12-22T12:00:00Z", "2026-12-23T12:00:00Z"),
        *_launch("compare", "c1", "2026-12-24T10:00:00Z", "2026-12-24T10:30:00Z"),
    ]
    (d / "launches.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    billing = {
        "source": "RunPod billing API",
        "read_at": "2026-12-24T11:00:00Z",
        "pods": [
            {"pod_id": "p1", "time_billed_ms": 1_800_000, "usd": 0.5},
            {"pod_id": "p2", "time_billed_ms": 3_600_000, "usd": 1.0},
            {"pod_id": "t1", "time_billed_ms": 36_000_000, "usd": 40.0},
            {"pod_id": "t1", "time_billed_ms": 3_600_000, "usd": 4.0},
            {"pod_id": "zz", "time_billed_ms": 60_000, "usd": 0.01},
        ],
        "storage_usd": 0.25,
        "total_usd": 45.76,
    }
    (d / "billing.json").write_text(json.dumps(billing))
    for name, value in (
        ("old-protocol-new-fp32", 2.74386),
        ("old-protocol-new-bf16", 2.74392),
        ("old-protocol-old-fp32", 3.1714),
    ):
        (d / "eval" / f"{name}.json").write_text(json.dumps({"losses": {"old_protocol_loss": {"value": value}}}))
    (d / "eval" / "base.json").write_text(
        json.dumps({"losses": {"old_protocol_loss": {"value": 2.74386}, "packed_loss": {"value": 2.78640}}})
    )
    (d / "teacher" / "summary.json").write_text(
        json.dumps(
            {
                "prompts_selected": 100,
                "answers_kept": 90,
                "generated_tokens_this_run": 9000,
                "generating_s_this_run": 60.0,
            }
        )
    )
    return d


def test_ledger_has_one_row_per_stage_with_billed_hours_and_dollars(story_dir: Path) -> None:
    ledger = hr.ledger(story_dir / "launches.jsonl", story_dir / "billing.json")

    by_stage = {r["stage"]: r for r in ledger}
    assert [r["stage"] for r in ledger] == ["prepare", "pretrain", "compare", "unlisted pods", "storage"]
    assert by_stage["prepare"]["attempts"] == 2
    assert by_stage["prepare"]["usd"] == pytest.approx(1.5)
    assert by_stage["prepare"]["billed_h"] == pytest.approx(1.5)
    assert by_stage["pretrain"]["usd"] == pytest.approx(44.0)
    assert by_stage["pretrain"]["started_at"] == "2026-12-22T12:00:00Z"
    assert by_stage["pretrain"]["ended_at"] == "2026-12-23T12:00:00Z"
    assert by_stage["compare"]["usd"] is None  # launched after the billing snapshot
    assert by_stage["compare"]["wall_h"] == pytest.approx(0.5)
    assert by_stage["unlisted pods"]["usd"] == pytest.approx(0.01)
    assert by_stage["storage"]["usd"] == pytest.approx(0.25)


def test_ledger_dollars_add_up_to_the_bill(story_dir: Path) -> None:
    billing = json.loads((story_dir / "billing.json").read_text())
    pods = [rec | {"usd": rec["usd"] + 0.00444} for rec in billing["pods"]]  # amounts 4 significant figures round away
    billing["pods"] = pods
    (story_dir / "billing.json").write_text(json.dumps(billing))

    ledger = hr.ledger(story_dir / "launches.jsonl", story_dir / "billing.json")

    expected = sum(r["usd"] for r in pods) + billing["storage_usd"]
    assert sum(r["usd"] for r in ledger if r["usd"] is not None) == pytest.approx(expected, abs=1e-3)


def test_crosschecks_compare_the_evaluate_stage_with_the_training_logs(story_dir: Path) -> None:
    checks = {
        r["check"]: r
        for r in hr.crosschecks(story_dir, logged_old_protocol=2.74392, logged_packed=2.78646, old_final=2.7992)
    }

    rescore = checks["new base model, old protocol: evaluate against W&B"]
    assert rescore["measured"] == pytest.approx(2.74386)
    assert rescore["difference"] == pytest.approx(-0.00006)
    assert rescore["verdict"] == "agrees"
    assert checks["new base model, bf16 against fp32"]["difference"] == pytest.approx(0.00006)
    assert checks["old published checkpoint, old protocol"]["verdict"] == "not comparable"


# --- the GitHub Pages copy ---------------------------------------------------------------------------------------


def _built(tmp_path: Path, names: list[str]) -> Path:
    out = tmp_path / "work" / "out"
    out.mkdir(parents=True)
    code = {"label": "health_report.py", "value": "print('x')", "type": "code", "lang": "python"}
    [
        (out / f"{n}.json").write_text(
            json.dumps({"rows": [{"a": 1}], "meta": [{"label": "Sources", "value": "W&B x"}, code]})
        )
        for n in names
    ]
    return tmp_path / "work"


def test_site_page_wraps_the_dashboard_page_and_lists_every_dataset_with_its_source() -> None:
    page = '<meta name="dash-one-writer">\n<meta name="dash-form" content="dashboard">\n<div class="th-page">hi</div>'
    sets = {"headline": ("Headline <numbers>", "What it is", "one row")}

    html = hr.site_page(page, sets, {"headline": "W&B 4604b39f"}, commit="c" * 40)

    assert html.startswith("<!DOCTYPE html>")
    assert '<div id="dash-root">' in html
    assert '<div class="th-page">hi</div>' in html
    assert "dash-one-writer" not in html  # the artifact runtime's own markers mean nothing on Pages
    assert "Headline &lt;numbers&gt;" in html  # titles are escaped
    assert 'href="data/headline.json"' in html
    assert "W&amp;B 4604b39f" in html
    assert "scripts/health_report.py" in html
    assert "c" * 40 in html


def test_site_writes_each_dataset_without_the_embedded_script(tmp_path: Path) -> None:
    names = list(hr.DATASETS | hr.BEHAVIOUR_DATASETS | hr.STORY_DATASETS)
    work = _built(tmp_path, names)
    site = tmp_path / "site"

    hr.write_site(work, site, commit="c" * 40)

    body = json.loads((site / "data" / "headline.json").read_text())
    assert body == {"rows": [{"a": 1}], "meta": [{"label": "Sources", "value": "W&B x"}]}
    assert sorted(json.loads((site / "data" / "index.json").read_text())) == sorted(names)
    assert (site / "index.html").read_text().count('href="data/') == len(names)


def test_site_refuses_a_build_missing_a_dataset(tmp_path: Path) -> None:
    work = _built(tmp_path, ["headline"])

    with pytest.raises(FileNotFoundError, match="checks"):
        hr.write_site(work, tmp_path / "site", commit="c" * 40)
