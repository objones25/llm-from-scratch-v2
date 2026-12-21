# Packed training pipeline: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run the pipeline that retrains the 479M model on packed data and scores it against the old model.

**Architecture:** Data is tokenized once into `uint16` shards. A batch is a pure function of the step number, so resume needs only a step. One training loop serves pretraining and SFT. A bash launcher handles pods, and a small Python module does its money arithmetic.

**Tech stack:** Python 3.13, uv, torch 2.16.0, datasets 5.2.0, tokenizers 1.0.0, wandb 0.32.0, safetensors 0.8.0, numpy, pytest 9.2.0, Hypothesis, ruff, pyright, bats, ShellCheck.

**Spec:** `docs/superpowers/specs/2026-12-21-packed-pretraining-rerun-design.md`

**Not in this plan:** the dashboard (milestone 7). It gets its own plan when results exist. This plan must save everything the dashboard needs.

## Global constraints

- All code is written from scratch. The old repo (commit `b991e01`) is only something to test against.
- Model: `d_model=1440, n_layers=20, n_heads=20, n_kv_heads=4, d_ff=3840, vocab_size=32768, rope_theta=10000.0`, tied embeddings, no biases, no dropout.
- Pretraining: 18,500 steps x 8 micro-batches x 32 rows x 2,048 positions. AdamW betas (0.9, 0.95), weight decay 0.1 on parameters with 2 or more dimensions, clip 1.0, LR 3e-4 to 3e-5, 200 warmup steps, bf16.
- SFT: one pass, LR 3e-5 to 3e-6, 50 warmup steps, otherwise the same.
- FineWeb-Edu config `sample-100BT`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`.
- `[PAD]` is the end token and is a training target.
- Total RunPod spend at or below $250. Only Owen runs paid commands.
- Credentials live in `.env` (ignored by git). Scripts may read it; agents never open or print it. Pods get RunPod secrets, never the file.
- Load the skills listed in `CLAUDE.md` before each kind of work.
- Every task ends with the gate below, then a commit of the named files only.

**The gate:**

```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright
uv run pytest --durations=5 --durations-min=1
uv run python scripts/audit_tests.py tests/
uv run python scripts/audit_negative_space.py src/ --select NSP000,NSP002,NSP003,NSP005,NSP006,NSP007
uv run python scripts/diff_guard.py
```

All must exit 0. For tasks 2, 4, 5, 6, 7 and 11, also run `scripts/mutate_check.py` on the functions named in the task and report each survivor.

## Review focus

Inputs the spec implies but does not spell out, most likely first. Each has a test in the task shown.

1. RunPod billing lags, so a pod that just ended is missing from past spend. Expect: the launcher adds the worst-case cost of its own recorded launches. (Task 11)
2. The same `pretrain` command is run after the stage has finished. Expect: it says so and creates no pod. (Task 11)
3. The process dies between writing a checkpoint and pointing to it. Expect: resume uses the previous one and removes the orphan. (Task 6)
4. An empty document, or a conversation with no assistant turn. Expect: skipped and counted in the manifest. (Task 4)
5. W&B is unreachable at start or midway. Expect: training continues offline and logs a warning. (Task 8)

## Files

| File | Responsibility |
|---|---|
| `src/packedlm/checks.py` | `require`, `expect`, `bounded` (copied from the negative-space skill) |
| `src/packedlm/config.py` | Frozen config dataclasses and their hash |
| `src/packedlm/model.py` | Transformer and KV cache |
| `src/packedlm/convert.py` | Old checkpoint to new state dict; safetensors export |
| `src/packedlm/chat.py` | Chat format and target masks |
| `src/packedlm/shards.py` | Shard writer, manifest, memory-mapped reader |
| `src/packedlm/prepare.py` | CLI that builds validation, pretraining and SFT data |
| `src/packedlm/batches.py` | Step number to batch |
| `src/packedlm/optim.py` | Loss, LR schedule, optimizer groups, one training step |
| `src/packedlm/checkpoint.py` | Save, verify, find, prune |
| `src/packedlm/metrics.py` | Health metrics on a probe batch |
| `src/packedlm/obslog/` | Logging and W&B wrapper (copied from the observability skill) |
| `src/packedlm/generate.py` | Greedy cached generation |
| `src/packedlm/train.py` | The loop and its CLI |
| `src/packedlm/evaluate.py` | All old/new comparisons |
| `src/packedlm/budget.py` | Spend and time-limit arithmetic |
| `scripts/launch.sh`, `scripts/pod_entry.sh` | Local launcher; in-pod supervisor |

---

### Task 1: Scaffold and recover the old model

**Files:** create `pyproject.toml`, `uv.lock`, `.python-version`, `.env.example`, `src/packedlm/__init__.py`, `src/packedlm/checks.py`, `tests/conftest.py`, `scripts/audit_tests.py`, `scripts/diff_guard.py`, `scripts/mutate_check.py`, `scripts/audit_negative_space.py`, `.github/workflows/tests.yml`, `docs/old-model.md`, `artifacts/tokenizer.json`.

**Produces:** the gate commands, and `artifacts/tokenizer.json` (the old tokenizer, committed).

- [ ] Create the project with `uv`, Python 3.13, and the pinned versions above. Copy the skill assets: strict pytest config, `conftest.py`, `conftest_ml.py`, ruff rules, audit scripts, `negative_space.py`. Pyright runs in strict mode on `src/`.
- [ ] Write `.env.example` with the variable names Owen confirmed and empty values.
- [ ] Add the CI workflow from the pytest skill's `assets/github/`, cut down to one Python version. Check it with `actionlint` and `zizmor`.
- [ ] Run the gate. Expected: all exit 0.
- [ ] Confirm `runpodctl version` prints 3.1.0 or later. If not, stop and ask Owen to update.
- [ ] List volume `6h1xyru65y` with `runpodctl network-volume`, reading its help first. If it needs an S3 key that is not in `.env`, ask Owen to add one. Download the checkpoint and `tokenizer.json` to `~/.cache/packedlm/old/`, outside the repo.
- [ ] Record in `docs/old-model.md`: file names, sizes, SHA-256, checkpoint keys, saved step, saved config, vocabulary size, and whether `head.weight` equals `token_emb.weight`. Load with `weights_only=True`.
- [ ] **Stop and ask Owen** if the tokenizer is missing, its vocabulary is not 32,768, or the two tied tensors differ.
- [ ] Commit: `chore: scaffold project and record the old model`

### Task 2: Model

**Files:** create `src/packedlm/config.py`, `src/packedlm/model.py`; test `tests/test_config.py`, `tests/test_model.py`.

**Produces:**

```python
@dataclass(frozen=True)
class ModelConfig: vocab_size: int; d_model: int; n_layers: int; n_heads: int; n_kv_heads: int; d_ff: int; rope_theta: float
MODEL_479M: ModelConfig
def config_hash(*configs: object) -> str            # sha256 of sorted JSON of dataclass fields

class KVCache:
    def __init__(self, n_layers: int, capacity: int) -> None
    length: int                                      # positions already stored
class Transformer(nn.Module):
    config: ModelConfig
    def forward(self, ids: Tensor, cache: KVCache | None = None) -> Tensor   # hidden (B, T, d_model)
    def logits(self, hidden: Tensor) -> Tensor       # (B, T, vocab)
```

`forward` returns normalized hidden states so the loss can own the projection. `nn.RMSNorm` keeps its default epsilon, as in the old model.

- [ ] Write failing tests, using a tiny config (`vocab 512, d_model 160, 3 layers, 10 heads, 2 KV heads, d_ff 426`):

```python
def test_logits_equal_hf_llama_on_copied_weights():          # max abs difference < 1e-5
def test_cached_decode_equals_full_forward():                # prefill 40, then 24 single tokens; atol 1e-5
def test_changing_a_future_token_leaves_earlier_logits_unchanged():   # torch.equal
def test_embedding_and_output_share_one_parameter():
def test_479m_config_has_478_553_760_parameters():           # on the meta device; figure from config_budget.py
def test_one_batch_can_be_memorized():                       # loss < 0.05 within 200 steps
def test_rejects_heads_that_do_not_divide_width():           # and KV heads that do not divide heads
def test_rejects_multi_token_query_on_non_empty_cache():
def test_rejects_cache_overflow():
def test_config_hash_changes_when_any_field_changes():       # parametrized over fields
```

- [ ] Run them. Expected: import errors.
- [ ] Implement. RoPE uses the halves layout, as Llama does. Init is `N(0, 0.02)`, and output projections use `0.02 / sqrt(2 * n_layers)`.
- [ ] Run the gate, and the mutation check on RoPE, the KV cache and attention.
- [ ] Commit: `feat: add transformer with verified RoPE, GQA and KV cache`

### Task 3: Load and publish the old model

**Files:** create `src/packedlm/convert.py`; test `tests/test_convert.py`.

**Produces:**

```python
def convert_old_state(old: Mapping[str, Tensor], config: ModelConfig) -> dict[str, Tensor]
def export_weights(model: Transformer, tokenizer_path: Path, out_dir: Path) -> None   # model.safetensors, config.json, tokenizer.json
def load_weights(directory: Path) -> Transformer
```

- [ ] Write failing tests on a synthetic old-format state dict:

```python
def test_splits_fused_key_value_projection():                # first half keys, second half values
def test_rejects_unmapped_tensor():                          # error names the tensor
def test_rejects_missing_tensor():
def test_rejects_tied_weights_that_differ():
def test_export_then_load_gives_identical_logits(tmp_path):
```

- [ ] Implement, then run the gate.
- [ ] Prove it on the real file: generate greedily from "What's the capital of France?" in chat format. Expected: `The capital of France is Paris.`, as in the old README.
- [ ] Give Owen the exact Hugging Face upload command for `objones25/llm-from-scratch-479m-v1` (public, weights only) and wait for a yes before running it.
- [ ] Commit: `feat: convert and export the old checkpoint`

### Task 4: Chat format and shards

**Files:** create `src/packedlm/chat.py`, `src/packedlm/shards.py`; test `tests/test_chat.py`, `tests/test_shards.py`.

**Produces:**

```python
def encode_conversation(tok: Tokenizer, messages: Sequence[Message], end_id: int) -> tuple[list[int], list[bool]]   # ids, is_target
def format_prompt(content: str) -> str                       # "<|user|>\n{content}\n<|assistant|>\n"

@dataclass(frozen=True)
class Manifest: kind: str; vocab_size: int; end_id: int; n_tokens: int; n_documents: int; n_skipped: int; n_end_tokens: int; source_revision: str; tokenizer_sha256: str; shards: tuple[ShardInfo, ...]
    def digest(self) -> str
class ShardWriter:                                           # context manager; writes <dir>/manifest.json last
    def add(self, ids: Sequence[int], is_target: Sequence[bool] | None = None) -> None   # appends end_id for plain documents
class TokenStore:
    def __init__(self, directory: Path, verify_hashes: bool) -> None
    manifest: Manifest
    def window(self, index: int, length: int) -> tuple[NDArray[np.uint16], NDArray[np.bool_]]   # length + 1 tokens from index * length
```

- [ ] Write failing tests:

```python
@given(documents=lists(lists(integers(2, 511), max_size=40), min_size=1))
def test_stream_is_every_document_in_order_joined_by_end_tokens(documents):
@given(...) def test_windows_overlap_by_exactly_one_token(...):
@given(...) def test_reading_across_a_shard_boundary_equals_reading_one_big_shard(...):
def test_only_assistant_turns_and_their_end_token_are_targets():
def test_encoding_matches_the_old_repo_on_a_multi_turn_example():     # expected ids stored as a fixture
def test_empty_document_is_skipped_and_counted():
def test_conversation_without_assistant_turn_is_skipped_and_counted():
def test_rejects_token_id_at_vocab_size():
def test_reader_rejects_a_flipped_byte():
def test_unfinished_write_leaves_no_manifest():
```

- [ ] Implement. Shards hold 2**28 tokens. SFT target flags go in a parallel `uint8` file.
- [ ] Run the gate and the mutation check on `window` and `add`. Commit: `feat: add packed token shards`

### Task 5: Prepare CLI and batches

**Files:** create `src/packedlm/prepare.py`, `src/packedlm/batches.py`, `artifacts/validation_ids.json`; test `tests/test_prepare.py`, `tests/test_batches.py`.

**Produces:**

```python
# python -m packedlm.prepare {validation,pretrain,sft} --out DIR [--min-tokens N]
class BatchPlan:
    def __init__(self, store: TokenStore, seq_len: int, rows_per_step: int, seed: int) -> None
    steps_per_pass: int
    def step(self, step: int) -> tuple[Tensor, Tensor]       # ids, targets: (rows, seq_len) int64; -100 where not a target
```

- [ ] Write failing tests:

```python
@given(...) def test_no_window_repeats_within_a_pass(...):
@given(...) def test_same_step_gives_same_batch_from_a_new_object(...):
@given(...) def test_targets_are_inputs_shifted_by_one(...):
def test_rejects_step_past_the_end_of_the_pass():
def test_validation_ids_and_identical_text_are_excluded_from_training():
def test_prepare_fails_when_the_source_has_too_few_tokens():
def test_prepare_resumes_after_the_last_complete_shard():
```

- [ ] Implement. The permutation is `np.random.default_rng(seed).permutation(n_windows)`. Pretraining needs `18_500 * 256 * 2_048 + 1 = 9_699_328_001` tokens.
- [ ] Build the validation ids with the old procedure in a throwaway environment with `datasets==5.0.1`: `shuffle(seed=42, buffer_size=1000).take(1000)`. Run it twice and confirm the ids match. Commit the ids.
- [ ] Repeat the audit's fill measurement with the recovered tokenizer, and record it in `docs/old-model.md`. Save 64 real rows, packed and unpacked, to `artifacts/padding_example.json` for the dashboard.
- [ ] Time `prepare pretrain` locally on 20,000 documents, and report tokens per second and the projected CPU-pod time.
- [ ] Run the gate and the mutation check on `BatchPlan`. Commit: `feat: add data preparation and step-indexed batches`

### Task 6: Checkpoints

**Files:** create `src/packedlm/checkpoint.py`; test `tests/test_checkpoint.py`.

**Produces:**

```python
@dataclass(frozen=True)
class TrainState: step: int; best_val_loss: float; config_hash: str; data_digest: str; wandb_run_id: str
class CheckpointStore:
    def __init__(self, directory: Path) -> None
    def save(self, state: TrainState, model: nn.Module, optimizer: Optimizer, *, is_best: bool) -> None
    def load_newest(self, model: nn.Module, optimizer: Optimizer, *, config_hash: str, data_digest: str) -> TrainState | None   # None only when the directory has no checkpoints
```

Weights go to `step_<n>.pt`. Small files `latest.json` and `best.json` hold the file name, step and SHA-256, and are replaced last, atomically. Files that neither one names are deleted after a successful save. When latest is also best, both name the same file.

- [ ] Write failing tests:

```python
def test_round_trip_restores_weights_optimizer_and_rng(tmp_path):
def test_keeps_at_most_two_weight_files(tmp_path):
def test_flipped_byte_in_latest_falls_back_to_best_and_logs_error(tmp_path, caplog):
def test_raises_when_checkpoints_exist_but_none_verify(tmp_path):
def test_raises_on_different_config_hash(tmp_path):          # and on a different data digest
def test_crash_before_pointer_update_resumes_from_previous_and_removes_orphan(tmp_path):
def test_failed_write_leaves_previous_checkpoint_usable(tmp_path):
```

- [ ] Implement. Flush and `fsync` before renaming. Retry a failed write at most 3 times. Load with `weights_only=True`.
- [ ] Run the gate and the mutation check on `load_newest`. Commit: `feat: add verified checkpoints`

### Task 7: Loss, schedule and training step

**Files:** create `src/packedlm/optim.py`; test `tests/test_optim.py`.

**Produces:**

```python
@dataclass(frozen=True)
class TrainConfig: stage: Literal["pretrain", "sft"]; steps: int; micro_batches: int; rows_per_micro_batch: int; seq_len: int; lr_max: float; lr_min: float; warmup_steps: int; weight_decay: float; beta1: float; beta2: float; grad_clip_norm: float; seed: int
def learning_rate(step: int, cfg: TrainConfig) -> float
def summed_loss(model: Transformer, ids: Tensor, targets: Tensor) -> Tensor
def make_optimizer(model: Transformer, cfg: TrainConfig) -> AdamW
def training_step(model: Transformer, optimizer: AdamW, ids: Tensor, targets: Tensor, step: int, cfg: TrainConfig) -> StepResult   # loss, grad_norm, lr, n_targets
```

Schedule: `lr_max * (step + 1) / warmup` during warmup, then `lr_min + 0.5 * (1 + cos(pi * (step - warmup) / (steps - warmup))) * (lr_max - lr_min)`.

- [ ] Write failing tests:

```python
@pytest.mark.parametrize(("step", "expected"), [(0, 1.5e-6), (199, 3e-4), (200, 3e-4), (9_350, 1.65e-4)])
def test_pretraining_learning_rate(step, expected):
def test_summed_loss_equals_plain_cross_entropy_sum():       # value and gradients
def test_micro_batches_with_uneven_targets_equal_one_large_batch():
def test_weight_decay_applies_only_to_matrices():
def test_rejects_step_with_no_targets():
def test_non_finite_gradient_raises_and_leaves_weights_unchanged():
```

- [ ] Implement. Divide each micro-batch's summed loss by the target count of the whole step. Use `F.linear_cross_entropy` with memory-saving options, after checking its signature in the installed torch. Clip with `error_if_nonfinite=True`.
- [ ] Run the gate and the mutation check on `learning_rate` and `training_step`. Commit: `feat: add training step`

### Task 8: Logging and health metrics

**Files:** create `src/packedlm/obslog/` (skill asset), `src/packedlm/metrics.py`; test `tests/test_obslog.py`, `tests/test_metrics.py`.

**Produces:**

```python
def block_health(model: Transformer, probe_ids: Tensor) -> dict[str, float]
def gradient_health(model: Transformer, before: Mapping[str, Tensor] | None) -> dict[str, float]
```

Keys look like `health/block_07/residual_norm`. `block_health` gives, per block: `residual_norm`, `input_output_cosine`, `inactive_gate_share`, `max_attention_logit`; plus `health/final_norm_output`. `gradient_health` gives per block `grad_norm`, and `update_to_weight` when weights from before the step are supplied. A gate counts as inactive if its activation stays below 1e-3 in size over the whole probe batch, as in the old analysis.

- [ ] Write failing tests:

```python
def test_probe_changes_no_gradient_rng_state_or_train_mode():
def test_max_attention_logit_matches_a_hand_computed_block():
def test_zeroed_block_has_cosine_one():
def test_dead_gates_are_counted():
def test_every_block_reports_every_metric():
def test_unreachable_wandb_falls_back_to_offline_and_warns(caplog):
def test_wandb_failure_midway_does_not_stop_the_caller():
```

- [ ] Implement with forward hooks that are always removed. Compute attention logits from the hooked queries and keys, because the fused attention call does not expose them.
- [ ] Run the gate and `audit_observability.py src/`. Commit: `feat: add logging and health metrics`

### Task 9: Training loop

**Files:** create `src/packedlm/generate.py`, `src/packedlm/train.py`, `artifacts/progress_prompts.json`; test `tests/test_generate.py`, `tests/test_train.py`.

**Produces:**

```python
def generate_greedy(model: Transformer, ids: Sequence[int], max_new_tokens: int, end_id: int) -> list[int]
def train(cfg: TrainConfig, model_cfg: ModelConfig, paths: TrainPaths, *, stop_after_step: int | None = None) -> TrainState
# python -m packedlm.train {pretrain,sft} --data DIR --checkpoints DIR --validation DIR [--init WEIGHTS_DIR] [--stop-after-step N]
```

On completion the loop writes `DONE.json` (step, final and best validation loss, W&B run id) and exports the final weights. Answers to the 8 progress prompts are appended to `samples.jsonl` every 500 steps with their step.

- [ ] Write failing tests with a 2-layer model and synthetic shards:

```python
def test_interrupted_run_equals_uninterrupted_run_bit_for_bit(tmp_path):   # 6 steps vs 3 + 3; torch.equal on all weights
def test_sigterm_saves_a_checkpoint_and_exits_cleanly(tmp_path):
def test_non_finite_loss_stops_without_overwriting_latest(tmp_path):
def test_pretraining_rejects_data_with_filler(tmp_path):                   # real-token share below 0.99
def test_sft_requires_initial_weights(tmp_path):
def test_finished_run_refuses_to_train_again(tmp_path):
def test_resumed_run_keeps_its_wandb_id(tmp_path):
def test_samples_are_not_duplicated_after_resume(tmp_path):
```

- [ ] Implement: checkpoint every 100 steps, validate every 500, health metrics every 100. On CUDA use bf16 autocast, `torch.compile` and TF32 matmuls. A background thread loads the next batch, with a queue of at most 2. Alert below 70% of a given throughput baseline, and when an attention logit passes 1,000.
- [ ] Run an end-to-end check on this Mac: 30 steps of a small model on a few real documents, killed with `kill -9` at step 15 and resumed.
- [ ] Run the gate. Commit: `feat: add training loop with exact resume`

### Task 10: Evaluation

**Files:** create `src/packedlm/evaluate.py`, `artifacts/comparison_prompts.json`; test `tests/test_evaluate.py`.

**Produces:**

```python
def old_protocol_loss(model: Transformer, documents: Sequence[Sequence[int]], pad_id: int) -> float
def packed_loss(model: Transformer, plan: BatchPlan) -> float
def score_choices(model: Transformer, context: Sequence[int], choices: Sequence[Sequence[int]]) -> int   # highest mean log-likelihood per answer token
def bootstrap_interval(correct: NDArray[np.bool_], seed: int, n_resamples: int = 10_000) -> tuple[float, float]
# python -m packedlm.evaluate --weights DIR --out results.json
```

`results.json` records weights hash, git commit, dataset revisions, chance level, score and interval for each measurement, plus the 200 greedy answers.

- [ ] Write failing tests:

```python
def test_old_protocol_drops_the_last_partial_batch():        # 1,000 documents score 992
def test_old_protocol_averages_batch_means_not_tokens():     # a case where the two differ
def test_score_choices_divides_by_answer_length():
def test_bootstrap_interval_of_all_correct_is_one_to_one():
def test_result_file_names_its_weights_and_commit(tmp_path):
```

- [ ] Implement. Use the full HellaSwag validation, ARC-Easy test and PIQA validation splits. Look up each dataset's current repo and pin its revision.
- [ ] Write the 200 prompts, including the two from the old README. Show them to Owen before committing.
- [ ] Run the old repo's own `evaluate` and `old_protocol_loss` on the old weights with 64 validation documents. Expected: agreement within 1e-4.
- [ ] Get the old pretraining run's final `val_loss` from W&B. Ask Owen for its run id if the project has several candidates.
- [ ] Run the gate. Commit: `feat: add old and new comparison`

### Task 11: Launcher

**Files:** create `src/packedlm/budget.py`, `scripts/launch.sh`, `scripts/pod_entry.sh`; test `tests/test_budget.py`, `tests/launch.bats`, `tests/fake_runpodctl`.

**Produces:**

```python
def committed_spend(billed_usd: float, launches: Sequence[Launch], billing_as_of: datetime) -> float
def allowed_hours(cap_usd: float, committed_usd: float, price_usd_per_hour: float, stage_limit_hours: float) -> float
```

```
launch.sh [--dry-run] {secrets|prepare|smoke|pretrain|sft|evaluate|status|stop|delete-volume}
```

**Credentials.** The launcher parses `.env` as `NAME=value` lines and never sources it, because sourcing runs whatever the file contains. `secrets` stores the W&B and Hugging Face tokens as RunPod secrets, sending values on standard input so they stay out of the process list. Pods reference them as `{{ RUNPOD_SECRET_<name> }}`.

- [ ] Recheck `runpodctl` 3.x help for pod create, auto-terminate, volumes and billing. Save real output from the free read-only commands as test fixtures, with account details removed.
- [ ] Write failing Python tests:

```python
def test_recent_launch_missing_from_billing_counts_at_its_maximum_cost():
def test_launch_already_in_billing_is_not_counted_twice():
def test_allowed_hours_never_exceeds_what_the_cap_leaves():  # property test
def test_no_hours_left_raises():
```

- [ ] Write failing bats tests against the fake CLI:

```
dry run creates nothing and prints the maximum cost
every created pod has an auto-terminate time
refuses when billing cannot be read
refuses without a terminal to confirm at
refuses a second pod while one is running
finished stage creates no pod
rerun after an interrupted stage uses the same volume and command
existing volume is reused, not recreated
delete-volume needs the volume name typed back
works from a folder with a space in its path
a command substitution inside .env is treated as text, not run
a missing credential is named in the error
no credential value appears in output, logs, arguments or .launches.jsonl
```

- [ ] Implement for bash 3.2. The launcher records each launch in `.launches.jsonl` (ignored by git) and passes the exact commit, which must already be pushed. The pod installs with `uv sync --locked`, restarts training at most 3 times, copies logs to the volume, then deletes itself, including on failure.
- [ ] Implement `smoke`: 200 steps, `kill -9` at step 120, resume from step 100, then compare losses for steps 101 to 120 with the first attempt. Print throughput, projected hours and projected total cost. Exit non-zero above $235. Its checkpoints go to a separate folder.
- [ ] Run `scripts/check.sh --target 3.2 --platform macos` from the bash skill, bats under `/bin/bash`, and the gate. Commit: `feat: add budget-capped launcher`

### Task 12: Review and paid runs

Owen launches every paid command. Before each one, give the command, expected hours and maximum cost.

- [ ] Whole-branch review by a fresh reviewer. Fix what it finds.
- [ ] Owen: `secrets`, then `prepare`. Check: the manifest has at least 9,699,328,001 tokens, all hashes verify, no validation ids are present.
- [ ] Owen: `smoke`. Check: losses match after resume, the GPU stays busy, data wait is near zero. **Stop and decide together above $235.**
- [ ] Owen: `pretrain`. Check W&B after 1 hour, then twice a day.
- [ ] Owen: `sft`, then `evaluate` for the old and new models.
- [ ] Commit result files. Give Owen the upload command for `objones25/llm-from-scratch-479m-v2`.
- [ ] Write `README.md` with results that name their run ids. Then plan the dashboard.
