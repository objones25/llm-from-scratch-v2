# llm-from-scratch-v2

This project retrains the 479M-parameter language model from [llm-from-scratch](https://github.com/objones25/llm-from-scratch) with the same architecture, tokenizer and compute budget, and changes only how data reaches the model. It then compares the old and new models with the same evaluation code.

## Why

The first run gave every document its own 2,048-token row and cut longer ones. Measured on 2,000 FineWeb-Edu documents with the recovered tokenizer, the mean row was 39.05% full (standard error 0.63 points), so about 61% of pretraining positions were padding, and cutting long documents dropped further tokens. The model saw roughly 3.7B real tokens, not the 9.7B its step count implies.
Supervised fine-tuning (SFT) had a similar problem.

This run packs documents end to end into full 2,048-token windows with an end token between them, averages the loss over real tokens only, and shuffles windows globally. Everything else is held fixed: architecture, optimizer settings, learning-rate schedule, batch size, data source and validation documents. The design, the audit behind it and the full table of what is fixed and what changes are in [docs/superpowers/specs/2026-12-21-packed-pretraining-rerun-design.md](docs/superpowers/specs/2026-12-21-packed-pretraining-rerun-design.md). The recovered old checkpoint and tokenizer are described in [docs/old-model.md](docs/old-model.md).

One asymmetry is known: the only old checkpoint that was found is the final one, after SFT and one epoch of DPO. The new model has no DPO stage.

## Status

Pretraining, SFT, evaluation and a side experiment in distillation have run. The results are on the dashboard at <https://objones25.github.io/llm-from-scratch-v2/>: the verdict, the old and new runs side by side, the evaluation, each model's answers token by token, and what every stage cost.

## The dashboard

`site/` is the dashboard as a static page, served by GitHub Pages (`.github/workflows/pages.yml` publishes it on every push to `main` that changes it). `site/index.html` and `site/data/` are generated; `site/dash.js` and `site/theme.css` are written by hand. To refresh it from the runs:

```bash
uv run python scripts/health_report.py fetch   # W&B histories into .health_report/
uv run python scripts/health_report.py build   # the datasets, into .health_report/out/
uv run python scripts/health_report.py site    # site/index.html and site/data/
```

`build` also reads files that `fetch` does not get: the evaluation and compare results in `.health_report/eval/` (`scripts/pull_eval.sh`), the teacher's `summary.json` and `comparison.json` in `.health_report/teacher/`, a copy of `.launches.jsonl` as `.health_report/launches.jsonl`, and RunPod's billing records as `.health_report/billing.json`.

## The new models

Each repo has the float32 weights, the tokenizer, a model card with its results, and code to load and run it with this project's `packedlm` package. None of them loads with Transformers' `AutoModel`.

| Model | Hugging Face | What it is |
|---|---|---|
| Base | [objones25/llm-from-scratch-479m-v2-base](https://huggingface.co/objones25/llm-from-scratch-479m-v2-base) | Pretrained on packed FineWeb-Edu; continues text |
| SFT | [objones25/llm-from-scratch-479m-v2-sft](https://huggingface.co/objones25/llm-from-scratch-479m-v2-sft) | The base model after one packed pass over SmolTalk; the chat model to use |
| Distilled | [objones25/llm-from-scratch-479m-v2-distill](https://huggingface.co/objones25/llm-from-scratch-479m-v2-distill) | The SFT model fine-tuned on OLMo 2 1B Instruct's answers; an experiment that loops more |

## The old model

- Weights: [objones25/llm-from-scratch-479m-v1](https://huggingface.co/objones25/llm-from-scratch-479m-v1) on Hugging Face.
- Code: [objones25/llm-from-scratch](https://github.com/objones25/llm-from-scratch).

## Layout

`src/packedlm/`:

| Module | Purpose |
|---|---|
| `batches.py` | Maps a step number to a batch; resuming needs only the step |
| `budget.py` | Spend and time-limit arithmetic for the launcher (standard library only) |
| `chat.py` | Chat format and which tokens are training targets |
| `checkpoint.py` | Writes, verifies, finds and prunes checkpoints |
| `checks.py` | Runtime checks that survive `python -O` |
| `config.py` | Model configuration and its hash |
| `convert.py` | Old checkpoint to this model's state dict; the published weights format |
| `envcheck.py` | Pod check that the installed torch is the locked one and one CUDA GPU is visible |
| `evaluate.py` | Validation losses, benchmark scores, greedy answers, result file |
| `generate.py` | Greedy decoding with the KV cache |
| `metrics.py` | Health metrics on a probe batch and on gradients, for W&B |
| `model.py` | Decoder-only transformer (RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings) |
| `obslog` (package) | Logging setup, log context, secret redaction and the W&B run helper |
| `optim.py` | Loss, learning-rate schedule, optimizer groups, one training step |
| `prepare.py` | Builds the validation, pretraining and SFT data |
| `shards.py` | Shard writer, manifest and memory-mapped reader |
| `train.py` | Training loop for both stages, with exact resume |

`scripts/`:

| Script | Purpose |
|---|---|
| `launch.sh` | Creates RunPod pods under a spending cap (see [docs/launching.md](docs/launching.md)) |
| `pod_entry.sh` | Runs inside each pod |
| `make_validation_ids.py` | Rebuilds `artifacts/validation_ids.json`, the old run's 1,000 validation documents |
| `measure_fill.py` | Measures how full the old run's rows were |
| `make_chat_fixture.py`, `make_llama_fixture.py` | Build test fixtures from reference implementations |
| `audit_tests.py`, `audit_negative_space.py`, `audit_observability.py`, `diff_guard.py`, `mutate_check.py` | Quality checks used in the gate below |

## Setup

The project needs [uv](https://docs.astral.sh/uv/) 0.13.7 or newer in the 0.13 series (CI installs 0.13.7, and the build backend is `uv_build>=0.13.7,<0.14`). The Python version is `>=3.13,<3.14`; `.python-version` pins 3.13, and uv downloads that interpreter if you don't have it.

```bash
uv sync --locked
```

## Tests and checks

The main check is the test suite. It has about 1,130 tests and takes about a minute:

```bash
uv run pytest -q
```

By default pytest skips tests marked `slow`, `integration`, `e2e`, `gpu` and `symbolic`, and fails below 80% branch coverage.

The full gate adds lint, types and the audits:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run python scripts/audit_tests.py tests/
uv run python scripts/audit_negative_space.py src/ --select NSP000,NSP002,NSP003,NSP005,NSP006,NSP007
uv run python scripts/diff_guard.py
```

`diff_guard.py` compares the test tree with `HEAD` and reports edits that weaken tests (deleted tests, loosened assertions, added skips). Run it in the full gate, before you commit. On a clean tree it has nothing to compare.

The CI workflow in `.github/workflows/tests.yml` runs the lint, type, audit and test steps above.

### Launcher shell tests (optional)

These cover `scripts/launch.sh` and `scripts/pod_entry.sh`, and only matter if you change them. Install [bats-core](https://github.com/bats-core/bats-core) (`brew install bats-core`, or `apt install bats` on Debian and Ubuntu), then:

```bash
/bin/bash "$(command -v bats)" tests/launch.bats tests/pod_entry.bats
```

The tests use fake `curl` and `uv`, so they need no network or credentials. They use about 85 seconds of CPU; on one machine the wall time was between 3 and 6 minutes, and in one timed run a single test took 14 minutes for a reason not found (it takes about 1.5 seconds on its own), so allow generous time. The shell lint commands are in [docs/launching.md](docs/launching.md).

## Data preparation

Each stage writes shards to `--out`. `--tokenizer` and `--validation-ids` default to the files in `artifacts/`.

```bash
uv run python -m packedlm.prepare validation --out DIR
uv run python -m packedlm.prepare pretrain --out DIR [--shard-tokens N] [--min-tokens N]
uv run python -m packedlm.prepare sft --out DIR [--shard-tokens N]
```

These stream FineWeb-Edu and SmolTalk from Hugging Face, so they need network access and take hours at full size.

## Training and evaluation

```bash
uv run python -m packedlm.train pretrain --data DIR --checkpoints DIR --validation DIR [--require-cuda]
uv run python -m packedlm.train sft --data DIR --checkpoints DIR --validation DIR --init WEIGHTS_DIR [--require-cuda]
uv run python -m packedlm.evaluate --weights WEIGHTS_DIR --out FILE.json --kind {base,chat} --validation DIR
```

`sft` requires `--init`, the weights directory of the pretrained model; `pretrain` rejects it. `train` resumes from the latest checkpoint in `--checkpoints`. For `--kind chat`, `evaluate` also takes `--prompts artifacts/comparison_prompts.json`. Run `--help` on either command for the remaining options.

Training at full size needs a CUDA GPU. To run it on RunPod, use `scripts/launch.sh`. The stages, prerequisites and cost limits are in [docs/launching.md](docs/launching.md). In short:

- Every command that creates a pod prints its maximum cost and requires you to type the command name at a terminal.
- The launcher refuses any launch that could take total spend past a fixed cap.
- `--dry-run` before the command prints what it would create and the maximum cost, and creates nothing.
- Even a dry run needs the `.env` file described in the launching guide, because it reads RunPod billing.

## License

Apache License 2.0. See [LICENSE](LICENSE).
