---
name: training-health-report
description: Refresh the training-health and old-vs-new dashboard for a packedlm pretraining run from W&B. Use when asked to check a run's health, rerun or update the health report or dashboard, or compare the new run with the old one, mid-run or after it finishes.
---

# Training-health report

`scripts/health_report.py` turns a W&B pretraining run into the data behind the dashboard artifact
`b01f74c5-6dc7-4a62-836b-a7ca93b63883` ("Packed-data rerun: health and old vs new"). The page is
`scripts/health_report.html`; the checks, forecast, anomaly scan and efficiency maths live in the script and are
tested in `tests/test_health_report.py`. Work happens in `.health_report/` (git-ignored, inside the repo because the
upload tool only attaches files from the working folder).

Scope: pretrain-stage packedlm runs that log `train/*`, `val/packed_loss`, `val/old_protocol_loss` and `health/*`.
The old run comes from `artifacts/old_run.json`.

## Steps

1. **Fetch.** `uv run python scripts/health_report.py fetch --run <entity/project/id>` (default: the current
   rerun). Done when it prints the run state and "2 old segments". W&B auth comes from the user's wandb login.
2. **Build.** `uv run python scripts/health_report.py build`. Done when it prints 17 datasets and the
   problem/watch counts. A `KeyError` naming a GPU means `PEAK_TFLOPS` lacks that card: add its dense BF16 peak from
   NVIDIA's spec page, with the URL in a comment.
3. **Upload.** `upload_asset` every `.health_report/out/*.json` to the artifact slug. Write
   `.health_report/blobs.json` as `{"<dataset>": "/_blob/<opaque_id>"}`, one entry per file (the name before `.json`).
4. **Documents.** `uv run python scripts/health_report.py docs --blobs .health_report/blobs.json`. Done when it
   writes 19 files to `.health_report/docs`.
5. **Write.** `db_get` each document's current version (`datasets/<name>`, `dash/meta`, `files/index.html`), then one
   `db_write_files` call with `op: set` and `ifVersion` for every file; the file name is the document path with `/`
   as `__`.
6. **Check.** `db_get` `data/users/<db_whoami id>/check` until `status` leaves `checking`, then read `/runs`.
   Done when the check passes. A failure names the drawing or script: fix `scripts/health_report.html` and repeat
   steps 4 and 5.

## Reporting

Lead with the problem and watch checks and what changed since the last refresh. Once the run has finished, the
forecast collapses to the final value and the backtest stays as a record of how good the forecast was. Numbers the
page shows that rest on an inference (the stall cause, the process-memory explanation, old-run real tokens from
fill 0.3905) say so on the page; keep that wording when editing it.
