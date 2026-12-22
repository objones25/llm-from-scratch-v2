# Launching runs on RunPod

`scripts/launch.sh` creates the RunPod pods that prepare data, train and evaluate the model, and refuses to
create one that could take total spend past a fixed cap. `scripts/pod_entry.sh` is what runs inside each pod.
The design is in `docs/superpowers/specs/2026-12-21-packed-pretraining-rerun-design.md`.

## Prerequisites

- macOS or Linux with bash 3.2 or later, `git` and `curl`.
- The project environment: run `uv sync --locked` once. The launcher uses `.venv/bin/python` (Python 3.11 or
  later; the project pins 3.13). Set `PACKEDLM_PYTHON` to use another interpreter.
- A `.env` file in the repository root, copied from `.env.example`, with these variable names filled in:
  `RUNPOD_API_KEY`, `WANDB_API_KEY`, `HF_TOKEN`. The launcher reads the file as `NAME=value` lines and never
  runs it as a script. The file is ignored by git. The key must be allowed to create pods and volumes, read
  billing and write secrets (RunPod documents the `secrets:write` scope for the last; the others were not checked).
- `PACKEDLM_DATA_CENTER`: the RunPod data center id for the network volume. It is only read when `prepare` has to
  create the volume. Once the volume exists, pods use the volume's own data center.
- A commit that is pushed to a public https remote. The pod clones the repository without credentials, so
  `git remote get-url origin` must be an `https://` URL (or set `PACKEDLM_REPO_URL`). The launcher refuses an
  uncommitted tree and a commit that no remote branch contains.
- `runpodctl` is not used. Version 3.2.0 has no flag for a pod stop time (`pod create --help` is saved in
  `tests/fixtures/runpodctl/`), so the launcher calls the RunPod REST API v2 with `curl`, which has `stopAt`.
  The API key and request bodies go to `curl` on standard input, so they never appear in the process list.
  Using REST with `curl` in place of `runpodctl pod create` was accepted on the project's review (ruling R33)
  because every pod must have a stop time. The tests use `tests/fake_curl` (the original plan called it
  `fake_runpodctl`).

## Stage order

```
launch.sh secrets
launch.sh prepare
launch.sh smoke
launch.sh pretrain
launch.sh sft
launch.sh evaluate
```

Add `--dry-run` before any command to print what it would create and its maximum cost without creating anything
(it still reads RunPod billing, which is free).

| Command | What it does | Machine | Maximum cost on an untouched budget |
|---|---|---|---|
| `secrets` | Stores `WANDB_API_KEY` and `HF_TOKEN` from `.env` as RunPod secrets with the same names. Pods read them as `{{ RUNPOD_SECRET_<name> }}`. A secret that already exists is left alone. | none | $0 |
| `prepare` | Creates the 60 GB network volume `packedlm-v2` if it is missing, then builds the validation, pretraining and SFT data under `/workspace/data`. | CPU pod, up to 8 h at an assumed $1.50/h | $12.00 |
| `smoke` | 200 pretraining steps with a forced crash and resume; reads the result, deletes its pod, prints the projection. | A100 SXM, up to 1.5 h at $2.19/h | $3.29 |
| `pretrain` | Starts or resumes pretraining. Needs a recorded smoke result, which supplies the throughput alert baseline. | A100 SXM, up to 95 h | $208.05 |
| `sft` | Starts or resumes SFT from `/workspace/runs/pretrain/final`. | A100 SXM, up to 12 h | $26.28 |
| `evaluate` | Downloads the old checkpoint, runs the old-protocol cross-check, then scores the pretrained and SFT weights. | A100 SXM, up to 2 h | $4.38 |
| `status` | Prints the cap, committed spend, running pods, which stages are finished and the smoke throughput. | none | $0 |
| `stop` | Asks each running pod for a checkpoint (SIGTERM to training), waits, then terminates it. | none | $0 |
| `delete-volume` | Deletes the network volume and everything on it. | none | $0 |

The maximum costs above are what `--dry-run` prints with nothing yet spent (the cap, less the storage reserve,
leaves $240 for pods). They shrink as spend accumulates.

Every pod command prints the stage, commit, image, committed spend and its maximum cost, then asks you to type the
command name (for example `pretrain`) at a terminal. Without a terminal on standard input and output it refuses,
so a script or an agent cannot launch a pod. `delete-volume` asks you to type the volume name instead.

## The spending cap

The cap is $250 for the whole project (success criterion 5 in the design). The launcher keeps $10 back for the
volume's storage, so pods can commit up to $240.

Before each launch it reads RunPod billing for pods and for network volumes since 2026-12-21, and refuses if
either cannot be read. It then adds the maximum cost of every earlier launch that billing has not yet seen to
the end. Billing is assumed to lag by 2 hours, a figure that has not been checked against a real account. A launch
is therefore counted at its maximum until billing reaches the end of its allowed window or the moment the
launcher saw the pod end. This can overstate spend and does not understate it.

What remains of the $240, divided by the pod's hourly price and rounded down to whole minutes, is the number of
hours the new pod may run, capped by the stage limit in the table. If less than a minute remains the launcher
refuses with "no hours left".

Enforcement does not rely on the training process:

- Each pod is created with `stopAt` set to the end of its allowed window. RunPod stops the pod then.
- The pod's restart policy is `NEVER`, so the container is not restarted by RunPod.
- `pod_entry.sh` also stops training five minutes before the window ends (SIGTERM, so a checkpoint is saved).
- If RunPod reports a pod price above the planned price, the launcher deletes the pod at once.
- Only one project pod may exist at a time.

## Pod image

The pod starts from a pinned public image and installs the exact commit; there is no Dockerfile.

- Repository: `runpod/pytorch`
- Tag: `3.1.0-cu1320-torch2150-ubuntu2404`
- Digest: `sha256:1ae408e4733ef1f769f370109d8e61dc51e1d0ea5b0f60adb6ad6d3f713b3424`

The tag list came from `https://hub.docker.com/v2/repositories/runpod/pytorch/tags` and the digest was confirmed
on 2026-12-21 from the registry's `Docker-Content-Digest` header for that tag. RunPod publishes no torch 2.16 tag
(the newest is torch 2.15.0). That does not matter, because the pod does not use the image's torch: it runs
`uv sync --locked`, which installs torch 2.16.0 and the CUDA 13 libraries named in `uv.lock`. The image supplies
the operating system, git and the driver-side CUDA, and `cu1320` is the same CUDA generation as the locked
libraries. GPU pods ask for hosts with CUDA 13.0 or newer. The launcher refuses any image reference that does not
end in a full sha256 digest.

On start the pod runs a short command that clones the repository into `/workspace/repo`, checks out the commit the
launcher recorded, and runs `scripts/pod_entry.sh`. If anything before the stage finishes fails, the pod deletes
itself, so a failed pod does not keep billing.

## What smoke checks

`smoke` trains 200 steps of pretraining in `/workspace/runs/smoke`, separate from the real checkpoints. When step
120 appears in the training log, the pod kills the process with `kill -9`. Checkpoints are written every 100
steps, so training resumes from step 100. The pod then requires that the losses logged for steps 101 to 120 in the
resumed run equal the first run's exactly. It records the median tokens per second over steps 21 to 100.

The launcher reads the result from the running pod, deletes the pod, and prints the throughput, the projected
pretraining and SFT hours, and the projected total project cost (committed spend plus the rest of the project at
the measured speed and $2.19/h). It exits non-zero and records nothing when the projection is above $235, which
would leave too little for restarts. In that case stop and decide before running `pretrain`. A within-limit result
is saved in `.launches.jsonl`, and `pretrain` passes its throughput to training as the alert baseline.

## Resuming after a crash

- Inside a pod, `pod_entry.sh` restarts training from the latest checkpoint at most 3 times. After that, or after
  a failure in install or data preparation, it deletes the pod.
- If the pod disappears for any reason, run the same command again (`launch.sh pretrain`). The pod uses the same
  volume, resumes from the newest verified checkpoint and runs the same command. A stage whose pod has stopped
  itself after finishing is recorded as finished, and rerunning it creates no pod.
- A rerun is limited by the money left, so a resumed stage may get fewer hours than the first launch.

`status` shows spend and which stages are finished. `stop` is for ending a run on purpose: it saves a
checkpoint, then terminates the pod; run the stage command again to continue. `delete-volume` is the only way
the launcher removes data, and it asks for the volume name.

A pod that stops itself is read as "finished". If RunPod stops a pod at its time limit instead, it looks the same
until you check: `status` lists the stage as finished, but the W&B run will not be complete. Remove that stage's
lines from `.launches.jsonl` and rerun the command; the pod notices an existing `DONE.json` and exits at once if
the stage really did finish.

## Where things are

- `.launches.jsonl` (repository root, ignored by git): one JSON line per launch, outcome and smoke result. It holds
  pod ids, times and costs, and no credentials.
- On the volume under `/workspace`: `repo/`, `data/`, `runs/{smoke,pretrain,sft}/` (checkpoints, `train.log.jsonl`,
  `DONE.json`, exported `final/` weights), `logs/` (one pod log per launch) and `eval/`.

## Settings read from the environment

`PACKEDLM_DATA_CENTER`, `PACKEDLM_REPO_URL`, `PACKEDLM_PYTHON`, `PACKEDLM_ENV_FILE` (a different `.env`) and
`PACKEDLM_LAUNCHES_FILE`. `PACKEDLM_POLL_SECONDS` and `PACKEDLM_POLL_LIMIT` change how often and how many times
`smoke` and `stop` poll. The tests use the last two.

## Evaluate stage outputs

All under `/workspace/eval/` on the volume. The cross-check (ruling R28) scores the old checkpoint
(`/workspace/old-v1`, downloaded from the Hugging Face repo `objones25/llm-from-scratch-479m-v1` on first use,
latest revision) and the new base weights with `python -m packedlm.evaluate --old-protocol --batch-size 32
--dtype fp32|bf16`. That mode computes only the old run's validation loss. It writes
`old-protocol-old-fp32.json`, `old-protocol-old-bf16.json`, `old-protocol-new-fp32.json` and
`old-protocol-new-bf16.json`, each recording the value, dtype, device, batch size and autocast setting. `bf16`
means autocast on CUDA and is refused on a CPU. `base.json` and `chat.json` are the full evaluations.

## Not finished

- The old-weights repository name comes from the project plan. The `evaluate` stage has not downloaded from it yet,
  and it takes the latest revision, not a pinned one.
- Nothing here has run against RunPod. The request and answer formats come from RunPod's published OpenAPI
  document (`https://api.runpod.io/v2/openapi.json`, read 2026-12-21) and the tests use a fake `curl`.

## Tests

```
/bin/bash "$(command -v bats)" tests/launch.bats tests/pod_entry.bats
uv run pytest tests/test_budget.py
scripts/check.sh --target 3.2 --platform macos scripts/launch.sh scripts/pod_entry.sh
```

`check.sh` is the checker in the bash-scripting skill. The bats suites run under the system bash 3.2 with fake
`curl` and `uv` (`tests/fake_curl`, `tests/fake_uv`) and need no network or credentials.
