# Launching runs on RunPod

`scripts/launch.sh` creates the RunPod pods that prepare data, train and evaluate the model, and refuses to
create one that could take total spend past a fixed cap. `scripts/pod_entry.sh` is what runs inside each pod.
The design is in `docs/superpowers/specs/2026-12-21-packed-pretraining-rerun-design.md`.

## Prerequisites

- Your machine: macOS or Linux with bash 3.2 or later, `git` and `curl`.
- The pod: it also needs `git` (to clone the repository) and `curl` (to delete itself). The first thing the pod's
  start command does is check that both exist, and it deletes the pod if either is missing. Whether the pinned
  image includes them is not confirmed; the first real launch will show.
- The project environment: run `uv sync --locked` once. The launcher uses `.venv/bin/python` (Python 3.11 or
  later; the project pins 3.13). Set `PACKEDLM_PYTHON` to use another interpreter.
- A `.env` file in the repository root, copied from `.env.example`. The launcher reads it as `NAME=value` lines
  and never runs it as a script. Git ignores the file. It needs three variables:
  - `RUNPOD_API_KEY`: a RunPod API key that can create pods and network volumes, read billing and write
    secrets. RunPod documents the `secrets:write` scope on its
    [update-a-secret page](https://docs.runpod.io/api-reference-v2/account/update-a-secret) (read 2026-12-21);
    the scopes for pods, volumes and billing were not checked.
  - `WANDB_API_KEY`: a Weights & Biases API key. The launcher stores it as a RunPod secret and the pod uses it to
    log runs.
  - `HF_TOKEN`: a Hugging Face access token. The launcher stores it as a RunPod secret and the pod uses it for
    Hugging Face downloads. The minimum token scope was not checked.
- `PACKEDLM_DATA_CENTER`: the RunPod data center id for the network volume. It is only read when `prepare` has to
  create the volume. Once the volume exists, pods use the volume's own data center.
- A commit that is pushed to a public https remote. The pod clones the repository without credentials, so
  `git remote get-url origin` must be an `https://` URL (or set `PACKEDLM_REPO_URL`). The launcher refuses an
  uncommitted tree and a commit that no remote branch contains.
- `runpodctl` is not used. Version 3.2.0 has no flag for a pod stop time (`pod create --help` is saved in
  `tests/fixtures/runpodctl/`), so the launcher calls the RunPod REST API v2 with `curl`, which has `stopAt`.
  The API key and request bodies go to `curl` on standard input, so they never appear in the process list.
  REST with `curl` replaces `runpodctl pod create` because every pod must have a stop time. The tests use
  `tests/fake_curl`.

## Stage order

```
scripts/launch.sh secrets
scripts/launch.sh prepare
scripts/launch.sh smoke
scripts/launch.sh pretrain
scripts/launch.sh sft
scripts/launch.sh evaluate
```

Add `--dry-run` before any command to print what it would create and its maximum cost without creating anything
(it still reads RunPod billing, the secret list and the pod list, all read-only requests).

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

The project's cap is $250 in total (success criterion 5 in the design). The launcher's own limit for pods is
$240: it holds $10 back for the network volume's storage, which the design puts at about $5.40 a month (60 GB at
$0.09/GB), so the volume can run for the better part of two months without the total passing $250. Spend that
shows up in billing (pods and volume) always counts against the full $250.

Before each launch it checks that the two RunPod secrets the pod reads (`WANDB_API_KEY`, `HF_TOKEN`) exist, so
a missing one fails before any money is committed. It also reads RunPod billing for pods and for network volumes
since 2026-12-21, and refuses if either cannot be read. It then adds the maximum cost of every earlier launch that
billing has not yet seen.

Billing is assumed to lag by 2 hours, a figure that has not been checked against a real account. A launch is
therefore counted at its maximum until billing reaches the end of its allowed window, or until the launcher saw
the pod end. This can overstate spend and does not understate it.

The launch is written down before the pod is requested. The launcher appends an `intent` line to
`.launches.jsonl` (stage, maximum cost, stop time), then asks RunPod for the pod, then adds a `launch` line with
the pod id that replaces the intent. If the request fails or times out, or the answer cannot be read, the
launcher lists the pods again and deletes and records any pod named `packedlm-<stage>`. If RunPod refused the
request outright (an HTTP 4xx answer) and no such pod exists, the intent is voided. In every other case the intent
keeps counting at its maximum cost until the pod is matched to it (the next `status` or launch does this) or its
stop time and the billing lag have passed. Only one launch can run at a time: it holds the folder
`.launches.jsonl.lock` from the first check to the end, and a pod list is read again right after you confirm. If
the launcher was killed and left the folder behind, remove it (`rmdir .launches.jsonl.lock`) once no launch is
running.

If `.launches.jsonl` is missing while billing shows spend, the launcher refuses, because it cannot tell what the
spend belonged to. Restore the file; do not create an empty one to get past this.

What remains of the $240, divided by the pod's hourly price and rounded down to whole minutes, is the number of
hours the new pod may run, capped by the stage limit in the table. If less than a minute remains the launcher
refuses with "no hours left".

Enforcement does not rely on the training process:

- Each pod is created with `stopAt` set to the end of its allowed window. RunPod stops the pod then.
- The pod's restart policy is `NEVER`, so the container is not restarted by RunPod.
- The pod receives the stop time as an absolute instant (`PACKEDLM_DEADLINE_EPOCH`, epoch seconds, the same
  moment as `stopAt`). `pod_entry.sh` stops training 10 minutes before it (SIGTERM, so a checkpoint is saved),
  which leaves time to write the checkpoint. Time spent starting the pod and installing counts against the window.
- If RunPod reports a pod price above the planned price, the launcher deletes the pod at once.
- Only one project pod may exist at a time. Before every GPU stage the pod checks that the installed torch is the
  version in `uv.lock`, that `torch.cuda.is_available()` is true and that exactly one GPU is visible
  (`python -m packedlm.envcheck`), and training runs with `--require-cuda`. A failure deletes the pod.

## Pod image

The pod starts from a pinned public image and installs the exact commit; there is no Dockerfile.

- Repository: `runpod/pytorch`
- Tag: `3.1.0-cu1320-torch2150-ubuntu2404`
- Digest: `sha256:1ae408e4733ef1f769f370109d8e61dc51e1d0ea5b0f60adb6ad6d3f713b3424`

The tag list came from `https://hub.docker.com/v2/repositories/runpod/pytorch/tags` and the digest was confirmed
on 2026-12-21 from the registry's `Docker-Content-Digest` header for that tag. RunPod publishes no torch 2.16 tag
(the newest is torch 2.15.0). That does not matter, because the pod does not use the image's torch: it runs
`uv sync --locked`, which installs torch 2.16.0 and the CUDA 13 libraries named in `uv.lock`.

The image supplies the operating system and the driver-side CUDA. As the start command checks, it must also supply
git and curl. `cu1320` is the same CUDA generation as the locked libraries. GPU pods ask for hosts with CUDA 13.0
or newer. The launcher refuses any image reference that does not end in a full sha256 digest.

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
- If the pod disappears for any reason, run the same command again (`scripts/launch.sh pretrain`). The pod uses
  the same volume, resumes from the newest verified checkpoint and runs the same command. A rerun is limited by
  the money left, so a resumed stage may get fewer hours than the first launch.
- When a stage succeeds, `pod_entry.sh` writes `/workspace/stages/<stage>.done` on the volume and deletes its own
  pod. A pod that is gone is recorded as `gone`, not `finished`, so the launcher can launch the stage again. That
  is harmless: the pod sees the marker, says so and deletes itself within a minute or two.
- If that delete fails, the script exits 0 and RunPod keeps a stopped (EXITED) pod. The launcher calls a stage
  finished only for an EXITED pod whose `restarts.lastExitCode` is the integer 0. RunPod documents that field as
  the exit code of the container's most recent exit
  (`https://api.runpod.io/v2/openapi.json`, schema `PodRestarts`, read 2026-12-21). An EXITED pod with any other
  value, or none, is recorded as `stopped` and the stage can be run again. The launcher deletes every EXITED pod it
  sees on every run, and stops with an error if a delete fails, so it retries until the pod is gone.

`status` shows spend and which stages are finished. `stop` is for ending a run on purpose: it saves a
checkpoint, then terminates the pod; run the stage command again to continue. `delete-volume` is the only way
the launcher removes data, and it asks for the volume name.

One case is ambiguous: RunPod's `stopAt` stop can also leave an EXITED pod. `pod_entry.sh` stops training before
that and exits 1, so a clean exit code 0 should mean a finished stage, but this has not been seen on a real pod. If
`status` calls a stage finished that is not, change the word `finished` to `stopped` on that stage's `outcome`
line in `.launches.jsonl` and rerun the command. Do not delete any `launch` or `intent` line: those lines are
where a pod's cost comes from, and the cap depends on them.

## Where things are

- `.launches.jsonl` (repository root, ignored by git): one JSON line per launch, outcome and smoke result. It holds
  pod ids, times and costs, and no credentials.
- On the volume under `/workspace`: `repo/`, `data/`, `runs/{smoke,pretrain,sft}/` (checkpoints, `train.log.jsonl`,
  `DONE.json`, exported `final/` weights), `logs/` (one pod log per launch), `stages/<stage>.done` (success markers), `old-v1/` and `eval/`.

## Settings read from the environment

On your machine (`scripts/launch.sh`):

| Variable | Meaning |
|---|---|
| `PACKEDLM_DATA_CENTER` | RunPod data center id; read only when `prepare` creates the volume |
| `PACKEDLM_REPO_URL` | public https URL the pod clones (default: `origin`); credentials in the URL are refused |
| `PACKEDLM_PYTHON` | the Python interpreter (default `.venv/bin/python`, else `python3`) |
| `PACKEDLM_ENV_FILE` | a different `.env` file |
| `PACKEDLM_LAUNCHES_FILE` | a different launch record (default `.launches.jsonl`); the lock folder sits beside it |
| `PACKEDLM_POLL_SECONDS`, `PACKEDLM_POLL_LIMIT` | how often and how many times `smoke` and `stop` poll (defaults 60 and 100 for smoke, 15 and 40 for stop); the tests set them small |

Set by the launcher on the pod (do not set these yourself): `PACKEDLM_STAGE`, `PACKEDLM_COMMIT`,
`PACKEDLM_REPO_URL`, `PACKEDLM_DEADLINE_EPOCH`, `PACKEDLM_DOLLARS_PER_HOUR` (GPU stages) and
`PACKEDLM_THROUGHPUT_BASELINE` (pretrain). `scripts/pod_entry.sh` also reads `PACKEDLM_WORKSPACE` (default
`/workspace`), `PACKEDLM_POLL_SECONDS` (default 5) and `PACKEDLM_SMOKE_RESULT_WAIT_S` (default 1200, how long the
smoke pod waits for the launcher to read its result).

## Evaluate stage outputs

All under `/workspace/eval/` on the volume. The cross-check scores the old checkpoint
(`/workspace/old-v1`, downloaded on first use from the Hugging Face repo `objones25/llm-from-scratch-479m-v1` at
revision `1e2c0c569025b34ba7a386dd7aafd6f749644a23`, only `config.json`, `model.safetensors` and `tokenizer.json`;
the file `.revision` records the revision, and on every run, including when the folder already exists, the pod
checks that revision and that `model.safetensors` has sha256
`b32be3dc6b47d2d294bd0d17b1440f7bbc5424f13b62fa360ee8b904ca4d296e`, which is the file's digest on the machine that
made the upload; a mismatch deletes the pod) and the new base weights with `python -m packedlm.evaluate --old-protocol --batch-size 32
--dtype fp32|bf16`. That mode computes only the old run's validation loss. It writes
`old-protocol-old-fp32.json`, `old-protocol-old-bf16.json`, `old-protocol-new-fp32.json` and
`old-protocol-new-bf16.json`, each recording the value, dtype, device, batch size and autocast setting. `bf16`
means autocast on CUDA and is refused on a CPU. `base.json` and `chat.json` are the full evaluations.

## Not finished

- The `evaluate` stage has not downloaded the old weights from Hugging Face yet; the revision and digest above
  were checked against the local copy only.
- Not done yet: hash-pinning the `pip install uv` step, timeouts on `git` and `hf` inside the pod, logging the
  start command's output to the volume, and measuring the real billing lag (2 hours is an assumption).
- Nothing here has run against RunPod. The request and answer formats come from RunPod's published OpenAPI
  document (`https://api.runpod.io/v2/openapi.json`, read 2026-12-21) and the tests use a fake `curl`.

## Tests

```
bash -n scripts/launch.sh scripts/pod_entry.sh
shellcheck scripts/launch.sh scripts/pod_entry.sh
shfmt -d -i 2 -ci -bn scripts/launch.sh scripts/pod_entry.sh
/bin/bash "$(command -v bats)" tests/launch.bats tests/pod_entry.bats
uv run pytest tests/test_budget.py
```

The scripts target bash 3.2, the version on stock macOS, so run bats under `/bin/bash` there. The bats suites use fake
`curl`, `uv`, `sha256sum` and `pkill` (`tests/fake_curl`, `tests/fake_uv`, `tests/fake_sha256sum`,
`tests/fake_pkill`) and need no network or credentials.
