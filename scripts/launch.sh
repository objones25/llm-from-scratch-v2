#!/usr/bin/env bash
#
# launch.sh: create RunPod pods for the packed-pretraining project without going over the spending cap.
#
# Usage: see usage() below, or run with --help.
# Requires: bash 3.2+ (stock macOS), git, curl, Python 3.11+ (the project's .venv), and the .env variable names
# RUNPOD_API_KEY, WANDB_API_KEY and HF_TOKEN. It talks to the RunPod REST API v2 with curl, because
# `runpodctl pod create` 3.2.0 has no flag that sets a stop time.
# bash-target: 3.2

# shellcheck disable=SC2310,SC2312 # every command whose failure matters is checked explicitly (|| die / || fail), so set -e is a backstop here, not the plan
set -Eeuo pipefail
shopt -s inherit_errexit 2>/dev/null || true # bash 4.4+: $(...) inherits set -e

readonly SCRIPT_NAME=${0##*/}
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
readonly SCRIPT_DIR ROOT

# ---- settings (the numbers come from docs/superpowers/specs/2026-12-21-packed-pretraining-rerun-design.md) ----

readonly CAP_USD=250                        # total RunPod spend for the project
readonly STORAGE_RESERVE_USD=10             # kept back from launches for the volume's monthly cost
readonly SMOKE_LIMIT_USD=235                # smoke fails when the projected project total is above this
readonly BILLING_LAG_HOURS=2                # assumed delay before a pod's cost shows in billing (unverified)
readonly BILLING_SINCE=2026-12-21T00:00:00Z # midnight UTC of the project's first day; billing is read by the day from here
readonly API=https://api.runpod.io
readonly VOLUME_NAME=packedlm-v2
readonly VOLUME_GB=80 # holds the data, the pretraining checkpoint, final weights and the SFT run (ruling R35)
readonly POD_PREFIX=packedlm-
# runpod/pytorch 3.1.0, CUDA 13.2, the newest non-release-candidate tag with CUDA 13 (no torch 2.16 tag exists;
# the pod installs torch from uv.lock, so the image only has to provide the driver-side CUDA). Digest read from
# the registry on 2026-12-21; see docs/launching.md.
readonly IMAGE='runpod/pytorch:3.1.0-cu1320-torch2150-ubuntu2404@sha256:1ae408e4733ef1f769f370109d8e61dc51e1d0ea5b0f60adb6ad6d3f713b3424'
readonly GPU=${PACKEDLM_GPU:-a100} # a100 or h100; prices are in GPU_OPTIONS in src/packedlm/budget.py
readonly CPU_PRICE_USD=1.50        # an upper bound for the CPU pod; a pod that reports more is deleted at once
readonly POLL_SECONDS_DEFAULT=60
readonly POLL_LIMIT_DEFAULT=100

# The pod runs this, with the commit and repository from its environment, so the command is the same on a rerun.
# shellcheck disable=SC2016 # the pod's shell expands these variables, not this one
readonly START_COMMAND='set -eu
delete_self() { printf "url = \"https://api.runpod.io/v2/pods/%s\"\nrequest = \"DELETE\"\nheader = \"Authorization: Bearer %s\"\n" "$RUNPOD_POD_ID" "$RUNPOD_API_KEY" | curl --silent --fail --max-time 30 --config - >/dev/null || true; }
ok=0
trap '"'"'if [ "$ok" != 1 ]; then delete_self; fi'"'"' EXIT
command -v git >/dev/null && command -v curl >/dev/null || { echo "the image needs git and curl" >&2; exit 1; }
mkdir -p /workspace
cd /workspace
if [ ! -d repo/.git ]; then git clone --quiet "$PACKEDLM_REPO_URL" repo; fi
cd repo
git fetch --quiet origin
git checkout --quiet --force --detach "$PACKEDLM_COMMIT"
bash scripts/pod_entry.sh
ok=1'

# ---- logging ----

log() { printf '%s: %s\n' "$SCRIPT_NAME" "$*" >&2; }
die() {
  log "error: $*"
  exit 1
}

usage() {
  cat <<EOF
Usage: $SCRIPT_NAME [--dry-run] COMMAND

Commands:
  init           create the empty launch record .launches.jsonl (once, before the first launch)
  secrets        store WANDB_API_KEY and HF_TOKEN from .env as RunPod secrets
  prepare        CPU pod: create the volume if missing, build the data shards
  smoke          GPU pod: 200 steps, kill at step 120, resume; prints throughput and projected cost
  pretrain       GPU pod: start or resume pretraining (the same command both times)
  sft            GPU pod: start or resume SFT from the pretrained weights
  evaluate       GPU pod: score the new models
  teacher        GPU pod: OLMo 2 1B Instruct answers distillation prompts until its time is up (after sft)
  distill        GPU pod: SFT on the teacher's answers, starting from the SFT weights
  compare        GPU pod: chat evaluation of the distilled model, then token traces of old, sft and distill
The GPU is PACKEDLM_GPU (a100, the default, or h100). Every GPU stage must use the GPU the smoke run measured.
  status         spend against the cap, running pods, finished stages
  stop           ask the running pod for a checkpoint, then terminate it
  delete-volume  delete the network volume (you must type its name)

Paid commands print their maximum cost and need you to type the command name at a terminal.
--dry-run prints what would be created and the maximum cost, and changes nothing.
Exit status: 0 success, 1 refused or failed, 2 usage error.
EOF
}

usage_error() {
  printf '%s: %s\n' "$SCRIPT_NAME" "$*" >&2
  printf "Try '%s --help'.\n" "$SCRIPT_NAME" >&2
  exit 2
}

tmpdir=''
lock_dir=''
cleanup() {
  if [[ -n $tmpdir ]]; then rm -rf -- "${tmpdir:?}" || true; fi
  if [[ -n $lock_dir ]]; then rmdir -- "$lock_dir" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

dry_run=0

# ---- credentials: parsed as NAME=value lines, never sourced ----

load_env() {
  local file=${PACKEDLM_ENV_FILE:-$ROOT/.env} line name value
  [[ -r $file ]] || die "cannot read $file; create it from .env.example"
  while IFS= read -r line || [[ -n $line ]]; do
    line=${line%$'\r'}
    case $line in
      RUNPOD_API_KEY=* | WANDB_API_KEY=* | HF_TOKEN=*)
        name=${line%%=*}
        value=${line#*=}
        case $value in
          \"*\") value=${value#\"} value=${value%\"} ;;
          \'*\') value=${value#\'} value=${value%\'} ;;
        esac
        printf -v "ENVV_$name" '%s' "$value"
        ;;
    esac
  done <"$file"
}

# need_env NAME...: fail naming every variable that is missing or empty
need_env() {
  local name ref missing=''
  for name in "$@"; do
    ref="ENVV_$name"
    if [[ -z ${!ref-} ]]; then missing="$missing $name"; fi
  done
  [[ -z $missing ]] || die "missing from .env:$missing"
}

# ---- Python helpers and the RunPod API ----

PYTHON=''
find_python() {
  if [[ -n ${PACKEDLM_PYTHON:-} ]]; then
    PYTHON=$PACKEDLM_PYTHON
  elif [[ -x $ROOT/.venv/bin/python ]]; then
    PYTHON=$ROOT/.venv/bin/python
  else
    PYTHON=python3
  fi
  "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || die "$PYTHON is missing or older than Python 3.11; run uv sync"
}

py() { PYTHONPATH="$ROOT/src" "$PYTHON" -m packedlm.budget "$@"; }

# api METHOD PATH OUT [BODY]: prints the HTTP status, writes the answer to OUT.
# The key and body go to curl on standard input, so neither is in the process list.
api() {
  local method=$1 path=$2 out=$3 body=${4-}
  {
    printf '%s\n' "$ENVV_RUNPOD_API_KEY"
    if [[ -n $body ]]; then printf '%s' "$body"; fi
  } | py curl-config "$method" "$API/$path" | curl --config - --silent --show-error --max-time 60 --output "$out" --write-out '%{http_code}'
}

# api_ok METHOD PATH OUT [BODY]: like api, but dies unless the answer is 2xx.
api_ok() {
  local code
  code=$(api "$@") || die "could not reach RunPod for $1 $2"
  case $code in
    2??) ;;
    *) die "RunPod answered $code for $1 $2: $(head -c 300 "$3" 2>/dev/null || true)" ;;
  esac
}

# delete_pod ID: delete it; a pod that is already gone (404) counts as deleted, any other non-2xx answer dies
delete_pod() {
  local code
  code=$(api DELETE "v2/pods/$1" "$tmpdir/reply.json") || die "could not reach RunPod to delete pod $1"
  case $code in
    2??) ;;
    404) log "pod $1 is already gone" ;;
    *) die "RunPod answered $code for DELETE v2/pods/$1: $(head -c 300 "$tmpdir/reply.json" 2>/dev/null || true)" ;;
  esac
}

now_utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# ---- the launch record ----

launches_file() { printf '%s' "${PACKEDLM_LAUNCHES_FILE:-$ROOT/.launches.jsonl}"; }

append_record() {
  printf '%s\n' "$1" >>"$(launches_file)" || die "could not write the launch record $(launches_file)"
}

# Only one launch at a time may go from "no pod is running" to "a pod exists". mkdir is atomic.
acquire_launch_lock() {
  local dir
  dir="$(launches_file).lock"
  mkdir -- "$dir" 2>/dev/null || die "another launch is in progress ($dir exists); if none is, remove that folder and rerun"
  lock_dir=$dir
}

# Read everything the decisions depend on. Any failure refuses: spend must never be guessed.
fetch_state() {
  local now
  now=$(now_utc)
  api_ok GET v2/pods "$tmpdir/pods.json"
  api_ok GET v2/network-volumes "$tmpdir/volumes.json"
  api_ok GET "v2/billing/pods?startTime=$BILLING_SINCE&endTime=$now&bucketSize=day" "$tmpdir/billing_pods.json" \
    || die "billing could not be read; refusing because spend would be a guess"
  api_ok GET "v2/billing/network-volumes?startTime=$BILLING_SINCE&endTime=$now&bucketSize=day" "$tmpdir/billing_volumes.json" \
    || die "billing could not be read; refusing because spend would be a guess"
}

# Bring the record in line with RunPod's list. A pod listed under a stage's name that no launch line has an id
# for belongs to the oldest waiting intent of that stage. A pod that stopped is recorded as finished only if its
# last exit code is 0, else as stopped; one that vanished is recorded as gone. Every stopped pod is deleted, on
# every run, until the delete works: the record's cost for it stays either way.
reconcile_launches() {
  local line pod_id outcome now adopted ended stopped
  now=$(now_utc)
  adopted=$(py adopt --launches "$(launches_file)" --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX") || die "could not match pods to launch requests"
  while IFS= read -r line; do
    [[ -n $line ]] || continue
    append_record "$line"
    log "recorded a pod that a launch request had created without the launcher seeing the answer"
  done <<<"$adopted"
  ended=$(py reconcile --launches "$(launches_file)" --pods "$tmpdir/pods.json") || die "could not reconcile the launch record"
  while read -r pod_id outcome; do
    [[ -n $pod_id ]] || continue
    append_record "$(py outcome-event --pod-id "$pod_id" --outcome "$outcome" --at "$now")"
    log "pod $pod_id ended: $outcome"
  done <<<"$ended"
  stopped=$(py exited-pods --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX") || die "could not list stopped pods"
  while read -r pod_id; do
    [[ -n $pod_id ]] || continue
    log "deleting stopped pod $pod_id"
    api_ok DELETE "v2/pods/$pod_id" "$tmpdir/reply.json"
  done <<<"$stopped"
}

committed_usd() {
  py committed --launches "$(launches_file)" --pod-billing "$tmpdir/billing_pods.json" --volume-billing "$tmpdir/billing_volumes.json" --now "$(now_utc)" --lag-hours "$BILLING_LAG_HOURS" --billing-since "$BILLING_SINCE"
}

launch_cap_usd() { awk -v c="$CAP_USD" -v r="$STORAGE_RESERVE_USD" 'BEGIN { print c - r }'; }

# ---- git: the pod runs an exact, already pushed commit ----

git_commit_to_run() {
  git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1 || die "$ROOT is not a git checkout"
  [[ -z $(git -C "$ROOT" status --porcelain) ]] || die "there are uncommitted changes; commit them first"
  head_sha=$(git -C "$ROOT" rev-parse HEAD)
  [[ -n $(git -C "$ROOT" branch -r --contains "$head_sha") ]] || die "commit $head_sha has not been pushed (no remote branch contains it); push it first"
  repo_url=${PACKEDLM_REPO_URL:-$(git -C "$ROOT" remote get-url origin)}
  case $repo_url in
    https://*) ;;
    *) die "the pod clones $repo_url anonymously; it must be a public https URL (set PACKEDLM_REPO_URL)" ;;
  esac
  local authority=${repo_url#https://}
  authority=${authority%%/*}
  [[ $authority != *@* ]] || die "the repository URL has credentials in it; the pod's environment would carry them (set PACKEDLM_REPO_URL to a plain public URL)"
}

# The pod reads WANDB_API_KEY and HF_TOKEN from RunPod secrets; a missing one would fail only after the pod was
# paid for, so look first (GET /v2/account/secrets lists names, never values).
check_secrets_exist() {
  local missing
  api_ok GET v2/account/secrets "$tmpdir/secrets.json"
  missing=$(py missing-secrets --secrets "$tmpdir/secrets.json" --names WANDB_API_KEY,HF_TOKEN | tr '\n' ' ') || die "could not read the RunPod secret list"
  [[ -z $missing ]] || die "RunPod secrets missing: $missing; run '$SCRIPT_NAME secrets' first"
}

# ---- terminal confirmation ----

# confirm WORD: the person must type WORD at a terminal
confirm() {
  local word=$1 answer
  [[ -t 0 && -t 1 ]] || die "this needs a terminal to type the confirmation at; run it yourself in a terminal"
  printf "Type '%s' to continue: " "$word"
  IFS= read -r answer || die "no confirmation typed"
  [[ $answer == "$word" ]] || die "confirmation did not match; nothing was created"
}

# ---- stages ----

stage_setup() {
  case $1 in
    prepare) machine=cpu price=$CPU_PRICE_USD limit_hours=8 ;;
    smoke) machine=gpu limit_hours=1.5 ;;
    pretrain) machine=gpu limit_hours=95 ;;
    sft) machine=gpu limit_hours=12 ;;
    evaluate) machine=gpu limit_hours=2 ;;
    teacher) machine=gpu limit_hours=2.5 ;; # the teacher generates until 10 minutes before this limit
    distill) machine=gpu limit_hours=1.5 ;;
    compare) machine=gpu limit_hours=1 ;;
    *) usage_error "unknown stage: $1" ;;
  esac
}

launch_stage() {
  local stage=$1 machine price limit_hours
  stage_setup "$stage"
  case $GPU in
    a100 | h100) ;;
    *) usage_error "PACKEDLM_GPU must be a100 or h100, got '$GPU'" ;;
  esac
  [[ $IMAGE == *@sha256:* ]] || die "the pod image is not pinned by digest"
  load_env
  need_env RUNPOD_API_KEY
  find_python
  if [[ $machine == gpu ]]; then price=$(py gpu-price --gpu "$GPU") || die "no price for GPU $GPU"; fi
  git_commit_to_run
  tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/$SCRIPT_NAME.XXXXXX")
  if ((dry_run == 0)); then acquire_launch_lock; fi
  fetch_state
  if ((dry_run == 0)); then reconcile_launches; fi
  check_secrets_exist

  if [[ $stage != smoke && $(py finished --launches "$(launches_file)" --stage "$stage") == yes ]]; then
    log "stage $stage already finished; nothing to launch"
    return 0
  fi
  local live
  live=$(py live-pods --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX" | tr '\n' ' ')
  [[ -z $live ]] || die "a pod is already running ($live); use '$SCRIPT_NAME status', or stop it first"

  local volume_id='' data_center volume_line
  volume_line=$(py find-volume --volumes "$tmpdir/volumes.json" --name "$VOLUME_NAME")
  if [[ -n $volume_line ]]; then
    volume_id=${volume_line%% *}
    data_center=${volume_line#* }
  else
    [[ $stage == prepare ]] || die "volume $VOLUME_NAME does not exist; run '$SCRIPT_NAME prepare' first"
    data_center=${PACKEDLM_DATA_CENTER:-}
    [[ -n $data_center ]] || die "volume $VOLUME_NAME is missing and PACKEDLM_DATA_CENTER (a RunPod data center id) is not set"
  fi

  # Every GPU stage after smoke runs on the GPU smoke measured; pretrain also gets that throughput as its baseline.
  local baseline=''
  if [[ $machine == gpu && $stage != smoke ]]; then
    baseline=$(py smoke-baseline --launches "$(launches_file)" --gpu "$GPU") || die "no usable smoke result for $GPU; see the message above"
    if [[ $stage != pretrain ]]; then baseline=''; fi
  fi

  local committed allowed hours cost
  committed=$(committed_usd) || die "spend could not be worked out"
  allowed=$(py allowed --cap "$(launch_cap_usd)" --committed "$committed" --price "$price" --limit-hours "$limit_hours") || die "no hours left under the cap (committed \$$committed of \$$CAP_USD)"
  read -r hours cost _ <<<"$allowed"
  local deadline deadline_epoch now
  now=$(now_utc)
  deadline=$(py add-hours --start "$now" --hours "$hours")
  deadline_epoch=$(py to-epoch --at "$deadline")

  if [[ $machine == gpu ]]; then
    printf 'stage: %s (gpu pod: %s, $%s/hour)\n' "$stage" "$GPU" "$price"
  else
    printf 'stage: %s (cpu pod, $%s/hour)\n' "$stage" "$price"
  fi
  printf 'commit: %s\nimage: %s\nvolume: %s (%s)\n' "$head_sha" "$IMAGE" "$VOLUME_NAME" "${volume_id:-to be created, ${VOLUME_GB} GB}"
  printf 'committed so far: $%s of $%s\n' "$committed" "$CAP_USD"
  printf 'runs at most %s hours, stopped by RunPod at %s\n' "$hours" "$deadline"
  printf 'maximum cost: $%s\n' "$cost"
  if ((dry_run)); then
    if [[ -z $volume_id ]]; then printf 'would create network volume %s in %s\n' "$VOLUME_NAME" "$data_center"; fi
    printf 'would create pod %s%s and record the launch in .launches.jsonl; nothing was created\n' "$POD_PREFIX" "$stage"
    return 0
  fi
  confirm "$stage"

  if [[ -z $volume_id ]]; then
    api_ok POST v2/network-volumes "$tmpdir/volume.json" "$(printf '{"name": "%s", "size": %s, "dataCenter": "%s"}' "$VOLUME_NAME" "$VOLUME_GB" "$data_center")"
    volume_id=$(py json-field id <"$tmpdir/volume.json")
    log "created volume $VOLUME_NAME ($volume_id)"
  fi

  local env_args
  env_args=(--env "PACKEDLM_STAGE=$stage" --env "PACKEDLM_COMMIT=$head_sha" --env "PACKEDLM_REPO_URL=$repo_url"
    --env "PACKEDLM_DEADLINE_EPOCH=$deadline_epoch" --env "WANDB_API_KEY={{ RUNPOD_SECRET_WANDB_API_KEY }}"
    --env "HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}")
  if [[ $machine == gpu ]]; then env_args+=(--env "PACKEDLM_DOLLARS_PER_HOUR=$price"); fi
  if [[ -n $baseline ]]; then env_args+=(--env "PACKEDLM_THROUGHPUT_BASELINE=$baseline"); fi
  # Look again just before creating: the confirmation can take minutes, and another pod must not slip in.
  api_ok GET v2/pods "$tmpdir/pods.json"
  live=$(py live-pods --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX" | tr '\n' ' ')
  [[ -z $live ]] || die "a pod appeared while waiting for the confirmation ($live); nothing was created"

  # A create request names one machine. A CPU stage tries each CPU choice in turn while RunPod reports no capacity;
  # a GPU stage has one choice (PACKEDLM_GPU), so the hardware never changes silently.
  local choices=('') choice line body intent_id code pod_id pod_cost created=0 machine_args
  if [[ $machine == cpu ]]; then
    choices=()
    while IFS= read -r line; do choices+=("$line"); done < <(py cpu-options)
  fi
  for choice in "${choices[@]}"; do
    machine_args=()
    if [[ -n $choice ]]; then machine_args=(--cpu "$choice"); fi
    if [[ $machine == gpu ]]; then machine_args=(--gpu "$GPU"); fi
    body=$(py pod-body --name "$POD_PREFIX$stage" --image "$IMAGE" --machine "$machine" --volume-id "$volume_id" --data-center "$data_center" --stop-at "$deadline" --start-command "$START_COMMAND" ${machine_args[@]+"${machine_args[@]}"} "${env_args[@]}")

    # Write the launch down first, at its maximum cost, so a pod that exists can never be missing from the record.
    intent_id="$(date -u +%Y%m%dT%H%M%SZ)-$$-$RANDOM"
    append_record "$(py intent-event --intent-id "$intent_id" --stage "$stage" --started "$now" --deadline "$deadline" --max-cost "$cost" --price "$price" --commit "$head_sha")"
    code=$(api POST v2/pods "$tmpdir/created.json" "$body") || code=000
    if [[ $code == 400 ]] && grep -q 'no longer any instances available' "$tmpdir/created.json" 2>/dev/null; then
      refused_without_pod "$stage" "$intent_id" "$code" "RunPod answered 400 with no capacity"
      if [[ -n $choice ]]; then log "no capacity for ${choice%%:*} with ${choice##*:} vCPUs; trying the next choice"; fi
      continue
    fi
    case $code in
      2??) ;;
      *) recover_create "$stage" "$intent_id" "$code" "RunPod answered ${code}: $(head -c 500 "$tmpdir/created.json" 2>/dev/null || true)" ;;
    esac
    created=1
    break
  done
  if ((created == 0)); then
    if [[ $machine == cpu ]]; then die "RunPod has no capacity for any CPU choice ($(py cpu-options | tr '\n' ' ')); nothing was created, try again later"; fi
    die "RunPod has no capacity for the GPU in $data_center; nothing was created, try again later"
  fi
  pod_id=$(py json-field id <"$tmpdir/created.json") || recover_create "$stage" "$intent_id" "$code" "the answer has no pod id"
  pod_cost=$(py json-field cost <"$tmpdir/created.json") || pod_cost=''
  append_record "$(py launch-event --intent-id "$intent_id" --pod-id "$pod_id" --stage "$stage" --started "$now" --deadline "$deadline" --max-cost "$cost" --price "$price" --commit "$head_sha")"
  if [[ ! $pod_cost =~ ^[0-9]+(\.[0-9]+)?$ ]] || awk -v got="$pod_cost" -v planned="$price" 'BEGIN { exit !(got > planned + 0.005) }'; then
    api_ok DELETE "v2/pods/$pod_id" "$tmpdir/reply.json"
    die "RunPod prices pod $pod_id at '$pod_cost' per hour, not a number at or below the planned \$$price; deleted it"
  fi
  log "created pod $pod_id (stops at $deadline at the latest)"
  if [[ $stage == smoke ]]; then smoke_wait "$pod_id" "$committed" "$cost"; fi
}

# After RunPod refused a create for lack of capacity: if a pod was made anyway, recover_create records it, deletes
# it and exits; otherwise the intent is voided so it stops counting.
refused_without_pod() { # refused_without_pod STAGE INTENT_ID HTTP_CODE REASON
  local stage=$1 intent_id=$2 code=$3 reason=$4 adopted
  api_ok GET v2/pods "$tmpdir/pods.json"
  adopted=$(py adopt --launches "$(launches_file)" --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX")
  if [[ -n $adopted ]]; then recover_create "$stage" "$intent_id" "$code" "$reason"; fi
  append_record "$(py void-event --intent-id "$intent_id")"
}

# After a create request that failed, or whose answer could not be read: look for the pod it may have made. Any
# pod listed under this stage's name is recorded (it takes the intent) and deleted. If none exists and RunPod
# refused the request outright (a 4xx answer), the intent is voided. In every other case the intent keeps counting
# at its maximum cost, which falls away by itself once billing passes its stop time.
recover_create() { # recover_create STAGE INTENT_ID HTTP_CODE REASON; always exits
  local stage=$1 intent_id=$2 code=$3 reason=$4 now line pod_id found=0
  log "the create request did not complete ($reason); looking for a pod it may have made"
  api_ok GET v2/pods "$tmpdir/pods.json"
  now=$(now_utc)
  while IFS= read -r line; do
    [[ -n $line ]] || continue
    found=1
    append_record "$line"
    pod_id=$(py json-field pod_id <<<"$line")
    api_ok DELETE "v2/pods/$pod_id" "$tmpdir/reply.json"
    append_record "$(py outcome-event --pod-id "$pod_id" --outcome gone --at "$now")"
    log "deleted pod $pod_id, which the failed request had created"
  done < <(py adopt --launches "$(launches_file)" --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX")
  if ((found == 0)) && [[ $code == 4?? ]]; then
    append_record "$(py void-event --intent-id "$intent_id")"
    die "$reason; no pod was created"
  fi
  die "$reason; the launch stays in the record at its maximum cost until it is matched to a pod or its stop time passes"
}

# The smoke pod keeps running after it writes its result, so this can read it, then deletes the pod.
# The exec endpoint is POST /v2/pods/{id}/exec: it answers 200 with stdout, stderr and exitCode (null if it timed
# out) for any command, whether it succeeded or not; 404 for a pod that does not exist; and 409 (the container is
# not up yet) or 503 (exec busy) with Retry-After, which this retries. Any other answer deletes the pod at once
# (OpenAPI document https://api.runpod.io/v2/openapi.json, read 2026-12-21).
smoke_wait() {
  local pod_id=$1 committed=$2 smoke_cost=$3
  local poll_seconds=${PACKEDLM_POLL_SECONDS:-$POLL_SECONDS_DEFAULT} poll_limit=${PACKEDLM_POLL_LIMIT:-$POLL_LIMIT_DEFAULT} polls=0 code exit_code
  local command='{"command": ["cat", "/workspace/runs/smoke/result.json"], "timeoutSeconds": 20}'
  while ((polls < poll_limit)); do
    polls=$((polls + 1))
    code=$(api POST "v2/pods/$pod_id/exec" "$tmpdir/exec.json" "$command") || code=000
    case $code in
      404) die "pod $pod_id is gone and left no smoke result; its log is on the volume under logs/" ;;
      000 | 409 | 503) ;; # no answer, the container is still starting, or exec is busy: try again
      2??)
        exit_code=$(py json-field exitCode <"$tmpdir/exec.json") || smoke_abort "$pod_id" "the exec answer has no exitCode"
        if [[ $exit_code == 0 ]]; then
          py json-field stdout <"$tmpdir/exec.json" >"$tmpdir/smoke.json" || smoke_abort "$pod_id" "the exec answer has no stdout"
          delete_pod "$pod_id"
          local total report_status=0
          total=$(awk -v a="$committed" -v b="$smoke_cost" 'BEGIN { print a + b }')
          py smoke-report --result "$tmpdir/smoke.json" --committed "$total" --price "$price" --limit "$SMOKE_LIMIT_USD" || report_status=$?
          [[ $report_status -eq 0 ]] || die "smoke projects the project above \$$SMOKE_LIMIT_USD (or its result could not be read); decide before pretraining"
          append_record "$(py smoke-event --result "$tmpdir/smoke.json" --gpu "$GPU")"
          return 0
        fi
        ;; # a non-zero exit code: the result file is not there yet
      *) smoke_abort "$pod_id" "RunPod answered $code for the exec request: $(head -c 300 "$tmpdir/exec.json" 2>/dev/null || true)" ;;
    esac
    sleep "$poll_seconds"
  done
  delete_pod "$pod_id"
  die "no smoke result came back from pod $pod_id before the poll limit; deleted the pod. Its log is on the volume under logs/"
}

smoke_abort() { # smoke_abort POD_ID REASON: a pod that cannot be asked for its result is deleted, not left billing
  delete_pod "$1"
  die "$2; deleted pod $1. Its log is on the volume under logs/"
}

# The launch record is the only thing that says what earlier billing belongs to, so a missing one is an error once
# anything is billed. Creating it is a separate, typed step, and only when there is none.
cmd_init() {
  local file
  file=$(launches_file)
  [[ ! -e $file ]] || die "$file already exists; init only creates a missing launch record"
  if ((dry_run)); then
    printf 'would create the empty launch record %s\n' "$file"
    return 0
  fi
  : >"$file" || die "could not create $file"
  log "created the empty launch record $file"
}

cmd_secrets() {
  load_env
  need_env RUNPOD_API_KEY WANDB_API_KEY HF_TOKEN
  find_python
  tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/$SCRIPT_NAME.XXXXXX")
  local name ref code body
  for name in WANDB_API_KEY HF_TOKEN; do
    if ((dry_run)); then
      printf 'would store RunPod secret %s from .env (value not shown)\n' "$name"
      continue
    fi
    ref="ENVV_$name"
    body=$(printf '%s' "${!ref}" | py secret-body --name "$name")
    code=$(api POST v2/account/secrets "$tmpdir/reply.json" "$body") || die "could not reach RunPod"
    case $code in
      2??) log "stored secret $name; pods read it as {{ RUNPOD_SECRET_$name }}" ;;
      409) log "secret $name already exists; to change it, delete it in the RunPod console and run this again" ;;
      *) die "RunPod answered $code for secret $name" ;;
    esac
  done
}

cmd_status() {
  load_env
  need_env RUNPOD_API_KEY
  find_python
  tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/$SCRIPT_NAME.XXXXXX")
  fetch_state
  if ((dry_run == 0)); then reconcile_launches; fi
  local committed live stage
  committed=$(committed_usd)
  printf 'cap: $%s.00 (launches stop at $%s, leaving a storage reserve)\n' "$CAP_USD" "$(launch_cap_usd).00"
  printf 'committed: $%s\n' "$committed"
  live=$(py live-pods --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX" | tr '\n' ' ')
  printf 'running pods: %s\n' "${live:-none}"
  for stage in prepare smoke pretrain sft evaluate teacher distill compare; do
    printf 'stage %s finished: %s\n' "$stage" "$(py finished --launches "$(launches_file)" --stage "$stage")"
  done
  printf 'smoke throughput: %s\n' "$(py smoke-baseline --launches "$(launches_file)" 2>/dev/null || printf 'not recorded')"
}

cmd_stop() {
  load_env
  need_env RUNPOD_API_KEY
  find_python
  tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/$SCRIPT_NAME.XXXXXX")
  api_ok GET v2/pods "$tmpdir/pods.json"
  local ids id polls poll_limit=${PACKEDLM_POLL_LIMIT:-40} poll_seconds=${PACKEDLM_POLL_SECONDS:-15}
  ids=$(py live-pods --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX")
  [[ -n $ids ]] || {
    log "no pod is running"
    return 0
  }
  local name
  for id in $ids; do
    name=$(py pod-name --pods "$tmpdir/pods.json" --id "$id")
    # Only training saves a checkpoint on request; any other pod has nothing to save, so it is terminated at once.
    case $name in
      "${POD_PREFIX}smoke" | "${POD_PREFIX}pretrain" | "${POD_PREFIX}sft" | "${POD_PREFIX}distill") ;;
      *)
        if ((dry_run)); then
          printf 'would terminate pod %s (%s)\n' "$id" "$name"
          continue
        fi
        log "terminating pod $id ($name has no checkpoint to save)"
        delete_pod "$id"
        continue
        ;;
    esac
    if ((dry_run)); then
      printf 'would ask pod %s for a checkpoint, then terminate it\n' "$id"
      continue
    fi
    log "asking pod $id to save a checkpoint"
    api_ok POST "v2/pods/$id/exec" "$tmpdir/reply.json" '{"command": ["sh", "-c", "touch /workspace/stop.requested; pkill -TERM -f \"[p]ackedlm.train\" || true"], "timeoutSeconds": 20}'
    polls=0
    while ((polls < poll_limit)); do
      polls=$((polls + 1))
      api_ok GET v2/pods "$tmpdir/pods.json"
      [[ " $(py live-pods --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX" | tr '\n' ' ') " == *" $id "* ]] || break
      sleep "$poll_seconds"
    done
    log "terminating pod $id"
    delete_pod "$id"
  done
}

cmd_delete_volume() {
  load_env
  need_env RUNPOD_API_KEY
  find_python
  tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/$SCRIPT_NAME.XXXXXX")
  api_ok GET v2/pods "$tmpdir/pods.json"
  api_ok GET v2/network-volumes "$tmpdir/volumes.json"
  local live volume_line
  live=$(py live-pods --pods "$tmpdir/pods.json" --prefix "$POD_PREFIX" | tr '\n' ' ')
  [[ -z $live ]] || die "a pod is running ($live); stop it first"
  volume_line=$(py find-volume --volumes "$tmpdir/volumes.json" --name "$VOLUME_NAME")
  [[ -n $volume_line ]] || die "there is no volume called $VOLUME_NAME"
  printf 'This deletes volume %s (%s) and everything on it: shards, checkpoints, logs.\n' "$VOLUME_NAME" "${volume_line%% *}"
  if ((dry_run)); then
    printf 'would delete the volume after you type its name\n'
    return 0
  fi
  confirm "$VOLUME_NAME"
  api_ok DELETE "v2/network-volumes/${volume_line%% *}" "$tmpdir/reply.json"
  log "deleted volume $VOLUME_NAME"
}

main() {
  local command=''
  while (($# > 0)); do
    case $1 in
      -h | --help)
        usage
        exit 0
        ;;
      -n | --dry-run) dry_run=1 ;;
      -?*) usage_error "unknown option: $1" ;;
      *)
        [[ -z $command ]] || usage_error "only one command, got '$command' and '$1'"
        command=$1
        ;;
    esac
    shift
  done
  [[ -n $command ]] || usage_error "a command is required"
  case $command in
    init) cmd_init ;;
    secrets) cmd_secrets ;;
    prepare | smoke | pretrain | sft | evaluate | teacher | distill | compare) launch_stage "$command" ;;
    status) cmd_status ;;
    stop) cmd_stop ;;
    delete-volume) cmd_delete_volume ;;
    *) usage_error "unknown command: $command" ;;
  esac
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
