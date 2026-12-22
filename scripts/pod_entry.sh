#!/usr/bin/env bash
#
# pod_entry.sh: runs inside the RunPod pod, started by scripts/launch.sh from the exact pushed commit.
# Installs from uv.lock, runs one stage, restarts training at most 3 times, keeps logs on the volume, and
# deletes the pod when it fails. After a successful stage it exits 0, which stops the pod (RunPod restart
# policy NEVER); launch.sh then sees the stopped pod, records the stage as finished and deletes it.
# bash-target: 3.2

# shellcheck disable=SC2310,SC2312 # every command whose failure matters is checked explicitly (|| die / || fail), so set -e is a backstop here, not the plan
set -Eeuo pipefail

readonly MAX_RESTARTS=3
readonly DEADLINE_MARGIN_S=300
readonly UV_VERSION=0.13.7
readonly SMOKE_KILL_STEP=120
readonly SMOKE_STEPS=200
readonly SMOKE_RESULT_WAIT_S=${PACKEDLM_SMOKE_RESULT_WAIT_S:-1200}

stage=${PACKEDLM_STAGE:?PACKEDLM_STAGE is not set}
workspace=${PACKEDLM_WORKSPACE:-/workspace}
poll_s=${PACKEDLM_POLL_SECONDS:-5}
allowed_s=${PACKEDLM_SECONDS_ALLOWED:?PACKEDLM_SECONDS_ALLOWED is not set}
started_s=$(date +%s)
deadline_s=$((started_s + allowed_s - DEADLINE_MARGIN_S))
data=$workspace/data
runs=$workspace/runs
logs=$workspace/logs
child=''

log() { printf '%s pod_entry[%s]: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$stage" "$*"; }

# The pod-scoped RUNPOD_API_KEY goes to curl on standard input, not in its arguments.
delete_self() {
  if [[ -z ${RUNPOD_POD_ID:-} || -z ${RUNPOD_API_KEY:-} ]]; then
    log "cannot delete this pod: RUNPOD_POD_ID or RUNPOD_API_KEY is not set"
    return 0
  fi
  printf 'url = "https://api.runpod.io/v2/pods/%s"\nrequest = "DELETE"\nheader = "Authorization: Bearer %s"\n' "$RUNPOD_POD_ID" "$RUNPOD_API_KEY" \
    | curl --silent --max-time 30 --config - >/dev/null || log "the delete request failed; RunPod will stop the pod at its stop time"
}

fail() {
  log "error: $*"
  delete_self
  exit 1
}

cleanup() {
  if [[ -n $child ]]; then kill "$child" 2>/dev/null || true; fi
}
trap cleanup EXIT

budget() { uv run python -m packedlm.budget "$@"; }

# Seconds left before the deadline; never negative.
seconds_left() {
  local now
  now=$(date +%s)
  if ((deadline_s > now)); then printf '%s' $((deadline_s - now)); else printf '0'; fi
}

# train_args STAGE RUN_DIR [extra...]: the arguments every train run for a stage shares
train_cmd() {
  local which=$1 run_dir=$2
  shift 2
  local data_dir=$data/pretrain
  if [[ $which == sft ]]; then data_dir=$data/sft; fi
  train_command=(uv run python -m packedlm.train "$which" --data "$data_dir" --checkpoints "$run_dir" --validation "$data/validation")
  if [[ $which == sft ]]; then train_command+=(--init "$runs/pretrain/final"); fi
  if [[ -n ${PACKEDLM_DOLLARS_PER_HOUR:-} ]]; then train_command+=(--dollars-per-hour "$PACKEDLM_DOLLARS_PER_HOUR"); fi
  if [[ -n ${PACKEDLM_THROUGHPUT_BASELINE:-} ]]; then train_command+=(--throughput-baseline "$PACKEDLM_THROUGHPUT_BASELINE"); fi
  train_command+=("$@")
}

# run_with_deadline CMD...: run it in the background and stop it with SIGTERM at the deadline (it saves a checkpoint)
run_with_deadline() {
  local watchdog status=0
  "$@" &
  child=$!
  (
    sleep "$(seconds_left)"
    kill -TERM "$child" 2>/dev/null || true
  ) >/dev/null 2>&1 &
  watchdog=$!
  wait "$child" || status=$?
  pkill -P "$watchdog" 2>/dev/null || true # its sleep, which would otherwise outlive it
  kill "$watchdog" 2>/dev/null || true
  wait "$watchdog" 2>/dev/null || true
  child=''
  return "$status"
}

# supervise STAGE RUN_DIR [extra train args...]: train until DONE.json exists, restarting at most MAX_RESTARTS times
supervise() {
  local which=$1 run_dir=$2 attempt=0 status
  shift 2
  while ((attempt <= MAX_RESTARTS)); do
    if [[ -e $run_dir/DONE.json ]]; then return 0; fi
    if [[ -e $workspace/stop.requested ]]; then
      log "a stop was requested; the checkpoint is saved"
      delete_self
      exit 0
    fi
    ((attempt == 0)) || log "restart $attempt of $MAX_RESTARTS, resuming from the latest checkpoint"
    [[ $(seconds_left) -gt 0 ]] || fail "the time limit passed before the stage finished; the checkpoint is on the volume, rerun the same command"
    attempt=$((attempt + 1))
    train_cmd "$which" "$run_dir" "$@"
    status=0
    run_with_deadline "${train_command[@]}" || status=$?
    log "training exited with status $status"
  done
  [[ -e $run_dir/DONE.json ]] || fail "training did not finish after $MAX_RESTARTS restarts"
}

install_project() {
  python -m pip install --quiet "uv==$UV_VERSION" || fail "could not install uv"
  uv sync --locked || fail "uv sync --locked failed; uv.lock does not match pyproject.toml or is unreadable"
}

stage_prepare() {
  local part
  for part in validation pretrain sft; do
    if [[ -e $data/$part.prepared ]]; then
      log "$part data already prepared"
      continue
    fi
    uv run python -m packedlm.prepare "$part" --out "$data/$part" || fail "prepare $part failed"
    : >"$data/$part.prepared"
  done
}

stage_train() {
  supervise "$1" "$runs/$1"
  log "stage $1 finished"
}

# smoke: 200 steps, kill -9 once step 120 is logged, resume from the step-100 checkpoint, and require the same
# losses for steps 101 to 120. The result is left for launch.sh to read, then this pod waits to be deleted.
stage_smoke() {
  local dir=$runs/smoke pid first_log=$runs/smoke/attempt1.log.jsonl
  rm -rf -- "${dir:?}"
  mkdir -p "$dir"
  train_cmd pretrain "$dir" --stop-after-step "$SMOKE_STEPS"
  "${train_command[@]}" &
  pid=$!
  child=$pid
  until grep -Eq "\"step\": ?${SMOKE_KILL_STEP}[,}]" "$dir/train.log.jsonl" 2>/dev/null; do
    kill -0 "$pid" 2>/dev/null || fail "training ended before step $SMOKE_KILL_STEP was logged (the train log needs a \"message\": \"step\" record with step, loss and tokens_per_s for every step)"
    [[ $(seconds_left) -gt 0 ]] || fail "step $SMOKE_KILL_STEP was not reached before the deadline"
    sleep "$poll_s"
  done
  kill -9 "$pid" 2>/dev/null || true
  pkill -KILL -f "packedlm.train.*$dir" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  child=''
  log "killed training with SIGKILL after step $SMOKE_KILL_STEP; resuming"
  mv "$dir/train.log.jsonl" "$first_log"
  run_with_deadline "${train_command[@]}" || fail "the resumed smoke run failed"
  budget smoke-check --first-log "$first_log" --second-log "$dir/train.log.jsonl" --out "$dir/result.json" || fail "the resumed losses for steps 101 to 120 do not match the first run, or throughput is missing"
  log "smoke result written; waiting up to $SMOKE_RESULT_WAIT_S s for launch.sh to read it and delete this pod"
  sleep "$SMOKE_RESULT_WAIT_S"
}

# evaluate: first the old-protocol cross-check (ruling R28): the old checkpoint and the new base weights each get
# the old run's validation loss at batch 32, in fp32 and in bf16 autocast, so the two numbers can be compared on
# the same terms. Then the full evaluations of the new models.
OLD_WEIGHTS_REPO=objones25/llm-from-scratch-479m-v1 # the old checkpoint, converted; public, weights only
OLD_PROTOCOL_BATCH_SIZE=32

old_protocol_check() { # old_protocol_check WEIGHTS_DIR NAME
  local dtype
  for dtype in fp32 bf16; do
    uv run python -m packedlm.evaluate --weights "$1" --out "$workspace/eval/old-protocol-$2-$dtype.json" --kind base --validation "$data/validation" --old-protocol --batch-size "$OLD_PROTOCOL_BATCH_SIZE" --dtype "$dtype" || fail "old-protocol check of the $2 weights ($dtype) failed"
  done
}

stage_evaluate() {
  local old=$workspace/old-v1
  mkdir -p "$workspace/eval"
  if [[ ! -e $old/model.safetensors ]]; then
    uv run hf download "$OLD_WEIGHTS_REPO" --local-dir "$old" || fail "could not download the old weights from $OLD_WEIGHTS_REPO"
  fi
  old_protocol_check "$old" old
  old_protocol_check "$runs/pretrain/final" new
  uv run python -m packedlm.evaluate --weights "$runs/pretrain/final" --out "$workspace/eval/base.json" --kind base --validation "$data/validation" || fail "evaluate base failed"
  uv run python -m packedlm.evaluate --weights "$runs/sft/final" --out "$workspace/eval/chat.json" --kind chat --validation "$data/validation" --prompts artifacts/comparison_prompts.json || fail "evaluate chat failed"
}

main() {
  mkdir -p "$logs" "$data" "$runs"
  exec > >(tee -a "$logs/$stage-$started_s.log") 2>&1
  rm -f "$workspace/stop.requested"
  log "starting from commit ${PACKEDLM_COMMIT:-unknown}, $allowed_s s allowed"
  install_project
  case $stage in
    prepare) stage_prepare ;;
    smoke) stage_smoke ;;
    pretrain | sft) stage_train "$stage" ;;
    evaluate) stage_evaluate ;;
    *) fail "unknown stage $stage" ;;
  esac
  log "done"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
