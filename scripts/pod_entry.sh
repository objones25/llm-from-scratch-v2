#!/usr/bin/env bash
#
# pod_entry.sh: runs inside the RunPod pod, started by scripts/launch.sh from the exact pushed commit.
# Installs from uv.lock, checks torch and the GPU, runs one stage, restarts training at most 3 times (never after a
# non-finite loss, which train exits with 3), keeps logs on the volume, and deletes the pod when it fails. On success
# it exits 0 without deleting: RunPod keeps the stopped pod with exit code 0 (restart policy NEVER), and launch.sh
# records the stage as finished and deletes the pod (smoke: launch.sh reads the result, then deletes it). A stop
# asked for with `launch.sh stop` exits 4, so it is never mistaken for a finished stage.
# bash-target: 3.2

# shellcheck disable=SC2310,SC2312 # every command whose failure matters is checked explicitly (|| die / || fail), so set -e is a backstop here, not the plan
set -Eeuo pipefail

readonly MAX_RESTARTS=3
readonly DEADLINE_MARGIN_S=600 # before the pod's stop time: SIGTERM so training saves a checkpoint, with time to spare
readonly UV_VERSION=0.13.7
readonly SYNC_ATTEMPTS=3
# A pod whose downloads are slower than this deletes itself before installing anything: from RunPod's EUR-IS-1 on
# 2026-12-22, PyPI gave 47 KB/s (an install of about 17 hours), while US-KS-2 gave 91 MB/s.
readonly MIN_DOWNLOAD_BYTES_PER_S=10000000
readonly SPEED_PROBE_S=10
readonly SYNC_RETRY_S=${PACKEDLM_SYNC_RETRY_S:-30}
# The environment lives on the pod's own disk, not the network volume: unpacking about 3 GB of CUDA wheels onto the
# network volume was slow enough that uv's 30 s download timeout ran out (first prepare launch, 2026-12-22). Every
# `uv run` below reads these, so they are exported once here.
export UV_PROJECT_ENVIRONMENT=${PACKEDLM_VENV_DIR:-/root/packedlm-venv}
# The teacher stage's vLLM pins its own torch, so it gets its own lock (teacher/uv.lock) and its own environment.
readonly TEACHER_VENV=${PACKEDLM_TEACHER_VENV_DIR:-/root/teacher-venv}
export UV_HTTP_TIMEOUT=300
readonly SMOKE_KILL_STEP=120
readonly SMOKE_STEPS=200
readonly SMOKE_EVAL_EVERY=100 # validation and sampling during smoke, so the GPU runs them once before pretraining
readonly EXIT_NON_FINITE=3    # packedlm.train's exit status after a non-finite loss
readonly EXIT_STOPPED=4       # this script's exit status after `launch.sh stop`
readonly SMOKE_RESULT_WAIT_S=${PACKEDLM_SMOKE_RESULT_WAIT_S:-1200}

# OLD_WEIGHTS_*: the converted old checkpoint, public on Hugging Face. The revision and the digest of
# model.safetensors are pinned, so the cross-check cannot run against a changed file.
readonly OLD_WEIGHTS_REPO=objones25/llm-from-scratch-479m-v1
readonly OLD_WEIGHTS_REVISION=1e2c0c569025b34ba7a386dd7aafd6f749644a23
readonly OLD_WEIGHTS_SHA256=b32be3dc6b47d2d294bd0d17b1440f7bbc5424f13b62fa360ee8b904ca4d296e

stage=${PACKEDLM_STAGE:?PACKEDLM_STAGE is not set}
workspace=${PACKEDLM_WORKSPACE:-/workspace}
poll_s=${PACKEDLM_POLL_SECONDS:-5}
# The same instant as the pod's stopAt, as epoch seconds: it does not move with how long the pod took to start.
deadline_epoch=${PACKEDLM_DEADLINE_EPOCH:?PACKEDLM_DEADLINE_EPOCH is not set}
started_s=$(date +%s)
deadline_s=$((${deadline_epoch//[!0-9]/0} - DEADLINE_MARGIN_S)) # a non-number is refused in main, before this is used
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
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
    | curl --silent --fail --max-time 30 --config - >/dev/null || log "the delete request failed; RunPod will stop the pod at its stop time"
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
  # distill is the sft trainer on the teacher's answers, starting from the SFT weights, under its own W&B name
  local data_dir=$data/$which mode=$which
  if [[ $which == distill ]]; then mode=sft; fi
  train_command=(uv run python -m packedlm.train "$mode" --data "$data_dir" --checkpoints "$run_dir" --validation "$data/validation" --require-cuda)
  if [[ $which == sft ]]; then train_command+=(--init "$runs/pretrain/final"); fi
  if [[ $which == distill ]]; then train_command+=(--init "$runs/sft/final" --wandb-name distill --wandb-tag distill); fi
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
      exit "$EXIT_STOPPED"
    fi
    ((attempt == 0)) || log "restart $attempt of $MAX_RESTARTS, resuming from the latest checkpoint"
    [[ $(seconds_left) -gt 0 ]] || fail "the time limit passed before the stage finished; the checkpoint is on the volume, rerun the same command"
    attempt=$((attempt + 1))
    train_cmd "$which" "$run_dir" "$@"
    status=0
    run_with_deadline "${train_command[@]}" || status=$?
    log "training exited with status $status"
    ((status != EXIT_NON_FINITE)) || fail "training stopped on a non-finite loss or gradient (exit $EXIT_NON_FINITE); restarting would repeat it, so the pod is deleted and the last good checkpoint is on the volume"
  done
  [[ -e $run_dir/DONE.json ]] || fail "training did not finish after $MAX_RESTARTS restarts"
}

# download_speed URL: bytes per second over a SPEED_PROBE_S download of URL (curl stops it at --max-time, exit 28)
download_speed() {
  local speed status=0
  speed=$(printf 'url = "%s"\nrequest = "GET"\n' "$1" | curl --config - --silent --location --output /dev/null --max-time "$SPEED_PROBE_S" --write-out '%{speed_download}') || status=$?
  if ((status != 0 && status != 28)); then return 1; fi
  speed=${speed%%.*}
  [[ $speed =~ ^[0-9]+$ ]] || return 1
  printf '%s' "$speed"
}

# Measure the two hosts every stage downloads from: PyPI (the locked torch wheel) and Hugging Face (the pinned old
# weights). Below the minimum the pod is deleted, which costs about a minute instead of hours of slow installs.
check_download_speed() {
  local torch_url url host speed mb_per_s
  torch_url=$(grep -o 'https://files.pythonhosted.org/[^"]*/torch-[0-9.]*-cp313-cp313-manylinux[^"]*x86_64[^"]*\.whl' "$repo_root/uv.lock" | sed -n 1p)
  [[ -n $torch_url ]] || fail "uv.lock names no torch wheel for this pod to time its download"
  for url in "$torch_url" "https://huggingface.co/$OLD_WEIGHTS_REPO/resolve/$OLD_WEIGHTS_REVISION/model.safetensors"; do
    host=${url#https://}
    host=${host%%/*}
    speed=$(download_speed "$url") || fail "could not download from $host to measure its speed"
    mb_per_s=$(awk -v bytes="$speed" 'BEGIN { printf "%.1f", bytes / 1e6 }')
    if ((speed < MIN_DOWNLOAD_BYTES_PER_S)); then
      fail "$host downloads at $mb_per_s MB/s, below the $((MIN_DOWNLOAD_BYTES_PER_S / 1000000)) MB/s minimum; this pod's network is too slow, so it is deleted. Launch again, or move to another data center"
    fi
    log "download speed: $host $mb_per_s MB/s"
  done
}

# install_project [PROJECT_DIR VENV]: the locked packages of the project (default) or of another lock, e.g. the teacher's
install_project() {
  local project=${1:-$repo_root} venv=${2:-$UV_PROJECT_ENVIRONMENT}
  python -m pip install --quiet "uv==$UV_VERSION" || fail "could not install uv"
  local attempt=0
  while ((attempt < SYNC_ATTEMPTS)); do
    attempt=$((attempt + 1))
    if UV_PROJECT_ENVIRONMENT=$venv uv sync --locked --project "$project"; then return 0; fi
    log "uv sync --locked failed (attempt $attempt of $SYNC_ATTEMPTS); the uv output above says why"
    if ((attempt < SYNC_ATTEMPTS)); then sleep "$SYNC_RETRY_S"; fi
  done
  fail "could not install the locked packages after $SYNC_ATTEMPTS attempts; the uv output above says why"
}

# Before any paid GPU work: the installed torch is the locked one, and one CUDA GPU is visible.
check_gpu_environment() {
  uv run python -m packedlm.envcheck --lock "$repo_root/uv.lock" || fail "the GPU environment check failed (torch version or CUDA)"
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

# verified_checkpoint RUN_DIR POINTER: prints the checkpoint file POINTER (latest.json) names, and fails unless that
# file exists and has the sha256 the pointer records
verified_checkpoint() {
  local dir=$1 pointer=$2 name digest
  [[ -e $dir/$pointer ]] || return 1
  name=$(budget json-field file <"$dir/$pointer") || return 1
  digest=$(budget json-field sha256 <"$dir/$pointer") || return 1
  [[ $name =~ ^step_[0-9]+\.pt$ && -f $dir/$name ]] || return 1
  [[ $(sha256_of "$dir/$name") == "$digest" ]] || return 1
  printf '%s' "$name"
}

# After DONE.json and the exported final/ weights exist, keep only the newest verified checkpoint (ruling R35): the
# 80 GB volume must hold the SFT run next to what pretraining left. Logs, samples, DONE.json and final/ stay.
prune_pretrain_checkpoints() {
  local run_dir=$runs/pretrain keep path best
  if [[ ! -e $run_dir/DONE.json || ! -e $run_dir/final/model.safetensors ]]; then
    log "pretraining has no DONE.json and exported weights; keeping every checkpoint"
    return 0
  fi
  if ! keep=$(verified_checkpoint "$run_dir" latest.json); then
    log "the newest checkpoint is missing or does not match its recorded sha256; keeping every checkpoint"
    return 0
  fi
  for path in "$run_dir"/step_*.pt "$run_dir"/step_*.pt.tmp; do
    [[ -e $path ]] || continue
    if [[ ${path##*/} != "$keep" ]]; then
      rm -f -- "$path" || log "could not delete $path"
    fi
  done
  if [[ -e $run_dir/best.json ]]; then
    best=$(budget json-field file <"$run_dir/best.json") || best=''
    if [[ $best != "$keep" ]]; then rm -f -- "${run_dir:?}/best.json" || log "could not delete $run_dir/best.json"; fi
  fi
  log "kept final/ and $keep in $run_dir; deleted the other checkpoints"
}

stage_train() {
  supervise "$1" "$runs/$1"
  if [[ $1 == pretrain ]]; then prune_pretrain_checkpoints; fi
  log "stage $1 finished"
}

# Only once result.json exists: the checkpoints are 5.7 GB each and smoke is never resumed (ruling R35).
delete_smoke_checkpoints() {
  local dir=$1
  [[ -s $dir/result.json ]] || return 0
  rm -f -- "${dir:?}"/step_*.pt "${dir:?}"/step_*.pt.tmp "${dir:?}/latest.json" "${dir:?}/best.json" || log "could not delete the smoke checkpoints"
  log "deleted the smoke checkpoints; the logs and result.json stay"
}

# smoke: 200 steps, kill -9 once step 120 is logged, resume from the step-100 checkpoint, and require the losses for
# steps 101 to 120 to agree (step 101 within 1e-5 relative, the rest within 0.01: GPU kernels are not bit-exact).
# Validation and sampling run every 100 steps. The result is left for launch.sh to read, then this pod waits to be
# deleted.
stage_smoke() {
  local dir=$runs/smoke pid first_log=$runs/smoke/attempt1.log.jsonl
  rm -rf -- "${dir:?}"
  mkdir -p "$dir"
  train_cmd pretrain "$dir" --stop-after-step "$SMOKE_STEPS" --validate-every "$SMOKE_EVAL_EVERY" --sample-every "$SMOKE_EVAL_EVERY" --wandb-name smoke --wandb-tag smoke
  "${train_command[@]}" &
  pid=$!
  child=$pid
  until grep -Eq "\"step\": ?${SMOKE_KILL_STEP}[,}]" "$dir/train.log.jsonl" 2>/dev/null; do
    kill -0 "$pid" 2>/dev/null || fail "training ended before step $SMOKE_KILL_STEP was logged (the train log needs a \"message\": \"step\" record with step, loss and tokens_per_s for every step)"
    [[ $(seconds_left) -gt 0 ]] || fail "step $SMOKE_KILL_STEP was not reached before the deadline"
    sleep "$poll_s"
  done
  kill -9 "$pid" 2>/dev/null || true
  pkill -KILL -f "[p]ackedlm.train.*$dir" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  child=''
  log "killed training with SIGKILL after step $SMOKE_KILL_STEP; resuming"
  mv "$dir/train.log.jsonl" "$first_log"
  run_with_deadline "${train_command[@]}" || fail "the resumed smoke run failed"
  budget smoke-check --first-log "$first_log" --second-log "$dir/train.log.jsonl" --out "$dir/result.json" || fail "the resumed losses for steps 101 to 120 do not match the first run within the tolerance (step 101: 1e-5 relative, then 0.01), or the timing is missing"
  delete_smoke_checkpoints "$dir"
  log "smoke result written; waiting up to $SMOKE_RESULT_WAIT_S s for launch.sh to read it and delete this pod"
  sleep "$SMOKE_RESULT_WAIT_S"
}

# sha256_of FILE: the digest, with whichever tool this machine has (sha256sum on Linux, shasum on macOS)
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# The old weights on the volume must be the pinned revision with the pinned digest, whether just downloaded or
# found from an earlier run.
verify_old_weights() {
  local dir=$1 digest
  [[ -e $dir/.revision && $(<"$dir/.revision") == "$OLD_WEIGHTS_REVISION" ]] || fail "$dir is not the pinned revision $OLD_WEIGHTS_REVISION (its .revision file differs or is missing); remove the folder and rerun"
  digest=$(sha256_of "$dir/model.safetensors") || fail "could not hash $dir/model.safetensors"
  [[ $digest == "$OLD_WEIGHTS_SHA256" ]] || fail "$dir/model.safetensors has sha256 $digest, not the pinned $OLD_WEIGHTS_SHA256"
}

# evaluate: first the old-protocol cross-check (ruling R28): the old checkpoint and the new base weights each get
# the old run's validation loss at batch 32, in fp32 and in bf16 autocast, so the two numbers can be compared on
# the same terms. Then the full evaluations of the new models.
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
    uv run hf download "$OLD_WEIGHTS_REPO" config.json model.safetensors tokenizer.json --revision "$OLD_WEIGHTS_REVISION" --local-dir "$old" || fail "could not download the old weights from $OLD_WEIGHTS_REPO"
    printf '%s\n' "$OLD_WEIGHTS_REVISION" >"$old/.revision"
  fi
  verify_old_weights "$old"
  old_protocol_check "$old" old
  old_protocol_check "$runs/pretrain/final" new
  uv run python -m packedlm.evaluate --weights "$runs/pretrain/final" --out "$workspace/eval/base.json" --kind base --validation "$data/validation" || fail "evaluate base failed"
  chat_evaluation "$runs/sft/final" "$workspace/eval/chat.json" || fail "evaluate chat failed"
  chat_evaluation "$old" "$workspace/eval/chat-old.json" || fail "evaluate chat (old) failed"
}

# chat_evaluation WEIGHTS OUT: benchmarks, SmolTalk loss and the comparison prompts; the new and the old model go
# through this one command line
chat_evaluation() {
  uv run python -m packedlm.evaluate --weights "$1" --out "$2" --kind chat --validation "$data/validation" --prompts artifacts/comparison_prompts.json
}

# teacher_python ARGS...: python -m packedlm.teacher in the teacher's environment; it imports only the standard
# library from this repository, so src goes on PYTHONPATH instead of installing the project there
teacher_python() {
  PYTHONPATH="$repo_root/src" UV_PROJECT_ENVIRONMENT=$TEACHER_VENV uv run --locked --project "$repo_root/teacher" python -m packedlm.teacher "$@"
}

# teacher: OLMo 2 1B Instruct answers the shuffled prompts in chunks until the time left will not fit another chunk,
# after first answering the comparison prompts greedily. A rerun continues after the last whole chunk.
stage_teacher() {
  [[ -e $workspace/stages/sft.done ]] || fail "the teacher stage comes after sft (stages/sft.done is missing)"
  teacher_python check || fail "the teacher environment's torch cannot see a CUDA GPU"
  run_with_deadline teacher_python generate --out "$workspace/teacher" --deadline-epoch "$deadline_s" --comparison-prompts "$repo_root/artifacts/comparison_prompts.json" || fail "the teacher stage failed; whole chunks stay in $workspace/teacher/answers, rerun to continue"
  log "teacher answers written to $workspace/teacher"
}

# distill: pack the kept teacher answers, then one pass of SFT over them from the SFT weights
stage_distill() {
  [[ -e $workspace/stages/teacher.done ]] || fail "the distill stage needs the teacher's answers (stages/teacher.done is missing)"
  [[ -e $runs/sft/final/model.safetensors ]] || fail "the distill stage starts from the SFT weights, and $runs/sft/final/model.safetensors is missing"
  if [[ ! -e $data/distill.prepared ]]; then
    uv run python -m packedlm.prepare distill --answers "$workspace/teacher/answers" --out "$data/distill" || fail "prepare distill failed"
    : >"$data/distill.prepared"
  fi
  supervise distill "$runs/distill"
  log "stage distill finished"
}

# compare: the distilled model gets the same chat evaluation as the others, then the old, SFT and distilled models
# are each traced token by token on the comparison prompts and score the teacher's greedy answers, for the
# dashboard's side-by-side view. An output already on the volume is not computed again.
stage_compare() {
  local old=$workspace/old-v1 teacher=$workspace/teacher/comparison.json name weights out
  [[ -e $workspace/stages/distill.done ]] || fail "the compare stage comes after distill (stages/distill.done is missing)"
  [[ -e $teacher ]] || fail "the compare stage needs the teacher's answers to the comparison prompts ($teacher is missing)"
  [[ -e $old/model.safetensors ]] || fail "the compare stage reuses the old weights the evaluate stage downloaded ($old is missing)"
  verify_old_weights "$old"
  mkdir -p "$workspace/eval"
  out=$workspace/eval/chat-distill.json
  [[ -e $out ]] || chat_evaluation "$runs/distill/final" "$out" || fail "evaluate chat (distill) failed"
  for name in old sft distill; do
    if [[ $name == old ]]; then weights=$old; else weights=$runs/$name/final; fi
    out=$workspace/eval/compare-$name.json
    [[ -e $out ]] && continue
    uv run python -m packedlm.compare --weights "$weights" --name "$name" --prompts artifacts/comparison_prompts.json --teacher "$teacher" --out "$out" || fail "compare $name failed"
  done
}

main() {
  mkdir -p "$logs" "$data" "$runs" "$workspace/stages"
  exec > >(tee -a "$logs/$stage-$started_s.log") 2>&1
  rm -f "$workspace/stop.requested"
  [[ $deadline_epoch =~ ^[0-9]+$ ]] || fail "PACKEDLM_DEADLINE_EPOCH must be epoch seconds, got '$deadline_epoch'"
  log "starting from commit ${PACKEDLM_COMMIT:-unknown}, $((deadline_epoch - started_s)) s until the pod's stop time"
  if [[ $stage != smoke && -e $workspace/stages/$stage.done ]]; then
    log "stage $stage already finished on this volume; nothing to do"
    exit 0
  fi
  if [[ $stage != prepare && ! -e $workspace/stages/prepare.done ]]; then
    fail "no prepared data on this volume (stages/prepare.done is missing); run 'launch.sh prepare' first"
  fi
  check_download_speed
  if [[ $stage == teacher ]]; then install_project "$repo_root/teacher" "$TEACHER_VENV"; else install_project; fi
  case $stage in
    prepare) stage_prepare ;;
    smoke)
      check_gpu_environment
      stage_smoke
      ;;
    pretrain | sft)
      check_gpu_environment
      stage_train "$stage"
      ;;
    evaluate)
      check_gpu_environment
      stage_evaluate
      ;;
    teacher) stage_teacher ;;
    distill)
      check_gpu_environment
      stage_distill
      ;;
    compare)
      check_gpu_environment
      stage_compare
      ;;
    *) fail "unknown stage $stage" ;;
  esac
  log "done"
  # The pod is not deleted here: it exits 0 and RunPod keeps it stopped, so launch.sh can see the clean exit,
  # record the stage as finished and delete the pod. A pod that deleted itself could only be recorded as gone.
  if [[ $stage != smoke ]]; then : >"$workspace/stages/$stage.done"; fi
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main "$@"
fi
