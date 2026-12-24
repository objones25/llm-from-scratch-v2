#!/usr/bin/env bats
# Tests for scripts/pod_entry.sh, the supervisor that runs inside the pod, against tests/fake_uv (a fake trainer)
# and tests/fake_curl. Run under bash 3.2:  /bin/bash "$(command -v bats)" tests/pod_entry.bats

bats_require_minimum_version 1.5.0

setup() {
  TESTS=$BATS_TEST_DIRNAME
  PROJECT=$(cd "$TESTS/.." && pwd)
  FAKE_STATE="$BATS_TEST_TMPDIR/state"
  WORKSPACE="$BATS_TEST_TMPDIR/workspace"
  mkdir -p "$FAKE_STATE" "$BATS_TEST_TMPDIR/bin" "$WORKSPACE"
  ln -s "$TESTS/fake_curl" "$BATS_TEST_TMPDIR/bin/curl"
  ln -s "$TESTS/fake_uv" "$BATS_TEST_TMPDIR/bin/uv"
  ln -s "$TESTS/fake_sha256sum" "$BATS_TEST_TMPDIR/bin/sha256sum"
  ln -s "$TESTS/fake_pkill" "$BATS_TEST_TMPDIR/bin/pkill"
  printf '#!/bin/sh\nexit 0\n' >"$BATS_TEST_TMPDIR/bin/python"
  chmod +x "$BATS_TEST_TMPDIR/bin/python"
  export PATH="$BATS_TEST_TMPDIR/bin:$PATH"
  export FAKE_STATE FAKE_SRC="$PROJECT/src"
  export PACKEDLM_PYTHON="$PROJECT/.venv/bin/python"
  export PACKEDLM_WORKSPACE="$WORKSPACE"
  export PACKEDLM_POLL_SECONDS=0.1
  PACKEDLM_DEADLINE_EPOCH=$(($(date +%s) + 3600))
  export PACKEDLM_DEADLINE_EPOCH
  export PACKEDLM_SMOKE_RESULT_WAIT_S=0 PACKEDLM_SYNC_RETRY_S=0
  export RUNPOD_POD_ID=pod-x RUNPOD_API_KEY=podkey-sentinel-9
  cd "$BATS_TEST_TMPDIR"
}

pod_entry() { # pod_entry STAGE; later stages find prepared data unless NO_PREPARED_DATA is set
  if [[ $1 != prepare && -z ${NO_PREPARED_DATA-} ]]; then mkdir -p "$WORKSPACE/stages" && : >"$WORKSPACE/stages/prepare.done"; fi
  PACKEDLM_STAGE=$1 run /bin/bash "$PROJECT/scripts/pod_entry.sh"
}

train_runs() { wc -l <"$FAKE_STATE/train_calls.log" | tr -d ' '; }
calls() { cat "$FAKE_STATE/calls.log" 2>/dev/null || true; }

@test "smoke kills training with SIGKILL at step 120, resumes, and records throughput" {
  FAKE_HANG_AT=120 pod_entry smoke
  [ "$status" -eq 0 ]
  [[ $output == *"killed training with SIGKILL after step 120"* ]]
  [ "$(train_runs)" -eq 2 ]
  [[ $(head -n 1 "$FAKE_STATE/train_calls.log") == *"--stop-after-step 200"* ]]
  [ -e "$WORKSPACE/runs/smoke/attempt1.log.jsonl" ]
  [[ $(cat "$WORKSPACE/runs/smoke/result.json") == *'"throughput_tokens_per_s": 524288.0'* ]]
  [[ $(cat "$WORKSPACE/runs/smoke/result.json") == *'"resume_losses_match": true'* ]]
}

@test "smoke fails and deletes the pod when the resumed losses differ" {
  FAKE_HANG_AT=120 FAKE_DIVERGE=1 pod_entry smoke
  [ "$status" -eq 1 ]
  [[ $output == *"do not match"* ]]
  [ ! -e "$WORKSPACE/runs/smoke/result.json" ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "training that always fails is restarted three times, then the pod is deleted" {
  FAKE_TRAIN_FAIL=1 pod_entry pretrain
  [ "$status" -eq 1 ]
  [ "$(train_runs)" -eq 4 ]
  [[ $output == *"restart 3 of 3"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "a finished stage exits 0 and leaves its pod for launch.sh to record, and a rerun does not train again" {
  pod_entry pretrain
  [ "$status" -eq 0 ]
  [ "$(train_runs)" -eq 1 ]
  [[ $(calls) != *"DELETE /v2/pods/pod-x"* ]]
  [ -e "$WORKSPACE/runs/pretrain/DONE.json" ]
  [ -e "$WORKSPACE/stages/pretrain.done" ]
  : >"$FAKE_STATE/calls.log"
  pod_entry pretrain
  [ "$status" -eq 0 ]
  [ "$(train_runs)" -eq 1 ]
  [[ $output == *"already finished"* ]]
  [[ $(calls) != *"DELETE /v2/pods/pod-x"* ]]
}

@test "a finished prepare stage makes no delete request, so its clean exit reaches launch.sh" {
  pod_entry prepare
  [ "$status" -eq 0 ]
  [ -e "$WORKSPACE/stages/prepare.done" ]
  [[ $(calls) != *"DELETE"* ]]
}

@test "smoke leaves its pod for launch.sh to delete after reading the result" {
  FAKE_HANG_AT=120 pod_entry smoke
  [ "$status" -eq 0 ]
  [[ $(calls) != *"DELETE"* ]]
}

@test "pretrain passes the throughput baseline and the price to training" {
  PACKEDLM_THROUGHPUT_BASELINE=30650.0 PACKEDLM_DOLLARS_PER_HOUR=2.19 pod_entry pretrain
  [ "$status" -eq 0 ]
  [[ $(cat "$FAKE_STATE/train_calls.log") == *"--throughput-baseline 30650.0 --dollars-per-hour 2.19"* ]] ||
    [[ $(cat "$FAKE_STATE/train_calls.log") == *"--dollars-per-hour 2.19 --throughput-baseline 30650.0"* ]]
}

@test "sft starts from the pretrained weights" {
  pod_entry sft
  [ "$status" -eq 0 ]
  [[ $(cat "$FAKE_STATE/train_calls.log") == *"--init $WORKSPACE/runs/pretrain/final"* ]]
}

@test "a requested stop deletes the pod without restarting training, and exits 4 so a failed delete never reads as finished" {
  FAKE_REQUEST_STOP=1 pod_entry pretrain
  [ "$status" -eq 4 ]
  [ "$(train_runs)" -eq 1 ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "a time limit that has already passed fails before training starts" {
  PACKEDLM_DEADLINE_EPOCH=$(($(date +%s) + 100)) pod_entry pretrain
  [ "$status" -eq 1 ]
  [[ $output == *"time limit passed"* ]]
  [ ! -e "$FAKE_STATE/train_calls.log" ]
}

@test "the pod key is sent on standard input and appears in no argument or log" {
  FAKE_TRAIN_FAIL=1 pod_entry pretrain
  ! grep -q "podkey-sentinel-9" "$FAKE_STATE/argv.log"
  ! grep -rq "podkey-sentinel-9" "$WORKSPACE/logs"
  [[ $output != *"podkey-sentinel-9"* ]]
}

@test "logs are kept on the volume" {
  pod_entry pretrain
  [ "$status" -eq 0 ]
  ls "$WORKSPACE"/logs/pretrain-*.log
}

@test "an unknown stage fails" {
  pod_entry bogus
  [ "$status" -eq 1 ]
  [[ $output == *"unknown stage"* ]]
}

@test "evaluate checks the old protocol on the old and new base weights at batch 32 in fp32 and bf16" {
  pod_entry evaluate
  [ "$status" -eq 0 ]
  [[ $(cat "$FAKE_STATE/hf_calls.log") == "hf download objones25/llm-from-scratch-479m-v1 config.json model.safetensors tokenizer.json --revision 1e2c0c569025b34ba7a386dd7aafd6f749644a23 --local-dir $WORKSPACE/old-v1" ]]
  for dtype in fp32 bf16; do
    grep -qF -- "--weights $WORKSPACE/old-v1 --out $WORKSPACE/eval/old-protocol-old-$dtype.json --kind base --validation $WORKSPACE/data/validation --old-protocol --batch-size 32 --dtype $dtype" "$FAKE_STATE/evaluate_calls.log"
    grep -qF -- "--weights $WORKSPACE/runs/pretrain/final --out $WORKSPACE/eval/old-protocol-new-$dtype.json --kind base --validation $WORKSPACE/data/validation --old-protocol --batch-size 32 --dtype $dtype" "$FAKE_STATE/evaluate_calls.log"
  done
  [ "$(grep -c -- '--old-protocol' "$FAKE_STATE/evaluate_calls.log")" -eq 4 ]
  grep -qF -- "--kind chat" "$FAKE_STATE/evaluate_calls.log"
  grep -qF -- "--weights $WORKSPACE/runs/pretrain/final --out $WORKSPACE/eval/base.json --kind base" "$FAKE_STATE/evaluate_calls.log"
}

@test "evaluate does not download the old weights again when they are on the volume" {
  mkdir -p "$WORKSPACE/old-v1"
  : >"$WORKSPACE/old-v1/model.safetensors"
  printf '%s\n' 1e2c0c569025b34ba7a386dd7aafd6f749644a23 >"$WORKSPACE/old-v1/.revision"
  pod_entry evaluate
  [ "$status" -eq 0 ]
  [ ! -e "$FAKE_STATE/hf_calls.log" ]
}

@test "evaluate fails and deletes the pod when the old weights cannot be downloaded" {
  FAKE_HF_FAIL=1 pod_entry evaluate
  [ "$status" -eq 1 ]
  [[ $output == *"could not download the old weights"* ]]
  [ ! -e "$FAKE_STATE/evaluate_calls.log" ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

# ---- fix round 1 ----

@test "the deadline is the absolute epoch minus a margin, not a duration counted from the pod's start" {
  # 700 s from now is more than the margin of 600 s, so training starts; 500 s from now is less, so it does not
  PACKEDLM_DEADLINE_EPOCH=$(($(date +%s) + 700)) pod_entry pretrain
  [ "$status" -eq 0 ]
  [ "$(train_runs)" -eq 1 ]
  rm -rf "$WORKSPACE" "$FAKE_STATE"/*.log
  mkdir -p "$WORKSPACE"
  PACKEDLM_DEADLINE_EPOCH=$(($(date +%s) + 500)) pod_entry pretrain
  [ "$status" -eq 1 ]
  [[ $output == *"time limit passed"* ]]
}

@test "a deadline that is not an epoch number is refused" {
  PACKEDLM_DEADLINE_EPOCH=tomorrow pod_entry pretrain
  [ "$status" -eq 1 ]
  [[ $output == *"PACKEDLM_DEADLINE_EPOCH"* ]]
  [ ! -e "$FAKE_STATE/train_calls.log" ]
}

@test "GPU stages check torch and CUDA against the lock before any work, and train with --require-cuda" {
  local stage
  for stage in pretrain sft; do
    pod_entry "$stage"
    [ "$status" -eq 0 ]
  done
  [ "$(wc -l <"$FAKE_STATE/envcheck_calls.log" | tr -d ' ')" -eq 2 ]
  [[ $(head -n 1 "$FAKE_STATE/envcheck_calls.log") == *"packedlm.envcheck"* ]] || [[ $(head -n 1 "$FAKE_STATE/envcheck_calls.log") == *"--lock"* ]]
  [[ $(cat "$FAKE_STATE/train_calls.log") == *"--require-cuda"* ]]
  [ "$(grep -c -- '--require-cuda' "$FAKE_STATE/train_calls.log")" -eq 2 ]
}

@test "a failed environment check deletes the pod before anything runs" {
  FAKE_ENV_FAIL=1 pod_entry pretrain
  [ "$status" -eq 1 ]
  [[ $output == *"CUDA"* ]]
  [ ! -e "$FAKE_STATE/train_calls.log" ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "the environment check also guards smoke and evaluate, and prepare needs no GPU" {
  FAKE_ENV_FAIL=1 pod_entry smoke
  [ "$status" -eq 1 ]
  FAKE_ENV_FAIL=1 pod_entry evaluate
  [ "$status" -eq 1 ]
  FAKE_ENV_FAIL=1 pod_entry prepare
  [ "$status" -eq 0 ]
}

@test "smoke fails when the restart begins again at step 1, even though the losses repeat" {
  FAKE_HANG_AT=120 FAKE_NO_RESUME=1 pod_entry smoke
  [ "$status" -eq 1 ]
  [[ $output == *"did not continue from the checkpoint"* ]]
  [ ! -e "$WORKSPACE/runs/smoke/result.json" ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "smoke kills only training: the pkill pattern cannot match the pkill command line" {
  FAKE_HANG_AT=120 pod_entry smoke
  [ "$status" -eq 0 ]
  grep -qF -- "-KILL -f [p]ackedlm.train" "$FAKE_STATE/pkill_calls.log"
}

@test "the old weights come from the pinned revision, and only the files evaluation needs" {
  pod_entry evaluate
  [ "$status" -eq 0 ]
  hf=$(cat "$FAKE_STATE/hf_calls.log")
  [[ $hf == *"--revision 1e2c0c569025b34ba7a386dd7aafd6f749644a23"* ]]
  [[ $hf == *"config.json"* && $hf == *"model.safetensors"* && $hf == *"tokenizer.json"* ]]
  [[ $(cat "$WORKSPACE/old-v1/.revision") == 1e2c0c569025b34ba7a386dd7aafd6f749644a23 ]]
}

@test "downloaded old weights with another sha256 are refused" {
  FAKE_SHA256=0000000000000000000000000000000000000000000000000000000000000000 pod_entry evaluate
  [ "$status" -eq 1 ]
  [[ $output == *"sha256"* ]]
  [ ! -e "$FAKE_STATE/evaluate_calls.log" ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "old weights already on the volume are checked for revision and hash too" {
  mkdir -p "$WORKSPACE/old-v1"
  : >"$WORKSPACE/old-v1/model.safetensors"
  printf '%s\n' 1e2c0c569025b34ba7a386dd7aafd6f749644a23 >"$WORKSPACE/old-v1/.revision"
  pod_entry evaluate
  [ "$status" -eq 0 ]
  [ ! -e "$FAKE_STATE/hf_calls.log" ]
  rm -f "$WORKSPACE/stages/evaluate.done"
  printf '%s\n' 0000000000000000000000000000000000000000 >"$WORKSPACE/old-v1/.revision"
  pod_entry evaluate
  [ "$status" -eq 1 ]
  [[ $output == *"revision"* ]]
  printf '%s\n' 1e2c0c569025b34ba7a386dd7aafd6f749644a23 >"$WORKSPACE/old-v1/.revision"
  FAKE_SHA256=1111111111111111111111111111111111111111111111111111111111111111 pod_entry evaluate
  [ "$status" -eq 1 ]
  [[ $output == *"sha256"* ]]
}

# ---- final review fixes ----

@test "smoke times steps 21 to 120 from the log timestamps and takes the evaluation out of that time" {
  FAKE_HANG_AT=120 pod_entry smoke
  [ "$status" -eq 0 ]
  result=$(cat "$WORKSPACE/runs/smoke/result.json")
  # 110 s from the record of step 20 to that of step 120, 10 s of them validation and sampling: 100 steps in 100 s
  [[ $result == *'"throughput_tokens_per_s": 524288.0'* ]]
  [[ $result == *'"eval_seconds_per_event": 10.0'* ]]
}

@test "smoke passes when the resumed losses drift a little after step 101, and records how far" {
  FAKE_HANG_AT=120 FAKE_DRIFT=1 pod_entry smoke
  [ "$status" -eq 0 ]
  result=$(cat "$WORKSPACE/runs/smoke/result.json")
  [[ $result == *'"resume_max_abs_diff_102_120": 0.004'* ]]
  [[ $result == *'"resume_step_101_rel_diff": 0.0'* ]]
}

@test "smoke trains with validation and sampling every 100 steps, and its W&B run is named and tagged smoke" {
  FAKE_HANG_AT=120 pod_entry smoke
  [ "$status" -eq 0 ]
  first=$(head -n 1 "$FAKE_STATE/train_calls.log")
  [[ $first == *"--validate-every 100 --sample-every 100"* ]]
  [[ $first == *"--wandb-name smoke --wandb-tag smoke"* ]]
}

@test "the other stages train with the design's validation interval and the stage's own W&B name" {
  pod_entry pretrain
  [ "$status" -eq 0 ]
  [[ $(cat "$FAKE_STATE/train_calls.log") != *"--validate-every"* ]]
  [[ $(cat "$FAKE_STATE/train_calls.log") != *"--wandb-name"* ]]
}

@test "smoke deletes its checkpoints once the result is written, and keeps its logs and the result" {
  FAKE_HANG_AT=120 pod_entry smoke
  [ "$status" -eq 0 ]
  smoke=$WORKSPACE/runs/smoke
  [ -s "$smoke/result.json" ]
  [ -s "$smoke/train.log.jsonl" ]
  [ -s "$smoke/attempt1.log.jsonl" ]
  [ -z "$(ls "$smoke"/step_*.pt* 2>/dev/null)" ]
  [ ! -e "$smoke/latest.json" ]
  [[ $output == *"deleted the smoke checkpoints"* ]]
}

@test "smoke deletes no checkpoint when its result was not written" {
  FAKE_HANG_AT=120 FAKE_DIVERGE=1 pod_entry smoke
  [ "$status" -eq 1 ]
  [ ! -e "$WORKSPACE/runs/smoke/result.json" ]
  [ -e "$WORKSPACE/runs/smoke/step_100.pt" ]
  [ -e "$WORKSPACE/runs/smoke/latest.json" ]
}

pretrain_checkpoints() { # three checkpoints, the newest named by latest.json with the digest the fake sha256sum gives
  local run=$WORKSPACE/runs/pretrain step
  mkdir -p "$run/final"
  : >"$run/final/model.safetensors"
  for step in 100 200 300; do printf 'weights %s' "$step" >"$run/step_$step.pt"; done
  printf 'partial' >"$run/step_400.pt.tmp"
  printf '{"file": "step_300.pt", "sha256": "b32be3dc6b47d2d294bd0d17b1440f7bbc5424f13b62fa360ee8b904ca4d296e", "step": 300}' >"$run/latest.json"
  printf '{"file": "step_100.pt", "sha256": "ffff", "step": 100}' >"$run/best.json"
}

@test "after DONE.json pretraining keeps final/ and only the newest verified checkpoint" {
  pretrain_checkpoints
  pod_entry pretrain
  [ "$status" -eq 0 ]
  run_dir=$WORKSPACE/runs/pretrain
  [ -e "$run_dir/DONE.json" ]
  [ -e "$run_dir/final/model.safetensors" ]
  [ -e "$run_dir/step_300.pt" ]
  [ -e "$run_dir/latest.json" ]
  [ ! -e "$run_dir/step_100.pt" ]
  [ ! -e "$run_dir/step_200.pt" ]
  [ ! -e "$run_dir/step_400.pt.tmp" ]
  [ ! -e "$run_dir/best.json" ]
  [ -s "$run_dir/train.log.jsonl" ]
}

@test "pretraining prunes nothing when the newest checkpoint does not match its digest" {
  pretrain_checkpoints
  FAKE_SHA256=0000000000000000000000000000000000000000000000000000000000000000 pod_entry pretrain
  [ "$status" -eq 0 ]
  [[ $output == *"keeping every checkpoint"* ]]
  [ -e "$WORKSPACE/runs/pretrain/step_100.pt" ]
  [ -e "$WORKSPACE/runs/pretrain/step_200.pt" ]
  [ -e "$WORKSPACE/runs/pretrain/step_300.pt" ]
}

@test "pretraining prunes nothing when final/ was not exported" {
  pretrain_checkpoints
  rm -rf "$WORKSPACE/runs/pretrain/final"
  pod_entry pretrain
  [ "$status" -eq 0 ]
  [ -e "$WORKSPACE/runs/pretrain/step_100.pt" ]
  [ -e "$WORKSPACE/runs/pretrain/step_200.pt" ]
}

@test "pretraining that did not finish deletes no checkpoint" {
  pretrain_checkpoints
  FAKE_TRAIN_FAIL=1 pod_entry pretrain
  [ "$status" -eq 1 ]
  [ ! -e "$WORKSPACE/runs/pretrain/DONE.json" ]
  [ -e "$WORKSPACE/runs/pretrain/step_100.pt" ]
  [ -e "$WORKSPACE/runs/pretrain/step_200.pt" ]
  [ -e "$WORKSPACE/runs/pretrain/step_300.pt" ]
  [ -e "$WORKSPACE/runs/pretrain/best.json" ]
}

@test "sft keeps all its checkpoints" {
  pretrain_checkpoints
  mkdir -p "$WORKSPACE/runs/sft"
  printf 'x' >"$WORKSPACE/runs/sft/step_100.pt"
  printf 'x' >"$WORKSPACE/runs/sft/step_200.pt"
  pod_entry sft
  [ "$status" -eq 0 ]
  [ -e "$WORKSPACE/runs/sft/step_100.pt" ]
  [ -e "$WORKSPACE/runs/pretrain/step_100.pt" ]
}

@test "training that stops on a non-finite loss (exit 3) is not restarted, and the pod is deleted" {
  FAKE_TRAIN_EXIT=3 pod_entry pretrain
  [ "$status" -eq 1 ]
  [ "$(train_runs)" -eq 1 ]
  [[ $output == *"non-finite"* ]]
  [[ $output != *"restart 1 of 3"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "training that exits with another error status is still restarted" {
  FAKE_TRAIN_EXIT=7 pod_entry pretrain
  [ "$status" -eq 1 ]
  [ "$(train_runs)" -eq 4 ]
}

@test "evaluate also scores the old checkpoint as a chat model into chat-old.json, with the new chat model's arguments" {
  pod_entry evaluate
  [ "$status" -eq 0 ]
  new=$(grep -F -- "--out $WORKSPACE/eval/chat.json" "$FAKE_STATE/evaluate_calls.log")
  old=$(grep -F -- "--out $WORKSPACE/eval/chat-old.json" "$FAKE_STATE/evaluate_calls.log")
  [ -n "$new" ]
  [ -n "$old" ]
  [[ $old == "--weights $WORKSPACE/old-v1 --out $WORKSPACE/eval/chat-old.json --kind chat --validation $WORKSPACE/data/validation --prompts artifacts/comparison_prompts.json" ]]
  [[ $new == "--weights $WORKSPACE/runs/sft/final --out $WORKSPACE/eval/chat.json --kind chat --validation $WORKSPACE/data/validation --prompts artifacts/comparison_prompts.json" ]]
}

@test "a failure scoring the old chat model deletes the pod" {
  FAKE_EVALUATE_FAIL_OUT=chat-old.json pod_entry evaluate
  [ "$status" -eq 1 ]
  [[ $output == *"evaluate chat (old) failed"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "the environment is installed off the network volume, with a long download timeout" {
  pod_entry prepare
  [ "$status" -eq 0 ]
  read -r venv timeout <"$FAKE_STATE/sync_env.log"
  [[ $venv == UV_PROJECT_ENVIRONMENT=/* ]]
  [[ $venv != "UV_PROJECT_ENVIRONMENT=$WORKSPACE"* ]]
  [ "$timeout" = "UV_HTTP_TIMEOUT=300" ]
}

@test "a failed package install is retried, and the stage goes on once it succeeds" {
  FAKE_SYNC_FAILS=2 pod_entry prepare
  [ "$status" -eq 0 ]
  [ "$(wc -l <"$FAKE_STATE/sync_env.log" | tr -d ' ')" -eq 3 ]
  [ -s "$FAKE_STATE/prepare_calls.log" ]
}

@test "after three failed installs the pod fails with the real reason, not a lock mismatch" {
  FAKE_SYNC_FAILS=3 pod_entry prepare
  [ "$status" -eq 1 ]
  [ "$(wc -l <"$FAKE_STATE/sync_env.log" | tr -d ' ')" -eq 3 ]
  [[ $output == *"could not install the locked packages after 3 attempts"* ]]
  [[ $output != *"does not match"* ]]
  [ ! -e "$FAKE_STATE/prepare_calls.log" ]
}

@test "every stage checks download speed first, on PyPI and Hugging Face" {
  pod_entry prepare
  [ "$status" -eq 0 ]
  [[ $(cat "$FAKE_STATE/urls.log") == *"GET https://files.pythonhosted.org/"*"torch-2.16.0-cp313-cp313-manylinux_2_28_x86_64.whl"* ]]
  [[ $(cat "$FAKE_STATE/urls.log") == *"GET https://huggingface.co/objones25/llm-from-scratch-479m-v1/resolve/"* ]]
  [[ $output == *"download speed: files.pythonhosted.org 50.0 MB/s"* ]]
}

@test "a pod with slow PyPI downloads deletes itself before installing anything" {
  printf '47000' >"$FAKE_STATE/speed_files.pythonhosted.org"
  pod_entry prepare
  [ "$status" -eq 1 ]
  [[ $output == *"files.pythonhosted.org downloads at 0.0 MB/s, below the 10 MB/s minimum"* ]]
  [ ! -e "$FAKE_STATE/sync_env.log" ]
  [[ $(cat "$FAKE_STATE/calls.log") == *"DELETE /v2/pods/pod-x"* ]]
}

@test "a pod with slow Hugging Face downloads deletes itself before installing anything" {
  printf '2000000' >"$FAKE_STATE/speed_huggingface.co"
  pod_entry smoke
  [ "$status" -eq 1 ]
  [[ $output == *"huggingface.co downloads at 2.0 MB/s, below the 10 MB/s minimum"* ]]
  [ ! -e "$FAKE_STATE/sync_env.log" ]
}

@test "a GPU stage fails before installing anything when the volume has no prepared data" {
  NO_PREPARED_DATA=1 pod_entry smoke
  [ "$status" -eq 1 ]
  [[ $output == *"no prepared data on this volume (stages/prepare.done is missing)"* ]]
  [ ! -e "$FAKE_STATE/sync_env.log" ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "teacher installs and runs in its own locked environment, after sft, with src on PYTHONPATH" {
  mkdir -p "$WORKSPACE/stages" && : >"$WORKSPACE/stages/sft.done"
  pod_entry teacher
  [ "$status" -eq 0 ]
  grep -qF -- "sync --locked --project $PROJECT/teacher" "$FAKE_STATE/sync_calls.log"
  grep -qF "UV_PROJECT_ENVIRONMENT=/root/teacher-venv" "$FAKE_STATE/sync_env.log"
  [ "$(sed -n 1p "$FAKE_STATE/teacher_calls.log")" == "PYTHONPATH=$PROJECT/src UV_PROJECT_ENVIRONMENT=/root/teacher-venv check" ]
  [[ $(sed -n 2p "$FAKE_STATE/teacher_calls.log") == *"generate --out $WORKSPACE/teacher --deadline-epoch "*" --comparison-prompts $PROJECT/artifacts/comparison_prompts.json" ]]
  grep -qxF "$PROJECT/teacher" "$FAKE_STATE/run_projects.log"
  [ ! -e "$FAKE_STATE/envcheck_calls.log" ]
  [ -e "$WORKSPACE/stages/teacher.done" ]
}

@test "teacher passes the deadline with the margin already taken off" {
  mkdir -p "$WORKSPACE/stages" && : >"$WORKSPACE/stages/sft.done"
  pod_entry teacher
  [ "$status" -eq 0 ]
  [[ $(sed -n 2p "$FAKE_STATE/teacher_calls.log") == *"--deadline-epoch $((PACKEDLM_DEADLINE_EPOCH - 600)) "* ]]
}

@test "teacher before sft has finished fails and deletes the pod" {
  pod_entry teacher
  [ "$status" -eq 1 ]
  [[ $output == *"comes after sft"* ]]
  [ ! -e "$FAKE_STATE/teacher_calls.log" ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "a teacher environment without CUDA fails before generating" {
  mkdir -p "$WORKSPACE/stages" && : >"$WORKSPACE/stages/sft.done"
  FAKE_TEACHER_FAIL=check pod_entry teacher
  [ "$status" -eq 1 ]
  [ "$(wc -l <"$FAKE_STATE/teacher_calls.log" | tr -d ' ')" -eq 1 ]
  [ ! -e "$WORKSPACE/stages/teacher.done" ]
}

@test "distill packs the teacher answers once, then trains the sft way from the SFT weights under its own W&B name" {
  mkdir -p "$WORKSPACE/stages" "$WORKSPACE/runs/sft/final" && : >"$WORKSPACE/stages/teacher.done" && : >"$WORKSPACE/runs/sft/final/model.safetensors"
  pod_entry distill
  [ "$status" -eq 0 ]
  [ "$(cat "$FAKE_STATE/prepare_calls.log")" == "distill --answers $WORKSPACE/teacher/answers --out $WORKSPACE/data/distill" ]
  local call
  call=$(cat "$FAKE_STATE/train_calls.log")
  [[ $call == "sft --data $WORKSPACE/data/distill --checkpoints $WORKSPACE/runs/distill "* ]]
  [[ $call == *"--init $WORKSPACE/runs/sft/final --wandb-name distill --wandb-tag distill"* ]]
  [[ $call == *"--require-cuda"* ]]
  [ -e "$WORKSPACE/data/distill.prepared" ]
  [ -e "$WORKSPACE/stages/distill.done" ]
}

@test "distill without the teacher's answers or the SFT weights fails before training" {
  pod_entry distill
  [ "$status" -eq 1 ]
  [[ $output == *"stages/teacher.done is missing"* ]]
  mkdir -p "$WORKSPACE/stages" && : >"$WORKSPACE/stages/teacher.done"
  pod_entry distill
  [ "$status" -eq 1 ]
  [[ $output == *"sft/final/model.safetensors is missing"* ]]
  [ ! -e "$FAKE_STATE/train_calls.log" ]
}

compare_ready() {
  mkdir -p "$WORKSPACE/stages" "$WORKSPACE/teacher" "$WORKSPACE/old-v1"
  : >"$WORKSPACE/stages/distill.done"
  : >"$WORKSPACE/teacher/comparison.json"
  : >"$WORKSPACE/old-v1/model.safetensors"
  printf '%s\n' 1e2c0c569025b34ba7a386dd7aafd6f749644a23 >"$WORKSPACE/old-v1/.revision"
}

@test "compare evaluates the distilled model, then traces old, sft and distill against the teacher's answers" {
  compare_ready
  pod_entry compare
  [ "$status" -eq 0 ]
  [ "$(cat "$FAKE_STATE/evaluate_calls.log")" == "--weights $WORKSPACE/runs/distill/final --out $WORKSPACE/eval/chat-distill.json --kind chat --validation $WORKSPACE/data/validation --prompts artifacts/comparison_prompts.json" ]
  local name weights
  for name in old sft distill; do
    if [[ $name == old ]]; then weights=$WORKSPACE/old-v1; else weights=$WORKSPACE/runs/$name/final; fi
    grep -qxF -- "--weights $weights --name $name --prompts artifacts/comparison_prompts.json --teacher $WORKSPACE/teacher/comparison.json --out $WORKSPACE/eval/compare-$name.json" "$FAKE_STATE/compare_calls.log"
  done
  [ "$(wc -l <"$FAKE_STATE/compare_calls.log" | tr -d ' ')" -eq 3 ]
  [ -e "$WORKSPACE/stages/compare.done" ]
}

@test "a rerun of compare skips the outputs already on the volume" {
  compare_ready
  mkdir -p "$WORKSPACE/eval"
  : >"$WORKSPACE/eval/chat-distill.json"
  : >"$WORKSPACE/eval/compare-old.json"
  pod_entry compare
  [ "$status" -eq 0 ]
  [ ! -e "$FAKE_STATE/evaluate_calls.log" ]
  [ "$(cut -d' ' -f4 "$FAKE_STATE/compare_calls.log" | tr '\n' ' ')" == "sft distill " ]
}

@test "compare fails before any work without distill, the teacher's answers or verified old weights" {
  pod_entry compare
  [ "$status" -eq 1 ]
  [[ $output == *"stages/distill.done is missing"* ]]
  compare_ready
  rm "$WORKSPACE/teacher/comparison.json"
  pod_entry compare
  [ "$status" -eq 1 ]
  [[ $output == *"comparison.json is missing"* ]]
  compare_ready
  printf '%s\n' 0000000000000000000000000000000000000000 >"$WORKSPACE/old-v1/.revision"
  pod_entry compare
  [ "$status" -eq 1 ]
  [[ $output == *"revision"* ]]
  [ ! -e "$FAKE_STATE/evaluate_calls.log" ]
  [ ! -e "$FAKE_STATE/compare_calls.log" ]
}

@test "a failed trace fails the compare stage and leaves it unfinished" {
  compare_ready
  FAKE_COMPARE_FAIL=sft pod_entry compare
  [ "$status" -eq 1 ]
  [[ $output == *"compare sft failed"* ]]
  [ ! -e "$WORKSPACE/stages/compare.done" ]
}
