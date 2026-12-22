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
  printf '#!/bin/sh\nexit 0\n' >"$BATS_TEST_TMPDIR/bin/python"
  chmod +x "$BATS_TEST_TMPDIR/bin/python"
  export PATH="$BATS_TEST_TMPDIR/bin:$PATH"
  export FAKE_STATE FAKE_SRC="$PROJECT/src"
  export PACKEDLM_PYTHON="$PROJECT/.venv/bin/python"
  export PACKEDLM_WORKSPACE="$WORKSPACE"
  export PACKEDLM_POLL_SECONDS=0.1
  export PACKEDLM_SECONDS_ALLOWED=3600
  export PACKEDLM_SMOKE_RESULT_WAIT_S=0
  export RUNPOD_POD_ID=pod-x RUNPOD_API_KEY=podkey-sentinel-9
  cd "$BATS_TEST_TMPDIR"
}

pod_entry() { # pod_entry STAGE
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
  [[ $(cat "$WORKSPACE/runs/smoke/result.json") == *'"throughput_tokens_per_s": 30000.0'* ]]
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

@test "a finished stage exits 0 without deleting the pod, and a rerun does not train again" {
  pod_entry pretrain
  [ "$status" -eq 0 ]
  [ "$(train_runs)" -eq 1 ]
  [[ $(calls) != *"DELETE"* ]]
  [ -e "$WORKSPACE/runs/pretrain/DONE.json" ]
  pod_entry pretrain
  [ "$status" -eq 0 ]
  [ "$(train_runs)" -eq 1 ]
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

@test "a requested stop deletes the pod without restarting training" {
  FAKE_REQUEST_STOP=1 pod_entry pretrain
  [ "$status" -eq 0 ]
  [ "$(train_runs)" -eq 1 ]
  [[ $(calls) == *"DELETE /v2/pods/pod-x"* ]]
}

@test "a time limit that has already passed fails before training starts" {
  PACKEDLM_SECONDS_ALLOWED=100 pod_entry pretrain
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
  [[ $(cat "$FAKE_STATE/hf_calls.log") == *"hf download objones25/llm-from-scratch-479m-v1 --local-dir $WORKSPACE/old-v1"* ]]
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
