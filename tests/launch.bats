#!/usr/bin/env bats
# Tests for scripts/launch.sh against tests/fake_curl, a stand-in for the RunPod REST API.
# Run under the oldest bash the launcher supports:  /bin/bash "$(command -v bats)" tests/launch.bats
# No network, no real credentials: .env holds made-up values, and every call goes to the fake.

bats_require_minimum_version 1.5.0

setup() {
  TESTS=$BATS_TEST_DIRNAME
  PROJECT=$(cd "$TESTS/.." && pwd)
  ROOT="$BATS_TEST_TMPDIR/repo with space"
  FAKE_STATE="$BATS_TEST_TMPDIR/fake state"
  REMOTE="$BATS_TEST_TMPDIR/remote.git"
  mkdir -p "$ROOT/scripts" "$ROOT/src/packedlm" "$BATS_TEST_TMPDIR/bin" "$FAKE_STATE"
  cp "$PROJECT/scripts/launch.sh" "$PROJECT/scripts/pod_entry.sh" "$ROOT/scripts/"
  cp "$PROJECT/src/packedlm/budget.py" "$PROJECT/src/packedlm/__init__.py" "$ROOT/src/packedlm/"
  printf '.env\n.launches.jsonl\n__pycache__/\n' >"$ROOT/.gitignore"
  ln -s "$TESTS/fake_curl" "$BATS_TEST_TMPDIR/bin/curl"

  printf 'RUNPOD_API_KEY=key-sentinel-1\nWANDB_API_KEY=wandb-sentinel-2\nHF_TOKEN=hf-sentinel-3\n' >"$ROOT/.env"
  printf '{"pods": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  printf '{"networkVolumes": [{"id": "vol-existing", "name": "packedlm-v2", "size": 60, "dataCenter": "US-9", "type": "STANDARD"}], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/volumes.json"
  set_billing 0
  printf '{"id": "pod-new", "name": "packedlm-x", "status": "PROVISIONING", "cost": 1.0}' >"$FAKE_STATE/created_pod.json"
  printf '{"secrets": [{"id": "s1", "name": "WANDB_API_KEY"}, {"id": "s2", "name": "HF_TOKEN"}]}' >"$FAKE_STATE/secrets.json"
  printf '{"stdout": "", "stderr": "", "exitCode": 1, "timedOut": false, "truncated": false, "durationMs": 5}' >"$FAKE_STATE/exec.json"

  git -C "$ROOT" init -q -b main
  git -C "$ROOT" config user.email test@example.invalid
  git -C "$ROOT" config user.name test
  git -C "$ROOT" add -A
  git -C "$ROOT" commit -q -m initial
  git init -q --bare "$REMOTE"
  git -C "$ROOT" remote add origin "$REMOTE"
  git -C "$ROOT" push -q origin main

  export PATH="$BATS_TEST_TMPDIR/bin:$PATH"
  export FAKE_STATE FAKE_LAUNCHES="$ROOT/.launches.jsonl"
  export PACKEDLM_PYTHON="$PROJECT/.venv/bin/python"
  export PACKEDLM_REPO_URL=https://github.com/example/repo.git
  export PACKEDLM_DATA_CENTER=US-1
  export PACKEDLM_POLL_SECONDS=0 PACKEDLM_POLL_LIMIT=3
  LAUNCH="$ROOT/scripts/launch.sh"
  cd "$BATS_TEST_TMPDIR"
}

# set_billing TOTAL: pod billing of TOTAL dollars in one day bucket of the project's first day, nothing for volumes
set_billing() {
  local total=$1
  printf '{"records": [{"startTime": "2026-12-21T00:00:00Z", "endTime": "2026-12-22T00:00:00Z", "podId": "p1", "totalAmount": %s, "gpuAmount": %s, "cpuAmount": 0, "diskAmount": 0, "timeBilledMs": 1, "diskSpaceBilledGb": 10}], "metadata": {"query": {}, "recordCount": 1, "uniquePodCount": 1, "totals": {"totalAmount": %s, "gpuAmount": %s, "cpuAmount": 0, "diskAmount": 0}}}' "$total" "$total" "$total" "$total" >"$FAKE_STATE/billing_pods.json"
  printf '{"records": [], "metadata": {"query": {}, "recordCount": 0, "uniqueNetworkVolumeCount": 0, "totals": {"totalAmount": 0, "standardAmount": 0, "highPerformanceAmount": 0}}}' >"$FAKE_STATE/billing_volumes.json"
}

record_smoke() { # record_smoke [GPU]
  printf '{"event": "smoke", "gpu": "%s", "throughput_tokens_per_s": 30650.0}\n' "${1:-a100}" >>"$ROOT/.launches.jsonl"
}

# Run the launcher with TEXT typed at a terminal (tests/run_in_pty.py supplies the pseudo-terminal).
typed() {
  local text=$1
  shift
  run "$PACKEDLM_PYTHON" "$TESTS/run_in_pty.py" "$text" /bin/bash "$LAUNCH" "$@"
}

calls() { cat "$FAKE_STATE/calls.log" 2>/dev/null || true; }

# The body of the pod-create request, as a file name.
pod_body_file() {
  local n
  n=$(grep -n '^POST /v2/pods$' "$FAKE_STATE/calls.log" | head -n 1 | cut -d: -f1)
  printf '%s/body.%s' "$FAKE_STATE" "$n"
}

body_field() { # body_field PATH, reading the pod-create body
  "$PACKEDLM_PYTHON" -c 'import json, sys
node = json.load(open(sys.argv[1]))
for part in sys.argv[2].split("."):
    node = node[part]
print(node if not isinstance(node, (dict, list)) else json.dumps(node, sort_keys=True))' "$(pod_body_file)" "$1"
}

@test "dry run creates nothing and prints the maximum cost" {
  record_smoke
  run -0 /bin/bash "$LAUNCH" --dry-run pretrain
  [[ $output == *"maximum cost: \$208.05"* ]]
  [[ $output == *"would create"* ]]
  [[ $(calls) != *"POST"* ]]
  [[ $(calls) != *"DELETE"* ]]
}

@test "every created pod has an auto-terminate time" {
  record_smoke
  local stage
  for stage in prepare smoke pretrain sft evaluate teacher distill compare; do
    printf '{"pods": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
    : >"$FAKE_STATE/calls.log"
    printf '{"stdout": "{\\"throughput_tokens_per_s\\": 30650.0, \\"eval_seconds_per_event\\": 12.5}", "stderr": "", "exitCode": 0, "timedOut": false, "truncated": false, "durationMs": 5}' >"$FAKE_STATE/exec.json"
    typed "$stage" "$stage"
    [ "$status" -eq 0 ] || { echo "stage $stage: $output"; false; }
    [[ $(body_field stopAt) == 20* ]]
    [[ $(body_field restarts.policy) == NEVER ]]
  done
}

@test "refuses when billing cannot be read" {
  record_smoke
  printf '/v2/billing/pods' >"$FAKE_STATE/fail_path"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"billing"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "refuses without a terminal to confirm at" {
  record_smoke
  run /bin/bash "$LAUNCH" pretrain </dev/null
  [ "$status" -ne 0 ]
  [[ $output == *"terminal"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "refuses a second pod while one is running" {
  record_smoke
  printf '{"pods": [{"id": "pod-live", "name": "packedlm-sft", "status": "RUNNING"}], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"pod-live"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "finished stage creates no pod" {
  {
    printf '{"event": "launch", "pod_id": "p1", "stage": "pretrain", "started_at": "2026-12-22T12:00:00Z", "deadline_at": "2026-12-26T12:00:00Z", "max_cost_usd": 200.0}\n'
    printf '{"event": "outcome", "pod_id": "p1", "outcome": "finished", "at": "2026-12-24T12:00:00Z"}\n'
  } >"$ROOT/.launches.jsonl"
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  [[ $output == *"already finished"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "an exited pod is recorded as finished and removed" {
  printf '{"event": "launch", "pod_id": "p1", "stage": "sft", "started_at": "2026-12-22T12:00:00Z", "deadline_at": "2026-12-26T12:00:00Z", "max_cost_usd": 20.0}\n' >"$ROOT/.launches.jsonl"
  printf '{"pods": [{"id": "p1", "name": "packedlm-sft", "status": "EXITED", "restarts": {"policy": "NEVER", "lastExitCode": 0}}], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  typed sft sft
  [ "$status" -eq 0 ]
  [[ $output == *"already finished"* ]]
  [[ $(calls) == *"DELETE /v2/pods/p1"* ]]
  grep -q '"outcome": "finished"' "$ROOT/.launches.jsonl"
}

@test "rerun after an interrupted stage uses the same volume and command" {
  record_smoke
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  first_volume=$(body_field mounts)
  first_command=$(body_field cmd)
  first_commit=$(body_field env.PACKEDLM_COMMIT)
  : >"$FAKE_STATE/calls.log"
  printf '{"pods": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  [[ $(calls) == *"POST /v2/pods"* ]]
  [[ $(body_field mounts) == "$first_volume" ]]
  [[ $(body_field cmd) == "$first_command" ]]
  [[ $(body_field env.PACKEDLM_COMMIT) == "$first_commit" ]]
}

@test "the second launch is limited by what the first may still cost" {
  record_smoke
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  printf '{"pods": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  run -0 /bin/bash "$LAUNCH" --dry-run pretrain
  [[ $output == *"maximum cost: \$31.94"* ]]
}

@test "existing volume is reused, not recreated" {
  typed prepare prepare
  [ "$status" -eq 0 ]
  [[ $(calls) != *"POST /v2/network-volumes"* ]]
  [[ $(body_field mounts) == *'"volumeId": "vol-existing"'* ]]
  [[ $(body_field dataCenterIds) == *"US-9"* ]]
}

@test "prepare creates the volume when it is missing, other stages refuse" {
  printf '{"networkVolumes": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/volumes.json"
  record_smoke
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"volume"* ]]
  [[ $(calls) != *"POST /v2/network-volumes"* ]]
  typed prepare prepare
  [ "$status" -eq 0 ]
  [[ $(calls) == *"POST /v2/network-volumes"* ]]
  [[ $(body_field mounts) == *'"volumeId": "vol-new"'* ]]
}

@test "delete-volume needs the volume name typed back" {
  typed wrong-name delete-volume
  [ "$status" -ne 0 ]
  [[ $(calls) != *"DELETE"* ]]
  typed packedlm-v2 delete-volume
  [ "$status" -eq 0 ]
  [[ $(calls) == *"DELETE /v2/network-volumes/vol-existing"* ]]
}

@test "delete-volume refuses while a pod is running" {
  printf '{"pods": [{"id": "pod-live", "name": "packedlm-sft", "status": "RUNNING"}], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  typed packedlm-v2 delete-volume
  [ "$status" -ne 0 ]
  [[ $(calls) != *"DELETE"* ]]
}

@test "works from a folder with a space in its path" {
  record_smoke
  cd "$ROOT/scripts"
  run -0 /bin/bash ./launch.sh --dry-run pretrain
  [[ $output == *"maximum cost"* ]]
  [[ $ROOT == *" "* ]]
}

@test "a command substitution inside .env is treated as text, not run" {
  printf 'RUNPOD_API_KEY=key-sentinel-1\nWANDB_API_KEY=$(touch "%s/pwned")\nHF_TOKEN=`touch "%s/pwned-too"`\n' "$BATS_TEST_TMPDIR" "$BATS_TEST_TMPDIR" >"$ROOT/.env"
  run -0 /bin/bash "$LAUNCH" secrets
  [ ! -e "$BATS_TEST_TMPDIR/pwned" ]
  [ ! -e "$BATS_TEST_TMPDIR/pwned-too" ]
  grep -q 'touch' "$FAKE_STATE"/body.*
}

@test "a missing credential is named in the error" {
  printf 'RUNPOD_API_KEY=key-sentinel-1\nHF_TOKEN=hf-sentinel-3\n' >"$ROOT/.env"
  run /bin/bash "$LAUNCH" secrets
  [ "$status" -ne 0 ]
  [[ $output == *"WANDB_API_KEY"* ]]
  [[ $(calls) != *"POST /v2/account/secrets"* ]]
}

@test "a missing RunPod key is named in the error" {
  printf 'HF_TOKEN=hf-sentinel-3\n' >"$ROOT/.env"
  run /bin/bash "$LAUNCH" status
  [ "$status" -ne 0 ]
  [[ $output == *"RUNPOD_API_KEY"* ]]
}

@test "secrets stores both tokens as RunPod secrets and says when one exists" {
  run -0 /bin/bash "$LAUNCH" secrets
  [[ $(calls) == *"POST /v2/account/secrets"* ]]
  [[ $(grep -c 'POST /v2/account/secrets' "$FAKE_STATE/calls.log") -eq 2 ]]
  : >"$FAKE_STATE/secret_exists"
  run -0 /bin/bash "$LAUNCH" secrets
  [[ $output == *"already exists"* ]]
}

@test "no credential value appears in output, logs, arguments or .launches.jsonl" {
  record_smoke
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  launch_output=$output
  run -0 /bin/bash "$LAUNCH" secrets
  secrets_output=$output
  for sentinel in key-sentinel-1 wandb-sentinel-2 hf-sentinel-3; do
    [[ $launch_output != *"$sentinel"* ]]
    [[ $secrets_output != *"$sentinel"* ]]
    ! grep -q "$sentinel" "$FAKE_STATE/argv.log"
    ! grep -q "$sentinel" "$ROOT/.launches.jsonl"
  done
  ! grep -rq "sentinel" "$ROOT/scripts" "$ROOT/.launches.jsonl"
}

@test "pretrain refuses until a smoke result is recorded" {
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"smoke"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "pretrain passes the smoke throughput and the price to the pod" {
  record_smoke
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  [[ $(body_field env.PACKEDLM_THROUGHPUT_BASELINE) == 30650.0 ]]
  [[ $(body_field env.PACKEDLM_DOLLARS_PER_HOUR) == 2.19 ]]
  [[ $(body_field env.WANDB_API_KEY) == "{{ RUNPOD_SECRET_WANDB_API_KEY }}" ]]
}

@test "the pod is told the exact pushed commit" {
  record_smoke
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  [[ $(body_field env.PACKEDLM_COMMIT) == "$(git -C "$ROOT" rev-parse HEAD)" ]]
}

@test "refuses a commit that is not on a remote branch" {
  record_smoke
  printf 'x\n' >"$ROOT/new.txt"
  git -C "$ROOT" add new.txt
  git -C "$ROOT" commit -q -m unpushed
  run /bin/bash "$LAUNCH" --dry-run pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"pushed"* ]]
}

@test "refuses a tree with uncommitted changes" {
  record_smoke
  printf 'x\n' >>"$ROOT/scripts/launch.sh"
  run /bin/bash "$LAUNCH" --dry-run pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"uncommitted"* ]]
}

@test "refuses when the cap leaves no hours" {
  record_smoke
  set_billing 240
  run /bin/bash "$LAUNCH" --dry-run pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"no hours left"* ]]
}

@test "a pod that costs more per hour than planned is deleted at once" {
  record_smoke
  printf '{"id": "pod-new", "name": "packedlm-pretrain", "status": "PROVISIONING", "cost": 3.5}' >"$FAKE_STATE/created_pod.json"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $(calls) == *"DELETE /v2/pods/pod-new"* ]]
}

@test "a wrong confirmation creates nothing" {
  record_smoke
  typed nope pretrain
  [ "$status" -ne 0 ]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "smoke prints the projection, deletes the pod and succeeds within the limit" {
  printf '{"stdout": "{\\"throughput_tokens_per_s\\": 30650.0, \\"eval_seconds_per_event\\": 12.5, \\"resume_losses_match\\": true}", "stderr": "", "exitCode": 0, "timedOut": false, "truncated": false, "durationMs": 5}' >"$FAKE_STATE/exec.json"
  typed smoke smoke
  [ "$status" -eq 0 ]
  [[ $output == *"smoke throughput: 30,650 tokens/s"* ]]
  [[ $output == *"projected total project cost"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-new"* ]]
  grep -q '"event": "smoke"' "$ROOT/.launches.jsonl"
}

@test "smoke exits non-zero when the project projects above 235 dollars" {
  printf '{"stdout": "{\\"throughput_tokens_per_s\\": 20000.0, \\"eval_seconds_per_event\\": 12.5, \\"resume_losses_match\\": true}", "stderr": "", "exitCode": 0, "timedOut": false, "truncated": false, "durationMs": 5}' >"$FAKE_STATE/exec.json"
  typed smoke smoke
  [ "$status" -ne 0 ]
  [[ $output == *"OVER the limit"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-new"* ]]
}

@test "smoke that never produces a result deletes its pod and fails" {
  typed smoke smoke
  [ "$status" -ne 0 ]
  [[ $output == *"no smoke result"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-new"* ]]
}

@test "stop asks the pod to save a checkpoint and terminates what is left" {
  printf '{"pods": [{"id": "pod-live", "name": "packedlm-pretrain", "status": "RUNNING"}], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  run -0 /bin/bash "$LAUNCH" stop
  [[ $(calls) == *"POST /v2/pods/pod-live/exec"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-live"* ]]
}

@test "stop terminates a prepare pod at once, without asking for a checkpoint" {
  printf '{"pods": [{"id": "pod-prep", "name": "packedlm-prepare", "status": "RUNNING"}], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  run -0 /bin/bash "$LAUNCH" stop
  [[ $(calls) != *"/exec"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-prep"* ]]
  [ "$(grep -c '^GET /v2/pods$' "$FAKE_STATE/calls.log")" -eq 1 ]
}

@test "status prints spend against the cap without creating anything" {
  record_smoke
  set_billing 12.5
  run -0 /bin/bash "$LAUNCH" status
  [[ $output == *"committed: \$12.50"* ]]
  [[ $output == *"cap: \$250.00"* ]]
  [[ $(calls) != *"POST"* ]]
}

@test "an unknown command is a usage error" {
  run -2 --separate-stderr /bin/bash "$LAUNCH" fly
  [[ $stderr == *"unknown command"* ]]
}

@test "help prints usage and exits 0" {
  run -0 /bin/bash "$LAUNCH" --help
  [[ $output == *"Usage:"* ]]
}

# ---- fix round 1: write-ahead launches, real completion, absolute deadline, pod checks ----

no_pods() { printf '{"pods": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"; }

pod_list() { # pod_list JSON_OF_PODS
  printf '{"pods": [%s], "pagination": {"hasNextPage": false, "nextCursor": null}}' "$1"
}

record_launch() { # record_launch POD_ID STAGE
  printf '{"event": "launch", "pod_id": "%s", "stage": "%s", "started_at": "2026-12-22T12:00:00Z", "deadline_at": "2026-12-26T12:00:00Z", "max_cost_usd": 20.0}\n' "$1" "$2" >>"$ROOT/.launches.jsonl"
}

@test "the launch is written down before the pod is requested, and the pod id completes the record" {
  record_smoke
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  [ "$(cat "$FAKE_STATE/intents_at_create")" -eq 1 ]
  grep -q '"event": "intent"' "$ROOT/.launches.jsonl"
  grep -q '"event": "launch".*"intent_id"\|"intent_id".*"event": "launch"' "$ROOT/.launches.jsonl"
  grep -q '"pod_id": "pod-new"' "$ROOT/.launches.jsonl"
}

@test "a create request that times out leaves its intent counting at the maximum cost" {
  record_smoke
  : >"$FAKE_STATE/create_timeout"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  grep -q '"event": "intent"' "$ROOT/.launches.jsonl"
  run -0 /bin/bash "$LAUNCH" status
  [[ $output == *"committed: \$208.05"* ]]
}

@test "a create request that fails finds and deletes the pod it made anyway, and records it" {
  record_smoke
  printf '500' >"$FAKE_STATE/create_error"
  pod_list '{"id": "pod-ghost", "name": "packedlm-pretrain", "status": "RUNNING"}' >"$FAKE_STATE/pods_after_create.json"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $(calls) == *"DELETE /v2/pods/pod-ghost"* ]]
  grep -q '"pod_id": "pod-ghost"' "$ROOT/.launches.jsonl"
  grep -q '"outcome": "gone"' "$ROOT/.launches.jsonl"
}

@test "a created pod whose answer cannot be read is found by listing, deleted and recorded" {
  record_smoke
  printf '{"unexpected": true}' >"$FAKE_STATE/created_pod.json"
  pod_list '{"id": "pod-ghost", "name": "packedlm-pretrain", "status": "RUNNING"}' >"$FAKE_STATE/pods_after_create.json"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $(calls) == *"DELETE /v2/pods/pod-ghost"* ]]
  grep -q '"pod_id": "pod-ghost"' "$ROOT/.launches.jsonl"
}

@test "a refused create with no pod made stops counting" {
  record_smoke
  printf '400' >"$FAKE_STATE/create_error"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  grep -q '"event": "intent_void"' "$ROOT/.launches.jsonl"
  run -0 /bin/bash "$LAUNCH" status
  [[ $output == *"committed: \$0.00"* ]]
}

@test "a refused create prints RunPod's reason" {
  record_smoke
  printf '400' >"$FAKE_STATE/create_error"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *'RunPod answered 400: {"error": "refused"}'* ]]
}

@test "a pod that appears later for an unanswered request is recorded by the next run" {
  record_smoke
  : >"$FAKE_STATE/create_timeout"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  rm -f "$FAKE_STATE/create_timeout"
  pod_list '{"id": "pod-late", "name": "packedlm-pretrain", "status": "RUNNING"}' >"$FAKE_STATE/pods.json"
  run -0 /bin/bash "$LAUNCH" status
  grep -q '"pod_id": "pod-late"' "$ROOT/.launches.jsonl"
  [[ $output == *"running pods: pod-late"* ]]
}

@test "an exited pod with a non-zero exit code is not finished, and is still deleted" {
  record_launch p1 sft
  pod_list '{"id": "p1", "name": "packedlm-sft", "status": "EXITED", "restarts": {"policy": "NEVER", "lastExitCode": 1}}' >"$FAKE_STATE/pods.json"
  run -0 /bin/bash "$LAUNCH" status
  [[ $(calls) == *"DELETE /v2/pods/p1"* ]]
  grep -q '"outcome": "stopped"' "$ROOT/.launches.jsonl"
  ! grep -q '"outcome": "finished"' "$ROOT/.launches.jsonl"
  [[ $output == *"stage sft finished: no"* ]]
}

@test "an exited pod without a recorded exit code is not finished" {
  record_launch p1 sft
  pod_list '{"id": "p1", "name": "packedlm-sft", "status": "EXITED"}' >"$FAKE_STATE/pods.json"
  run -0 /bin/bash "$LAUNCH" status
  [[ $output == *"stage sft finished: no"* ]]
}

@test "a stopped pod whose delete failed is deleted again by the next run, with one outcome recorded" {
  record_launch p1 sft
  pod_list '{"id": "p1", "name": "packedlm-sft", "status": "EXITED", "restarts": {"policy": "NEVER", "lastExitCode": 0}}' >"$FAKE_STATE/pods.json"
  printf '/v2/pods/p1' >"$FAKE_STATE/fail_path"
  run /bin/bash "$LAUNCH" status
  [ "$status" -ne 0 ]
  rm -f "$FAKE_STATE/fail_path"
  : >"$FAKE_STATE/calls.log"
  run -0 /bin/bash "$LAUNCH" status
  [[ $(calls) == *"DELETE /v2/pods/p1"* ]]
  [ "$(grep -c '"event": "outcome"' "$ROOT/.launches.jsonl")" -eq 1 ]
}

@test "the pod gets the absolute stop time as an epoch, the same instant as stopAt" {
  record_smoke
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  expected=$("$PACKEDLM_PYTHON" -c 'import sys
from datetime import datetime
print(int(datetime.fromisoformat(sys.argv[1]).timestamp()))' "$(body_field stopAt)")
  [[ $(body_field env.PACKEDLM_DEADLINE_EPOCH) == "$expected" ]]
  [[ $(body_field env) != *PACKEDLM_SECONDS_ALLOWED* ]]
}

@test "refuses when a RunPod secret is missing, naming it" {
  record_smoke
  printf '{"secrets": [{"id": "s1", "name": "WANDB_API_KEY"}]}' >"$FAKE_STATE/secrets.json"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"HF_TOKEN"* ]]
  [[ $output == *"secrets"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "refuses a repository URL that carries a user name or password" {
  record_smoke
  PACKEDLM_REPO_URL=https://user:pass@github.com/example/repo.git run /bin/bash "$LAUNCH" --dry-run pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"credentials"* ]]
  [[ $output != *"pass@"* ]]
}

@test "refuses while another launch holds the lock, and releases the lock afterwards" {
  record_smoke
  mkdir "$ROOT/.launches.jsonl.lock"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"another launch"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
  rmdir "$ROOT/.launches.jsonl.lock"
  typed pretrain pretrain
  [ "$status" -eq 0 ]
  [ ! -e "$ROOT/.launches.jsonl.lock" ]
}

@test "a pod that started while the confirmation was pending stops the launch" {
  record_smoke
  pod_list '{"id": "pod-sneaky", "name": "packedlm-sft", "status": "RUNNING"}' >"$FAKE_STATE/pods.2.json"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"pod-sneaky"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "a pod price that is not a number is deleted and refused" {
  record_smoke
  printf '{"id": "pod-new", "name": "packedlm-x", "status": "PROVISIONING", "cost": "cheap"}' >"$FAKE_STATE/created_pod.json"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $(calls) == *"DELETE /v2/pods/pod-new"* ]]
}

@test "a missing launch record is an error when billing shows spend" {
  record_smoke
  rm -f "$ROOT/.launches.jsonl"
  set_billing 12.5
  run /bin/bash "$LAUNCH" status
  [ "$status" -ne 0 ]
  [[ $output == *"no launch record"* ]]
}

@test "stop's pkill pattern cannot match its own shell" {
  pod_list '{"id": "pod-live", "name": "packedlm-sft", "status": "RUNNING"}' >"$FAKE_STATE/pods.json"
  PACKEDLM_POLL_SECONDS=0 run -0 /bin/bash "$LAUNCH" stop
  grep -qF '[p]ackedlm.train' "$FAKE_STATE"/body.*
}

# ---- final review fixes ----

smoke_result() { # a good smoke result as the pod's exec answer
  printf '{"stdout": "{\\"throughput_tokens_per_s\\": 30650.0, \\"eval_seconds_per_event\\": 12.5, \\"resume_losses_match\\": true}", "stderr": "", "exitCode": 0, "timedOut": false, "truncated": false, "durationMs": 5}' >"$FAKE_STATE/exec.json"
}

@test "the volume is created with 80 GB" {
  printf '{"networkVolumes": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/volumes.json"
  typed prepare prepare
  [ "$status" -eq 0 ]
  n=$(grep -n '^POST /v2/network-volumes$' "$FAKE_STATE/calls.log" | head -n 1 | cut -d: -f1)
  [[ $(cat "$FAKE_STATE/body.$n") == *'"size": 80'* ]]
}

@test "stop treats a pod that is already gone (404 on the delete) as stopped" {
  printf '{"pods": [{"id": "pod-live", "name": "packedlm-pretrain", "status": "RUNNING"}], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  printf '404' >"$FAKE_STATE/delete_code"
  run -0 /bin/bash "$LAUNCH" stop
  [[ $output == *"already gone"* ]]
}

@test "stop still fails when the delete fails for another reason" {
  printf '{"pods": [{"id": "pod-live", "name": "packedlm-pretrain", "status": "RUNNING"}], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
  printf '500' >"$FAKE_STATE/delete_code"
  run /bin/bash "$LAUNCH" stop
  [ "$status" -ne 0 ]
  [[ $output == *"500"* ]]
}

@test "smoke deletes the pod at once when the exec request is refused, not after the poll limit" {
  local code
  for code in 400 401 403 413 422 500 502; do
    : >"$FAKE_STATE/calls.log"
    rm -f "$FAKE_STATE/exec_calls"
    printf '%s' "$code" >"$FAKE_STATE/exec_code"
    printf '{"pods": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
    : >"$ROOT/.launches.jsonl"
    typed smoke smoke
    [ "$status" -ne 0 ] || { echo "code $code: $output"; false; }
    [[ $output == *"answered $code"* ]]
    [[ $(calls) == *"DELETE /v2/pods/pod-new"* ]]
    [ "$(cat "$FAKE_STATE/exec_calls")" -eq 1 ]
  done
}

@test "smoke keeps polling while the container is starting (409) or exec is busy (503), then reads the result" {
  smoke_result
  printf '409' >"$FAKE_STATE/exec_code.1"
  printf '503' >"$FAKE_STATE/exec_code.2"
  typed smoke smoke
  [ "$status" -eq 0 ]
  [ "$(cat "$FAKE_STATE/exec_calls")" -eq 3 ]
  [[ $output == *"smoke throughput: 30,650 tokens/s"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-new"* ]]
}

@test "smoke deletes the pod when the exec answer is 200 but has no exitCode" {
  printf '{"stdout": "x"}' >"$FAKE_STATE/exec.json"
  typed smoke smoke
  [ "$status" -ne 0 ]
  [[ $output == *"exitCode"* ]]
  [[ $(calls) == *"DELETE /v2/pods/pod-new"* ]]
  [ "$(cat "$FAKE_STATE/exec_calls")" -eq 1 ]
}

@test "smoke finishes even when its pod is already gone by the time it is deleted" {
  smoke_result
  printf '404' >"$FAKE_STATE/delete_code"
  typed smoke smoke
  [ "$status" -eq 0 ]
  [[ $output == *"smoke throughput"* ]]
}

# ---- billing by day, and init ----

@test "billing is requested by the day from midnight of the project's first day" {
  record_smoke
  run -0 /bin/bash "$LAUNCH" status
  grep -q 'GET https://api.runpod.io/v2/billing/pods?startTime=2026-12-21T00:00:00Z&endTime=.*&bucketSize=day' "$FAKE_STATE/urls.log"
  grep -q 'GET https://api.runpod.io/v2/billing/network-volumes?startTime=2026-12-21T00:00:00Z&endTime=.*&bucketSize=day' "$FAKE_STATE/urls.log"
  ! grep -q 'bucketSize=month' "$FAKE_STATE/urls.log"
}

@test "a month bucket in the billing answer is refused, never counted" {
  record_smoke
  printf '{"records": [{"startTime": "2026-12-01T00:00:00Z", "endTime": "2027-01-01T00:00:00Z", "podId": "old", "totalAmount": 63.08, "gpuAmount": 49.11, "cpuAmount": 0, "diskAmount": 13.97, "timeBilledMs": 1, "diskSpaceBilledGb": 50}], "metadata": {"query": {}, "recordCount": 1, "totals": {"totalAmount": 63.08}}}' >"$FAKE_STATE/billing_pods.json"
  run /bin/bash "$LAUNCH" status
  [ "$status" -ne 0 ]
  [[ $output == *"starts before"* ]]
}

@test "day buckets of a few cents are counted" {
  record_smoke
  set_billing 0.03
  run -0 /bin/bash "$LAUNCH" status
  [[ $output == *"committed: \$0.03"* ]]
}

@test "init creates an empty launch record when there is none" {
  rm -f "$ROOT/.launches.jsonl"
  run -0 /bin/bash "$LAUNCH" init
  [ -e "$ROOT/.launches.jsonl" ]
  [ ! -s "$ROOT/.launches.jsonl" ]
  [[ $(calls) == "" ]]
}

@test "init refuses when a launch record exists, and leaves it alone" {
  record_smoke
  before=$(cat "$ROOT/.launches.jsonl")
  run /bin/bash "$LAUNCH" init
  [ "$status" -ne 0 ]
  [[ $output == *"already exists"* ]]
  [[ $(cat "$ROOT/.launches.jsonl") == "$before" ]]
}

@test "with init done, billing of a few cents from before any launch is allowed" {
  rm -f "$ROOT/.launches.jsonl"
  set_billing 0.05
  run /bin/bash "$LAUNCH" status
  [ "$status" -ne 0 ]
  [[ $output == *"no launch record"* ]]
  run -0 /bin/bash "$LAUNCH" init
  run -0 /bin/bash "$LAUNCH" status
  [[ $output == *"committed: \$0.05"* ]]
}

@test "prepare falls back to the next CPU choice when RunPod has no capacity, and voids each refused intent" {
  printf '2\n' >"$FAKE_STATE/create_no_capacity"
  typed prepare prepare
  [ "$status" -eq 0 ]
  [[ $(sed -n 1p "$FAKE_STATE/refused_bodies.log") == *'"cpu": {"id": "cpu5c", "vcpuCount": 16}'* ]]
  [[ $(sed -n 2p "$FAKE_STATE/refused_bodies.log") == *'"cpu": {"id": "cpu5c", "vcpuCount": 8}'* ]]
  [ "$(grep -c '"event": "intent_void"' "$ROOT/.launches.jsonl")" -eq 2 ]
  [ "$(grep -c '"event": "launch"' "$ROOT/.launches.jsonl")" -eq 1 ]
  [[ $output == *"no capacity for cpu5c with 16 vCPUs"* ]]
}

@test "prepare stops when no CPU choice has capacity" {
  printf '99\n' >"$FAKE_STATE/create_no_capacity"
  typed prepare prepare
  [ "$status" -ne 0 ]
  [ "$(wc -l <"$FAKE_STATE/refused_bodies.log" | tr -d ' ')" -eq 6 ]
  [ "$(grep -c '"event": "intent_void"' "$ROOT/.launches.jsonl")" -eq 6 ]
  [[ $output == *"RunPod has no capacity for any CPU choice"* ]]
}

@test "a GPU stage does not fall back when RunPod has no capacity" {
  record_smoke
  printf '99\n' >"$FAKE_STATE/create_no_capacity"
  typed pretrain pretrain
  [ "$status" -ne 0 ]
  [ "$(wc -l <"$FAKE_STATE/refused_bodies.log" | tr -d ' ')" -eq 1 ]
}

@test "PACKEDLM_GPU=h100 asks RunPod for an H100 SXM at its own price" {
  PACKEDLM_GPU=h100 typed smoke smoke
  [[ $output == *"stage: smoke (gpu pod: h100, \$4.39/hour)"* ]]
  [[ $(body_field gpu) == *'"id": "NVIDIA H100 80GB HBM3"'* ]]
}

@test "a GPU stage refuses to run on another GPU than the smoke run measured" {
  record_smoke a100
  PACKEDLM_GPU=h100 typed pretrain pretrain
  [ "$status" -ne 0 ]
  [[ $output == *"the latest smoke result was measured on a100, not h100"* ]]
  [[ $(calls) != *"POST /v2/pods"* ]]
}

@test "an unknown PACKEDLM_GPU is a usage error" {
  PACKEDLM_GPU=v100 run /bin/bash "$LAUNCH" --dry-run smoke
  [ "$status" -eq 2 ]
  [[ $output == *"PACKEDLM_GPU must be a100 or h100, got 'v100'"* ]]
}

@test "the teacher pod may run 2.5 hours, the distill pod 1.5 hours and the compare pod 1 hour" {
  record_smoke
  local stage hours started stops
  for stage in teacher distill compare; do
    printf '{"pods": [], "pagination": {"hasNextPage": false, "nextCursor": null}}' >"$FAKE_STATE/pods.json"
    : >"$FAKE_STATE/calls.log"
    typed "$stage" "$stage"
    [ "$status" -eq 0 ] || { echo "stage $stage: $output"; false; }
    case $stage in
      teacher) hours='at most 2.5000 hours' ;;
      distill) hours='at most 1.5000 hours' ;;
      compare) hours='at most 1.0000 hours' ;;
    esac
    [[ $output == *"$hours"* ]] || { echo "stage $stage: $output"; false; }
  done
}

@test "status lists the teacher, distill and compare stages" {
  run "$LAUNCH" status
  [ "$status" -eq 0 ]
  [[ $output == *"stage teacher finished: no"* ]]
  [[ $output == *"stage distill finished: no"* ]]
  [[ $output == *"stage compare finished: no"* ]]
}
