#!/usr/bin/env bash
# Downloads a folder of the packedlm-v2 volume, by default the evaluate stage's results (/workspace/eval), through RunPod's
# S3-compatible API, so no pod runs. Needs runpodctl 3.1+ and RUNPOD_S3_ACCESS_KEY and RUNPOD_S3_SECRET_KEY
# in .env (created under S3 API keys in the RunPod console; they are not the RunPod API key).
# Usage: scripts/pull_eval.sh [local-dir [remote-path]]   (defaults .health_report/eval and eval/; a remote path
# ending in / is a folder, anything else one file, e.g. teacher/summary.json)
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
VOLUME_ID=ev8f79znit
DATA_CENTER=US-MO-1
dest=${1:-$ROOT/.health_report/eval}
remote=${2:-eval/}
env_file=${PACKEDLM_ENV_FILE:-$ROOT/.env}

die() { printf 'pull_eval.sh: %s\n' "$*" >&2; exit 1; }

[[ -r $env_file ]] || die "cannot read $env_file"
command -v runpodctl >/dev/null || die "runpodctl not found"

# Parsed as NAME=value lines, never sourced, as scripts/launch.sh does; values are never printed.
access='' secret=''
while IFS= read -r line || [[ -n $line ]]; do
  line=${line%$'\r'}
  value=${line#*=}
  case $value in
    \"*\") value=${value#\"} value=${value%\"} ;;
    \'*\') value=${value#\'} value=${value%\'} ;;
  esac
  case $line in
    RUNPOD_S3_ACCESS_KEY=*) access=$value ;;
    RUNPOD_S3_SECRET_KEY=*) secret=$value ;;
  esac
done <"$env_file"
[[ -n $access ]] || die "RUNPOD_S3_ACCESS_KEY missing from $env_file"
[[ -n $secret ]] || die "RUNPOD_S3_SECRET_KEY missing from $env_file"

mkdir -p "$dest"
# Keys go through the environment, not flags, so they stay out of the process list.
RUNPOD_S3_ACCESS_KEY=$access RUNPOD_S3_SECRET_KEY=$secret \
  runpodctl network-volume download "$VOLUME_ID" "$remote" "$dest/" --data-center-id "$DATA_CENTER"
ls -l "$dest"
