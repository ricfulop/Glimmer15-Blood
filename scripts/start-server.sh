#!/usr/bin/env bash
set -euo pipefail

# Memory-aware launcher for MIT-CBA-Glimmer15-Blood (auto-detects 16 GB / 32 GB / 64-128 GB Macs)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PROFILE="auto"
HOST="${GLIMMER_HOST:-127.0.0.1}"
PORT="${GLIMMER_PORT:-8000}"
MODEL="${GLIMMER_MODEL:-$ROOT_DIR/gguf/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf}"
MMPROJ="${GLIMMER_MMPROJ:-$ROOT_DIR/gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
DFLASH="${GLIMMER_DFLASH:-$ROOT_DIR/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
MODEL_NAME="${GLIMMER_MODEL_NAME:-muse-glimmer-1.5-30b-rlm}"
USE_DFLASH="auto"
USE_MMPROJ="yes"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --mmproj) MMPROJ="$2"; shift 2 ;;
    --dflash) DFLASH="$2"; USE_DFLASH="yes"; shift 2 ;;
    --no-dflash) USE_DFLASH="no"; shift ;;
    --no-mmproj) USE_MMPROJ="no"; shift ;;
    -h|--help)
      echo "Usage: $0 [--profile auto|16gb|32gb|128gb] [--host 127.0.0.1] [--port 8000] [--model PATH] [--no-dflash] [--no-mmproj] [extra blood_cpp serve args...]"
      exit 0
      ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

MEM_GB="$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))"
if [[ "$PROFILE" == "auto" ]]; then
  if (( MEM_GB <= 24 )); then
    PROFILE="16gb"
  elif (( MEM_GB <= 48 )); then
    PROFILE="32gb"
  else
    PROFILE="128gb"
  fi
fi

case "$PROFILE" in
  16gb)
    MAX_PREFIX=65536
    MAX_TAIL=1024
    MAX_BATCH=1
    LRU_SLOTS=8
    [[ "$USE_DFLASH" == "auto" ]] && USE_DFLASH="no"
    ;;
  32gb)
    MAX_PREFIX=65536
    MAX_TAIL=1024
    MAX_BATCH=8
    LRU_SLOTS=8
    [[ "$USE_DFLASH" == "auto" ]] && USE_DFLASH="yes"
    ;;
  128gb)
    MAX_PREFIX=262144
    MAX_TAIL=2048
    MAX_BATCH=8
    LRU_SLOTS=8
    [[ "$USE_DFLASH" == "auto" ]] && USE_DFLASH="yes"
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected auto, 16gb, 32gb, or 128gb)" >&2
    exit 1
    ;;
esac

CMD=(
  "$ROOT_DIR/bin/blood_cpp" serve "$MODEL"
  --model-name "$MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --max-prefix "$MAX_PREFIX"
  --max-tail "$MAX_TAIL"
  --max-batch "$MAX_BATCH"
  --prefix-cache-slots "$LRU_SLOTS"
)

if [[ "$USE_MMPROJ" == "yes" && -f "$MMPROJ" ]]; then
  CMD+=(--mmproj "$MMPROJ")
fi
if [[ "$USE_DFLASH" == "yes" && -f "$DFLASH" ]]; then
  CMD+=(--dflash "$DFLASH" --dflash-draft 7)
fi
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "==> Starting MIT-CBA-Glimmer15-Blood (profile=${PROFILE}, host_ram=${MEM_GB}GB, dflash=${USE_DFLASH}, max_batch=${MAX_BATCH}, max_prefix=${MAX_PREFIX})"
exec "${CMD[@]}"
