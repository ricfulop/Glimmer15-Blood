#!/usr/bin/env bash
set -euo pipefail

# Memory-aware launcher for Glimmer15-Blood (auto-detects 16 GB / 24 GB / 32 GB / 64-128 GB Macs)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${GLIMMER_BLOOD_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
BLOOD_BIN="${GLIMMER_BLOOD_BIN:-$ROOT_DIR/bin/blood_cpp}"
if [[ ! -x "$BLOOD_BIN" && -x "$SCRIPT_DIR/../bin/blood_cpp" ]]; then
  BLOOD_BIN="$SCRIPT_DIR/../bin/blood_cpp"
fi

PROFILE="auto"
HOST="${GLIMMER_HOST:-127.0.0.1}"
PORT="${GLIMMER_PORT:-8000}"
OLLAMA_PORT="${GLIMMER_OLLAMA_PORT:-0}"
MODEL="${GLIMMER_MODEL:-}"
MMPROJ="${GLIMMER_MMPROJ:-$ROOT_DIR/gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
DFLASH="${GLIMMER_DFLASH:-$ROOT_DIR/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
MODEL_NAME="${GLIMMER_MODEL_NAME:-muse-glimmer-1.5-30b-rlm}"
USE_DFLASH="auto"
USE_MMPROJ="auto"
PREFILL_CHUNK="0"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --ollama) OLLAMA_PORT="11434"; shift ;;
    --ollama-port) OLLAMA_PORT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --mmproj) MMPROJ="$2"; USE_MMPROJ="yes"; shift 2 ;;
    --with-mmproj) USE_MMPROJ="yes"; shift ;;
    --no-mmproj) USE_MMPROJ="no"; shift ;;
    --dflash) DFLASH="$2"; USE_DFLASH="yes"; shift 2 ;;
    --with-dflash) USE_DFLASH="yes"; shift ;;
    --no-dflash) USE_DFLASH="no"; shift ;;
    --prefill-chunk) PREFILL_CHUNK="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--profile auto|16gb|24gb|32gb|128gb] [--host 127.0.0.1] [--port 8000] [--ollama | --ollama-port 11434] [--model PATH] [--prefill-chunk N] [--with-dflash | --no-dflash] [--with-mmproj | --no-mmproj] [extra blood_cpp serve args...]"
      exit 0
      ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

MEM_GB="$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))"
if [[ "$PROFILE" == "auto" ]]; then
  if (( MEM_GB <= 18 )); then
    PROFILE="16gb"
  elif (( MEM_GB <= 28 )); then
    PROFILE="24gb"
  elif (( MEM_GB <= 48 )); then
    PROFILE="32gb"
  else
    PROFILE="128gb"
  fi
fi

IQ2_XXS_PATH="$ROOT_DIR/gguf/Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
Q2_K_XL_PATH="$ROOT_DIR/gguf/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf"

case "$PROFILE" in
  16gb)
    MAX_PREFIX=32768
    MAX_TAIL=4096
    MAX_BATCH=1
    LRU_SLOTS=4
    [[ "$PREFILL_CHUNK" == "0" ]] && PREFILL_CHUNK=128
    [[ "$USE_DFLASH" == "auto" ]] && USE_DFLASH="no"
    [[ "$USE_MMPROJ" == "auto" ]] && USE_MMPROJ="no"
    if [[ -z "$MODEL" ]]; then
      if [[ -f "$IQ2_XXS_PATH" ]]; then
        MODEL="$IQ2_XXS_PATH"
      else
        MODEL="$Q2_K_XL_PATH"
        echo "WARNING: 16 GB Edition weights not found at $IQ2_XXS_PATH; falling back to UD-Q2_K_XL (12.44 GB)." >&2
        echo "         On 16 GB Macs, UD-Q2_K_XL exceeds macOS's 10.67 GiB Metal working-set limit and will swap-thrash." >&2
        echo "         Run $SCRIPT_DIR/install-16gb.sh to install UD-IQ2_XXS (10.00 GiB -> ~10.24 GiB total)." >&2
      fi
    fi
    ;;
  24gb)
    MAX_PREFIX=32768
    MAX_TAIL=1024
    MAX_BATCH=4
    LRU_SLOTS=8
    [[ "$USE_DFLASH" == "auto" ]] && USE_DFLASH="yes"
    [[ "$USE_MMPROJ" == "auto" ]] && USE_MMPROJ="yes"
    [[ -z "$MODEL" ]] && MODEL="$Q2_K_XL_PATH"
    ;;
  32gb)
    MAX_PREFIX=65536
    MAX_TAIL=1024
    MAX_BATCH=8
    LRU_SLOTS=8
    [[ "$USE_DFLASH" == "auto" ]] && USE_DFLASH="yes"
    [[ "$USE_MMPROJ" == "auto" ]] && USE_MMPROJ="yes"
    [[ -z "$MODEL" ]] && MODEL="$Q2_K_XL_PATH"
    ;;
  128gb)
    MAX_PREFIX=262144
    MAX_TAIL=2048
    MAX_BATCH=8
    LRU_SLOTS=8
    [[ "$USE_DFLASH" == "auto" ]] && USE_DFLASH="yes"
    [[ "$USE_MMPROJ" == "auto" ]] && USE_MMPROJ="yes"
    [[ -z "$MODEL" ]] && MODEL="$Q2_K_XL_PATH"
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected auto, 16gb, 24gb, 32gb, or 128gb)" >&2
    exit 1
    ;;
esac

CMD=(
  "$BLOOD_BIN" serve "$MODEL"
  --model-name "$MODEL_NAME"
  --host "$HOST"
  --port "$PORT"
  --max-prefix "$MAX_PREFIX"
  --max-tail "$MAX_TAIL"
  --max-batch "$MAX_BATCH"
  --prefix-cache-slots "$LRU_SLOTS"
)

if [[ "$OLLAMA_PORT" != "0" ]]; then
  CMD+=(--ollama-port "$OLLAMA_PORT")
fi
if [[ "$PREFILL_CHUNK" != "0" ]]; then
  CMD+=(--prefill-chunk "$PREFILL_CHUNK")
fi
if [[ "$USE_MMPROJ" == "yes" && -f "$MMPROJ" ]]; then
  CMD+=(--mmproj "$MMPROJ")
fi
if [[ "$USE_DFLASH" == "yes" && -f "$DFLASH" ]]; then
  CMD+=(--dflash "$DFLASH")
fi
if (( ${#EXTRA_ARGS[@]} > 0 )); then
  CMD+=("${EXTRA_ARGS[@]}")
fi

echo "==> Starting Glimmer15-Blood (profile=${PROFILE}, host_ram=${MEM_GB}GB, model=$(basename "$MODEL"), dflash=${USE_DFLASH}, mmproj=${USE_MMPROJ}, max_batch=${MAX_BATCH}, max_prefix=${MAX_PREFIX}, prefill_chunk=${PREFILL_CHUNK}, ollama_port=${OLLAMA_PORT})"
exec "${CMD[@]}"
