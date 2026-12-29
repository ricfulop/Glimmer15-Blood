#!/usr/bin/env bash
set -euo pipefail

# Turnkey installer for Glimmer15-Blood (Apple Silicon Native Blood + Metal)
# Zero Python / zero Unsloth / zero huggingface_hub required (falls back to resumable curl).
# Auto-detects 16 GB vs. 24 GB vs. 32 GB vs. 64-128 GB Macs and installs the optimal profile.

REPO="ric-fulop/MIT-CBA-Glimmer15-Blood"
UNSLOTH_REPO="unsloth/Muse-Glimmer-1.5-30B-GGUF"
IQ2_XXS_FILE="Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
Q2_K_XL_FILE="Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf"
INSTALL_DIR="${GLIMMER_BLOOD_DIR:-$HOME/models/glimmer15-blood}"
PROFILE="auto"
MODEL_VARIANT="auto"
WITH_DFLASH="auto"
WITH_MMPROJ="auto"
VERIFY_CHECKSUMS=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --model-variant) MODEL_VARIANT="$2"; shift 2 ;;
    --with-dflash) WITH_DFLASH="yes"; shift ;;
    --no-dflash) WITH_DFLASH="no"; shift ;;
    --with-mmproj) WITH_MMPROJ="yes"; shift ;;
    --no-mmproj) WITH_MMPROJ="no"; shift ;;
    --skip-checksums) VERIFY_CHECKSUMS=0; shift ;;
    -h|--help)
      echo "Usage: $0 [--dir PATH] [--profile auto|16gb|24gb|32gb|128gb] [--model-variant auto|iq2_xxs|q2_k_xl] [--with-dflash | --no-dflash] [--with-mmproj | --no-mmproj] [--skip-checksums]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Error: Glimmer15-Blood requires Apple Silicon macOS (arm64)." >&2
  exit 1
fi

MEM_BYTES="$(sysctl -n hw.memsize)"
MEM_GB="$(( MEM_BYTES / 1024 / 1024 / 1024 ))"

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

case "$PROFILE" in
  16gb)
    [[ "$MODEL_VARIANT" == "auto" ]] && MODEL_VARIANT="iq2_xxs"
    [[ "$WITH_DFLASH" == "auto" ]] && WITH_DFLASH="no"
    [[ "$WITH_MMPROJ" == "auto" ]] && WITH_MMPROJ="no"
    ;;
  24gb|32gb|128gb)
    [[ "$MODEL_VARIANT" == "auto" ]] && MODEL_VARIANT="q2_k_xl"
    [[ "$WITH_DFLASH" == "auto" ]] && WITH_DFLASH="yes"
    [[ "$WITH_MMPROJ" == "auto" ]] && WITH_MMPROJ="yes"
    ;;
  *)
    echo "Unknown profile: $PROFILE (expected auto, 16gb, 24gb, 32gb, or 128gb)" >&2
    exit 1
    ;;
esac

echo "==> Detected Apple Silicon Mac with ${MEM_GB} GB unified memory (profile: ${PROFILE}, model: ${MODEL_VARIANT}, dflash: ${WITH_DFLASH}, mmproj: ${WITH_MMPROJ})"
echo "==> Installing into: ${INSTALL_DIR}"
mkdir -p "$INSTALL_DIR/bin" "$INSTALL_DIR/scripts" "$INSTALL_DIR/gguf"

DL_BIN=""
if command -v hf >/dev/null 2>&1; then
  DL_BIN="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then
  DL_BIN="huggingface-cli"
fi

curl_hf_file() {
  local repo="$1"
  local remote_path="$2"
  local dest="$3"
  local url="https://huggingface.co/${repo}/resolve/main/${remote_path}?download=true"
  mkdir -p "$(dirname "$dest")"
  echo "  downloading ${remote_path} ..."
  curl -fL --retry 3 --retry-delay 2 -C - --progress-bar -o "${dest}.part" "$url"
  mv -f "${dest}.part" "$dest"
}

rm -f "$INSTALL_DIR/bin/blood_cpp"

if [[ -n "$DL_BIN" ]]; then
  INCLUDES=(
    "bin/blood_cpp"
    "scripts/*"
    "SHA256SUMS"
    "REPORT.md"
  )
  [[ "$MODEL_VARIANT" == "q2_k_xl" ]] && INCLUDES+=("gguf/${Q2_K_XL_FILE}")
  [[ "$WITH_MMPROJ" == "yes" ]] && INCLUDES+=("gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
  [[ "$WITH_DFLASH" == "yes" ]] && INCLUDES+=("gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

  ARGS=("download" "$REPO" "--local-dir" "$INSTALL_DIR")
  for pat in "${INCLUDES[@]}"; do
    ARGS+=("--include" "$pat")
  done

  echo "==> Downloading self-contained bundle via ${DL_BIN} from https://huggingface.co/${REPO} ..."
  "$DL_BIN" "${ARGS[@]}"

  if [[ "$MODEL_VARIANT" == "iq2_xxs" ]]; then
    echo "==> Downloading ${IQ2_XXS_FILE} (10.00 GiB, 16 GB Edition) from https://huggingface.co/${UNSLOTH_REPO} ..."
    "$DL_BIN" download "$UNSLOTH_REPO" \
      --local-dir "$INSTALL_DIR/gguf" \
      --include "$IQ2_XXS_FILE"
  fi
else
  echo "==> Downloading self-contained bundle via curl (zero-Python mode) ..."
  for f in \
    "bin/blood_cpp" \
    "SHA256SUMS" \
    "REPORT.md" \
    "scripts/glimmer15-blood" \
    "scripts/install.sh" \
    "scripts/install-16gb.sh" \
    "scripts/start-server.sh" \
    "scripts/start-server-16gb.sh" \
    "scripts/verify_live.py"; do
    curl_hf_file "$REPO" "$f" "$INSTALL_DIR/$f"
  done
  if [[ "$MODEL_VARIANT" == "iq2_xxs" ]]; then
    [[ -f "$INSTALL_DIR/gguf/${IQ2_XXS_FILE}" ]] || curl_hf_file "$UNSLOTH_REPO" "$IQ2_XXS_FILE" "$INSTALL_DIR/gguf/${IQ2_XXS_FILE}"
  else
    [[ -f "$INSTALL_DIR/gguf/${Q2_K_XL_FILE}" ]] || curl_hf_file "$REPO" "gguf/${Q2_K_XL_FILE}" "$INSTALL_DIR/gguf/${Q2_K_XL_FILE}"
  fi
  if [[ "$WITH_MMPROJ" == "yes" && ! -f "$INSTALL_DIR/gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" ]]; then
    curl_hf_file "$REPO" "gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" "$INSTALL_DIR/gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
  fi
  if [[ "$WITH_DFLASH" == "yes" && ! -f "$INSTALL_DIR/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ]]; then
    curl_hf_file "$REPO" "gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" "$INSTALL_DIR/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  fi
fi

if [[ "$MODEL_VARIANT" == "iq2_xxs" ]]; then
  INSTALLED_MODEL="$INSTALL_DIR/gguf/${IQ2_XXS_FILE}"
else
  INSTALLED_MODEL="$INSTALL_DIR/gguf/${Q2_K_XL_FILE}"
fi

chmod +x "$INSTALL_DIR/bin/blood_cpp" "$INSTALL_DIR/scripts/"*.sh "$INSTALL_DIR/scripts/verify_live.py"
[[ -f "$INSTALL_DIR/scripts/glimmer15-blood" ]] && chmod +x "$INSTALL_DIR/scripts/glimmer15-blood"
xattr -d com.apple.quarantine "$INSTALL_DIR/bin/blood_cpp" 2>/dev/null || true

if (( VERIFY_CHECKSUMS == 1 )) && [[ -f "$INSTALL_DIR/SHA256SUMS" ]]; then
  echo "==> Verifying SHA-256 checksums for installed files ..."
  (
    cd "$INSTALL_DIR"
    while read -r expected file; do
      [[ -z "${file:-}" ]] && continue
      if [[ -f "$file" ]]; then
        actual="$(shasum -a 256 "$file" | awk '{print $1}')"
        if [[ "$actual" != "$expected" ]]; then
          echo "CHECKSUM MISMATCH for $file: expected $expected, got $actual" >&2
          exit 1
        fi
        echo "  ok: $file"
      fi
    done < SHA256SUMS
  )
fi

echo "==> Running Metal shader selfcheck (all 17 GGML quant types x r1/r8/r16/prefill + embed) ..."
"$INSTALL_DIR/bin/blood_cpp" selfcheck

START_CMD="${INSTALL_DIR}/scripts/start-server.sh"
if [[ "$PROFILE" == "16gb" ]]; then
  START_CMD="${INSTALL_DIR}/scripts/start-server-16gb.sh"
fi

cat <<EOF

Install complete!

Start the OpenAI + Ollama-compatible Metal server (${PROFILE} profile auto-detected):
  ${START_CMD}

Auto-configure OpenCode:
  ${INSTALL_DIR}/scripts/glimmer15-blood setup-opencode

Run the native Blood RLM agent with sandboxed ipython execution:
  ${INSTALL_DIR}/bin/blood_cpp rlm ${INSTALLED_MODEL} \\
    --prompt prompt.txt --branches 4

EOF
