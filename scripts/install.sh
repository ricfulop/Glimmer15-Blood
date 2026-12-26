#!/usr/bin/env bash
set -euo pipefail

# Turnkey installer for ric-fulop/MIT-CBA-Glimmer15-Blood (Apple Silicon Native Blood + Metal)
# Auto-detects 16 GB vs. 32 GB vs. 64-128 GB Macs and installs the optimal profile.

REPO="ric-fulop/MIT-CBA-Glimmer15-Blood"
INSTALL_DIR="${GLIMMER_BLOOD_DIR:-$HOME/models/glimmer15-blood}"
WITH_DFLASH="auto"
VERIFY_CHECKSUMS=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --with-dflash) WITH_DFLASH="yes"; shift ;;
    --no-dflash) WITH_DFLASH="no"; shift ;;
    --skip-checksums) VERIFY_CHECKSUMS=0; shift ;;
    -h|--help)
      echo "Usage: $0 [--dir PATH] [--with-dflash | --no-dflash] [--skip-checksums]"
      exit 0
      ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Error: MIT-CBA-Glimmer15-Blood requires Apple Silicon macOS (arm64)." >&2
  exit 1
fi

MEM_BYTES="$(sysctl -n hw.memsize)"
MEM_GB="$(( MEM_BYTES / 1024 / 1024 / 1024 ))"

if (( MEM_GB <= 24 )); then
  PROFILE="16gb"
  [[ "$WITH_DFLASH" == "auto" ]] && WITH_DFLASH="no"
elif (( MEM_GB <= 48 )); then
  PROFILE="32gb"
  [[ "$WITH_DFLASH" == "auto" ]] && WITH_DFLASH="yes"
else
  PROFILE="128gb"
  [[ "$WITH_DFLASH" == "auto" ]] && WITH_DFLASH="yes"
fi

echo "==> Detected Apple Silicon Mac with ${MEM_GB} GB unified memory (profile: ${PROFILE}, dflash: ${WITH_DFLASH})"
echo "==> Installing into: ${INSTALL_DIR}"
mkdir -p "$INSTALL_DIR"

DL_BIN=""
if command -v hf >/dev/null 2>&1; then
  DL_BIN="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then
  DL_BIN="huggingface-cli"
else
  echo "Error: neither 'hf' nor 'huggingface-cli' found. Install with: pip install -U huggingface_hub" >&2
  exit 1
fi

INCLUDES=(
  "bin/blood_cpp"
  "scripts/*"
  "SHA256SUMS"
  "REPORT.md"
  "gguf/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf"
  "gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
)
if [[ "$WITH_DFLASH" == "yes" ]]; then
  INCLUDES+=("gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
fi

ARGS=("download" "$REPO" "--local-dir" "$INSTALL_DIR")
for pat in "${INCLUDES[@]}"; do
  ARGS+=("--include" "$pat")
done

echo "==> Downloading self-contained bundle from https://huggingface.co/${REPO} ..."
"$DL_BIN" "${ARGS[@]}"

chmod +x "$INSTALL_DIR/bin/blood_cpp" "$INSTALL_DIR/scripts/"*.sh "$INSTALL_DIR/scripts/verify_live.py"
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

echo "==> Running Metal shader selfcheck (all 15 GGML quant types x r1/r8/r16/prefill) ..."
"$INSTALL_DIR/bin/blood_cpp" selfcheck

cat <<EOF

Install complete!

Start the OpenAI-compatible Metal server (${PROFILE} profile auto-detected):
  ${INSTALL_DIR}/scripts/start-server.sh

Verify live (/v1/models, streaming tok/s, ipython tool call, on-demand + cached vision):
  python3 ${INSTALL_DIR}/scripts/verify_live.py

Run the native Blood RLM agent with sandboxed ipython execution:
  ${INSTALL_DIR}/bin/blood_cpp rlm ${INSTALL_DIR}/gguf/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf \\
    --prompt prompt.txt --branches 4

EOF
