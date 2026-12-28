#!/usr/bin/env bash
set -euo pipefail

# Dedicated 16 GB Apple Silicon Mac Edition installer for Glimmer15-Blood.
#
# Why a separate 16 GB Edition?
#   macOS caps Metal GPU working-set memory on 16 GB Macs at ~10.67 GiB (2/3 of RAM).
#   The standard 12.44 GB UD-Q2_K_XL weights exceed that budget and cause Metal
#   pager/swap thrashing during decode and prefill.
#
#   The 16 GB Edition pairs:
#     1. Unsloth's Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf (10.00 GiB, native IQ2_XXS + Q3_K Metal kernels)
#     2. Engine memory diet (--prefill-chunk 128, 24 MB M5 NAX scratch, 4K paged Global INT4 KV)
#   Total GPU allocation at boot: ~10.24 GiB (M1-M4) / ~10.26 GiB (M5) — >400 MiB
#   BELOW macOS's 10.67 GiB Metal working-set limit with zero swap thrashing!

REPO="ric-fulop/MIT-CBA-Glimmer15-Blood"
UNSLOTH_REPO="unsloth/Muse-Glimmer-1.5-30B-GGUF"
IQ2_XXS_FILE="Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
INSTALL_DIR="${GLIMMER_BLOOD_DIR:-$HOME/models/glimmer15-blood}"
WITH_MMPROJ="no"
WITH_DFLASH="no"
VERIFY_CHECKSUMS=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dir) INSTALL_DIR="$2"; shift 2 ;;
    --with-mmproj) WITH_MMPROJ="yes"; shift ;;
    --no-mmproj) WITH_MMPROJ="no"; shift ;;
    --with-dflash) WITH_DFLASH="yes"; shift ;;
    --no-dflash) WITH_DFLASH="no"; shift ;;
    --skip-checksums) VERIFY_CHECKSUMS=0; shift ;;
    -h|--help)
      cat <<EOF
Usage: $0 [--dir PATH] [--with-mmproj] [--with-dflash] [--skip-checksums]

Installs Glimmer15-Blood 16 GB Edition (~10.24 GiB steady-state GPU footprint):
  - Native Blood + Metal binary & scripts from https://huggingface.co/${REPO}
  - ${IQ2_XXS_FILE} (10.00 GiB) from https://huggingface.co/${UNSLOTH_REPO}

Options:
  --dir PATH        Install directory (default: \$HOME/models/glimmer15-blood)
  --with-mmproj     Also download on-demand ViT-G/14 vision projector (+1.66 GB disk, 0 B idle VRAM)
  --with-dflash     Also download DFlash-2 drafter (+1.88 GB; only if raising iogpu.wired_limit_mb)
  --skip-checksums  Skip SHA-256 verification after download
EOF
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

echo "==> Glimmer15-Blood 16 GB Edition Installer (detected ${MEM_GB} GB unified memory)"
echo "==> Target footprint: ~10.24 GiB GPU alloc (< 10.67 GiB macOS Metal working-set limit)"
echo "==> Installing into: ${INSTALL_DIR}"
mkdir -p "$INSTALL_DIR/gguf"

DL_BIN=""
if command -v hf >/dev/null 2>&1; then
  DL_BIN="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then
  DL_BIN="huggingface-cli"
else
  echo "Error: neither 'hf' nor 'huggingface-cli' found. Install with: pip install -U huggingface_hub" >&2
  exit 1
fi

# 1. Download binary, scripts, checksums, and optional extras from Glimmer15-Blood repo
CORE_INCLUDES=(
  "bin/blood_cpp"
  "scripts/*"
  "SHA256SUMS"
  "REPORT.md"
)
if [[ "$WITH_MMPROJ" == "yes" ]]; then
  CORE_INCLUDES+=("gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
fi
if [[ "$WITH_DFLASH" == "yes" ]]; then
  CORE_INCLUDES+=("gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
fi

CORE_ARGS=("download" "$REPO" "--local-dir" "$INSTALL_DIR")
for pat in "${CORE_INCLUDES[@]}"; do
  CORE_ARGS+=("--include" "$pat")
done

echo "==> Downloading Blood + Metal engine & scripts from https://huggingface.co/${REPO} ..."
"$DL_BIN" "${CORE_ARGS[@]}"

# 2. Download Unsloth's 10.00 GiB UD-IQ2_XXS weights directly into $INSTALL_DIR/gguf/
echo "==> Downloading ${IQ2_XXS_FILE} (10.00 GiB) from https://huggingface.co/${UNSLOTH_REPO} ..."
"$DL_BIN" download "$UNSLOTH_REPO" \
  --local-dir "$INSTALL_DIR/gguf" \
  --include "$IQ2_XXS_FILE"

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

echo "==> Running Metal shader selfcheck (all 17 GGML quant types incl. IQ2_XXS/IQ2_XS + Q3_K/Q2_K embed) ..."
"$INSTALL_DIR/bin/blood_cpp" selfcheck

OLD_Q2_PATH="$INSTALL_DIR/gguf/Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf"
OLD_Q2_TIP=""
if [[ -f "$OLD_Q2_PATH" ]]; then
  OLD_Q2_TIP="
Note: Found larger UD-Q2_K_XL weights from a previous install. To reclaim 12.4 GB of disk space:
  rm \"$OLD_Q2_PATH\"
"
fi

cat <<EOF

16 GB Edition install complete!
${OLD_Q2_TIP}
Start the 16 GB Edition Metal server (~10.24 GiB GPU alloc, prefill_chunk=128, 32K paged KV):
  ${INSTALL_DIR}/scripts/start-server-16gb.sh

Connect OpenCode / OpenAI clients:
  Base URL: http://127.0.0.1:8000/v1
  Model:    muse-glimmer-1.5-30b-rlm

Quick live check:
  curl -s http://127.0.0.1:8000/v1/models

EOF
