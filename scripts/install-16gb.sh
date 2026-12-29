#!/usr/bin/env bash
set -euo pipefail

# Dedicated 16 GB Apple Silicon Mac Edition installer for Glimmer15-Blood.
# Zero Python / zero Unsloth / zero huggingface_hub required (falls back to resumable curl).
#
# Total GPU allocation at boot: ~10.24 GiB (M1-M4) / ~10.26 GiB (M5) — >400 MiB
# BELOW macOS's 10.67 GiB Metal working-set limit with zero swap thrashing!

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
  - Zero Python / Unsloth / huggingface_hub required (uses hf CLI if present, else curl)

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

# Remove existing binary before download so macOS AMFI gets a fresh inode.
rm -f "$INSTALL_DIR/bin/blood_cpp"

if [[ -n "$DL_BIN" ]]; then
  CORE_INCLUDES=(
    "bin/blood_cpp"
    "scripts/*"
    "SHA256SUMS"
    "REPORT.md"
  )
  [[ "$WITH_MMPROJ" == "yes" ]] && CORE_INCLUDES+=("gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")
  [[ "$WITH_DFLASH" == "yes" ]] && CORE_INCLUDES+=("gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")

  CORE_ARGS=("download" "$REPO" "--local-dir" "$INSTALL_DIR")
  for pat in "${CORE_INCLUDES[@]}"; do
    CORE_ARGS+=("--include" "$pat")
  done

  echo "==> Downloading Blood + Metal engine & scripts via ${DL_BIN} ..."
  "$DL_BIN" "${CORE_ARGS[@]}"

  echo "==> Downloading ${IQ2_XXS_FILE} (10.00 GiB) from https://huggingface.co/${UNSLOTH_REPO} ..."
  "$DL_BIN" download "$UNSLOTH_REPO" \
    --local-dir "$INSTALL_DIR/gguf" \
    --include "$IQ2_XXS_FILE"
else
  echo "==> Downloading Blood + Metal engine & scripts via curl (zero-Python mode) ..."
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
  if [[ "$WITH_MMPROJ" == "yes" && ! -f "$INSTALL_DIR/gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" ]]; then
    curl_hf_file "$REPO" "gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" "$INSTALL_DIR/gguf/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
  fi
  if [[ "$WITH_DFLASH" == "yes" && ! -f "$INSTALL_DIR/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" ]]; then
    curl_hf_file "$REPO" "gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" "$INSTALL_DIR/gguf/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
  fi
  if [[ ! -f "$INSTALL_DIR/gguf/${IQ2_XXS_FILE}" ]]; then
    echo "==> Downloading ${IQ2_XXS_FILE} (10.00 GiB) from https://huggingface.co/${UNSLOTH_REPO} ..."
    curl_hf_file "$UNSLOTH_REPO" "$IQ2_XXS_FILE" "$INSTALL_DIR/gguf/${IQ2_XXS_FILE}"
  else
    echo "==> Found existing $INSTALL_DIR/gguf/${IQ2_XXS_FILE}; verifying checksum..."
  fi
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

Or with Ollama auto-discovery on port 11434 (for Open WebUI, Zed, Continue, etc.):
  ${INSTALL_DIR}/scripts/start-server-16gb.sh --ollama

Auto-configure OpenCode:
  ${INSTALL_DIR}/scripts/glimmer15-blood setup-opencode

EOF
