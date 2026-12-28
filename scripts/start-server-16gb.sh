#!/usr/bin/env bash
set -euo pipefail

# Dedicated launcher for the Glimmer15-Blood 16 GB Edition.
# Uses Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf (10.00 GiB) + --prefill-chunk 128
# to stay at ~10.24 GiB (< 10.67 GiB macOS Metal working-set limit).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/start-server.sh" --profile 16gb "$@"
