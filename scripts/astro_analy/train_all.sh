#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_ID=${GPU_ID:-0}
export GPU_ID

echo "=== Serial astro training queue started on GPU ${GPU_ID} ==="

bash "${SCRIPT_DIR}/train_chronomixer_search.sh"
bash "${SCRIPT_DIR}/train_patchtst_search.sh"
bash "${SCRIPT_DIR}/train_timexer_search.sh"
bash "${SCRIPT_DIR}/train_timekan_search.sh"

echo "=== All astro training searches completed ==="
