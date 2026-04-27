#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_ID=${GPU_ID:-0}
export GPU_ID

LOG_DIR="logs/astro_analy/parallel"
mkdir -p "$LOG_DIR"

echo "=== Parallel astro training queue started on GPU ${GPU_ID} ==="
echo "Logs for launcher processes: ${LOG_DIR}"

bash "${SCRIPT_DIR}/train_chronomixer_search.sh" > "${LOG_DIR}/ChronoMixer.launch.log" 2>&1 &
pid_chronomixer=$!

bash "${SCRIPT_DIR}/train_patchtst_search.sh" > "${LOG_DIR}/PatchTST.launch.log" 2>&1 &
pid_patchtst=$!

bash "${SCRIPT_DIR}/train_timexer_search.sh" > "${LOG_DIR}/TimeXer.launch.log" 2>&1 &
pid_timexer=$!

bash "${SCRIPT_DIR}/train_timekan_search.sh" > "${LOG_DIR}/TimeKAN.launch.log" 2>&1 &
pid_timekan=$!

wait "$pid_chronomixer"
wait "$pid_patchtst"
wait "$pid_timexer"
wait "$pid_timekan"

echo "=== All parallel astro training searches completed ==="
