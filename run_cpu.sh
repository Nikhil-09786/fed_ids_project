#!/bin/bash
# Runs every stage as its own process (resumable: finished stages are skipped).
cd "$(dirname "$0")"
export TF_CPP_MIN_LOG_LEVEL=3 FLWR_TELEMETRY_ENABLED=0
for st in leakage baselines centralized federated explain lightweight deploy multiclass extras flower; do
  [ -f results/.done_$st ] && { echo "== skip $st"; continue; }
  echo "== $(date +%H:%M:%S) start $st"
  python3 run.py $st --config configs/cpu_run.yaml > results/log_$st.txt 2>&1 && touch results/.done_$st
  echo "== $(date +%H:%M:%S) end $st exit=$?"
done
python3 run.py report --config configs/cpu_run.yaml > results/log_report.txt 2>&1
echo "== ALL DONE $(date +%H:%M:%S)"
