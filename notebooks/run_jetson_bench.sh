#!/usr/bin/env bash
# Jetson Orin Nano (JetPack 7.2): CPU-threading diagnostic, then notebook 14 at 15W and
# MAXN_SUPER with the math library pinned to one thread. About 2 h 15 min in total.
# Usage: from notebooks/, with the venv active:  bash run_jetson_bench.sh
# Safe to re-run (e.g. after a reboot): steps that already finished are skipped.
set -euo pipefail
MODES=("0 15W" "2 MAXN_SUPER")      # nvpmodel ID and label (from: sudo nvpmodel -p --verbose)
NB=14_jetson_benchmark.ipynb
LOG=jetson_bench_v2.log
EDGE_OUT=edge                       # results go to ../results/edge
PIN="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NVPL_NUM_THREADS=1 NVPL_BLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"

# Pre-flight: power monitor, GPU and diagnostic script must be present.
grep -qx VDD_IN /sys/class/hwmon/hwmon*/in*_label 2>/dev/null \
  || { echo "INA3221 rail VDD_IN not found: energy cannot be measured. Stopping."; exit 1; }
python -c "import torch; assert torch.cuda.is_available()" \
  || { echo "CUDA is not available in this Python. Activate the venv. Stopping."; exit 1; }
[[ -f jetson_diag.py ]] || { echo "jetson_diag.py not found in this folder. Stopping."; exit 1; }

# Ask for the sudo password once and keep it alive for the whole run.
sudo -v
while true; do sudo -n true; sleep 60; done 2>/dev/null &
KEEP=$!
trap 'kill $KEEP 2>/dev/null' EXIT

for m in "${MODES[@]}"; do
  set -- $m; id=$1; name=$2; out=14_jetson_v2_${name}.ipynb
  if [[ -f $out && -f ../results/$EDGE_OUT/summary_${name}.csv ]]; then
    echo "[$name] already done, skipping" | tee -a "$LOG"; continue
  fi
  echo "[$name] $(date '+%F %T') switching to nvpmodel mode $id" | tee -a "$LOG"
  echo NO | sudo nvpmodel -m "$id" || true          # answer NO if it offers to reboot right away
  cur=$(sudo nvpmodel -q 2>/dev/null || true)
  if [[ $cur != *"NV Power Mode: $name"* ]]; then
    echo "[$name] mode not active yet (needs a reboot). Run 'sudo reboot', then run this script again;" \
         "finished steps are kept." | tee -a "$LOG"
    exit 2
  fi
  sudo jetson_clocks
  echo "[$name] clocks pinned, settling for 180 s" | tee -a "$LOG"
  sleep 180
  if [[ $name == 15W && ! -f jetson_diag.json ]]; then
    echo "[$name] $(date '+%F %T') threading diagnostic (about 4 min)" | tee -a "$LOG"
    python jetson_diag.py 2>&1 | tee -a "$LOG"     # runs without the pinning, on purpose
  fi
  echo "[$name] $(date '+%F %T') running $NB with one pinned thread (about 1 h)" | tee -a "$LOG"
  env $PIN EDGE_OUT=$EDGE_OUT POWER_MODE=$name jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output "$out" "$NB" 2>&1 | tee -a "$LOG"
  echo "[$name] $(date '+%F %T') done" | tee -a "$LOG"
done

cd ..
tar -czf jetson_results_v2.tar.gz "results/$EDGE_OUT" notebooks/14_jetson_v2_*.ipynb \
  notebooks/jetson_diag.json "notebooks/$LOG"
echo "All finished. Send back: $(pwd)/jetson_results_v2.tar.gz"
