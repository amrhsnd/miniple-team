#!/usr/bin/env bash
# Training step (Track A pilot): resume the three cooldown curves from the
# linear control's stage1_end.pt. Run on the rented RTX 3090, NOT on a Mac.
#
# Usage, from the repo root on the GPU machine:
#   tmux new -s training                     # keeps the run alive if SSH drops
#   source .venv/bin/activate
#   bash scripts/emily_training_runs.sh      # or: GPU_ID=1 bash scripts/...
#   (detach: Ctrl-b then d   |   reattach later: tmux attach -t training)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Pilot recipe. These must match the control run exactly, or resume fails on purpose.
export GPU_ID="${GPU_ID:-0}"
export SEED=1337
export DATA_DIR=data/ultrafineweb_pilot
export STAGE1_TOKENS=210000000
export DECAY_TOKENS=90000000
export MIX_START_TOKENS=150000000
export WARMUP_TOKENS=1000000

CHECKPOINT=runs/pilot_linear/stage1_end.pt

# Pre-flight checks: stop before touching the GPU if something is missing.
[[ -f "$CHECKPOINT" ]] || { echo "Missing $CHECKPOINT. Is the control run past update 1281?" >&2; exit 1; }
for exponent in 1.0 0.5 0.7; do
  if [[ -e "runs/pilot_branch_$exponent/metrics.jsonl" ]]; then
    echo "runs/pilot_branch_$exponent already has a run. Move it aside first." >&2
    exit 1
  fi
done

# Record what we start from (goes into the experiment ledger).
mkdir -p runs
{
  echo "date: $(date -Is)"
  echo "git commit: $(git rev-parse HEAD)"
  echo "git diff files: $(git status --porcelain | tr '\n' ' ')"
  echo "checkpoint sha256: $(sha256sum "$CHECKPOINT")"
  echo "gpu: $(nvidia-smi -i "$GPU_ID" --query-gpu=name,uuid --format=csv,noheader)"
} | tee runs/emily_branches_ledger.txt

# The three curves. 1.0 = linear (resumed control), 0.5 = candidate, 0.7 = ablation.
for exponent in 1.0 0.5 0.7; do
  start=$(date +%s)
  echo "=== Starting exponent $exponent at $(date -Is) ===" | tee -a runs/emily_branches_ledger.txt
  COOLDOWN_EXPONENT="$exponent" OUT_DIR="runs/pilot_branch_$exponent" \
    bash scripts/train.sh --resume "$CHECKPOINT"
  echo "=== Finished exponent $exponent: $(( $(date +%s) - start )) s wall time ===" \
    | tee -a runs/emily_branches_ledger.txt
done
echo "All three branches done. Results: runs/pilot_branch_*/metrics.jsonl"
