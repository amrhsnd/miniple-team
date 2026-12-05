#!/usr/bin/env bash
# Track A cooldown pilot, all in one: the uninterrupted linear control, then the
# three cooldown branches resumed from the control's stage1_end.pt.
# Run on the rented RTX 3090 (Linux), NOT on a Mac.
#
# Usage, from the repo root on the GPU machine:
#   tmux new -s training                     # keeps the run alive if SSH drops
#   source .venv/bin/activate
#   bash scripts/emily_training_runs.sh      # or: GPU_ID=1 bash scripts/...
#   (detach: Ctrl-b then d   |   reattach later: tmux attach -t training)
#
# Safe to re-run: finished runs are skipped. An unfinished run stops the script
# with a message, so nothing is overwritten.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON:-$PWD/.venv/bin/python}"

[[ -z "$(git status --porcelain)" ]] || {
  echo "Use a clean checkout of the agreed training commit before launching the pilot." >&2; exit 1; }

# Pilot recipe from docs/COOLDOWN_EXPERIMENT.md. Control and branches must match.
export GPU_ID="${GPU_ID:-0}"
export SEED=1337
export DATA_DIR=data/ultrafineweb_pilot
export STAGE1_TOKENS=210000000
export DECAY_TOKENS=90000000
export MIX_START_TOKENS=150000000
export WARMUP_TOKENS=1000000

CONTROL=runs/pilot_linear
CHECKPOINT=$CONTROL/stage1_end.pt
LEDGER=runs/emily_pilot_ledger.txt

# Pre-flight: stop before touching the GPU if the data is missing.
[[ -f "$DATA_DIR/metadata.json" ]] || {
  echo "Missing $DATA_DIR. Upload or prepare the pilot data first." >&2; exit 1; }
mkdir -p runs
exec 8>runs/emily_pilot.lock
flock -n 8 || { echo "Another pilot runner owns this checkout." >&2; exit 1; }

# Verify the transferred bytes and prepared-data contract before querying a GPU.
(cd "$DATA_DIR" && sha256sum --check ../../docs/pilot_data.sha256)
CUDA_VISIBLE_DEVICES="" "$python_bin" train.py --data-dir "$DATA_DIR" --validate-data-only
gpu_description="$(nvidia-smi -i "$GPU_ID" --query-gpu=name,uuid,driver_version --format=csv,noheader)"

is_complete() { [[ "$(cat "$1/status" 2>/dev/null)" == complete ]]; }
has_started() { [[ -e "$1/metrics.jsonl" || -e "$1/latest.pt" ]]; }

{
  echo "date: $(date -Is)"
  echo "git commit: $(git rev-parse HEAD)"
  echo "uncommitted changes: $(git status --porcelain | tr '\n' ' ')"
  echo "gpu: $gpu_description"
  echo "data metadata sha256: $(sha256sum "$DATA_DIR/metadata.json")"
  cat docs/pilot_data.sha256
} | tee -a "$LEDGER"
"$python_bin" -m pip freeze > runs/environment.txt

run_logged() {  # name, then the command
  local name=$1; shift
  local start; start=$(date +%s)
  echo "=== Starting $name at $(date -Is) ===" | tee -a "$LEDGER"
  { printf 'command: '; printf '%q ' "$@"; printf '\n'; } | tee -a "$LEDGER"
  "$@"
  echo "=== Finished $name: $(( $(date +%s) - start )) s wall time ===" | tee -a "$LEDGER"
}

# Step 1: uninterrupted linear control (1,830 updates). Saves stage1_end.pt at update 1,281.
if is_complete "$CONTROL"; then
  echo "Control already complete, skipping."
elif has_started "$CONTROL"; then
  echo "$CONTROL started but did not finish. See docs/SETUP.md section 6 to resume it." >&2
  exit 1
else
  run_logged "control (exponent 1.0, uninterrupted)" \
    env COOLDOWN_EXPONENT=1.0 OUT_DIR="$CONTROL" bash scripts/train.sh
fi
[[ -f "$CHECKPOINT" ]] || { echo "Missing common checkpoint: $CHECKPOINT" >&2; exit 1; }
echo "checkpoint sha256: $(sha256sum "$CHECKPOINT")" | tee -a "$LEDGER"

# Step 2: three branches. 1.0 = resumed linear, 0.5 = candidate, 0.7 = ablation.
for exponent in 1.0 0.5 0.7; do
  out="runs/pilot_branch_$exponent"
  if is_complete "$out"; then
    echo "$out already complete, skipping."; continue
  elif has_started "$out"; then
    echo "$out started but did not finish. Move it aside (mv $out ${out}_failed) and re-run." >&2
    exit 1
  fi
  run_logged "branch exponent $exponent" \
    env COOLDOWN_EXPONENT="$exponent" OUT_DIR="$out" bash scripts/train.sh --resume "$CHECKPOINT"
done

# Step 3: summary of the final frozen validation loss (lower is better).
"$python_bin" - "$CONTROL" runs/pilot_branch_1.0 runs/pilot_branch_0.5 runs/pilot_branch_0.7 <<'EOF' | tee -a "$LEDGER"
import json, sys
for run in sys.argv[1:]:
    rows = [json.loads(line) for line in open(f"{run}/metrics.jsonl")]
    val = [r for r in rows if r.get("event") == "validation"]
    print(f"{run:28s} final validation loss {val[-1]['loss']:.4f} at update {val[-1]['step']}")
EOF
echo "All done. Ledger: $LEDGER"
