# Track A cooldown experiment

Starting revision `ab78ea34b49edc000e8dc05128857ce6b036c721` (`v1.0.2`). The learning-rate multiplier during cooldown is `1 - progress**a`, applied to Muon and AdamW. The proposal uses `a=1.0` for the linear control, `a=0.5` for the candidate, and `a=0.7` for the proposed ablation. The intermediate exponent tests whether validation loss changes monotonically with the shape. The primary measurement is the control branch's final frozen full-vocabulary CE minus the candidate branch's CE, after exactly 2,999,910,400 tokens per model.

![Learning-rate multipliers across training and during cooldown](cooldown_schedule.png)

See [project status](PROJECT_STATUS.md) for ownership and progress, and the [GPU runbook](EMILY_GPU_RUNBOOK.md) for the frozen pilot version, data transfer, and artifact backup. The integrated instructor reference is CE **3.0082439556717873**; the paired control/candidate comparison remains the primary result. The supplied full baseline does not provide our common pre-cooldown checkpoint, so this experiment retains its own uninterrupted linear control and resumed branches.

## Pilot commands

On the allocated Linux machine, follow the [GPU runbook](EMILY_GPU_RUNBOOK.md). After copying the verified pilot data, the standard entry point is `bash scripts/emily_training_runs.sh`; it runs the control and three branches and records the ledger. The expanded commands below explain that same recipe. Reconstruct the pilot only if a verified copy is unavailable; the full-data downloader installs the 3B corpus, not this pilot. Replace GPU ID `0` with the allocated ID if needed.

```bash
set -euo pipefail
mkdir -p runs
python -u prepare_data.py --out-dir data/ultrafineweb_pilot \
  --stage1-tokens 210000000 --decay-tokens 90000000 \
  --mix-start-tokens 150000000 2>&1 | tee runs/pilot_prepare.log
python train.py --data-dir data/ultrafineweb_pilot --validate-data-only

export GPU_ID=0 SEED=1337 DATA_DIR=data/ultrafineweb_pilot
export STAGE1_TOKENS=210000000 DECAY_TOKENS=90000000
export MIX_START_TOKENS=150000000 WARMUP_TOKENS=1000000

OUT_DIR=runs/pilot_linear bash scripts/train.sh
sha256sum runs/pilot_linear/stage1_end.pt
for exponent in 1.0 0.5 0.7; do
  COOLDOWN_EXPONENT="$exponent" OUT_DIR="runs/pilot_branch_$exponent" \
    bash scripts/train.sh --resume runs/pilot_linear/stage1_end.pt
done
```

The pilot runs for 1,830 updates (299,827,200 tokens), with the first 200 updates serving as the smoke test. The mixture starts after 915 updates, and `stage1_end.pt` is saved after 1,281 updates. Each branch completes the remaining 549 updates. Check GPU memory, the logged learning rates for both optimizers, and the frozen validation CE. Compare the uninterrupted and resumed linear scores to measure variation introduced by resuming. Use pilot results for implementation checks.

After pilot verification, the full experiment uses `data/ultrafineweb_3b` downloaded and hash-checked following [SETUP.md](SETUP.md), or independently reconstructed and verified against the canonical hashes. Start a new shell or unset the pilot overrides before using the full recipe. Run the uninterrupted linear control first, then resume fresh output directories from its `stage1_end.pt` for the paired comparison. Score each `final_l3_mix.pt` with `scripts/evaluate_loss.py --batch-size 20`, using that run's prepared data directory and a distinct `--out` path.

## Experiment ledger

| Run | Seed | Scheduled tokens | GPU hours | Result or status |
|---|---:|---:|---:|---|
| CPU schedule checks | — | — | 0 | Passed. Linear factors matched the original for all 18,310 updates. The candidate and ablation passed phase and ordering checks. |
| Frozen validation and tokenizer verification | — | — | 0 | Passed bundled manifest check. |
| Pilot data preparation | 1337 | — | — | Prepared in Colab. Local copy passed the trainer’s data, frozen validation, and tokenizer checks. |
| Pilot attempt 1 (stopped) | 1337 | 299,827,200 | 0.47 | Stopped at update 110 on Vast machine 138362: GPU thermally throttled (89 °C, 225 MHz SM clock), 12.3k tok/s. Logs kept in `runs/attempt1_overheated/`. Not a result. |
| Uninterrupted pilot control | 1337 | 299,827,200 | 2.01 | **CE 3.5029** (1,830 updates). Vast machine 150449, RTX 3090, ~46.6k tok/s stable phase. |
| Pilot branch 1.0 (resumed linear) | 1337 | 89,948,160 new | 0.61 | **CE 3.5029**, identical to the uninterrupted control to 4 decimals: resuming adds no measurable change. |
| Pilot branch 0.7 (ablation) | 1337 | 89,948,160 new | 0.60 | **CE 3.5075** (+0.0046 vs linear). |
| Pilot branch 0.5 (candidate) | 1337 | 89,948,160 new | 0.60 | **CE 3.5138** (+0.0109 vs linear). Pilot ordering: linear < 0.7 < 0.5. Single seed and reduced budget, so this is a pilot observation, not the final result. |
| Pilot curve/LR audit (CPU; Amir) | 1337 | Existing logs only | 0 | [Reproduced reversal and LR exposure](TRACK_A_PILOT_ANALYSIS.md); 704 logged optimizer LR checks passed; no new training. |
| Uninterrupted full control | 1337 | 2,999,910,400 | — | Emily reported launch (team update relayed 2026-12-08); exact manifest/live state and result pending. |
| Full branches from `stage1_end.pt` | 1337 | 899,973,120 new per branch | — | Pending full control checkpoint. |

For each training attempt, record the exact command, Git revision and diff, data and checkpoint SHA-256 hashes, environment, elapsed GPU time, and measured result. Keep failed attempts in the ledger.
