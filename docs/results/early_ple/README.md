# Leonard's early-layer PLE: full 3B run (seed 1337)

**Change:** PLE widths 80 for layers 1–9 and 48 for layers 10–18 instead of 64 everywhere (same total width 1,152, same 146,496,016 parameters). Branch `leonard/early-ple`, commit `ce1d508` (code from `6577e51`), `PLE_LAYOUT=early`. Trained from scratch with the same recipe, data, token budget (2,999,910,400), linear cooldown and seed as the control. The log confirms `PLE widths: (80 ×9, 48 ×9)`.

**Control:** uninterrupted linear run, seed 1337, frozen tag `41b0166` (`docs/results/full_3b/full_linear`).

| Metric | Control | Amir (48/64/80) | Leonard (80/48) | Leonard − control |
|---|---|---|---|---|
| Official validation CE (lower is better) | 3.00895 | 3.00960 | **3.00810** | −0.00085 (better) |
| HellaSwag acc_norm | 0.3297 | 0.3297 | 0.3268 | −0.0029 (±0.0047) |
| PIQA acc | 0.6447 | 0.6366 | 0.6387 | −0.0060 (±0.011) |
| ARC-Easy acc | 0.5337 | 0.5269 | 0.5332 | −0.0005 (±0.010) |
| ARC-Challenge acc_norm | 0.2543 | 0.2560 | 0.2509 | −0.0034 (±0.013) |

**Reading:** the validation CE is lower than the control and than Amir's redistribution, and just under the common target 3.00824 (by 0.00014). Moving PLE capacity to early layers helped slightly here, while moving it to late layers (Amir) hurt slightly. All benchmark differences are within one standard error.

**Limitations:** one seed only. The improvement (0.00085) is smaller than the control's seed-to-seed spread (SD 0.00117 across seeds 1337/1338/1339), so this is a promising hint, not a proven gain. The control ran on `41b0166` and this run on `ce1d508`. The planned pilot was skipped for time; instead, the first ~250 steps were checked by hand (no crash, loss falling, ~86k tok/s, correct PLE widths).

**Run details:** Vast machine 141714, RTX 3090 (350 W, driver 595.99.02), about 86k tok/s stable and 75k tok/s decay, about 10.3 h wall time, about $2.7. Official CE from `scripts/evaluate_loss.py --batch-size 20` (bf16, GPU); benchmarks from `scripts/evaluate.py --batch-size 8`, no limit. Checkpoint SHA-256 `0da2bb6b30d194ed157e3a2e85ee87a3a5750d91b58f625c95bb9b228b6c17f8`, stored in `~/miniple_full_runs/early_ple` on Emily's Mac (copy verified).