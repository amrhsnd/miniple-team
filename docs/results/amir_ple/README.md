# Amir's PLE redistribution: full 3B run (seed 1337)

**Change:** PLE widths 48 / 64 / 80 for layers 1–6 / 7–12 / 13–18 instead of 64 everywhere (same total width 1,152, same 146,496,016 parameters). Branch `amir/ple-redistribution`, commit `9afcfad`, `PLE_LAYOUT=redistributed`. Trained from scratch, same recipe, data, token budget (2,999,910,400) and seed as the control.

**Control:** uninterrupted linear run, seed 1337, frozen tag `41b0166` (`docs/results/full_3b/full_linear`).

| Metric | Control | Amir | Difference |
|---|---|---|---|
| Official validation CE (lower is better) | 3.00895 | 3.00960 | +0.00065 (worse) |
| HellaSwag acc_norm | 0.3297 | 0.3297 | 0.0000 (±0.0047) |
| PIQA acc | 0.6447 | 0.6366 | −0.0082 (±0.011) |
| ARC-Easy acc | 0.5337 | 0.5269 | −0.0067 (±0.010) |
| ARC-Challenge acc_norm | 0.2543 | 0.2560 | +0.0017 (±0.012) |

**Reading:** the validation CE is slightly higher, which fails the handoff's improvement criterion ("equal or higher candidate CE fails"). All benchmark differences are within one standard error. No evidence that the redistribution helps.

**Limitations:** one seed only. The control ran on `41b0166` and this run on `9afcfad`; the uniform layout was checked to match `ed2d952` exactly on CPU, but GPU numerics were not re-verified.

**Failed attempt:** `full_ple_redistributed/` (commit `e805ffa`) crashed at the first optimizer step with `FailOnRecompileLimitHit` (12 Muon bucket shapes vs. default recompile limit 8). Fixed in `9afcfad`.

**Run details:** Vast machine 40935, RTX 3090 (350 W), about 79k tok/s. Plots in `docs/figures/amir_ple/`. Checkpoint SHA-256 `187b0f6fe5e5607a708825bd2ff5589453cdd1ad810bf9e089f14bf595084e41`, stored in `~/miniple_full_runs/amir_ple` on Emily's Mac.