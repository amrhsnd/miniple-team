# Cooldown shape: three-seed results (full 3B runs)

All runs use frozen tag `pilot-ready-2026-12-05` (`41b0166`), the same data, token budget (2,999,910,400) and recipe. Only the seed changes. Each seed has an uninterrupted linear control and three branches resumed from that seed's `stage1_end.pt` (step 12817) with cooldown exponent a = 1.0 / 0.5 / 0.7. The fair control for the branches is the a = 1.0 branch (same starting checkpoint).

## Official validation CE (frozen 128×2048, lower is better)

| Run | Seed 1337 | Seed 1338 | Seed 1339 |
|---|---|---|---|
| Uninterrupted control | 3.00895 | 3.00683 | 3.00702 |
| Branch a = 1.0 (fair control) | 3.00902 | 3.00690 | 3.00712 |
| Branch a = 0.5 | 3.00741 | 3.00478 | 3.00591 |
| Branch a = 0.7 | 3.00753 | 3.00505 | 3.00562 |
| Resume gap (control vs 1.0 branch) | 0.000075 | 0.000069 | 0.000099 |

## Win vs the a = 1.0 branch (positive = better)

| Branch | Seed 1337 | Seed 1338 | Seed 1339 | Average |
|---|---|---|---|---|
| a = 0.5 | 0.00161 | 0.00212 | 0.00121 | 0.00165 |
| a = 0.7 | 0.00149 | 0.00186 | 0.00150 | 0.00162 |

## Decision rule (`docs/ANALYSIS.md`)

1. **Wins in all three seeds:** yes, for both a = 0.5 and a = 0.7.
2. **Average win bigger than the control's seed-to-seed change:** the a = 1.0 branch scored 3.00902 / 3.00690 / 3.00712. The rule does not say how to measure this change:
   - standard deviation = 0.00117 → both branches pass → **helps**
   - highest minus lowest = 0.00212 → both branches fail → **unclear**
3. **Restart check:** resume gaps (0.00007–0.0001) are more than 10× smaller than the wins → passes.
4. **Middle run (a = 0.7):** between 1.0 and 0.5 in seeds 1337 and 1338, but best of all in seed 1339 → no clear step-by-step pattern.

Benchmark scores are in each run's `evaluation.json`.

## Run details

| Seed | Machine | GPU power limit | Notes |
|---|---|---|---|
| 1337 | Vast 144003 | see `full_3b/` | `docs/results/full_3b/` |
| 1338 | Vast, RTX 3090 | 300 W | first try of branch 1.0 crashed (exit 139, segfault during `torch.compile` right after resume); identical retry worked; kept in `failed_attempt1_branch_1.0_s1338/` |
| 1339 | Vast, RTX 3090 | 220 W | slower (about 45–51k tok/s), same results path |

Checkpoint SHA-256s: `full_3b_s1338/checkpoints_s1338.sha256`, `full_3b_s1339/checkpoints_s1339.sha256`. Checkpoints stored in `~/miniple_full_runs/seed1338` and `seed1339` on Emily's Mac. Plots: `docs/figures/full_3b_s1338/`, `docs/figures/full_3b_s1339/`.