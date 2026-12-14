# Project status and team coordination

Last reviewed: 2026-12-08 (Europe/Rome).

Read this before starting work, including when using an agent. This document owns progress and task ownership. The [experiment guide](COOLDOWN_EXPERIMENT.md) owns the recipe/run ledger, the [GPU runbook](EMILY_GPU_RUNBOOK.md) owns the pilot handoff, and [PROTOCOL.md](PROTOCOL.md) owns scoring rules. Update each document only for its subject and link evidence here.

## Current experiment

Track A: change the final 30% learning-rate cooldown and compare full-vocabulary next-token validation CE at equal training tokens. Exponents are 1.0 (linear control), 0.5 (candidate), and 0.7 (ablation), with seed 1337 and fixed data. Lower final CE is better.

Stage: Full 3B experiment complete (2026-12-08, Emily). Uninterrupted control and three branches finished on frozen tag `pilot-ready-2026-12-05` (`41b0166`). Official CE: control 3.00895, resumed linear 3.00902, 0.7 3.00753, 0.5 3.00741 (one seed, preliminary). Benchmarks show no difference beyond standard error. Next: decide on extra seeds, final report.

## Completed and verified

| Work | Evidence | Status |
|---|---|---|
| Cooldown implementation and common branching checkpoint | Original work `db9a2ea`; `train.py`, `scripts/train.sh` | Preserved; all 18,310 original linear update factors match |
| Shared coordination instructions | PR #2, merged at `49a2130` | On `main`; agents must read/update this tracker |
| Emily's all-in-one pilot script and runbook | Integrated `9ea3cd9`, `4dcbde3` | Includes control and three branches; handoff updated to fixed team tag |
| Instructor baseline, canonical data downloader, rules and attribution | Integrated upstream through `99aa2da`, including `9d61d15` | Current target CE **3.0082439556717873**; references retained unchanged from upstream |
| Pilot data | Amir's local `data/ultrafineweb_pilot/`; [seven-file manifest](pilot_data.sha256) | All hashes recorded; trainer data-only validation passed |
| Integrated CPU verification | Starter check, 49 unit tests, frozen artifact check, pilot data-only validation | Passed; five launcher tests use inert GPU/training stand-ins |
| Pilot provenance and concurrency protections | `scripts/emily_training_runs.sh`, `tests/test_pilot_launcher.py` | Checks clean source, seven data hashes and CPU validity before GPU query; checkout-wide runner lock; logs exact commands and environment |
| Cleanup | Superseded `TEAM_UPDATE.md` removed; links consolidated here | Local duplicate pilot ZIP, duplicate validation folder, Python caches and OS metadata removed after verification; about 437 MB freed |

These are CPU and packaging results, not Linux/CUDA compatibility or measured quality improvements. GPU checks remain the run operator's responsibility. The instructor's supplied full control lacks our common pre-cooldown checkpoint, so our paired experiment still runs its own uninterrupted linear control.

## Before Emily starts training

| Task | Owner | Status / completion condition |
|---|---|---|
| Integrate and verify the handoff version | Amir / agent in this chat | Done in this handoff: [PR #3](https://github.com/amrhsnd/miniple-team/pull/3), fixed tag `pilot-ready-2026-12-05`; code checks recorded at `2e215b5` |
| Confirm allocation, GPU operator and transfer | Emily is the intended operator; confirmation pending | Record machine, allocated GPU, approved budget, frozen commit, environment and dataset location below |
| Validate the actual GPU-machine copy | Emily, after allocation | Check all seven hashes, CPU checks and CUDA environment using the runbook |
| Run and inspect the pilot | Emily, after allocation and handoff | Control and three branches complete; compare uninterrupted/resumed linear CE; retain logs and checkpoints |
| Full experiment and final evaluation | Emily | Done 2026-12-08: control and three branches, official CE and four benchmarks; see the [experiment ledger](COOLDOWN_EXPERIMENT.md#experiment-ledger) and `docs/results/full_3b/` |
| Final report, plots and submission artifacts | Unassigned | Filled report/result files with measured evidence; current templates are blank |

## Active work and file ownership

Use one row per active task and explicit `proposed`, `in progress`, `blocked`, `ready for review`, or `done` status. Unknown owners stay unassigned. Integration and cleanup are complete in this handoff; details are in the history below.

| Owner | Task | Branch / version | Files / scope | Status | Next handoff |
|---|---|---|---|---|---|
| Emily | Pilot execution | Frozen tag `pilot-ready-2026-12-05` (`41b0166`) | `runs/pilot_linear`, `runs/pilot_branch_*` | Done | Results in COOLDOWN_EXPERIMENT ledger; artifacts on Emily's Mac |
| Emily | Analysis: code review, plotting/summary script, pilot results check | `emily/analysis` (deleted after merge) | `docs/CODE_REVIEW.md`, `docs/ANALYSIS.md`, `scripts/plot_results.py` | Done | Merged via PR #6 and #9 |
| Emily | Full 3B run, scoring and benchmarks | Frozen tag `pilot-ready-2026-12-05` (`41b0166`) | `docs/results/full_3b/`, `docs/figures/full_3b/` | Done | Checkpoints in `~/miniple_full_runs` on Emily's Mac (hashes verified) |

| Leonard | Early-layer PLE allocation (80 × 9 / 48 × 9) | `leonard/early-ple` | `model.py`, `train.py`, `muon.py`, `scripts/train.sh`, `scripts/check_starter.py`, `tests/test_ple_layout.py`; results `docs/results/early_ple/` | Full run done; ready for review | Amir agreed via Leonard. CPU checks passed. Full 3B run done by Emily on `ce1d508` (pilot skipped for time): official CE 3.00810 vs control 3.00895. Results in `docs/results/early_ple/`. |

No other active ownership has been confirmed. Claim a task before editing overlapping files. Move completed details to handoff history and preserve other teammates' entries.

## Working in parallel

1. Fetch `origin` and read the newest tracker on `origin/main`, plus any shared pending coordination PR. Do not pull into a running training checkout. Disclose unavailable remote access.
2. Use a separate clone or worktree and a task branch. Record owner, files, status and handoff; push/share the branch or PR so teammates can see the claim. Check with an existing owner before overlapping edits. Markdown rows do not provide mutual exclusion.
3. Give training-code integration one agreed owner at a time. Others can draft reports or evaluation work on separate branches while Emily runs. Propose changes to the hypothesis, data, schedule or metrics before implementing them.
4. Merge through reviewed PRs. Check the latest `main` for overlapping changes and preserve tracker entries. A fetched branch is not automatically approved for training.
5. Freeze a clean commit for each run. Keep that checkout, configuration and dataset fixed through completion. Changes on `main` do not authorize altering active runs. Never overwrite another run or stop someone else's job.
6. At handoff, record actual checks, remaining work and artifact locations, including failed attempts. A plan or launcher script is not a completed run.

## Training handoff / active run manifest

Fill missing fields before launch. Repeat for a new experiment or materially different configuration and retain previous records in the experiment ledger. A manifest does not authorize compute spending.

- Actual Operator and GPU budget: about 4.3 GPU-hours of training across two Vast instances, plus setup time.
- Machine / allocated GPU identifier: Vast.ai machine 150449 (instance 64387437), 1× RTX 3090, UUID GPU-805e9385-8d1c-50a2-636a-fc3a074f2860, driver 595.91.07. Attempt 1 on machine 138362 was stopped (thermal throttling).
- Frozen version: **`pilot-ready-2026-12-05`**. Run `git rev-parse HEAD` after checking out this tag and record the full hash in the run ledger. Do not substitute moving `main` or the older `emily-training` branch.
- Exact launch command: `GPU_ID=0 bash scripts/emily_training_runs.sh`, replacing `0` with the allocated GPU ID.
- Environment: Linux x86_64 / Python 3.12 using the supplied installer; actual versions are recorded in `runs/environment.txt` by the launcher.
- Dataset: shared pilot in `data/ultrafineweb_pilot/`; [expected hashes](pilot_data.sha256). **copied to /workspace/miniple-team/data/ultrafineweb_pilot on the GPU machine; all seven hashes OK**; preserve metadata unchanged.
- Seed / exponents: `1337` / `1.0`, `0.5`, `0.7`.
- Pilot budget: 1,830 updates, 299,827,200 tokens per model; common checkpoint after 1,281 updates; each resumed branch adds 549 updates (89,948,160 tokens).
- Output paths: `runs/pilot_linear`, `runs/pilot_branch_1.0`, `_0.5`, `_0.7`; confirm they are fresh.
- Run state and last observation: complete on 2026-12-06; no running job. Instances destroyed after backup.
- Raw logs, elapsed compute, checkpoint hashes and artifact location: complete `runs/` copy (logs, plots, ledger, environment, 7 checkpoints) on Emily's Mac, all 7 SHA-256 checks OK against `runs/checkpoints.sha256`. Wall time: control 7,253 s; branches 2,200 / 2,186 / 2,176 s. CE taken from the trainer's final frozen 128×2048 validation; `scripts/evaluate_loss.py` not run for the pilot. `stage1_end.pt` SHA-256 3595c7cb…54092.
- Before releasing a rented instance: copy required checkpoints as well as logs, environment and ledger; verify checkpoint hashes using the runbook.

### Full 3B run (2026-12-07 to 2026-12-08)

- Operator / budget: Emily; about 21.4 GPU-hours of training plus setup and scoring on one Vast instance (0.251 USD/h).
- Total GPU cost (all work, from the Vast.ai invoice of 14 Dec 2026): 32.40 USD, about 129 GPU-hours, covering pilots, the three seeds, Amir's and Leonard's runs, tests and false starts.
- Machine: Vast.ai machine 144003 (instance 64651106), 1× RTX 3090, UUID GPU-b4ae988a-91d4-42b0-01e0-6c31dfbcaade, driver 610.57.04.
- Frozen version: `pilot-ready-2026-12-05` (`41b0166afeffaa584091620de3e1f35599d607b5`), clean checkout.
- Data: `data/ultrafineweb_3b` installed with `scripts/download_data.py`; `--validate-data-only` passed; all six hashes in `baselines/3b/data.sha256` OK.
- Commands: control `COOLDOWN_EXPONENT=1.0 OUT_DIR=runs/full_linear GPU_ID=0 bash scripts/train.sh`; branches `COOLDOWN_EXPONENT=<a> OUT_DIR=runs/full_branch_<a> GPU_ID=0 bash scripts/train.sh --resume runs/full_linear/stage1_end.pt` for a = 1.0, 0.5, 0.7.
- Scoring: `scripts/evaluate_loss.py --batch-size 20` and `scripts/evaluate.py --batch-size 8` (no `--limit`), both on the GPU.
- Artifacts: logs, metrics, scores, ledger and checkpoint hashes in `docs/results/full_3b/`; plots in `docs/figures/full_3b/`. Five checkpoints (four `final_l3_mix.pt` and `stage1_end.pt`, SHA-256 30037e33…71193) in `~/miniple_full_runs` on Emily's Mac, all hashes verified. `latest.pt` and `mix_start.pt` not kept. Instance destroyed after backup.

## Data and storage

| Dataset | Size | Availability |
|---|---|---|
| Pilot (~300M training tokens) | 619,867,821 bytes: about 620 MB / 591 MiB, including validation, tokenizer and metadata | Verified on Amir's local machine; transfer the folder separately from Git |
| Full 3B corpus download | 6,019,880,960 bytes: about 6.02 GB / 5.61 GiB across three parts | Instructor release `data-3b-v1`; install with `python scripts/download_data.py` |

For full data, allow roughly 12 GB if retaining downloads and extracted data, plus environment/checkpoint/log space. Full data is not installed locally. The redundant local pilot ZIP was removed after comparing all seven archived files against the retained folder. Keep pilot and full datasets separate; never reuse resume fingerprints across them. Data, source caches, credentials and `.pt` files stay out of Git.

## CPU checks before a training handoff

From the repository root in the installed environment:

```bash
python3 scripts/check_starter.py
python -m unittest discover -s tests -v
python3 scripts/verify_artifacts.py --checkpoints none
(cd data/ultrafineweb_pilot && shasum -a 256 --check ../../docs/pilot_data.sha256)
python train.py --data-dir data/ultrafineweb_pilot --validate-data-only
```

The pilot launcher checks the same manifest with Linux `sha256sum`. For full data, validate its directory and verify canonical training hashes as documented in [SETUP.md](SETUP.md). Record the checked commit and results; Mac CPU checks do not replace Linux/CUDA preflight.

## Handoff history

Append date, owner, branch/commit or PR, changed scope, actual checks, remaining work and artifact location. Use explicit `pending` values rather than inventing results. The experiment ledger owns per-run scientific evidence.

- **2026-12-05 — Amir / agent, `docs/project-coordination`:** created the tracker and agent instructions; PR #2 merged at `49a2130`. Initial snapshot reviewed `7f8261d`, recorded 29 passing tests, and identified pending Emily/upstream integrations.
- **2026-12-05 — Amir / agent, `integration/pilot-ready`:** integrated Emily through `4dcbde3` and upstream through `99aa2da`; preserved cooldown logic and instructor reference evidence. Updated the GPU handoff, added pilot hashes and launcher preflight/locking checks, consolidated the superseded team note, and removed about 437 MB of verified local duplicates/caches. Starter check, 49 tests, frozen references and pilot data-only validation passed. GPU allocation, remote checks and training results remain pending. Delivered through [PR #3](https://github.com/amrhsnd/miniple-team/pull/3) with fixed handoff tag `pilot-ready-2026-12-05`. Training code was verified at `2e215b5`; the final follow-up changes only status documentation and its source manifest.
- **2026-12-06 — Emily, `emily/pilot-results`:** ran the pilot on frozen tag `pilot-ready-2026-12-05` (`41b0166`). Attempt 1 stopped (thermal throttling, machine 138362). Attempt 2 on machine 150449 completed the control and three branches; CE linear 3.5029, resumed linear 3.5029, 0.7 3.5075, 0.5 3.5138. All seven data hashes and seven checkpoint hashes verified. Remaining: team review, full 3B experiment.

- **2026-12-07 — Emily, `emily/analysis`:** reviewed cooldown change `db9a2ea` (one training change; pilot logged LRs match the formula). Added `scripts/plot_results.py`: main validation-CE graph with target line, LR and training-CE graphs split by candidate count, and a summary table. Tested on pilot runs: Δ vs control branch 0.7 −0.0046, 0.5 −0.0110, resume gap 0.000015 (preliminary, one seed). Remaining: evaluate_loss.py, benchmarks, seed rule.

- **2026-12-08 — Emily, `emily/full-results`:** ran the full 3B experiment on frozen tag `pilot-ready-2026-12-05` (`41b0166`), Vast machine 144003. Control 10.84 h; branches 3.51 / 3.51 / 3.52 h. Official CE: control 3.00895, resumed linear 3.00902 (resume gap 0.000075), 0.7 3.00753, 0.5 3.00741. Four benchmarks within standard error of each other. Data hashes and five checkpoint hashes verified; instance destroyed. Remaining: decide on extra seeds (the decision rule needs three for a claim), final report.

- **2026-12-10 — Emily, `emily/amir-ple-results`:** ran Amir's PLE redistribution (`amir/ple-redistribution`, `PLE_LAYOUT=redistributed`, seed 1337, full 3B from scratch) on Vast machine 40935 (RTX 3090, 350 W). Attempt 1 on `e805ffa` crashed at the first optimizer step (`FailOnRecompileLimitHit`: 12 Muon bucket shapes exceed the default recompile limit of 8); Amir's fix `9afcfad` raised the limit. Attempt 2 on `9afcfad` completed at about 79k tok/s; the log confirms PLE widths 48×6 / 64×6 / 80×6. Official CE 3.00960 vs the uniform seed-1337 control 3.00895 (+0.00065, so worse; fails the handoff criterion). All four benchmarks are within one standard error of the control. One seed, and the control used frozen tag `41b0166`, so code versions differ. Logs and scores in `docs/results/amir_ple/`; checkpoint (SHA-256 187b0f6f…84e41) in `~/miniple_full_runs/amir_ple` on Emily's Mac. Instance destroyed after backup.

- **2026-12-10 — Emily, `main`:** ran seeds 1338 and 1339 of the full cooldown experiment on frozen tag `41b0166` (Vast RTX 3090s: seed 1338 at 300 W, seed 1339 at 220 W). Each seed: uninterrupted control + branches a = 1.0 / 0.5 / 0.7 from its own `stage1_end.pt`. Official CE wins vs the a = 1.0 branch: a = 0.5 0.00161 / 0.00212 / 0.00121 (avg 0.00165), a = 0.7 0.00149 / 0.00186 / 0.00150 (avg 0.00162) for seeds 1337 / 1338 / 1339. Both win in all three seeds. Rule part 2 depends on how "control seed-to-seed change" is measured: SD 0.00117 → helps; range 0.00212 → unclear; team to decide and report both. Resume gaps 0.000069–0.000099. Seed 1338 branch 1.0 attempt 1 segfaulted (exit 139) during `torch.compile` after resume; identical retry succeeded. Results `docs/results/full_3b_s1338/`, `full_3b_s1339/`, summary `docs/results/THREE_SEEDS.md`, plots `docs/figures/full_3b_s133*/`. Checkpoint hashes verified after copy to Emily's Mac; all instances destroyed. Remaining: decide the spread reading, final report.
- **2026-12-13 — Leonard, `leonard/early-ple` (implementation commit `6577e51`):** implemented the optional early PLE layout, reusing Amir’s `9afcfad` architecture and Muon changes. Updated `model.py`, `train.py`, `muon.py`, `scripts/train.sh`, `scripts/check_starter.py`, `tests/test_ple_layout.py` and added `docs/EARLY_PLE_EXPERIMENT.md`. Starter check, 54 CPU tests and frozen reference check passed on macOS; early and uniform models both have 146,496,016 parameters. Remaining: review, GPU compatibility and a matched pilot after resource allocation; no GPU run. Development checkout: `/private/tmp/miniple-leo-early-ple`.

- **2026-12-13 — Leonard, `leonard/early-ple` (handoff draft):** added a GPU handoff and explicit pilot settings in `docs/EARLY_PLE_EXPERIMENT.md`. Static inspection confirmed launcher forwarding; no GPU or data check on Emily’s machine has been performed. Remaining: review and freeze code with team agreement, verify data, agree budget and run a bounded GPU check before any pilot.

- **2026-12-14 — Emily, `leonard/early-ple`:** ran Leonard's early PLE layout (`ce1d508`, `PLE_LAYOUT=early`, seed 1337, full 3B from scratch; pilot skipped by team choice for time, first ~250 steps checked by hand) on Vast machine 141714 (RTX 3090, 350 W), about 86k tok/s, about 10.3 h. The log confirms PLE widths 80×9 / 48×9. Official CE 3.00810 vs the uniform seed-1337 control 3.00895 (−0.00085, better) and Amir's 3.00960; just under the common target 3.00824. All four benchmarks are within one standard error of the control. One seed, smaller than the control seed SD 0.00117, and the control used `41b0166`, so code versions differ. Logs and scores in `docs/results/early_ple/`; checkpoint (SHA-256 0da2bb6b…6c17f8) in `~/miniple_full_runs/early_ple` on Emily's Mac. Instance destroyed after backup.