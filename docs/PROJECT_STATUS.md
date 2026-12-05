# Project status and team coordination

Last reviewed: 2026-12-05 (Europe/Rome).

Read this before starting work, including when using an agent. This is the shared source for project progress and ownership. The [experiment guide](COOLDOWN_EXPERIMENT.md) owns the recipe and run ledger; [PROTOCOL.md](PROTOCOL.md) owns scoring rules. Update those documents when their subject changes and link the evidence here.

## Current experiment

Track A: test whether changing the final 30% learning-rate cooldown improves frozen full-vocabulary next-token validation CE at equal training tokens. Compare exponent 1.0 (linear control), 0.5 (candidate), and 0.7 (ablation), with seed 1337 and fixed data. Lower final CE is better.

Stage: pilot preparation. The implementation and local pilot dataset have passed CPU checks. No team GPU training results were found in the reviewed branches or local run directory. This does not establish whether someone has an unreported remote job; the run owner must record it below.

## Completed and verified

| Work | Evidence | Status |
|---|---|---|
| Cooldown implementation and common branching checkpoint | `db9a2ea`; `train.py`, `scripts/train.sh`, `scripts/check_starter.py` | Implemented; linear schedule matched all 18,310 original update factors |
| Experiment recipe and initial handoff | `80c3668`; `COOLDOWN_EXPERIMENT.md`, `TEAM_UPDATE.md` | Recorded |
| Pilot data | Amir's local `data/ultrafineweb_pilot/`; prepared in Colab | Trainer's data-only validation passed; not stored in Git |
| Emily's initial branch launcher | PR #1, merged into `main` at `7f8261d` | Merged; requires an existing control checkpoint |
| Emily's all-in-one pilot launcher and GPU runbook | `origin/emily-training` at `4dcbde3` (also includes `9ea3cd9`) | Fetched and reviewed; not yet merged into `main` |
| CPU verification of team `main` at `7f8261d` | Starter checks, 29 unit tests, frozen artifact verification, pilot data-only validation | All passed on 2026-12-05; no GPU training performed |

These checks do not establish GPU compatibility or a measured quality improvement. Emily's newer launcher has not been exercised on a GPU in this review.

## Before Emily starts training

| Task | Owner | Status / completion condition |
|---|---|---|
| Share this coordination document | Amir / agent in this chat | Documentation prepared on `docs/project-coordination`; needs integration into `main` |
| Integrate Emily's latest launcher and runbook | Unassigned; coordinate with Emily | Review and merge `9ea3cd9` and `4dcbde3`; current `main` has only the earlier launcher |
| Integrate instructor updates | Unassigned | Review `upstream/main` at `99aa2da`, including `9d61d15`; preserve the team's cooldown changes and reconcile reference documentation |
| Verify the integrated training version | Unassigned | Run CPU checks below; validate the actual dataset on the GPU machine before training |
| Confirm GPU allocation, operator, and transfer | Emily is the intended operator; confirmation pending | Record machine, allocated GPU, approved budget, dataset location, and frozen commit below |
| Run and inspect the pilot | Emily, after allocation and handoff | Control and three branches complete; compare uninterrupted/resumed linear CE; retain logs and checkpoints |
| Full experiment and final evaluation | Unassigned; after pilot review | Follow exact-budget recipe, frozen evaluator, and full benchmark suite |
| Final report, plots, and submission artifacts | Unassigned | Filled report/result files with measured evidence; current templates are blank |

Instructor updates matter: the fetched upstream publishes the canonical full dataset and changes the assignment reference CE from historical `3.0081611946225166` to `3.0082439556717873`. Team `main` still has the older documents. Reconcile `AGENTS.md`, protocol, track briefs, templates, and setup together before treating the new reference as the integrated team protocol. The frozen tokenizer/validation remain unchanged. Review source hashes and control requirements before using a supplied baseline.

## Active work and file ownership

Record one row per task. Use `proposed`, `in progress`, `blocked`, `ready for review`, or `done`. Leave unknown owners unassigned; proposed roles are not confirmed assignments.

| Owner | Task | Branch | Files / scope | Status | Next handoff |
|---|---|---|---|---|---|
| Amir / agent in this chat | Integrate Emily + instructor updates; cleanup and verify | `integration/pilot-ready` | Integration across source, setup/protocol, pilot launcher/runbook, tracker; remove superseded handoff and disposable caches | In progress; authorized by Amir | CPU checks and reviewed integration PR; preserve pilot data and reference evidence |
| Amir / agent in this chat | Shared coordination tracker | `docs/project-coordination` | `AGENTS.md`, `README.md`, `docs/TEAM_UPDATE.md`, `docs/PROJECT_STATUS.md` | Ready for review | Review and integrate; no training-code changes |
| Emily | Pilot execution | `emily-training` | Pilot launcher, GPU runbook, remote `runs/pilot_*` artifacts | Proposed; runtime status unconfirmed | Confirm readiness and record run manifest |

No other active ownership has been confirmed. Claim a task before editing overlapping files. Keep this table compact and move completed details into the handoff history.

## Working in parallel

1. Fetch `origin` and read the newest tracker on `origin/main`, plus any shared pending coordination PR. Do not pull into a running training checkout. If remote access fails, disclose that limitation.
2. Use a separate clone or worktree and a task branch. Record owner, scope, files, status, and handoff. Push/share the branch or PR so teammates can see the claim. Check with an existing owner before overlapping edits; tracker rows do not provide mutual exclusion.
3. Give training-code integration one agreed owner at a time. Others can draft reports or evaluation work on separate branches while Emily runs. Propose changes to the hypothesis, data, schedule, or metrics explicitly before implementing them.
4. Merge changes through reviewed PRs. Before merging, check the latest `main` for overlapping changes and preserve all current tracker entries. A fetched branch is not automatically integrated or approved for training.
5. Freeze a clean commit for each run. Keep that checkout, its configuration, and dataset fixed through completion. Changes on `main` do not authorize altering the active experiment. Never overwrite another run or stop someone else's job.
6. At handoff, update ownership, evidence, remaining work, and artifact locations. Record actual outcomes, including failed attempts. Do not mark a run complete from a launcher script or a plan alone.

## Training handoff / active run manifest

Fill this before launch. Repeat the block for a new experiment or materially different configuration; retain previous records in the run ledger. Publishing a manifest does not authorize compute spending.

- Operator and approved GPU budget: **not recorded**.
- Machine / allocated GPU identifier: **not recorded** (never include credentials).
- Frozen clean Git commit: **not selected**. `7f8261d` is the reviewed `main` snapshot, not an agreed launch version.
- Exact launch command and environment versions: **not recorded**.
- Dataset location and hashes of each training file, tokenizer, and validation: **not recorded for the GPU machine**.
- Seed / cooldown exponents: planned `1337` / `1.0`, `0.5`, `0.7`.
- Pilot budget: 1,830 updates, 299,827,200 tokens per model; common checkpoint after 1,281 updates; each resumed branch adds 549 updates (89,948,160 tokens).
- Output paths: planned `runs/pilot_linear` and `runs/pilot_branch_1.0`, `_0.5`, `_0.7`; confirm they are fresh.
- Run state and last observation: **no running job confirmed in this tracker**.
- Raw logs, elapsed compute, evaluation JSON, checkpoint hashes, and persistent artifact location: **pending**.
- Before releasing a rented instance: verify that logs and required checkpoints have been copied to persistent storage. The runbook's log-copy command excludes `.pt` files; archive required checkpoints separately.

## Data and storage

| Dataset | Size | Availability |
|---|---|---|
| Pilot (~300M training tokens) | 619,867,821 bytes: about 620 MB / 591 MiB, including validation, tokenizer, and metadata | Verified on Amir's local machine; transfer separately from Git |
| Full 3B corpus download | 6,019,880,960 bytes: about 6.02 GB / 5.61 GiB across three parts | Instructor release `data-3b-v1`; downloader is on the unmerged upstream branch |

For full data, allow roughly 12 GB if retaining both download parts and extracted data, plus separate space for checkpoints, logs, the environment, and any source caches. Full data is not present locally in the reviewed checkout. Do not replace the pilot directory with full data or reuse its resume fingerprints. Keep data, credentials, and `.pt` files out of Git; share persistent artifact locations and hashes instead.

## CPU checks before a training handoff

From the repository root in the installed environment:

```bash
python3 scripts/check_starter.py
python -m unittest discover -s tests -v
python3 scripts/verify_artifacts.py --checkpoints none
python train.py --data-dir data/ultrafineweb_pilot --validate-data-only
```

For a full run, validate the selected full-data directory and verify canonical training hashes when using the updated instructor reference. These commands do not launch training. Record the checked commit and results; the Mac CPU checks do not replace Linux/CUDA preflight.

## Handoff history

Append concise entries with date, owner, branch/commit or PR, changed files, actual checks, remaining work, and artifact location. Use explicit `pending` values rather than inventing results. The experiment ledger retains per-run scientific evidence.

- **2026-12-05 — Amir / agent, `docs/project-coordination`:** created this tracker; linked it from `AGENTS.md`, `README.md`, and the initial team note. Scope is documentation only. Recorded the verified state of `main` at `7f8261d`, pending Emily/upstream integrations, and measured pilot / published full-download sizes. Local Markdown links, required coordination sections, and whitespace checks passed. Review/merge and the training handoff remain pending. No new GPU run or result is claimed.
