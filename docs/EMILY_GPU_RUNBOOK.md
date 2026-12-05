# GPU runbook: Track A cooldown pilot

Run the linear control and three cooldown branches on one allocated RTX 3090 using `scripts/emily_training_runs.sh`. Read [PROJECT_STATUS.md](PROJECT_STATUS.md) first. Use the frozen team tag `pilot-ready-2026-12-05`; record its full commit hash in the run manifest and ledger. GPU allocation and budget must be agreed before renting or launching.

## Before renting

Get Amir's verified `data/ultrafineweb_pilot/` folder (about 620 MB); it is excluded from Git. From your local repository root, verify all seven files:

```bash
(cd data/ultrafineweb_pilot && shasum -a 256 --check ../../docs/pilot_data.sha256)
.venv/bin/python train.py --data-dir data/ultrafineweb_pilot --validate-data-only
```

The full-data downloader installs the 3B corpus, not the pilot. If you cannot obtain the shared pilot, coordinate a reconstruction using the budgets in [COOLDOWN_EXPERIMENT.md](COOLDOWN_EXPERIMENT.md). A different training-file hash is a different dataset: record and review it rather than editing the manifest to pass.

Have access to the private team repository ready through your existing GitHub login or a read-only repository token. Keep credentials outside the repository and logs.

## 1. Connect and get the frozen code

Connect to the allocated Linux machine using its SSH port and address. The examples below use `41234` and `123.45.67.89`; replace both with your allocated connection details. Check `nvidia-smi` and confirm your assigned RTX 3090 is available.

In the remote terminal:

```bash
cd /workspace
git clone --branch pilot-ready-2026-12-05 https://github.com/amrhsnd/miniple-team.git
cd miniple-team
git rev-parse HEAD
git status --short
```

This checks out a fixed tag. Keep this checkout unchanged while training. Record the printed hash in the tracker/run manifest; do not pull new code into it. Other work continues on separate branches or checkouts.

## 2. Install

The installer requires Linux x86_64 and Python 3.12:

```bash
python3.12 --version
bash scripts/install.sh
source .venv/bin/activate
mkdir -p runs data
python -m pip freeze > runs/environment.txt
```

If Python 3.12 is unavailable, install it before running the installer, for example with `uv`:

```bash
pip install uv
uv python install 3.12
PYTHON_BIN="$(uv python find 3.12)" bash scripts/install.sh
source .venv/bin/activate
```

The installer verifies CUDA access and reports PyTorch, FlashAttention, and GPU versions. Installation duration depends on network and wheel availability. Follow [SETUP.md](SETUP.md) if a build is needed.

## 3. Upload and check the pilot

From a terminal on your Mac, in your local repository root:

```bash
scp -P 41234 -r data/ultrafineweb_pilot root@123.45.67.89:/workspace/miniple-team/data/
```

In the remote repository, with `.venv` active:

```bash
python3 scripts/check_starter.py
python -m unittest discover -s tests -v
python3 scripts/verify_artifacts.py --checkpoints none
(cd data/ultrafineweb_pilot && sha256sum --check ../../docs/pilot_data.sha256)
python train.py --data-dir data/ultrafineweb_pilot --validate-data-only
```

Record the machine, GPU identifier, approved budget, frozen commit, environment, exact command, and dataset hashes in the [run manifest](PROJECT_STATUS.md#training-handoff--active-run-manifest). Stop on a failed check and preserve its output.

## 4. Train and monitor

```bash
tmux new -s training
source .venv/bin/activate
GPU_ID=0 bash scripts/emily_training_runs.sh
```

Replace GPU `0` with the allocated ID. The launcher checks the clean checkout, all seven dataset hashes, and CPU data validity before querying the GPU; it prevents two pilot runners sharing the checkout. It writes the command, source commit, hashes, GPU information, environment and per-run wall time under `runs/`.

1. The uninterrupted control, `runs/pilot_linear`, runs 1,830 updates (299,827,200 tokens) and saves `stage1_end.pt` at update 1,281.
2. Branches `runs/pilot_branch_1.0`, `_0.5`, and `_0.7` each resume that same checkpoint and perform 549 more updates (89,948,160 new tokens).
3. The script prints the final frozen validation CE of all four runs. Lower is better. Compare uninterrupted and resumed linear controls before interpreting candidate differences.

The first 200 control updates are the smoke test: inspect memory, finite losses, throughput and both optimizer learning rates. In a second terminal:

```bash
tail -n 5 runs/pilot_linear/train.log
nvidia-smi
```

Each branch should report a resume at optimizer step 1,281. Halfway through cooldown, logged AdamW LR is approximately `3.0e-4` (1.0), `2.3e-4` (0.7), and `1.8e-4` (0.5). All reach zero at update 1,830. Use Ctrl-b then d to detach; reconnect with `tmux attach -t training`.

Finished runs are skipped on rerun. Unfinished runs stop the script to preserve evidence; follow [SETUP.md](SETUP.md#6-resume-your-own-interrupted-run) for deliberate recovery. Record interruptions, replayed tokens, resumed controls, and failed attempts in the experiment ledger; a resumed control must be labelled as such.

## 5. Save all required evidence before releasing the instance

On the GPU machine:

```bash
python loss_plots.py runs/pilot_linear runs/pilot_branch_1.0 runs/pilot_branch_0.5 runs/pilot_branch_0.7
(cd runs && find . -type f -name '*.pt' -print0 | sort -z | xargs -0 sha256sum > checkpoints.sha256)
```

From your Mac's local repository root, copy the complete run directory, including checkpoints, to persistent storage:

```bash
rsync -av -e "ssh -p 41234" root@123.45.67.89:/workspace/miniple-team/runs/ runs/
(cd runs && shasum -a 256 --check checkpoints.sha256)
```

Allow space for several roughly 1.4 GB checkpoints per run. Verify that every run's `metrics.jsonl`, logs, final checkpoint, the common `stage1_end.pt`, `environment.txt`, and `emily_pilot_ledger.txt` are present. Update the tracker and experiment ledger with actual CE, compute, hashes, and persistent artifact locations. Only release the rented machine after verifying the backup. Keep data and checkpoints outside Git.

## Time estimate

The instructor's full assignment control took about 10.6 hours. Pilot training plus three short branches is expected to take a few hours; installation, compilation, transfer, hardware, and cache state affect the total. These are planning estimates, not measured team GPU results. Record actual elapsed time and the provider's actual bill in the ledger. Proceed to the full 3B experiment after the pilot is reviewed.
