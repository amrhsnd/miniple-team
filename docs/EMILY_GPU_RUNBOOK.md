# GPU runbook: Track A cooldown pilot

From "instance is ready" to "results saved". One RTX 3090 on Vast.ai, connected with VS Code Remote-SSH. You run everything: the linear control and the three cooldown curves. All of it is in one script, `scripts/emily_training_runs.sh` (on the `emily-training` branch).

## Before you rent (free, on your Mac)

1. **Get the pilot data**, about 0.6 GB in `data/ultrafineweb_pilot`. It is not in Git. Pick one way:
   - Ask Amir for his folder (he prepared it in Colab). Put it in `~/Documents/miniple-team/data/ultrafineweb_pilot`.
   - Or make it yourself on your Mac. It uses CPU and internet, not a GPU:
     ```bash
     cd ~/Documents/miniple-team
     .venv/bin/python -u prepare_data.py --out-dir data/ultrafineweb_pilot --stage1-tokens 210000000 --decay-tokens 90000000 --mix-start-tokens 150000000
     ```
   Either way, check it before renting:
   ```bash
   .venv/bin/python train.py --data-dir data/ultrafineweb_pilot --validate-data-only
   ```
2. **Make a GitHub token** in case VS Code can't pass on your login (step 2 below): GitHub → Settings → Developer settings → Fine-grained tokens → only `amrhsnd/miniple-team`, Contents: read-only. Keep it in your password manager. Never put it in a file or log.

The clock starts when the instance starts. Have this page open before you rent.

## 1. Connect

1. On Vast, copy the instance's SSH line. It looks like `ssh -p 41234 root@123.45.67.89`. Write down the **port** and **IP**.
2. In VS Code: Remote-SSH → Connect to Host → paste the SSH line. Open the folder `/workspace`.
3. Open a terminal (Terminal → New Terminal). Check the GPU:
   ```bash
   nvidia-smi
   ```
   You should see one RTX 3090 with no processes.

## 2. Get the code

```bash
cd /workspace
git clone https://github.com/amrhsnd/miniple-team.git
cd miniple-team
git checkout emily-training
```

If it asks for a password, use the token from "Before you rent" (username: your GitHub name).

## 3. Install

The installer needs Python 3.12 on Linux. Check:
```bash
python3.12 --version
```
If that works:
```bash
bash scripts/install.sh
```
If it says "command not found", get 3.12 with uv first:
```bash
pip install uv
uv python install 3.12
PYTHON_BIN="$(uv python find 3.12)" bash scripts/install.sh
```
The installer ends by printing three things: `2.8.0+cu128`, `2.8.3.post1` and `NVIDIA GeForce RTX 3090`. That means it worked. Then:
```bash
source .venv/bin/activate
python -m pip freeze > environment.txt
```
Takes about 5–15 minutes, mostly downloads.

## 4. Upload the pilot data

On your **Mac**, in a normal Terminal (not the remote one). Use your port and IP:
```bash
cd ~/Documents/miniple-team
scp -P 41234 -r data/ultrafineweb_pilot root@123.45.67.89:/workspace/miniple-team/data/
```
(Or drag the folder into `data/` in VS Code's file list.)

## 5. Run the checks (remote terminal)

```bash
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
python train.py --data-dir data/ultrafineweb_pilot --validate-data-only
```
All should say PASS / OK. If one fails, stop and paste the error into the thread.

## 6. Train

```bash
tmux new -s training
source .venv/bin/activate
bash scripts/emily_training_runs.sh
```

What happens:
1. **Control** (`runs/pilot_linear`): 1,830 updates from scratch. Saves `stage1_end.pt` at update 1,281. About 1–1.5 h.
2. **Three curves** (`runs/pilot_branch_1.0`, `_0.5`, `_0.7`): each loads `stage1_end.pt` and runs the last 549 updates. About 25–35 min each.
3. **Summary**: prints the final validation loss of all four. Lower is better.

To leave it running: press **Ctrl-b**, then **d**. You can close VS Code. To look again later:
```bash
tmux attach -t training
```
If the script stops with an error, it says why. Finished runs are skipped when you run it again.

## 7. Check while it runs

In a second terminal:
```bash
tail -n 5 runs/pilot_linear/train.log
nvidia-smi
```
- The first ~200 updates are your smoke test. You should see `tok/s` (historical runs: ~78,000) and `peak … GiB` well under 24 GB.
- Loss should go down. Errors or `nan` mean stop and ask.
- Each curve's log should say `resumed from runs/pilot_linear/stage1_end.pt at optimizer step 1281`.
- Halfway through the cooldown (update ~1,556), `lr` should be about 3.0e-4 (1.0), 2.3e-4 (0.7) and 1.8e-4 (0.5). All reach 0 at 1,830.

## 8. Save results, then destroy

Make plots on the instance:
```bash
for r in runs/pilot_linear runs/pilot_branch_*; do python loss_plots.py "$r"; done
```
Copy everything except the big checkpoints to your **Mac**:
```bash
cd ~/Documents/miniple-team
rsync -av -e "ssh -p 41234" --exclude '*.pt' root@123.45.67.89:/workspace/miniple-team/runs/ runs/
scp -P 41234 root@123.45.67.89:/workspace/miniple-team/environment.txt runs/
```
Check on your Mac that `runs/emily_pilot_ledger.txt` and each run's `metrics.jsonl` are there. Then **destroy** the instance on Vast (stopping it still bills for disk).

The ledger already has the commit, GPU, data hash, checkpoint hash and wall time for each run. Copy those into the table in `docs/COOLDOWN_EXPERIMENT.md`.

## Time and cost (estimate, $0.21/h)

Based on the historical 3090 log: 18,310 updates in 11 h, about 2.2 s per update. Real speed on your instance can differ.

| Part | GPU time |
|---|---|
| Setup, install, upload, checks | 0.5–1 h |
| Control | 1–1.5 h |
| Three curves | 1.25–1.75 h |
| **Pilot total** | **about 3–4 h, roughly $0.65–0.85** |

The later full experiment (same pattern on `data/ultrafineweb_3b`, 10× longer) is about 11 h for the control plus about 3.5–4 h per curve, so about 22–23 h, roughly $5. Prepare that bigger dataset (about 6 GB) on your Mac too if you can, so you don't pay for GPU time while it downloads.
