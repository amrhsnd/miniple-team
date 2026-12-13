# Early-layer PLE experiment (proposed)

Track A, seed 1337. Hypothesis: allocating more PLE channels to early layers improves fixed-budget next-token validation CE. Compare the uniform model (64 channels per layer) with the early layout (80 channels in layers 1–9, 48 in layers 10–18). Both start from random weights; no cooldown checkpoint is reused. Keep data, seed, optimizer, linear cooldown, token budget and frozen evaluation fixed. An equal or higher candidate CE does not support improvement in that comparison. One seed is preliminary.

The optional `PLE_LAYOUT=early` environment setting is forwarded to `--ple-layout early`; an unset layout retains the uniform default and resumes retain their saved layout. `redistributed` remains Amir’s 48/64/80 across six-layer groups. Parameter counts and CPU checks must be verified before running; use a bounded, matched pilot before considering a full 2,999,910,400-token run and the four benchmarks. No run or GPU allocation is authorized by this document.

| Run | Revision | Seed | Tokens | Data and checkpoint hashes | GPU-hours | Fixed CE | Decision |
|---|---|---:|---:|---|---:|---:|---|
| Uniform control | pending | 1337 | pending | pending | pending | pending | pending |
| Early candidate | pending | 1337 | pending | pending | pending | pending | pending |

Record the exact command, code diff, environment, GPU, all attempts, and artifact paths when a run is actually made. Confirm matching pilot conditions before reusing a control.

## GPU handoff (not yet run)

Before booking compute, review this local branch and freeze a clean commit. Transfer that exact commit to a separate GPU checkout; the uncommitted changes in `/private/tmp` are not on GitHub. Confirm allocation and budget, install the project's environment, and verify the frozen references and pilot data:

```bash
python3 scripts/check_starter.py
python -m unittest discover -s tests -v
python3 scripts/verify_artifacts.py --checkpoints none
(cd data/ultrafineweb_pilot && sha256sum --check ../../docs/pilot_data.sha256)
python train.py --data-dir data/ultrafineweb_pilot --validate-data-only
```

The pilot is a full 299,827,200-token run, not a short smoke test. First carry out a separately bounded GPU compatibility check and confirm finite loss, gradients, optimizer updates, memory and throughput; do not treat that check as a quality result. When the pilot and budget are explicitly agreed, set `GPU_ID` to the allocated device and run in a fresh directory:

```bash
PLE_LAYOUT=early SEED=1337 COOLDOWN_EXPONENT=1.0 \
DATA_DIR=data/ultrafineweb_pilot OUT_DIR=runs/pilot_early_ple \
STAGE1_TOKENS=210000000 DECAY_TOKENS=90000000 \
MIX_START_TOKENS=150000000 WARMUP_TOKENS=1000000 \
bash scripts/train.sh
```

Do not use `scripts/emily_training_runs.sh` for this: it controls cooldown branching, not this scratch architecture experiment. Compare with the existing uninterrupted uniform pilot only after matching data hashes, schedule, seed, evaluation and software; disclose differences. Preserve command, frozen revision, hashes, environment, GPU time, logs and checkpoints. The pilot alone cannot establish equal-3B-token quality.
