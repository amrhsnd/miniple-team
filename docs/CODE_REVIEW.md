# Code review: cooldown exponent

**Commit:** `db9a2ea` · **Reviewer:** emily · **Date:** 7 Dec 2026. \
The only change that affects training is in wsd_lr: during the cooldown (the last 30% of steps), the progress frac (0 to 1) is raised to the power "cooldown-exponent" before the learning rate is computed as: \
**peak × (1 − frac)**. \
Warm-up, the stable phase, the cooldown length, data, batch size and model are untouched.\
The default exponent is 1.0, so the control is exactly the original linear schedule. The rest of the commit is safety plumbing: it rejects non-positive or infinite values, stores the exponent in checkpoints, and refuses to change it in the middle of a cooldown. The pilot's logged learning rates match the formula exactly for 1.0, 0.7 and 0.5.