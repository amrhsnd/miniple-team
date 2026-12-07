# Analysis notes (emily)

## Official score check (pilot)
`scripts/evaluate_loss.py` on `pilot_branch_0.5/final_l3_mix.pt` (CPU, fp32, batch 4):
loss 3.513611 vs training log 3.513821 (difference 0.0002, from GPU bf16 vs CPU fp32).
Checkpoint SHA256 matches `runs/checkpoints.sha256`. Real runs: grade all on the GPU, batch 20.

## Benchmark plan
- **What:** `scripts/evaluate.py` runs four multiple-choice quizzes on each final model: HellaSwag, PIQA, ARC-Easy, ARC-Challenge.
- **Where/when:** on the GPU machine after the real runs, after `pip install -r requirements-eval.txt`.
- **Rule:** never use `--limit` (it only tests a few questions; forbidden for reported scores).
- **Scores to report:** HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`.

## Real or noise: the decision rule
We wrote this rule down before any real run, so we can't bend it after seeing the results.

"Difference" = control score minus candidate score. A positive number means the candidate did better.
(The control is the a = 1.0 branch.)

- **Only one seed (1337):** we report the difference, but we call it *preliminary*. We do not claim the change helps.
- **Three seeds (1337, 1338, 1339):** we say the change *helps* only if:
  1. the candidate wins in all three seeds, and
  2. its average win is bigger than how much the control's score changes from one seed to another.
  If the average difference is zero or negative, the change *does not help*. Anything in between is *unclear*.
- **Restart check:** if stopping and restarting a run (the resume gap) changes the score as much as the difference does, the result is *unclear*.
- **Middle run (a = 0.7):** if its score lands between 1.0 and 0.5, the shape of the curve seems to matter step by step. If not, it doesn't.

## Pilot reading
Resume gap 0.000015. Differences vs control: 0.7 −0.0046, 0.5 −0.0110.
Preliminary, one seed; the pilot is not used to choose settings.