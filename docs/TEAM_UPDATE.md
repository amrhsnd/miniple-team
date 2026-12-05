# MiniPLE team update

This is the initial handoff note. Use [PROJECT_STATUS.md](PROJECT_STATUS.md) for current progress, ownership, and coordination; use [COOLDOWN_EXPERIMENT.md](COOLDOWN_EXPERIMENT.md) for the experiment recipe and run ledger.

The cooldown code and the 300M-token pilot dataset are ready. Our next step is to run the pilot on an RTX 3090.

For Track A, we’re testing whether reducing the learning rate faster during the final 30% of training improves the model’s predictions. We’ll compare the original linear curve (exponent 1.0), a faster drop (0.5), and an intermediate curve (0.7). We’ll use the same data and seed and compare final loss on the frozen validation set. Lower loss is better.

## What I’ve done

- Implemented the three curves. All 29 CPU tests passed, and the linear curve matched the original at every one of the 18,310 scheduled updates.
- Prepared the pilot dataset in Colab, downloaded it, and verified the local copy with the trainer. GPU results are pending.
- Added the [experiment guide and run commands](COOLDOWN_EXPERIMENT.md).

## How we can finish early

| Suggested role | First task |
|---|---|
| GPU setup | Copy the prepared pilot dataset to persistent storage on the rented RTX 3090. Run the data verification command, start the linear control, and check speed and memory use during the first 200 updates. |
| Training | Resume each cooldown from the same pre-cooldown checkpoint. This reuses the first 70% of training and gives every curve the same starting point. |
| Evaluation | Prepare the results table while the pilot runs. Record validation loss and GPU time for each run. Compare the resumed and uninterrupted linear runs to check the effect of restarting. |
| Report | Draft the hypothesis and method while training runs. Add the loss curves and results after the full comparison. |

Let’s each pick a role. Once the pilot checks pass, we can prepare the full dataset and run the comparison at 2,999,910,400 tokens per model.
