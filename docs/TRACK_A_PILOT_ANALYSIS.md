# Track A pilot: early gains reverse during cooldown

Amir, 2026-12-08. Seed 1337; reduced pilot budget. This is a preliminary observation, not a full-run improvement claim.

## Observed validation curve

The paired reference is the resumed linear branch. Lower CE is better.

| Update | Training tokens | Linear branch | a=0.7 | a=0.5 |
|---|---:|---:|---:|---:|
| 1500 | 245,760,000 | 3.594539 | 3.582964 | 3.574676 |
| 1750 | 286,720,000 | 3.514461 | 3.515842 | 3.519731 |
| 1830 | 299,827,200 | 3.502868 | 3.507483 | 3.513821 |

At update 1500, a=0.5 beats the paired control by **0.019863 nats**. At the endpoint it is **0.010953 nats worse**; a=0.7 is **0.004614 nats worse**. Both candidates change from better to worse between scheduled validations at 1500 and 1750. Those observations bracket a change in ordering; they do not locate an exact crossing. The uninterrupted linear endpoint is 3.502883, giving a resume gap of **0.000015333**.

## Mechanism to investigate

For cooldown multiplier `1 - x**a`, the continuous mean is `a/(a+1)`. Exact sums across the pilot's 549 discrete cooldown updates are:

| a | Sum of LR multipliers | Fraction of linear sum |
|---|---:|---:|
| 1.0 | 274.500000 | 100.0000% |
| 0.7 | 226.148722 | 82.3857% |
| 0.5 | 183.175471 | 66.7306% |

The exponent therefore changes both curve shape and cumulative scheduled LR. These sums use every scheduled update, not sparse logged LR samples. They are not optimizer update distance or effective training time. Early benefit followed by late loss is consistent with premature cooling, but is not proof: optimizer dynamics and the simultaneous data-mixture/full-softmax switch remain relevant. This pilot does not separate those mechanisms or estimate seed variability.

## Evidence and reproduction

Original logs, supplied by Emily, are on `emily/pilot-results` at immutable commit [1055620d7c1b53c6ea4c53f5cc3cd84a1cd59284](https://github.com/amrhsnd/miniple-team/tree/1055620d7c1b53c6ea4c53f5cc3cd84a1cd59284/docs/results/pilot). That artifact commit is not yet merged into main. No duplicate full logs or generated plots are added by this analysis. [Source provenance](../tools/track_a_analysis/pilot_provenance.json) records the four input SHA256s.

From the repository root, extract the existing Git objects into an ignored directory without switching the training checkout:

```bash
git fetch origin
mkdir -p runs/analysis_source
git archive 1055620d7c1b53c6ea4c53f5cc3cd84a1cd59284 docs/results/pilot | tar -x -C runs/analysis_source
P=runs/analysis_source/docs/results/pilot
python3 tools/track_a_analysis/check_results.py --budget pilot --out runs/analysis/pilot "$P/pilot_linear" "$P/pilot_branch_1.0" "$P/pilot_branch_0.7" "$P/pilot_branch_0.5"
python3 tools/track_a_analysis/analyze_cooldown.py --budget pilot --out runs/analysis/pilot_detail "$P/pilot_linear" "$P/pilot_branch_1.0" "$P/pilot_branch_0.7" "$P/pilot_branch_0.5"
python3 tools/track_a_analysis/make_figure.py --analysis runs/analysis/pilot_detail/analysis.json --out runs/analysis/pilot_mechanism.png
```

The first two Python commands need only the standard library; the figure uses existing matplotlib. The complete original logs passed the result checks and **704 logged AdamW/Muon LR comparisons**. All four completion events record 1830 updates and 299,827,200 tokens; the branches start at 1281 with matching logged checkpoint path, configuration, seed and data fingerprint. Seven new unit tests cover valid pilot and synthetic full metadata, bad evidence and incorrect LR logs.

Checkpoint bytes and data binaries were not rehashed here. The operator's hash manifest is evidence of their recorded checks, not independent verification. Official-evaluator and benchmark outputs are separate requirements; there is no completed full-run score in this analysis.

## Full-run handoff and other ideas

Emily reported starting the full linear control in the team update relayed on December 8. Its machine/command/frozen revision and live state have not been independently checked here. Wait for its completion, retain `stage1_end.pt`, and complete the planned paired 1.0/0.7/0.5 branches, within the agreed allocation. Use `--budget full` and actual output directories for the tools. Then use the official GPU batch-20 frozen evaluator and all four benchmarks without `--limit`, as in [the protocol](PROTOCOL.md). Check whether the early-benefit/late-loss pattern recurs at the full budget. Keep the current experiment and scoring fixed.

Track A is broader than cooldown. Amir proposes investigating the following while waiting; neither is implemented, launched or claimed to improve quality:

| Separate possible experiment | What changes | Required comparison |
|---|---|---|
| Peak LR | Scale both optimizer peaks by one declared multiplier, preserving their ratio | New matched scratch control/candidate; same data, geometry, cooldown and exact tokens |
| Warm-up duration | Change warm-up tokens only | New matched scratch control/candidate; fixed peak LRs, mixture boundaries and exact tokens |

Both affect training before the current branching checkpoint and need their own scratch experiments; the existing stage-1 checkpoint cannot isolate either change. Choose one only after the team fixes the hypothesis, candidate value, failure criterion and available GPU budget. CPU inspection/planning can proceed now; additional compute has not been allocated by this handoff. Preserve negative results and all attempted costs. These are proposals, not changes to the preregistered cooldown study.
