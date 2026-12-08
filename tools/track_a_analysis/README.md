# Track A result checks

Standard-library tools for completed pilot/full comparisons. These do not launch training, load checkpoints, or call an API.

```bash
python3 tools/track_a_analysis/check_results.py --budget pilot --out runs/analysis/pilot RUN_LINEAR RUN_BRANCH_1.0 RUN_BRANCH_0.7 RUN_BRANCH_0.5
python3 tools/track_a_analysis/analyze_cooldown.py --budget pilot --out runs/analysis/pilot_detail RUN_LINEAR RUN_BRANCH_1.0 RUN_BRANCH_0.7 RUN_BRANCH_0.5
```

Replace the four `RUN_*` arguments with actual run directories. Use `--budget full` after all four full runs finish. Outputs are JSON/CSV; positive delta means the candidate beats the resumed linear control. Checks enforce the proposal's 20×4×2048 geometry, exact budgets, matching model/seed/data fingerprint/arguments and logged checkpoint paths, completed final full-vocabulary validation, and LR formula agreement for both optimizers. The analysis reports the exact discrete cooldown LR sum.

Incomplete runs and concatenated restart sessions are rejected. Reconcile restart segments before using these tools. Matching logged paths is not proof of identical checkpoint bytes; verify binaries separately. Trainer scores do not replace the official frozen evaluator or the full benchmark suite. Resume variation does not estimate seed variation. Full-mode unit coverage uses synthetic metadata, not full training results.

Optional pilot figure, using the existing matplotlib environment:

```bash
python3 tools/track_a_analysis/make_figure.py --analysis runs/analysis/pilot_detail/analysis.json --out runs/analysis/pilot_mechanism.png
python3 -m unittest discover -s tests -p test_track_a_analysis.py -v
```

Generated outputs belong in ignored `runs/`. The compact test fixture contains selected original records, attributed to commit `1055620`; it is not a full log. See [pilot analysis](../../docs/TRACK_A_PILOT_ANALYSIS.md) for findings, immutable sources, exact reproduction instructions and next steps.
