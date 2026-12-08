#!/usr/bin/env python3
"""Reproduce the Track A pilot mechanism analysis using only Python's standard library."""
import argparse
import csv
import json
import math
from pathlib import Path
from check_results import audit, require


def factor(index, count, exponent):
    return 0.0 if count == 1 else 1.0 - (index / (count - 1)) ** exponent


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(folders, budget, out):
    report = audit(folders, budget)
    curves, areas, schedule_checks = {}, [], 0
    for run in report["runs"]:
        records = [json.loads(s) for s in (Path(run["folder"]) / "metrics.jsonl").read_text().splitlines() if s.strip()]
        start = records[0]
        schedule, args = start["schedule"], start["args"]
        count, boundary, exponent = schedule["decay_steps"], schedule["stage1_steps"], run["exponent"]
        for row in records:
            if row.get("event") != "train":
                continue
            step = row["step"] - 1  # logged steps are one-based; schedule uses zero-based steps
            require(row["tokens"] == row["step"] * schedule["tokens_per_step"], "train token accounting mismatch")
            if step < schedule["warmup_steps"]:
                expected = (step + 1) / schedule["warmup_steps"]
            elif step < boundary:
                expected = 1.0
            else:
                expected = factor(step - boundary, count, exponent)
            for name in ("lr", "muon_lr"):
                require(math.isclose(row[name], args[name] * expected, rel_tol=1e-10, abs_tol=1e-15),
                        f"{run['role']}: logged {name} differs from schedule at step {row['step']}")
                schedule_checks += 1
        if run["role"] == "uninterrupted":
            continue
        curves[run["role"]] = {r["step"]: r["loss"] for r in records if r.get("event") == "validation"}
        discrete_area = sum(factor(i, count, exponent) for i in range(count))
        linear_area = (count / 2) if count > 1 else 0
        areas.append({"exponent": exponent, "cooldown_steps": count,
                      "sum_lr_multiplier": discrete_area,
                      "mean_lr_multiplier": discrete_area / count,
                      "relative_to_linear": discrete_area / linear_area if linear_area else None,
                      "continuous_mean_a_over_a_plus_1": exponent / (exponent + 1)})
    common = sorted(set.intersection(*(set(curve) for curve in curves.values())))
    require(bool(common), "no common validation steps")
    rows = []
    for step in common:
        control = curves["branch_1.0"][step]
        rows.append({"step": step, "tokens": step * 163840, "linear_ce": control,
                     "a0_7_ce": curves["branch_0.7"][step], "a0_5_ce": curves["branch_0.5"][step],
                     "delta_linear_minus_a0_7": control - curves["branch_0.7"][step],
                     "delta_linear_minus_a0_5": control - curves["branch_0.5"][step]})
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "validation_timeline.csv", rows)
    write_csv(out / "cooldown_lr_exposure.csv", areas)
    result = {"budget": budget, "seed": report["seed"], "logged_optimizer_lr_checks": schedule_checks,
              "timeline": rows, "lr_exposure": areas, "run_audit": report,
              "interpretation_limits": [
                  "A positive delta means the candidate has lower CE at that scheduled validation.",
                  "A sign reversal brackets a change in ordering; it does not locate an exact crossing.",
                  "Sum of LR multipliers measures scheduled LR exposure, not optimizer update distance or effective training time.",
                  "The exponent changes both shape and cumulative LR exposure; this comparison does not separate their effects.",
                  "Early benefit followed by final harm is consistent with premature cooling; this is a hypothesis, not a causal finding.",
                  "One seed and a reduced token budget cannot establish full-run behavior or statistical significance."]}
    (out / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", required=True, choices=("pilot", "full"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", nargs=4, type=Path)
    cli = parser.parse_args()
    try:
        result = analyze(cli.runs, cli.budget, cli.out)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(2, f"ANALYSIS FAILED: {exc}\n")
    print(f"Verified {result['logged_optimizer_lr_checks']} logged optimizer learning rates; wrote {cli.out}")
