#!/usr/bin/env python3
"""Audit four MiniPLE runs without loading checkpoints or using a GPU.

Usage: python3 check_results.py --budget pilot --out pilot_report runs/pilot_*
Use --budget full for the final 3B comparison. Outputs JSON and CSV.
Only completed, matched runs are accepted. No third-party packages required.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

BUDGETS = {"pilot": (1830, 1281), "full": (18310, 12817)}
TOKENS_PER_STEP = 163840


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_run(folder, budget):
    path = Path(folder) / "metrics.jsonl"
    raw = path.read_bytes()
    records = []
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: invalid JSON") from exc
        require(isinstance(record, dict), f"{path}:{number}: expected JSON object")
        records.append(record)
    require(bool(records), f"{path}: empty metrics")
    starts = [r for r in records if r.get("event") == "start"]
    require(len(starts) == 1 and records[0] == starts[0],
            f"{path}: expected one initial start event; reconcile concatenated restarts first")
    start = starts[0]
    args, schedule = start.get("args", {}), start.get("schedule", {})
    require(isinstance(args, dict) and isinstance(schedule, dict), f"{path}: invalid metadata")
    steps, branch_step = BUDGETS[budget]
    expected = {"total_steps": steps, "stage1_steps": branch_step,
                "decay_steps": steps - branch_step, "tokens_per_step": TOKENS_PER_STEP,
                "total_scheduled_tokens": steps * TOKENS_PER_STEP,
                "stage1_scheduled_tokens": branch_step * TOKENS_PER_STEP,
                "decay_scheduled_tokens": (steps - branch_step) * TOKENS_PER_STEP,
                "mix_start_steps": 915 if budget == "pilot" else 9155,
                "warmup_steps": 7 if budget == "pilot" else 62}
    for key, value in expected.items():
        require(schedule.get(key) == value, f"{path}: {key} must be {value} for {budget}")
    require(start.get("total_steps") == steps, f"{path}: inconsistent start budget")
    scale = 1 if budget == "pilot" else 10
    expected_args = {"stage1_tokens": 210000000 * scale,
                     "decay_tokens": 90000000 * scale,
                     "mix_start_tokens": 150000000 * scale,
                     "warmup_tokens": 1000000 * scale,
                     "micro_batch": 20, "grad_accum": 4, "seq_len": 2048,
                     "lr": 0.0006, "muon_lr": 0.0008,
                     "sampled_softmax": "pr360", "full_softmax_at_decay": True,
                     "eval_interval": 250, "eval_sequences": 128}
    for key, value in expected_args.items():
        require(args.get(key) == value, f"{path}: {key} must be {value} for {budget}")
    require(bool(schedule.get("data_fingerprint")), f"{path}: missing data fingerprint")
    require(isinstance(args.get("seed"), int) and not isinstance(args.get("seed"), bool),
            f"{path}: missing integer seed")
    exponent = schedule.get("cooldown_exponent")
    require(exponent in (1.0, 0.7, 0.5) and not isinstance(exponent, bool),
            f"{path}: unexpected exponent {exponent}")
    require(args.get("cooldown_exponent") == exponent, f"{path}: inconsistent exponent")
    require(start.get("resume") == args.get("resume"), f"{path}: inconsistent resume metadata")
    resumed = start.get("resume") is not None
    require(start.get("step") == (branch_step if resumed else 0),
            f"{path}: wrong starting step")
    require(resumed or exponent == 1.0, f"{path}: uninterrupted run must be linear")
    complete = records[-1]
    require(complete.get("event") == "complete", f"{path}: run has not completed")
    require(sum(r.get("event") == "complete" for r in records) == 1,
            f"{path}: multiple completion events")
    validations = [r for r in records if r.get("event") == "validation"]
    require(bool(validations), f"{path}: no validation")
    final = validations[-1]
    for event in (complete, final):
        require(event.get("step") == steps and event.get("tokens") == steps * TOKENS_PER_STEP,
                f"{path}: final validation/completion does not match exact budget")
    require(final.get("full_vocabulary") is True and final.get("sequences") == 128,
            f"{path}: final validation must use full vocabulary and 128 sequences")
    loss = final.get("loss")
    require(isinstance(loss, (int, float)) and not isinstance(loss, bool)
            and math.isfinite(loss) and loss >= 0, f"{path}: invalid final loss")
    model = start.get("model_config")
    require(isinstance(model, dict) and bool(model), f"{path}: missing model configuration")
    require(model.get("max_seq_len") == 2048 and model.get("vocab_size") == 32768,
            f"{path}: unexpected model context/vocabulary")
    role = f"branch_{exponent:.1f}" if resumed else "uninterrupted"
    return {"role": role, "folder": str(folder), "exponent": exponent, "loss": loss,
            "steps": steps, "tokens": steps * TOKENS_PER_STEP,
            "metrics_sha256": hashlib.sha256(raw).hexdigest(),
            "start": start}


def audit(folders, budget):
    runs = [read_run(folder, budget) for folder in folders]
    roles = [r["role"] for r in runs]
    require(len(roles) == 4 and set(roles) == {
        "uninterrupted", "branch_1.0", "branch_0.7", "branch_0.5"},
        "provide exactly four runs: uninterrupted linear and branches 1.0, 0.7, 0.5")
    indexed = {r["role"]: r for r in runs}
    reference = indexed["branch_1.0"]["start"]
    ignored_args = {"out_dir", "resume", "cooldown_exponent", "data_dir"}
    for run in runs:
        start = run["start"]
        require(start["model_config"] == reference["model_config"],
                f"{run['folder']}: model configuration mismatch")
        require({k: v for k, v in start["schedule"].items() if k != "cooldown_exponent"}
                == {k: v for k, v in reference["schedule"].items() if k != "cooldown_exponent"},
                f"{run['folder']}: schedule/data fingerprint/precision mismatch")
        require({k: v for k, v in start["args"].items() if k not in ignored_args}
                == {k: v for k, v in reference["args"].items() if k not in ignored_args},
                f"{run['folder']}: training arguments/seed mismatch")
        if run["role"] != "uninterrupted":
            require(start["resume"] == reference["resume"],
                    f"{run['folder']}: branch checkpoint path mismatch")
    control = indexed["branch_1.0"]["loss"]
    gap = abs(control - indexed["uninterrupted"]["loss"])
    rows = []
    for role in ("uninterrupted", "branch_1.0", "branch_0.7", "branch_0.5"):
        row = {k: v for k, v in indexed[role].items() if k != "start"}
        row["delta_control_minus_run"] = control - row["loss"]
        row["effect_exceeds_resume_gap"] = (abs(row["delta_control_minus_run"]) > gap
                                             if role in ("branch_0.7", "branch_0.5") else None)
        rows.append(row)
    return {"budget": budget, "seed": reference["args"]["seed"],
            "status": "completed matched runs; preliminary single-seed observation",
            "resume_gap": gap, "runs": rows,
            "limitations": ["Trainer validation scores; official evaluator outputs are not checked.",
                            "Matching logged checkpoint paths do not prove identical checkpoint bytes.",
                            "Dataset and checkpoint binaries are not loaded or hash-verified.",
                            "Resume gap is not an estimate of variation across seeds."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", required=True, choices=BUDGETS)
    parser.add_argument("--out", type=Path, required=True, help="output filename prefix")
    parser.add_argument("runs", nargs=4, type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.runs, args.budget)
    except (ValueError, OSError, UnicodeError) as exc:
        parser.exit(2, f"CHECK FAILED: {exc}\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with args.out.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report["runs"][0]))
        writer.writeheader()
        writer.writerows(report["runs"])
    print(report["status"])
    print(f"{'Run':<18} {'CE':>10} {'Control minus run':>19}")
    for row in report["runs"]:
        print(f"{row['role']:<18} {row['loss']:>10.6f} {row['delta_control_minus_run']:>+19.6f}")
    print(f"Resume gap: {report['resume_gap']:.9f}")
    print("Official evaluator, artifact hashes and seed variability still need separate checks.")


if __name__ == "__main__":
    main()
