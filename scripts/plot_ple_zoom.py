# Zoomed comparison of the three PLE layouts: control, Amir (late layers), Leonard (early layers).
# Usage: python scripts/plot_ple_zoom.py OUTPUT_FOLDER
import json
import os
import sys
import matplotlib.pyplot as plt

TARGET = 3.0082439556717873   # the score to beat, from the assignment
out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)

# label: (run folder, official CE from evaluate_loss.py, colour)
runs = {
    "Control (64 everywhere)": ("docs/results/full_3b/full_linear", 3.008948, "tab:blue"),
    "Amir (more PLE late)": ("docs/results/amir_ple/full_ple_redistributed_try2", 3.009601, "tab:green"),
    "Leonard (more PLE early)": ("docs/results/early_ple/full_ple_early", 3.008102, "tab:red"),
}


def validation(folder):
    """Return {tokens in billions: validation loss} from a run's metrics.jsonl."""
    points = {}
    for line in open(folder + "/metrics.jsonl"):
        record = json.loads(line)
        if record["event"] == "validation":
            points[round(record["tokens"] / 1e9, 4)] = record["loss"]
    return points


curves = {label: validation(folder) for label, (folder, _, _) in runs.items()}
control = curves["Control (64 everywhere)"]

fig, (last, diff, bars) = plt.subplots(1, 3, figsize=(16, 4.5))

# Panel 1: only the last 0.3B tokens, so the lines separate
for label, points in curves.items():
    tokens = [t for t in sorted(points) if t >= 2.7]
    last.plot(tokens, [points[t] for t in tokens], marker="o", label=label, color=runs[label][2])
last.axhline(TARGET, color="black", linestyle="--", label="target 3.00824")
last.set_title("Last 0.3B tokens (zoomed)")
last.set_xlabel("Training tokens (billions)")
last.set_ylabel("Validation loss")
last.legend()

# Panel 2: difference from the control at the same point (below 0 = better than control)
for label, points in curves.items():
    if label.startswith("Control"):
        continue
    tokens = [t for t in sorted(points) if t >= 1.0 and t in control]
    diff.plot(tokens, [points[t] - control[t] for t in tokens], marker="o", label=label, color=runs[label][2])
diff.axhline(0, color="tab:blue", label="Control")
diff.axvline(2.1, color="gray", linestyle=":", label="cooldown starts")
diff.set_title("Difference from control (below 0 = better)")
diff.set_xlabel("Training tokens (billions)")
diff.set_ylabel("Run loss minus control loss")
diff.legend()

# Panel 3: official final scores; the y-axis does not start at 0
names = list(runs)
scores = [runs[name][1] for name in names]
bars.bar(range(len(names)), scores, color=[runs[name][2] for name in names])
bars.set_xticks(range(len(names)), [name.split(" (")[0] for name in names])
bars.axhline(TARGET, color="black", linestyle="--", label="target 3.00824")
bars.set_ylim(3.0075, 3.0100)
for i, score in enumerate(scores):
    bars.text(i, score + 0.00005, f"{score:.5f}", ha="center")
bars.set_title("Official final CE (axis starts at 3.0075)")
bars.set_ylabel("Validation CE")
bars.legend()

fig.suptitle("PLE layouts, seed 1337: one seed; seed-to-seed SD of the control is 0.00117")
fig.tight_layout()
fig.savefig(out_dir + "/zoom_comparison.png", dpi=150)
print("saved", out_dir + "/zoom_comparison.png")
