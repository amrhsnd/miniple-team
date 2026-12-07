import json
import matplotlib.pyplot as plt

TARGET = 3.0082439556717873   # the score to beat, from the assignment

# the four pilot runs, each with a label for the legend
runs = {
    "linear (uninterrupted)": "runs/pilot_linear",
    "a = 1.0 (branch)": "runs/pilot_branch_1.0",
    "a = 0.7 (branch)": "runs/pilot_branch_0.7",
    "a = 0.5 (branch)": "runs/pilot_branch_0.5",
}

fig, (full, zoom) = plt.subplots(1, 2, figsize=(12, 4.5))  # two panels side by side

for label, folder in runs.items():        # repeat for each run
    tokens = []
    losses = []
    for line in open(folder + "/metrics.jsonl"):
        record = json.loads(line)
        if record["event"] == "validation":
            tokens.append(record["tokens"] / 1e9)
            losses.append(record["loss"])
    full.plot(tokens, losses, marker="o", label=label)
    zoom.plot(tokens, losses, marker="o", label=label)

# Find where the cooldown starts, from the first line of the control's diary
first = json.loads(open("runs/pilot_linear/metrics.jsonl").readline())
cooldown_start = first["schedule"]["stage1_scheduled_tokens"] / 1e9

for panel in (full, zoom):
    panel.axvline(cooldown_start, color="gray", linestyle=":", label="cooldown starts")
    panel.set_xlabel("Training tokens (billions)")
    panel.set_ylabel("Validation loss")

full.axhline(TARGET, color="red", linestyle="--", label="target 3.008")
full.set_title("Whole run")
zoom.set_title("Cooldown only (zoomed)")
zoom.set_xlim(cooldown_start - 0.01, None)   # show only from the cooldown onwards
zoom.set_ylim(3.49, 3.60)                    # zoom in on the scores
full.legend()
plt.tight_layout()
plt.savefig("plot_test.png")
print("saved plot_test.png")