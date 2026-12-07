import json
import os
import sys
import matplotlib.pyplot as plt

TARGET = 3.0082439556717873   # the score to beat, from the assignment

# Read the command line: output folder first, then the run folders
out_dir = sys.argv[1]          # first word: folder to save the pictures in
folders = sys.argv[2:]         # all the other words: the run folders
os.makedirs(out_dir, exist_ok=True)
runs = {folder.rstrip("/").split("/")[-1]: folder for folder in folders}  # label = folder name

# find where the cooldown starts, from the first line of the first run's diary
first = json.loads(open(folders[0] + "/metrics.jsonl").readline())
cooldown_start = first["schedule"]["stage1_scheduled_tokens"] / 1e9

# ---- Main graph: validation loss ----
fig, (full, zoom) = plt.subplots(1, 2, figsize=(12, 4.5))  # two panels side by side
cooldown_losses = []    #every validation score from the cooldown, all runs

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
    for t, l in zip(tokens, losses):      # remember the cooldown scores
        if t >= cooldown_start:
            cooldown_losses.append(l)

for panel in (full, zoom):
    panel.axvline(cooldown_start, color="gray", linestyle=":", label="cooldown starts")
    panel.set_xlabel("Training tokens (billions)")
    panel.set_ylabel("Validation loss")

full.axhline(TARGET, color="red", linestyle="--", label="target 3.008")
full.set_title("Whole run")
zoom.set_title("Cooldown only (zoomed)")
zoom.set_xlim(cooldown_start - 0.01, None)   # show only from the cooldown onwards
low, high = min(cooldown_losses), max(cooldown_losses)   # automatic zoom
margin = (high - low) * 0.1
zoom.set_ylim(low - margin, high + margin)
full.legend()
plt.tight_layout()
plt.savefig(out_dir + "/main_validation_loss.png")
print("saved main_validation_loss.png")

# ---- Supporting graph 1: learning rate actually used ----
peak_lr = first["schedule"]["lr"]       # the top of the hill, read from the diary
plt.figure(figsize=(7, 4))              # start a new, separate picture
for label, folder in runs.items():
    tokens = []
    lr_factor = []
    for line in open(folder + "/metrics.jsonl"):
        record = json.loads(line)
        if record["event"] == "train":
            tokens.append(record["tokens"] / 1e9)
            lr_factor.append(record["lr"] / peak_lr)
    plt.plot(tokens, lr_factor, label=label)

plt.axvline(cooldown_start, color="gray", linestyle=":", label="cooldown starts")
plt.xlabel("Training tokens (billions)")
plt.ylabel("Learning rate (fraction of peak)")
plt.title("Learning-rate schedule actually used")
plt.legend()
plt.tight_layout()
plt.savefig(out_dir + "/support_lr_schedule.png")
print("saved support_lr_schedule.png")

# ---- Supporting graph 2: training loss, one panel per quiz size ----
widths = set()                                   # collect every quiz size that appears
for folder in runs.values():
    for line in open(folder + "/metrics.jsonl"):
        record = json.loads(line)
        if record["event"] == "train":
            widths.add(record["candidate_max"])
widths = sorted(widths)

fig, panels = plt.subplots(1, len(widths), figsize=(5 * len(widths), 4))
for panel, width in zip(panels, widths):         # one panel per quiz size
    for label, folder in runs.items():
        tokens = []
        losses = []
        for line in open(folder + "/metrics.jsonl"):
            record = json.loads(line)
            if record["event"] == "train" and record["candidate_max"] == width:
                tokens.append(record["tokens"] / 1e9)
                losses.append(record["loss"])
        panel.plot(tokens, losses, label=label)
    name = "full vocabulary" if width == 32768 else f"{width:,} candidates"
    panel.set_title("Training loss, " + name)
    panel.set_xlabel("Training tokens (billions)")
    panel.set_ylabel("Training loss")
panels[-1].legend()
plt.tight_layout()
plt.savefig(out_dir + "/support_training_loss.png")
print("saved support_training_loss.png")

# ---- Results table ----
final = {}       # run name -> final validation loss
exponent = {}    # run name -> cooldown exponent
resumed = {}     # run name -> True if it is a branch (started from the saved checkpoint)
for label, folder in runs.items():
    records = [json.loads(line) for line in open(folder + "/metrics.jsonl")]
    start = records[0]                                   # the first line describes the run
    exponent[label] = start["schedule"]["cooldown_exponent"]
    resumed[label] = start["resume"] is not None
    validations = [r for r in records if r["event"] == "validation"]
    final[label] = validations[-1]["loss"]               # the last test score

# The fair control is the a = 1.0 branch: same starting point as the other branches
control = [name for name in runs if resumed[name] and exponent[name] == 1.0][0]
uninterrupted = [name for name in runs if not resumed[name]][0]

table = ["| Run | a | Final validation loss | Difference vs control |",
         "|---|---|---|---|"]
for name in runs:
    difference = final[control] - final[name]           # positive = better than control
    table.append(f"| {name} | {exponent[name]} | {final[name]:.4f} | {difference:+.4f} |")
resume_gap = abs(final[uninterrupted] - final[control])
table.append("")
table.append(f"Control: {control}. Difference = control minus run, so positive means better.")
table.append(f"Resume gap (uninterrupted vs control branch): {resume_gap:.6f}")

open(out_dir + "/summary.md", "w").write("\n".join(table) + "\n")
print("\n".join(table))