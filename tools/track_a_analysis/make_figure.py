"""Optional static figure. Requires matplotlib; core analysis has no dependencies."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_cooldown import factor

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--analysis", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
cli = parser.parse_args()
data = json.loads(cli.analysis.read_text())
if data["budget"] != "pilot":
    parser.error("this figure layout is for the pilot; core analysis supports --budget full")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
colors = {1.0: "#303745", 0.7: "#087F8C", 0.5: "#B84B19"}
timeline = data["timeline"]
x = [r["tokens"] / 1e6 for r in timeline]
for exponent, key in ((0.7, "delta_linear_minus_a0_7"), (0.5, "delta_linear_minus_a0_5")):
    y = [r[key] for r in timeline]
    axes[0].plot(x, y, marker="o", color=colors[exponent], label=f"a = {exponent}")
    axes[0].annotate(f"{y[-1]:+.5f}", (x[-1], y[-1]), xytext=(5, -3), textcoords="offset points", fontsize=9)
axes[0].axhline(0, color=colors[1.0], linestyle="--", linewidth=1)
axes[0].set(xlabel="Training tokens (millions)", ylabel="CE(linear branch) − CE(candidate)",
            title="Early benefit reverses before the endpoint", xlim=(240, 314), ylim=(-.015, .025))
axes[0].text(.03, .96, "Above zero: candidate better", transform=axes[0].transAxes, va="top", fontsize=9)
axes[0].legend(loc="lower left", frameon=False)
for area in sorted(data["lr_exposure"], key=lambda r: -r["exponent"]):
    a = area["exponent"]
    n = area["cooldown_steps"]
    axes[1].plot([i / (n - 1) for i in range(n)], [factor(i, n, a) for i in range(n)],
                 color=colors[a], label=f"a = {a}: {area['relative_to_linear']:.1%} of linear LR sum")
axes[1].set(xlabel="Cooldown progress", ylabel="LR / peak LR", title="Faster cooldown also reduces cumulative LR", xlim=(0, 1), ylim=(0, 1.03))
axes[1].legend(frameon=False, fontsize=9)
for ax in axes:
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(alpha=.15)
fig.suptitle(f"Track A {data["budget"]} · seed {data["seed"]} · {data["run_audit"]["runs"][0]["tokens"]:,} tokens", fontsize=13)
fig.text(.5, .015, "Scheduled validation points; connecting lines do not locate an exact crossing. LR sum is not optimizer update distance.", ha="center", fontsize=8)
fig.tight_layout(rect=(0, .04, 1, .95))
cli.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(cli.out, dpi=180)
plt.close(fig)
