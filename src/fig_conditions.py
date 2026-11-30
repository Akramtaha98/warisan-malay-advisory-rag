"""Grouped bars of chrF by condition and arm, with 95% bootstrap CIs, for the two test splits."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# (mean, lo, hi) copied from the measured scorer output
D = {
 "Cluster-separated split": {
   "No context":      {"Base": (31.2, 30.1, 32.3), "Fine-tuned": (31.4, 29.8, 33.1)},
   "Oracle":          {"Base": (45.8, 43.7, 47.9), "Fine-tuned": (62.9, 59.6, 66.2)},
   "Pool-retrieved":  {"Base": (43.5, 41.5, 45.5), "Fine-tuned": (58.3, 55.2, 61.4)},
   "Gold-removed":    {"Base": (28.8, 27.5, 30.1), "Fine-tuned": (36.0, 34.0, 38.0)}},
 "Document-level split": {
   "No context":      {"Base": (31.6, 30.4, 32.8), "Fine-tuned": (33.6, 31.8, 35.6)},
   "Oracle":          {"Base": (41.5, 39.9, 43.1), "Fine-tuned": (65.2, 61.8, 68.5)},
   "Pool-retrieved":  {"Base": (41.0, 39.2, 42.8), "Fine-tuned": (60.8, 57.5, 64.1)},
   "Gold-removed":    {"Base": (29.1, 27.7, 30.5), "Fine-tuned": (36.1, 34.1, 38.2)}}}
col = {"Base": "#8a9bb0", "Fine-tuned": "#c0612b"}
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
for ax, (title, conds) in zip(axes, D.items()):
    x = np.arange(len(conds)); w = 0.36
    for k, arm in enumerate(("Base", "Fine-tuned")):
        v = np.array([conds[c][arm] for c in conds])
        ax.bar(x + (k - .5) * w, v[:, 0], w, color=col[arm], label=arm, zorder=2)
        ax.errorbar(x + (k - .5) * w, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor="black", lw=.8, capsize=2, zorder=3)
        for xi, m, hi_ in zip(x + (k - .5) * w, v[:, 0], v[:, 2]):
            ax.text(xi, hi_ + 1.2, f"{m:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(list(conds), fontsize=8)
    ax.set_title(title, fontsize=9); ax.set_ylim(0, 80); ax.grid(axis="y", lw=.3, zorder=0)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
axes[0].set_ylabel("chrF (mean, 95% CI)", fontsize=9); axes[0].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig("figures/fig_conditions.pdf"); fig.savefig("figures/fig_conditions.png", dpi=160)
