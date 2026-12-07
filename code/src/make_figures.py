#!/usr/bin/env python3
"""Data figures for the manuscript. All values are measured from project files (see comments)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.frameon": False,
                     "pdf.fonttype": 42, "figure.dpi": 150})
C = {"blue": "#1f5fa8", "orange": "#d9822b", "green": "#3a8f5c", "red": "#b8433a", "grey": "#8a8f98", "teal": "#2a9d9d"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# Fig: nearest-neighbour QUESTION similarity (TF-IDF word 1-2gram cosine) of 2,000 held-out records to 22,480 pool records
h=[5,26,305,428,362,243,146,112,67,60,53,40,29,22,21,15,18,16,7,22]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.bar(np.arange(20)*0.05+0.025, h, width=0.045, color=C["blue"])
ax.axvline(0.80, color=C["red"], ls="--", lw=1)
ax.text(0.78, 400, "3.3% of records\n$\\geq$ 0.80", color=C["red"], fontsize=8, va="top", ha="right")
ax.set_xlabel("Highest question similarity to any pool record (TF-IDF cosine)")
ax.set_ylabel("Held-out records")
ax.set_xlim(0, 1.0)
save(fig, "fig_neardup")

# Fig: gold answer vs best reference answer in the 300 evaluation contexts (word-overlap Jaccard)
j = [78, 160, 38, 17, 6, 1, 0, 0, 0, 0]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
x = np.arange(10) * 0.1 + 0.05
ax.bar(x, j, width=0.085, color=C["orange"])
ax.set_xlabel("Word-overlap (Jaccard) between gold answer and best reference in context")
ax.set_ylabel("Evaluation items (n = 300)")
ax.annotate("median 0.14;\nno item above 0.5\ngold verbatim in context:\n5 of 300", xy=(0.52, 100), fontsize=8, color="#444")
ax.set_xlim(0, 1)
save(fig, "fig_goldctx")

# Fig: target answer length in training set (answer text only, reasoning block removed; n = 6,000; clipped at 400 words)
h = [2589, 1999, 790, 336, 142, 63, 35, 21, 11, 8, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.bar(np.arange(20) * 20 + 10, h, width=18, color=C["teal"])
ax.set_xlim(0, 200)
ax.set_xlabel("Answer length (words, reasoning block removed)")
ax.set_ylabel("Training examples")
ax.annotate("median 23 words\n10th pct 8, 90th pct 60", xy=(95, 1800), fontsize=8, color="#444")
save(fig, "fig_anslen")

# Fig: merged category distribution (labels lower-cased; collection n = 24,480) and evaluation-set categories
lab = ["Tatabahasa", "Istilah", "Makna", "Lain-lain", "Terjemahan", "Ejaan", "Other labels"]
val = [12771, 3890, 3319, 3200, 566, 378, 356]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
a.barh(lab[::-1], val[::-1], color=C["blue"])
for i, v in enumerate(val[::-1]):
    a.text(v + 150, i, f"{v:,}", va="center", fontsize=7.5)
a.set_xlim(0, 15500)
a.set_xlabel("Records (collection, n = 24,480)")
a.set_title("(a) Collection (labels merged by case)", loc="left", fontsize=8.5)
cat = ["Tatabahasa", "Makna", "Istilah", "Lain-lain", "Terjemahan", "Ejaan"]
cv = [160, 41, 41, 40, 14, 4]
b.barh(cat[::-1], cv[::-1], color=C["green"])
for i, v in enumerate(cv[::-1]):
    b.text(v + 2, i, str(v), va="center", fontsize=8)
b.set_xlabel("Items (evaluation set, n = 300)")
b.set_title("(b) Evaluation set", loc="left", fontsize=8.5)
fig.tight_layout()
save(fig, "fig_categories")

# Fig: answer length by category (collection; median and 90th percentile, words)
cats = ["Tatabahasa", "Istilah", "Makna", "Lain-lain", "Terjemahan", "Ejaan"]
med = [22, 20, 27, 23, 17, 15]; p90 = [66, 49, 64, 72, 40, 50]
fig, ax = plt.subplots(figsize=(5.4, 2.8))
x = np.arange(6); w = 0.38
ax.bar(x - w / 2, med, w, color=C["blue"], label="Median")
ax.bar(x + w / 2, p90, w, color=C["orange"], label="90th percentile")
ax.set_xticks(x, cats, rotation=20, ha="right")
ax.set_ylabel("Answer length (words)")
ax.legend(fontsize=8)
save(fig, "fig_lenbycat")

# Fig: per-category near-duplicate rate (share with question similarity >= 0.80 to a pool record)
cats = ["Tatabahasa\n(1,452)", "Lain-lain\n(173)", "Makna\n(172)", "Istilah\n(144)", "Terjemahan\n(24)", "Ejaan\n(21)"]
rate = [3.7, 4.6, 1.2, 2.1, 0.0, 0.0]
fig, ax = plt.subplots(figsize=(5.4, 2.8))
ax.bar(range(6), rate, color=[C["blue"]] * 4 + [C["grey"]] * 2)
for i, v in enumerate(rate):
    ax.text(i, v + 0.1, f"{v:.1f}", ha="center", fontsize=8)
ax.axhline(3.3, color=C["red"], ls="--", lw=1)
ax.text(5.45, 3.5, "overall 3.3", color=C["red"], fontsize=8, ha="right")
ax.set_xticks(range(6), cats, fontsize=7.5)
ax.set_ylabel("Records with a near-duplicate (%)")
ax.set_ylim(0, 6)
save(fig, "fig_neardup_cat")

# Fig: leakage ladder
labs = ["Same question\n(exact)", "Same answer\n(exact)", "Question sim.\n$\\geq$ 0.90", "Question sim.\n$\\geq$ 0.80", "Question sim.\n$\\geq$ 0.70", "Question sim.\n$\\geq$ 0.50"]
pct = [0.35, 3.6, 1.6, 3.3, 5.1, 12.3]
fig, ax = plt.subplots(figsize=(6.0, 2.8))
cols = [C["teal"]] * 2 + [C["orange"]] * 4
ax.bar(range(6), pct, color=cols)
for i, v in enumerate(pct):
    ax.text(i, v + 0.3, f"{v:g}%", ha="center", fontsize=8)
ax.set_xticks(range(6), labs, fontsize=7.2)
ax.set_ylabel("Held-out records (%)")
ax.set_ylim(0, 15)
save(fig, "fig_ladder")

# Fig: threshold validation - does a similar question carry the same answer?
bl = ["<0.5\n(1,754)", "0.5-0.6\n(93)", "0.6-0.7\n(51)", "0.7-0.8\n(36)", "0.8-0.9\n(34)", "0.9-1.0\n(32)"]
cont = [8.8, 38.7, 39.2, 55.6, 52.9, 65.6]
fig, ax = plt.subplots(figsize=(5.4, 2.8))
ax.bar(range(6), cont, color=[C["grey"]] + [C["blue"]] * 5)
for i, v in enumerate(cont):
    ax.text(i, v + 1.2, f"{v:.1f}", ha="center", fontsize=8)
ax.set_xticks(range(6), bl, fontsize=7.5)
ax.set_xlabel("Question-similarity band (records)")
ax.set_ylabel("Nearest neighbour answer shares\n$\\geq$ 50% of answer words (%)")
ax.set_ylim(0, 80)
save(fig, "fig_bands")

# Fig: training runs (from server logs)
runs = ["v1", "v2", "v3"]
ev = [0.4783, 0.5459, 0.5327]
tr = [np.nan, 0.5641, 0.5508]
mins = [1128 / 60, 1461 / 60, 1522 / 60]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.7))
w = 0.36
xx = np.arange(3)
a.bar(xx - w / 2, ev, w, color=C["blue"], label="Validation loss")
a.bar(xx + w / 2, tr, w, color=C["orange"], label="Final train loss")
a.set_xticks(xx, runs)
a.set_ylim(0.4, 0.6)
a.set_ylabel("Loss")
a.legend(fontsize=8, loc="upper left")
a.set_title("(a) Loss (runs use different data;\nnot comparable)", loc="left", fontsize=8.5)
b.bar(xx, mins, 0.55, color=C["teal"])
for i, m in enumerate(mins):
    b.text(i, m + 0.3, f"{m:.1f}", ha="center", fontsize=8)
b.set_xticks(xx, runs)
b.set_ylabel("Training time (min)")
b.set_title("(b) Wall-clock time (one H200)", loc="left", fontsize=8.5)
b.set_ylim(0, 30)
fig.tight_layout()
save(fig, "fig_training")

# Fig: audit outcomes of the 43-case hard exam, two builds
fig, ax = plt.subplots(figsize=(5.6, 2.4))
builds = ["20--21 Oct build\n(exam-repair-3)", "1 Nov audit\n(evidence-v1 prompt)"]
data = {"Pass": [9, 10], "Review": [24, 28], "Fail": [10, 3], "Error": [0, 2]}
col = {"Pass": C["green"], "Review": C["orange"], "Fail": C["red"], "Error": C["grey"]}
left = np.zeros(2)
for k, v in data.items():
    ax.barh(builds, v, left=left, color=col[k], label=k)
    for i, (l, x) in enumerate(zip(left, v)):
        if x:
            ax.text(l + x / 2, i, str(x), ha="center", va="center", color="white", fontsize=8.5)
    left += np.array(v)
ax.set_xlabel("Cases (43 per build)")
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.28))
ax.invert_yaxis()
save(fig, "fig_audit")
print("figures written to", OUT, sorted(os.listdir(OUT)))
