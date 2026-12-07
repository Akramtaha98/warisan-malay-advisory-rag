"""Evaluation matrix figure (Fig. 'design'): metrics per arm x context condition, with review status. Run: python fig_design.py -> figures/fig_design.pdf"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
cols = ["A: base,\nno context", "B: base,\ncontext", "C: fine-tuned,\nno context", "D: fine-tuned,\ncontext"]
rows = ["Oracle\n(gold + 2 neighbours)", "Pool-retrieved\n(full collection)", "Gold-removed\n(abstention set)"]
cell = [["not applicable", "chrF, ROUGE-L, token F1;\nexpert rating", "not applicable", "chrF, ROUGE-L, token F1;\nexpert rating"],
        ["chrF (parametric recall);\nexpert rating", "Recall@k, chrF,\nexpert rating", "chrF (parametric recall);\nexpert rating", "Recall@k, chrF,\nexpert rating"],
        ["not applicable", "abstention P/R/F1, false abstention;\nanswerability (1 rater, done);\npassage sufficiency (2 raters, pending)", "not applicable", "abstention P/R/F1, false abstention;\nanswerability (1 rater, done);\npassage sufficiency (2 raters, pending)"]]
col = {0: "#fbe3cc", 1: "#d6e6f5", 2: "#d9efd9"}
fig, ax = plt.subplots(figsize=(11, 4.2)); ax.set_xlim(0, 4.6); ax.set_ylim(0, 3.6); ax.axis("off")
for j, c in enumerate(cols): ax.text(0.9 + j * 0.92 + 0.46, 3.4, c, ha="center", va="center", fontsize=9, weight="bold")
for i, r in enumerate(rows):
    y = 2.35 - i * 1.0; ax.text(0.8, y + 0.4, r, ha="right", va="center", fontsize=9, weight="bold")
    for j in range(4):
        t = cell[i][j]; na = t == "not applicable"
        ax.add_patch(FancyBboxPatch((0.92 + j * 0.92, y), 0.88, 0.8, boxstyle="round,pad=0.01", fc="#f2f2f2" if na else (col[0] if i == 1 and j in (0, 2) else col[i if i != 1 else 1]), ec="#888", lw=0.6))
        ax.text(0.92 + j * 0.92 + 0.44, y + 0.4, t, ha="center", va="center", fontsize=7.2, color="#777" if na else "k")
fig.tight_layout(); fig.savefig("figures/fig_design.pdf")
