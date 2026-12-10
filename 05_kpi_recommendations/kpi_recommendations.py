"""Step 5 - KPI and recommendations (recommendations: markdown only, in kpi_recommendations.ipynb). KPI: share of homepage recipes that are high traffic, per week/month (= precision of the selection).

Initial value (baseline): share of high-traffic recipes in the data (current manual selection).
Expected value with the model: test precision of logistic regression at t = 0.5 (step 4, bootstrap 95% CI).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "recipe_cleaned.csv"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
TARGET = 0.80  # business target
MODEL_PRECISION, MODEL_LO, MODEL_HI = 0.850, 0.782, 0.910  # step 4: logreg t = 0.5, test set, bootstrap 95% CI

main = "#C9929B"  # dusty pink
dark = "#7D4E57"
text = "#3D4651"  # dark grey: all text
muted = "#7A8590"  # light grey: subtitles
grey = "#B0B7BE"
sns.set_theme(style="whitegrid", font="DejaVu Sans", rc={  # font ships with matplotlib, so also in DataCamp
    "text.color": text, "axes.labelcolor": text, "xtick.color": text, "ytick.color": text,
    "axes.edgecolor": "#CFD6DB", "grid.color": "#EDF0F2", "grid.linewidth": 0.8,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9})


def add_title(fig, title, subtitle):
    """Left-aligned bold title with a grey subtitle underneath."""
    h = fig.get_figheight()
    fig.text(0.015, 1 - 0.2 / h, title, ha="left", va="top", fontsize=15, fontweight="bold")
    fig.text(0.015, 1 - 0.55 / h, subtitle, ha="left", va="top", fontsize=10, color=muted)
    return 1 - 0.8 / h


df = pd.read_csv(DATA)
n, n_high = len(df), int(df["high_traffic"].sum())
baseline = n_high / n
print(f"baseline (current selection): {n_high} / {n} = {baseline:.1%}")
print(f"expected with model: {MODEL_PRECISION:.1%} [95% CI {MODEL_LO:.1%}, {MODEL_HI:.1%}]")
print(f"target: >= {TARGET:.0%}")

fig, ax = plt.subplots(figsize=(7, 4))
labels = ["current selection\n(baseline)", "model selection\n(logreg, t = 0.5)"]
values = [baseline, MODEL_PRECISION]
ax.bar(labels, values, width=0.45, color=[grey, main])
ax.errorbar(1, MODEL_PRECISION, yerr=[[MODEL_PRECISION - MODEL_LO], [MODEL_HI - MODEL_PRECISION]],
            color=dark, capsize=6, lw=1.2)
ax.axhline(TARGET, color=text, lw=0.8, ls="--")
ax.text(1.45, TARGET + 0.015, "target 80%", color=text, fontsize=9, ha="right")
for i, v in enumerate(values):
    ax.text(i, v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_ylabel("share of high-traffic recipes")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.grid(axis="x", visible=False)
sns.despine(left=True)
top = add_title(fig, "KPI: share of homepage recipes with high traffic",
                f"baseline: all {n} recipes; model: test set, bar = 95% bootstrap interval")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "kpi_baseline_vs_model.png", dpi=120)
