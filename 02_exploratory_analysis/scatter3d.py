"""Step 2 (part 3) - 3D scatter of carbohydrate, sugar, protein (log10 axes), coloured by high_traffic."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "recipe_cleaned.csv"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
nutrients = ["carbohydrate", "sugar", "protein"]  # x, y, z
main = "#C9929B"  # dusty pink: high traffic
other = "#B0B7BE"  # grey: not high traffic
text = "#3D4651"  # dark grey: all text
muted = "#7A8590"  # light grey: subtitles
sns.set_theme(style="whitegrid", font="DejaVu Sans", rc={  # font ships with matplotlib, so also in DataCamp
    "text.color": text, "axes.labelcolor": text, "xtick.color": text, "ytick.color": text,
    "axes.edgecolor": "#CFD6DB", "grid.color": "#EDF0F2", "grid.linewidth": 0.8,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9})


def add_title(fig, title, subtitle):
    """Left-aligned bold title with a grey subtitle underneath."""
    h = fig.get_figheight()  # place the text in inches from the top, so the spacing is the same for any figure size
    fig.text(0.015, 1 - 0.2 / h, title, ha="left", va="top", fontsize=15, fontweight="bold")
    fig.text(0.015, 1 - 0.55 / h, subtitle, ha="left", va="top", fontsize=10, color=muted)
    return 1 - 0.8 / h  # top of the plotting area


d = df.dropna(subset=nutrients)  # drops the 54 rows with all nutrients missing (n = 893)
n_zero = int((d[nutrients] == 0).any(axis=1).sum())  # log10(0) is undefined: drop rows with a zero (2, in protein)
d = d[(d[nutrients] > 0).all(axis=1)]
logs = np.log10(d[nutrients])
print(f"{len(d)} recipes plotted ({n_zero} with a zero nutrient dropped)")

fig = plt.figure(figsize=(9, 8))
top = add_title(fig, "Carbohydrate, sugar and protein by traffic",
                f"{len(d)} recipes, log10 axes ({n_zero} recipes with 0 g protein dropped)")
ax = fig.add_axes([0.0, -0.04, 0.95, top + 0.04], projection="3d")
groups = [(0, other, "not high", 0.7), (1, main, "high", 0.7)]  # not high first, so the pink points sit on top
for value, color, label, alpha in groups:
    g = logs[d["high_traffic"] == value]
    ax.scatter(g["carbohydrate"], g["sugar"], g["protein"], s=12, color=color, alpha=alpha,
               edgecolors="none", label=f"{label} (n = {len(g)})", depthshade=False)

ticks = np.arange(-2, 3)  # 0.01 ... 100 g
labels = ["0.01", "0.1", "1", "10", "100"]
for axis, col in zip([ax.xaxis, ax.yaxis, ax.zaxis], nutrients):
    lo, hi = np.floor(logs[col].min()), np.ceil(logs[col].max())
    keep = (ticks >= lo) & (ticks <= hi)
    axis.set_ticks(ticks[keep])
    getattr(ax, f"set_{axis.axis_name}lim")(lo, hi)
    axis.set_ticklabels([lab for lab, k in zip(labels, keep) if k])
    axis.set_pane_color((1, 1, 1, 0))
    axis._axinfo["grid"].update(color="#E3E7EA", linewidth=0.8)
ax.set_xlabel("carbohydrate (g, log10)", labelpad=8)
ax.set_ylabel("sugar (g, log10)", labelpad=8)
ax.set_zlabel("protein (g, log10)", labelpad=6)
ax.view_init(elev=20, azim=-55)
ax.set_box_aspect(None, zoom=0.95)
ax.legend(title="traffic", loc="upper right", bbox_to_anchor=(1.0, 0.95), frameon=False, markerscale=2)

fig.savefig(FIG / "scatter3d_nutrients_traffic.png", dpi=120)
