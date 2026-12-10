"""Step 2 (part 1) - Univariate analysis: histograms of numeric variables, counts of categorical ones."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "recipe_cleaned.csv"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
num = ["calories", "carbohydrate", "sugar", "protein"]
cat = ["category", "servings", "high_traffic"]
units = {"calories": "kcal", "carbohydrate": "g", "sugar": "g", "protein": "g"}
main = "#C9929B"  # dusty pink: all bars and histograms
dark = "black"  # mean/median lines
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


print("=" * 60, "\n1. NUMERIC VARIABLES: mean, median, std (missing rows excluded)")
stats = df[num].agg(["count", "mean", "median", "std"]).T.round(2)
print(stats.to_string())

titles = {"count": "Distribution of nutrients per recipe", "density": "Distribution of nutrients per recipe (normalised)"}


def plot_hists(stat, log=False):
    """Histograms of the numeric variables; stat="count" or "density" (area = 1); log=True: log x axis, zeros dropped."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, col in zip(axes.flat, num):
        x = df[col].dropna()
        if log:
            x = x[x > 0]
        sns.histplot(x, bins=40, stat=stat, color=main, edgecolor="white", linewidth=0.6, alpha=0.9, log_scale=log, ax=ax)
        ax.axvline(x.mean(), color=dark, lw=1.2, label="mean")
        ax.axvline(x.median(), color=dark, lw=1.2, ls=(0, (4, 2)), label="median")
        ax.set_xlabel(f"{col} ({units[col]})", labelpad=6)
        ax.set_ylabel(f"density (1/{units[col]})" if stat == "density" else "")
        ax.text(0.03 if log else 0.97, 0.94, f"mean {x.mean():.1f}\nmedian {x.median():.1f}\nstd {x.std():.1f}\nn = {len(x)}",
                transform=ax.transAxes, ha="left" if log else "right", va="top", fontsize=8.5, linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.6,rounding_size=0.4", facecolor="white", edgecolor="#DDE3E7", alpha=0.9))
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="both", length=0)
        sns.despine(ax=ax, left=True)
    axes.flat[0].legend(loc="center left" if log else "center right", frameon=False)
    subtitle = f"{len(df[num].dropna())} recipes with complete nutrient data, 40 bins"
    if log:
        subtitle = "Log-spaced bins on a log x axis; recipes with value 0 are dropped"
    top = add_title(fig, titles[stat] + (" on a log x axis" if log else ""), subtitle)
    fig.tight_layout(rect=(0, 0, 1, top), h_pad=2.5, w_pad=2.5)
    return fig


plot_hists("count").savefig(FIG / "histograms_numeric.png", dpi=120)
plot_hists("density").savefig(FIG / "histograms_numeric_density.png", dpi=120)
plot_hists("count", log=True).savefig(FIG / "histograms_numeric_log.png", dpi=120)

print("=" * 60, "\n2. CATEGORICAL VARIABLES: counts")
for col in cat:
    vc = df[col].value_counts()
    if col == "servings":
        vc = vc.sort_index()
    print(f"\n{col}:\n", pd.DataFrame({"count": vc, "share": (vc / len(df)).round(3)}).to_string())

fig, axes = plt.subplots(1, 3, figsize=(14, 5), gridspec_kw={"width_ratios": [1.6, 1, 1]})
for ax, col in zip(axes, cat):
    vc = df[col].value_counts()
    if col == "category":
        sns.barplot(x=vc.values, y=vc.index, color=main, saturation=1, width=0.6, ax=ax)
        ax.set(xlabel="", ylabel="", xticks=[])
        ax.margins(x=0.2)
    else:
        sns.barplot(x=vc.index, y=vc.values, color=main, saturation=1, width=0.45, ax=ax)
        ax.set(xlabel=col, ylabel="", yticks=[])
        ax.margins(y=0.12)
    ax.bar_label(ax.containers[0], labels=[f"{v:.0f} ({v / len(df):.0%})" for v in ax.containers[0].datavalues],
                 padding=4, fontsize=9, color=text)
    ax.grid(False)
    ax.tick_params(axis="both", length=0)
    sns.despine(ax=ax, left=True, bottom=(col == "category"))
top = add_title(fig, "Recipes by category, servings and traffic", f"Number of recipes (share of all {len(df)})")
fig.tight_layout(rect=(0, 0, 1, top), w_pad=4)
fig.savefig(FIG / "counts_categorical.png", dpi=120)
