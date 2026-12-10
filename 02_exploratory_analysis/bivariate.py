"""Step 2 (part 2) - Bivariate analysis: correlations of the numeric variables with high_traffic."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "recipe_cleaned.csv"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
cols = ["calories", "carbohydrate", "sugar", "protein", "servings", "high_traffic"]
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



cmap = LinearSegmentedColormap.from_list("slate_pink", ["#4F6D7A", "#A9BCC6", "#F7F4F4", main, "#7D4E57"])  # diverging: slate (negative) - white (0) - dusty pink (positive)

print("=" * 60, "\n1. PEARSON CORRELATION (pairwise complete rows)")
print(df[cols].corr().round(2).to_string())

corr = df[cols].corr()
fig, ax = plt.subplots(figsize=(8, 6.8))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1, center=0, square=True,
            linewidths=2, linecolor="white", annot_kws={"fontsize": 9},
            cbar_kws={"shrink": 0.7, "label": "Pearson r"}, ax=ax)
ax.collections[0].colorbar.outline.set_visible(False)
ax.tick_params(length=0)
ax.tick_params(axis="y", rotation=0)
ax.grid(False)
top = add_title(fig, "Correlation between variables", "Pearson r, pairwise complete rows (nutrients: n = 893)")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "correlation_heatmap.png", dpi=120)

print("=" * 60, "\n1b. SPEARMAN CORRELATION (rank-based; robust to the skew of the nutrients)")
print(df[cols].corr(method="spearman").round(2).to_string())

corr_s = df[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 6.8))
sns.heatmap(corr_s, mask=mask, annot=True, fmt=".2f", cmap=cmap, vmin=-1, vmax=1, center=0, square=True,
            linewidths=2, linecolor="white", annot_kws={"fontsize": 9},
            cbar_kws={"shrink": 0.7, "label": "Spearman ρ"}, ax=ax)
ax.collections[0].colorbar.outline.set_visible(False)
ax.tick_params(length=0)
ax.tick_params(axis="y", rotation=0)
ax.grid(False)
top = add_title(fig, "Correlation between variables (rank-based)", "Spearman ρ, pairwise complete rows (nutrients: n = 893)")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "correlation_heatmap_spearman.png", dpi=120)

grey = "#B0B7BE"  # not-high traffic
d = df.dropna(subset=["calories"]).assign(traffic=lambda x: x["high_traffic"].map({1: "high", 0: "not high"}))
order = d.groupby("category")["calories"].median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(10, 7))
sns.stripplot(data=d, y="category", x="calories", hue="traffic", order=order, hue_order=["high", "not high"],
              palette={"high": main, "not high": grey}, jitter=0.3, size=4, alpha=0.8, log_scale=(True, False), ax=ax)
ax.set(xlabel="calories (kcal)", ylabel="")
ax.grid(axis="y", visible=False)
ax.legend(title="traffic", frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
sns.despine(ax=ax, left=True)
top = add_title(fig, "Calories by category and traffic", f"{len(d)} recipes with calorie data, one point per recipe; categories ordered by median calories; log x axis")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "strip_calories_category_traffic.png", dpi=120)

fig, ax = plt.subplots(figsize=(10, 7))
sns.boxplot(data=d, y="category", x="calories", hue="traffic", order=order, hue_order=["high", "not high"],
            palette={"high": main, "not high": grey}, saturation=1, width=0.6, linewidth=1, linecolor=text,
            log_scale=(True, False), flierprops={"marker": "o", "markersize": 3, "markerfacecolor": "white", "markeredgecolor": text}, ax=ax)
ax.set(xlabel="calories (kcal)", ylabel="")
ax.grid(axis="y", visible=False)
ax.legend(title="traffic", frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
sns.despine(ax=ax, left=True)
top = add_title(fig, "Calories by category and traffic", "Box = interquartile range, line = median, whiskers = 1.5 IQR; log x axis")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "box_calories_category_traffic.png", dpi=120)

ct = pd.crosstab(df["category"], df["high_traffic"]).rename(columns={1: "high", 0: "not high"})[["high", "not high"]]
share = ct.div(ct.sum(axis=1), axis=0).sort_values("high", ascending=False)
ct = ct.loc[share.index]
labels = ct.astype(str) + "\n(" + (share * 100).round().astype(int).astype(str) + "%)"
fig, ax = plt.subplots(figsize=(6, 7.5))
sns.heatmap(share, annot=labels, fmt="", cmap=LinearSegmentedColormap.from_list("pink", ["white", main, "#7D4E57"]),
            vmin=0, vmax=1, linewidths=2, linecolor="white", annot_kws={"fontsize": 9},
            cbar_kws={"shrink": 0.6, "label": "share of recipes in the category"}, ax=ax)
ax.collections[0].colorbar.outline.set_visible(False)
ax.tick_params(length=0)
ax.set(xlabel="traffic", ylabel="")
top = add_title(fig, "Traffic by category", f"All {len(df)} recipes: count (share within category)")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "heatmap_category_traffic.png", dpi=120)

from scipy.stats import chi2_contingency

ct = pd.crosstab(df["servings"], df["high_traffic"]).rename(columns={1: "high", 0: "not high"})[["high", "not high"]]
share = ct.div(ct.sum(axis=1), axis=0)
labels = ct.astype(str) + "\n(" + (share * 100).round().astype(int).astype(str) + "%)"
fig, ax = plt.subplots(figsize=(6, 4.5))
sns.heatmap(share, annot=labels, fmt="", cmap=LinearSegmentedColormap.from_list("pink", ["white", main, "#7D4E57"]),
            vmin=0, vmax=1, linewidths=2, linecolor="white", annot_kws={"fontsize": 9},
            cbar_kws={"shrink": 0.8, "label": "share of recipes"}, ax=ax)
ax.collections[0].colorbar.outline.set_visible(False)
ax.tick_params(length=0)
ax.tick_params(axis="y", rotation=0)
ax.set(xlabel="traffic", ylabel="servings")
top = add_title(fig, "Traffic by servings", f"All {len(df)} recipes: count (share within servings)")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "heatmap_servings_traffic.png", dpi=120)

print("=" * 60, "\n4. SERVINGS vs TRAFFIC")
print(ct.assign(share_high=share["high"].round(3)).to_string())
res = chi2_contingency(ct)
print(f"Chi-square test of independence: chi2 = {res.statistic:.2f}, dof = {res.dof}, p-value = {res.pvalue:.3f}")

print("=" * 60, "\n5. TESTS vs TRAFFIC")
ct_cat = pd.crosstab(df["category"], df["high_traffic"])
res = chi2_contingency(ct_cat)
print(f"category vs high_traffic - chi-square test of independence: chi2 = {res.statistic:.1f}, dof = {res.dof}, p-value = {res.pvalue:.1e}")

from scipy.stats import mannwhitneyu

rows = []
for col in ["calories", "carbohydrate", "sugar", "protein"]:
    hi = df.loc[df["high_traffic"] == 1, col].dropna()
    lo = df.loc[df["high_traffic"] == 0, col].dropna()
    res = mannwhitneyu(hi, lo)
    rows.append({"variable": col, "median high": hi.median(), "median not high": lo.median(),
                 "n high": len(hi), "n not high": len(lo), "U": res.statistic, "p-value": res.pvalue})
mw = pd.DataFrame(rows).set_index("variable").round({"median high": 2, "median not high": 2, "p-value": 4})
print(mw.to_string())
