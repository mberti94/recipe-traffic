"""Step 1 (part 2) - Data cleaning: encode the target high_traffic, fix servings labels."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "recipe_site_traffic_synthetic.csv"
OUT = ROOT / "data" / "processed" / "recipe_cleaned.csv"

df = pd.read_csv(RAW)
nutr = ["calories", "carbohydrate", "sugar", "protein"]

print("=" * 60, "\n1. SERVINGS: keep the leading number, check category")
odd = ~df["servings"].str.fullmatch(r"\d+")
print(df.loc[odd, ["recipe", "category", "servings"]].to_string())
print("categories of these rows:", df.loc[odd, "category"].unique())
df["servings"] = df["servings"].str.extract(r"^(\d+)", expand=False).astype(int)
print("after:\n", df["servings"].value_counts().sort_index().to_string())
print("dtype:", df["servings"].dtype)

print("=" * 60, "\n2. CATEGORY: Chicken Breast -> Chicken (original kept as uncleaned_cat)")
df = df.rename(columns={"category": "uncleaned_cat"})
df["category"] = df["uncleaned_cat"].replace({"Chicken Breast": "Chicken"})
print(df["category"].value_counts().to_string())

print("=" * 60, "\n3. HIGH_TRAFFIC (target): 'High' -> 1, missing -> 0")
print("before:\n", df["high_traffic"].value_counts(dropna=False).to_string())
df["high_traffic"] = (df["high_traffic"] == "High").astype(int)
print("after:\n", df["high_traffic"].value_counts().to_string())

print("=" * 60, "\n4. MISSING DATA: high_traffic in rows with missing nutrients")
from scipy.stats import fisher_exact
miss = df[nutr].isna().all(axis=1)
table = pd.crosstab(miss, df["high_traffic"])
print(table.to_string())
print("share high:", df.groupby(miss)["high_traffic"].mean().round(3).to_dict())
res = fisher_exact(table)
print(f"Fisher exact: odds ratio = {res.statistic:.2f}, p-value = {res.pvalue:.3f}")

OUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT, index=False)
print("=" * 60, f"\nsaved {OUT.relative_to(ROOT)}  shape={df.shape}")
