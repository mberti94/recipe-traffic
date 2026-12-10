"""Step 1 - Data validation: overview, missing values, dtypes, categories/units."""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "recipe_site_traffic_synthetic.csv"

# Read everything as string first, so pandas does not silently coerce types
df_str = pd.read_csv(RAW, dtype=str, keep_default_na=False)
df = pd.read_csv(RAW)

print("=" * 60, "\n1. OVERVIEW")
print("shape:", df.shape)
print(df.head(10).to_string())
print("\nduplicated rows:", df.duplicated().sum(),
      "| duplicated recipe IDs:", df["recipe"].duplicated().sum())
print(df.describe().T.to_string())

print("=" * 60, "\n2. MISSING VALUES (pandas NaN)")
miss = df.isna().sum()
print(pd.DataFrame({"n_missing": miss, "pct": (100 * miss / len(df)).round(2)}).to_string())
nutr = ["calories", "carbohydrate", "sugar", "protein"]
print("rows with ALL nutrients missing:", df[nutr].isna().all(axis=1).sum(),
      "| with SOME but not all:", (df[nutr].isna().any(axis=1) & ~df[nutr].isna().all(axis=1)).sum())
print("raw string tokens counted as missing:",
      {c: sorted(set(df_str[c][df[c].isna()])) for c in df.columns if df[c].isna().any()})

print("=" * 60, "\n3. DATA TYPES (as inferred by pandas)")
print(df.dtypes.to_string())
for c in df.columns:
    if not pd.api.types.is_numeric_dtype(df[c]):
        num = pd.to_numeric(df[c], errors="coerce")
        bad = df[c][num.isna() & df[c].notna()].unique()
        print(f"{c}: non-numeric values -> {bad[:20]}")

print("=" * 60, "\n4. CATEGORIES AND UNITS")
for c in ["category", "servings", "high_traffic"]:
    print(f"\n{c}:\n", df[c].value_counts(dropna=False).to_string())
print("\nnegative nutrient values:", (df[nutr] < 0).sum().to_dict())
print("zero nutrient values:", (df[nutr] == 0).sum().to_dict())

print("=" * 60, "\n5. CATEGORY vs EXERCISE DESCRIPTION (10 groupings)")
EXPECTED = ["Lunch/Snacks", "Beverages", "Potato", "Vegetable", "Meat",
            "Chicken", "Pork", "Dessert", "Breakfast", "One Dish Meal"]
found = set(df["category"])
print("in data but not in the description:", sorted(found - set(EXPECTED)))
print("in the description but not in data:", sorted(set(EXPECTED) - found))
