"""Step 3 (part 2) - Model development, all features: missing nutrients dropped (A) vs imputed + missing flag (B).

Comparison with 5-fold cross-validation on the training set only (test set untouched until step 4).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "recipe_cleaned.csv"
SEED = 42
NUTRIENTS = ["calories", "carbohydrate", "sugar", "protein"]
FEATURES = ["category", "servings"] + NUTRIENTS

df = pd.read_csv(DATA)

print("=" * 60, "\n1. FEATURES, TARGET, SPLIT (same split as part 1)")
X = df[FEATURES]
y = df["high_traffic"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
miss_train = X_train["calories"].isna()
print(f"train: {len(X_train)} rows, of which {miss_train.sum()} with missing nutrients")
print(f"test:  {len(X_test)} rows, of which {X_test['calories'].isna().sum()} with missing nutrients")


def preprocessor(impute):
    """One-hot category; servings scaled; nutrients log1p + scaled (A) or log1p + median imputation + scaled + missing flag (B)."""
    nutr_steps = [("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]  # log1p: protein has 0s
    if impute:
        nutr_steps.append(("impute", SimpleImputer(strategy="median")))
    nutr_steps.append(("scale", StandardScaler()))
    transformers = [
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
        ("serv", StandardScaler(), ["servings"]),
        ("nutr", Pipeline(nutr_steps), NUTRIENTS),
    ]
    if impute:
        transformers.append(("missing", MissingIndicator(), ["calories"]))  # all 4 nutrients are missing together: one flag
    return ColumnTransformer(transformers)


def make_models(impute):
    return {
        "logreg": Pipeline([("prep", preprocessor(impute)), ("model", LogisticRegression())]),
        "tree": Pipeline([("prep", preprocessor(impute)), ("model", DecisionTreeClassifier(max_depth=3, random_state=SEED))]),
    }


def category_only():
    """Reference from part 1."""
    return {
        "logreg": Pipeline([("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["category"])])),
                            ("model", LogisticRegression())]),
        "tree": Pipeline([("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["category"])])),
                          ("model", DecisionTreeClassifier(max_depth=3, random_state=SEED))]),
    }


def scores(y_true, p):
    pred = (p >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred), "roc_auc": roc_auc_score(y_true, p)}


print("=" * 60, "\n2. 5-FOLD CROSS-VALIDATION ON THE TRAINING SET")
# In each fold: A is fitted on the complete rows only, B and the category-only reference on all rows.
# Scores on two validation subsets: complete rows (all variants can predict) and all rows (A cannot).
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for fold, (tr, va) in enumerate(cv.split(X_train, y_train)):
    Xtr, ytr, Xva, yva = X_train.iloc[tr], y_train.iloc[tr], X_train.iloc[va], y_train.iloc[va]
    complete_tr, complete_va = Xtr["calories"].notna(), Xva["calories"].notna()
    variants = {
        "category only": (category_only(), Xtr, ytr),
        "A: drop": (make_models(False), Xtr[complete_tr], ytr[complete_tr]),
        "B: impute + flag": (make_models(True), Xtr, ytr),
    }
    for variant, (models, Xf, yf) in variants.items():
        for name, model in models.items():
            model.fit(Xf, yf)
            subsets = {"complete rows": (Xva[complete_va], yva[complete_va])}
            if variant != "A: drop":
                subsets["all rows"] = (Xva, yva)
            for subset, (Xs, ys) in subsets.items():
                rows.append({"fold": fold, "variant": variant, "model": name, "validated on": subset,
                             **scores(ys, model.predict_proba(Xs)[:, 1])})

cv_res = pd.DataFrame(rows)
summary = cv_res.groupby(["validated on", "model", "variant"], sort=False)[["accuracy", "precision", "recall", "roc_auc"]]
table = summary.mean().round(3).astype(str) + " ± " + summary.std().round(3).astype(str)
print(table.sort_index().to_string())

print("=" * 60, "\n3. WHAT THE MODELS LEARNED (fitted on the whole training set)")
fitted = {"A": make_models(False), "B": make_models(True)}
for model in fitted["A"].values():
    model.fit(X_train[~miss_train], y_train[~miss_train])
for model in fitted["B"].values():
    model.fit(X_train, y_train)

coefs = {}
for v in ["A", "B"]:
    lr = fitted[v]["logreg"]
    coefs[v] = pd.Series(lr.named_steps["model"].coef_[0], index=lr.named_steps["prep"].get_feature_names_out())
coefs = pd.DataFrame(coefs).round(2)
print("logistic regression coefficients (numeric features: per 1 std of log1p value):")
print(coefs.sort_values("B", ascending=False).to_string())

for v in ["A", "B"]:
    t = fitted[v]["tree"]
    print(f"\ndecision tree {v}:")
    print(export_text(t.named_steps["model"], feature_names=list(t.named_steps["prep"].get_feature_names_out())))
