"""Step 3 (part 1) - Model development, category only: baseline (logistic regression) vs comparison (decision tree)."""
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "recipe_cleaned.csv"
SEED = 42  # fixed random_state: same split every run

df = pd.read_csv(DATA)

print("=" * 60, "\n1. FEATURES AND TARGET")
X = df[["category"]]  # 2D (DataFrame): scikit-learn expects a table of features, even with one column
y = df["high_traffic"]
print(f"X: {X.shape}, y: {y.shape}, missing in category: {X['category'].isna().sum()}")
print(f"share of high traffic: {y.mean():.3f}")

print("=" * 60, "\n2. TRAIN/TEST SPLIT (80/20, stratified)")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"train: {len(X_train)} rows, share high {y_train.mean():.3f}")
print(f"test:  {len(X_test)} rows, share high {y_test.mean():.3f}")

print("=" * 60, "\n3. PREPROCESSING: one-hot encoding of category (fitted on train only)")
enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
enc.fit(X_train)
print("dummy columns:", list(enc.get_feature_names_out()))
print(pd.DataFrame(enc.transform(X_train.head(3)), columns=enc.get_feature_names_out(), index=X_train.head(3)["category"]).astype(int).to_string())

print("=" * 60, "\n4. SANITY FLOOR: dummy classifier (always the majority class)")
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("predicts always:", dummy.predict(X_train.head(1))[0])

print("=" * 60, "\n5. BASELINE: logistic regression")
logreg = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore")), ("model", LogisticRegression())])
logreg.fit(X_train, y_train)
coef = pd.Series(logreg.named_steps["model"].coef_[0], index=logreg.named_steps["onehot"].get_feature_names_out())
print(f"intercept: {logreg.named_steps['model'].intercept_[0]:.2f}")
print("coefficients (log-odds), sorted:\n", coef.sort_values(ascending=False).round(2).to_string())
cats = pd.DataFrame({"category": sorted(df["category"].unique())})
learned = cats.assign(p_high_logreg=logreg.predict_proba(cats)[:, 1])

print("=" * 60, "\n6. COMPARISON: decision tree")
tree = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore")), ("model", DecisionTreeClassifier(max_depth=3, random_state=SEED))])
tree.fit(X_train, y_train)
print(export_text(tree.named_steps["model"], feature_names=list(tree.named_steps["onehot"].get_feature_names_out())))
learned["p_high_tree"] = tree.predict_proba(cats)[:, 1]

print("=" * 60, "\n7. WHAT THE MODELS LEARNED vs share of high traffic in the training set")
train_share = y_train.groupby(X_train["category"]).mean().rename("share_high_train")
print(learned.set_index("category").join(train_share).sort_values("share_high_train", ascending=False).round(2).to_string())
