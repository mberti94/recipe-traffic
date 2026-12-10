"""Step 4 - Model evaluation: baseline (logistic regression) vs comparison (decision tree) on the test set.

Models: all features, missing nutrients imputed + flag (variant B of step 3). Category-only logistic regression as reference.
Threshold chosen on out-of-fold training predictions (5-fold CV), then applied once to the test set.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "recipe_cleaned.csv"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)
SEED = 42
TARGET_PRECISION = 0.80  # business target
NUTRIENTS = ["calories", "carbohydrate", "sugar", "protein"]
FEATURES = ["category", "servings"] + NUTRIENTS

main = "#C9929B"  # dusty pink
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


def preprocessor():
    nutr = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                     ("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
        ("serv", StandardScaler(), ["servings"]),
        ("nutr", nutr, NUTRIENTS),
        ("missing", MissingIndicator(), ["calories"]),
    ])


def metrics(y_true, p, t=0.5):
    pred = (p >= t).astype(int)
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred), "roc_auc": roc_auc_score(y_true, p)}


df = pd.read_csv(DATA)
X, y = df[FEATURES], df["high_traffic"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

models = {
    "logistic regression": Pipeline([("prep", preprocessor()), ("model", LogisticRegression())]),
    "decision tree": Pipeline([("prep", preprocessor()), ("model", DecisionTreeClassifier(max_depth=3, random_state=SEED))]),
    "category only (ref.)": Pipeline([("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["category"])])),
                                      ("model", LogisticRegression())]),
}

print("=" * 60, "\n1. TEST SET SCORES AT THRESHOLD 0.5 (models fitted on the whole training set)")
proba = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    proba[name] = model.predict_proba(X_test)[:, 1]
test_05 = pd.DataFrame({name: metrics(y_test, p) for name, p in proba.items()}).T
print(f"test set: {len(y_test)} recipes, {y_test.sum()} high ({y_test.mean():.1%})")
print(test_05.round(3).to_string())

print("=" * 60, "\n2. CONFUSION MATRICES (threshold 0.5)")
labels = ["high", "not high"]
cms = {}
for name in ["logistic regression", "decision tree"]:
    cms[name] = confusion_matrix(y_test, (proba[name] >= 0.5).astype(int), labels=[1, 0])
    print(name, "\n", pd.DataFrame(cms[name], index=["true " + l for l in labels], columns=["pred " + l for l in labels]).to_string())

cmap = LinearSegmentedColormap.from_list("pink", ["#F7F4F4", main])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, cbar=False, square=True, linewidths=2, linecolor="white",
                xticklabels=labels, yticklabels=labels, annot_kws={"fontsize": 13}, vmin=0, vmax=len(y_test) / 2, ax=ax)
    ax.set_title(name, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.tick_params(length=0)
    ax.tick_params(axis="y", rotation=0)
top = add_title(fig, "Confusion matrices on the test set", f"threshold 0.5, n = {len(y_test)} recipes")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "confusion_matrices.png", dpi=120)

print("=" * 60, f"\n3. THRESHOLD FOR PRECISION >= {TARGET_PRECISION} (out-of-fold predictions on the training set)")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
chosen, curves = {}, {}
for name in ["logistic regression", "decision tree"]:
    oof = cross_val_predict(models[name], X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    curves[name] = (thr, prec[:-1], rec[:-1])
    ok = prec[:-1] >= TARGET_PRECISION
    if ok.any():
        i = np.argmax(ok)  # lowest threshold reaching the target = highest recall among those
        chosen[name] = thr[i]
        print(f"{name}: threshold {thr[i]:.3f} -> out-of-fold precision {prec[i]:.3f}, recall {rec[i]:.3f}")
    else:
        chosen[name] = 0.5
        print(f"{name}: target not reachable (max out-of-fold precision {prec[:-1].max():.3f}) -> keep threshold 0.5")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, (name, (thr, prec, rec)) in zip(axes, curves.items()):
    ax.plot(thr, prec, color=main, lw=2, drawstyle="steps-post", label="precision")
    ax.plot(thr, rec, color=grey, lw=2, drawstyle="steps-post", label="recall")
    ax.axhline(TARGET_PRECISION, color=text, lw=0.8, ls="--")
    ax.axvline(chosen[name], color=text, lw=0.8, ls=":")
    note = "" if curves[name][1].max() >= TARGET_PRECISION else " (target not reachable)"
    ax.text(chosen[name], 0.03, f" t = {chosen[name]:.2f}{note}", color=text, fontsize=9)
    ax.set_title(name, loc="left", fontsize=11, fontweight="bold")
    ax.set_xlabel("decision threshold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
axes[0].text(0.01, TARGET_PRECISION + 0.015, "target 0.80", color=text, fontsize=9)
axes[1].legend(loc="lower left", frameon=False)
top = add_title(fig, "Precision and recall vs decision threshold",
                "out-of-fold predictions, 5-fold CV on the training set (n = 757)")
fig.tight_layout(rect=(0, 0, 1, top))
fig.savefig(FIG / "precision_recall_threshold.png", dpi=120)

print("=" * 60, "\n4. TEST SET SCORES AT THE CHOSEN THRESHOLDS")
test_t = pd.DataFrame({name: {"threshold": chosen[name], **metrics(y_test, proba[name], chosen[name])} for name in chosen}).T
print(test_t.round(3).to_string())

print("=" * 60, "\n5. UNCERTAINTY: bootstrap 95% interval of test precision (1000 resamples of the test set)")
rng = np.random.default_rng(SEED)
yt = y_test.to_numpy()
for name, t in dict.fromkeys([(n, 0.5) for n in chosen] + list(chosen.items())):  # unique (model, threshold) pairs
    pred = (proba[name] >= t).astype(int)
    boot = []
    for _ in range(1000):
        idx = rng.integers(0, len(yt), len(yt))
        if pred[idx].sum() > 0:
            boot.append(precision_score(yt[idx], pred[idx]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"{name:20s} t = {t:.2f}: precision {precision_score(yt, pred):.3f}  [{lo:.3f}, {hi:.3f}]")
