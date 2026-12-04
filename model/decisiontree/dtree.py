"""
Landslide detection in North-East India (NER) using a Decision Tree classifier
WITH EXPLAINABILITY (XAI).

Workflow
  1. Load the FULL training set (ner_train.csv) - no hold-out split.
  2. Stratified K-fold cross-validation:
       - GridSearchCV (K-fold) picks the hyper-parameters
       - Nested CV gives an unbiased performance estimate
       - Out-of-fold predictions give CV confusion matrix / ROC
  3. Retrain the best model on ALL training data.
  4. Evaluate on the independent set ner_synthetic_test.csv.
  5. Explainability (Section 8):
       - Tree visualization  (plot_tree, full structure)
       - Decision path       (decision_path, rules followed per prediction)
       - Feature importance  (feature_importances_ + permutation importance)
       - Rule extraction     (human-readable IF-THEN rules)
       - SHAP                (shap.TreeExplainer: global + local)
       - LIME                (LimeTabularExplainer: local)
  6. Save every report, plot, prediction file and the model to OUT_DIR.

Extra requirements:  pip install shap lime
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import matplotlib.pyplot as plt
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, cross_val_predict)
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_auc_score,
                             RocCurveDisplay, PrecisionRecallDisplay)

# ------------------------------------------------------------------ #
# 1. Paths & settings
# ------------------------------------------------------------------ #
TRAIN_PATH = r"C:\Users\hp\OneDrive\Desktop\Study Material\MTech\ML\LS Pred\dataset\ner_train.csv"
TEST_PATH = r"C:\Users\hp\OneDrive\Desktop\Study Material\MTech\ML\LS Pred\dataset\ner_synthetic_test.csv"
OUT_DIR = r"C:\Users\hp\OneDrive\Desktop\Study Material\MTech\ML\LS Pred\model\decisiontree"
XAI_DIR = os.path.join(OUT_DIR, "explainability")      # all XAI outputs go here
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(XAI_DIR, exist_ok=True)

RANDOM_STATE = 42
K_FOLDS = 5
TARGET = "landslide"
DROP_COLS = [TARGET, "neg_type", "date", "lat", "lon", "aspect_deg"]
CLASS_NAMES = ["No landslide", "Landslide"]


class Tee:
    """Print to console and to a report file at the same time."""
    def __init__(self, path):
        self.console, self.file = sys.stdout, open(path, "w", encoding="utf-8")
    def write(self, msg):
        self.console.write(msg); self.file.write(msg)
    def flush(self):
        self.console.flush(); self.file.flush()


sys.stdout = Tee(os.path.join(OUT_DIR, "full_report.txt"))


def save_fig(name, folder=OUT_DIR):
    plt.tight_layout()
    plt.savefig(os.path.join(folder, name), dpi=200, bbox_inches="tight")
    plt.close()


def df_to_md(d, floatfmt="{:.4f}"):
    """Small DataFrame -> markdown table (no 'tabulate' dependency)."""
    cols = list(d.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in d.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                 for v in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ #
# 2. Load training data (all of it is used)
# ------------------------------------------------------------------ #
df = pd.read_csv(TRAIN_PATH)
print("=" * 70, "\nTRAINING DATA\n" + "=" * 70)
print("Shape:", df.shape)
print("Class distribution:\n", df[TARGET].value_counts(), "\n")
print("Missing values:", df.isna().sum().sum())

X = df.drop(columns=DROP_COLS)
y = df[TARGET]
FEATURES = list(X.columns)
print("Features used:", FEATURES, "\n")

# ------------------------------------------------------------------ #
# 3. K-fold cross-validated hyper-parameter search
# ------------------------------------------------------------------ #
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 3, 4, 5, 6],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 3, 5],
    "ccp_alpha": [0.0, 0.005, 0.01, 0.02],
}
cv = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE)
base = DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)

# refit=True (default): after the K-fold search, the best parameters are
# RETRAINED on the entire training set.
grid = GridSearchCV(base, param_grid, cv=cv, scoring="f1", n_jobs=-1, refit=True)
grid.fit(X, y)
model = grid.best_estimator_

print("=" * 70, f"\n{K_FOLDS}-FOLD CROSS-VALIDATION (TRAIN)\n" + "=" * 70)
print("Best parameters:", grid.best_params_)
print(f"Best CV F1 (grid search): {grid.best_score_:.3f}\n")

# Nested CV: hyper-parameter search inside each outer fold -> unbiased estimate
outer_cv = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE + 1)
inner = GridSearchCV(base, param_grid, cv=cv, scoring="f1", n_jobs=-1)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
nested = cross_validate(inner, X, y, cv=outer_cv, scoring=scoring)
print("Nested CV (unbiased estimate, mean +/- std over outer folds):")
nested_summary = {}
for m in scoring:
    s = nested[f"test_{m}"]
    nested_summary[m] = {"mean": float(s.mean()), "std": float(s.std()),
                         "folds": [float(v) for v in s]}
    print(f"  {m:10s}: {s.mean():.3f} +/- {s.std():.3f}")
print()

# Out-of-fold predictions with the chosen model
oof_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
oof_pred = (oof_prob >= 0.5).astype(int)
print("Out-of-fold classification report (all training data):\n",
      classification_report(y, oof_pred, target_names=CLASS_NAMES))
print("Out-of-fold ROC-AUC:", round(roc_auc_score(y, oof_prob), 3), "\n")

pd.DataFrame(grid.cv_results_).sort_values("rank_test_score").to_csv(
    os.path.join(OUT_DIR, "cv_results.csv"), index=False)
pd.DataFrame({"y_true": y, "oof_pred": oof_pred, "oof_prob": oof_prob}).to_csv(
    os.path.join(OUT_DIR, "cv_oof_predictions.csv"), index=False)

# Training-set (resubstitution) accuracy of the retrained model, for reference
print("Retrained model - accuracy on its own training data:",
      round(accuracy_score(y, model.predict(X)), 3), "\n")

# ------------------------------------------------------------------ #
# 4. Feature importance
# ------------------------------------------------------------------ #
importance = (pd.Series(model.feature_importances_, index=FEATURES)
              .sort_values(ascending=False))
print("Feature importance:\n", importance[importance > 0], "\n")
importance.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"),
                  header=["importance"])

# ------------------------------------------------------------------ #
# 5. Independent test on ner_synthetic_test.csv
# ------------------------------------------------------------------ #
print("=" * 70, "\nEXTERNAL TEST: ner_synthetic_test.csv\n" + "=" * 70)
test_df = pd.read_csv(TEST_PATH)
print("Shape:", test_df.shape)

missing = [c for c in FEATURES if c not in test_df.columns]
if missing:
    raise ValueError(f"Test file is missing training features: {missing}")

X_test = test_df[FEATURES]
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = model.predict(X_test)

out = test_df.copy()
out["pred_landslide"] = y_pred
out["pred_prob"] = y_prob
out.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

test_metrics = {}
has_labels = TARGET in test_df.columns
if has_labels:
    y_test = test_df[TARGET]
    print("Class distribution:\n", y_test.value_counts(), "\n")
    test_metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
    }
    if y_test.nunique() == 2:
        test_metrics["roc_auc"] = roc_auc_score(y_test, y_prob)
    for k, v in test_metrics.items():
        print(f"Test {k:10s}: {v:.3f}")
    print("\nClassification report:\n",
          classification_report(y_test, y_pred, labels=[0, 1],
                                target_names=CLASS_NAMES, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred, labels=[0, 1]))
else:
    print(f"No '{TARGET}' column in the test file -> predictions only.")
    print("Predicted class counts:\n", pd.Series(y_pred).value_counts())

# ------------------------------------------------------------------ #
# 6. Plots
# ------------------------------------------------------------------ #
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y, oof_pred),
                       display_labels=["No LS", "LS"]).plot(ax=ax, cmap="Blues")
ax.set_title(f"CV Confusion Matrix ({K_FOLDS}-fold, out-of-fold)")
save_fig("cv_confusion_matrix.png")

fig, ax = plt.subplots(figsize=(5, 4))
RocCurveDisplay.from_predictions(y, oof_prob, ax=ax, name="Out-of-fold")
ax.set_title("CV ROC Curve")
save_fig("cv_roc_curve.png")

fig, ax = plt.subplots(figsize=(7, 4))
ax.boxplot([nested_summary[m]["folds"] for m in scoring], labels=scoring)
ax.set_title("Nested CV scores per outer fold")
ax.set_ylabel("Score")
save_fig("nested_cv_scores.png")

fig, ax = plt.subplots(figsize=(7, 5))
importance[importance > 0].sort_values().plot(kind="barh", ax=ax, color="teal")
ax.set_title("Feature Importance (Decision Tree)")
save_fig("feature_importance.png")

fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(model, feature_names=FEATURES, class_names=["No LS", "LS"],
          filled=True, rounded=True, fontsize=9, ax=ax)
save_fig("decision_tree.png")

if has_labels:
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred, labels=[0, 1]),
                           display_labels=["No LS", "LS"]).plot(ax=ax, cmap="Blues")
    ax.set_title("Test Confusion Matrix (synthetic)")
    save_fig("test_confusion_matrix.png")

    if y_test.nunique() == 2:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax)
        ax.set_title("Test ROC Curve (synthetic)")
        save_fig("test_roc_curve.png")

        fig, ax = plt.subplots(figsize=(5, 4))
        PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=ax)
        ax.set_title("Test Precision-Recall Curve (synthetic)")
        save_fig("test_pr_curve.png")

# ------------------------------------------------------------------ #
# 7. Save metrics + model
# ------------------------------------------------------------------ #
with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
    json.dump({
        "best_params": grid.best_params_,
        "grid_search_cv_f1": grid.best_score_,
        "nested_cv": nested_summary,
        "oof_roc_auc": roc_auc_score(y, oof_prob),
        "external_test": {k: float(v) for k, v in test_metrics.items()},
    }, f, indent=2)

model_path = os.path.join(OUT_DIR, "landslide_dt_model.joblib")
joblib.dump({"model": model, "features": FEATURES}, model_path)

# ================================================================== #
# 8. EXPLAINABILITY (XAI)
# ================================================================== #
print("\n" + "=" * 70, "\nEXPLAINABILITY (XAI)\n" + "=" * 70)

X_test = X_test.reset_index(drop=True)
y_test_arr = test_df[TARGET].reset_index(drop=True) if has_labels else None
y_prob = np.asarray(y_prob)
y_pred = np.asarray(y_pred)
tree_ = model.tree_

md = []                                   # lines of explainability_report.md
md.append("# Explainability Report - Landslide Decision Tree (NER)\n")
md.append(f"- Best parameters: `{grid.best_params_}`")
md.append(f"- Tree depth: {model.get_depth()}, leaves: {model.get_n_leaves()}")
md.append(f"- Features: {', '.join(FEATURES)}")
md.append(f"- Training rows: {len(X)}, external test rows: {len(X_test)}")
md.append("- Note: the model uses `class_weight='balanced'`, so node class "
          "probabilities/values are class-weighted, not raw counts.\n")

# ---------- 8.1 Tree visualization ------------------------------------
print("\n[8.1] Tree visualization")
fig, ax = plt.subplots(figsize=(max(22, model.get_n_leaves() * 1.6), 12))
plot_tree(model, feature_names=FEATURES, class_names=["No LS", "LS"],
          filled=True, rounded=True, impurity=True, fontsize=9, ax=ax)
ax.set_title("Full decision-making structure of the tree")
save_fig("01_tree_full_structure.png", XAI_DIR)

tree_text = export_text(model, feature_names=FEATURES, show_weights=True)
with open(os.path.join(XAI_DIR, "01_tree_text.txt"), "w", encoding="utf-8") as f:
    f.write(tree_text)
md += ["## 1. Tree visualization",
       "Full structure: `01_tree_full_structure.png`. Each node shows the split "
       "rule, impurity, samples, class values and majority class. Text version:\n",
       "```", tree_text, "```\n"]

# ---------- 8.2 Feature importance ------------------------------------
print("[8.2] Feature importance")
imp_df = pd.DataFrame({"feature": FEATURES,
                       "impurity_importance": model.feature_importances_})
has_perm = has_labels and y_test_arr.nunique() == 2
if has_perm:
    perm = permutation_importance(model, X_test, y_test_arr, scoring="f1",
                                  n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1)
    imp_df["permutation_f1_drop"] = perm.importances_mean
    imp_df["permutation_std"] = perm.importances_std
imp_df = imp_df.sort_values("impurity_importance", ascending=False)
imp_df.to_csv(os.path.join(XAI_DIR, "02_feature_importance_full.csv"), index=False)

ncols = 2 if has_perm else 1
fig, axes = plt.subplots(1, ncols, figsize=(7 * ncols, 5), squeeze=False)
d1 = imp_df[imp_df.impurity_importance > 0].sort_values("impurity_importance")
axes[0, 0].barh(d1.feature, d1.impurity_importance, color="teal")
axes[0, 0].set_title("Impurity-based (feature_importances_)")
if has_perm:
    d2 = imp_df.sort_values("permutation_f1_drop").tail(max(len(d1), 5))
    axes[0, 1].barh(d2.feature, d2.permutation_f1_drop,
                    xerr=d2.permutation_std, color="darkorange")
    axes[0, 1].set_title("Permutation importance (F1 drop, external test)")
save_fig("02_feature_importance.png", XAI_DIR)
md += ["## 2. Feature importance",
       "Impurity importance (`feature_importances_`) = share of total impurity "
       "reduction contributed by each feature. Permutation importance (when test "
       "labels exist) = drop in F1 when that feature is shuffled; it is "
       "model-agnostic and not biased towards high-cardinality features.\n",
       df_to_md(imp_df), "\n", "Plot: `02_feature_importance.png`\n"]
print(imp_df.head(10).to_string(index=False))

# ---------- 8.3 Rule extraction (IF-THEN) -----------------------------
print("\n[8.3] Rule extraction")


def extract_rules(clf, feature_names, class_names):
    t = clf.tree_
    rules = []

    def recurse(node, conds):
        if t.children_left[node] != t.children_right[node]:      # internal node
            fname = feature_names[t.feature[node]]
            thr = t.threshold[node]
            recurse(t.children_left[node], conds + [f"{fname} <= {thr:.4f}"])
            recurse(t.children_right[node], conds + [f"{fname} > {thr:.4f}"])
        else:                                                      # leaf
            val = t.value[node][0]
            p = val / val.sum()
            cls = int(np.argmax(p))
            rules.append({
                "leaf_id": node,
                "rule": " AND ".join(conds) if conds else "(always)",
                "predicted_class": class_names[cls],
                "p_landslide": float(p[1]),
                "n_samples": int(t.n_node_samples[node]),
            })

    recurse(0, [])
    return pd.DataFrame(rules)


rules_df = extract_rules(model, FEATURES, CLASS_NAMES)
rules_df = rules_df.sort_values("p_landslide", ascending=False)
rules_df.to_csv(os.path.join(XAI_DIR, "03_rules.csv"), index=False)

rule_lines = []
for _, r in rules_df.iterrows():
    rule_lines.append(f"IF {r['rule']}\n   THEN {r['predicted_class']} "
                      f"(P(landslide)={r['p_landslide']:.3f}, "
                      f"samples={r['n_samples']}, leaf={r['leaf_id']})\n")
with open(os.path.join(XAI_DIR, "03_rules.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(rule_lines))
print(f"{len(rules_df)} rules saved (03_rules.txt / 03_rules.csv)")
md += ["## 3. Rule extraction (IF-THEN)",
       "Each leaf of the tree is one human-readable rule, sorted by landslide "
       "probability. Files: `03_rules.txt`, `03_rules.csv`.\n", "```",
       "\n".join(rule_lines), "```\n"]

# ---------- pick representative test samples --------------------------
# TP / TN / FP / FN (if labels) else most- and least-likely landslide.
samples = {}                                  # name -> row position in X_test


def first_idx(mask, order_desc=True, by=None):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None
    if by is not None:
        idx = idx[np.argsort(by[idx])[::-1] if order_desc else np.argsort(by[idx])]
    return int(idx[0])


if has_labels:
    yt = y_test_arr.values
    cand = {
        "TP_correct_landslide": first_idx((yt == 1) & (y_pred == 1), True, y_prob),
        "TN_correct_no_landslide": first_idx((yt == 0) & (y_pred == 0), False, y_prob),
        "FP_false_alarm": first_idx((yt == 0) & (y_pred == 1), True, y_prob),
        "FN_missed_landslide": first_idx((yt == 1) & (y_pred == 0), False, y_prob),
    }
else:
    cand = {
        "highest_risk": first_idx(np.ones(len(X_test), bool), True, y_prob),
        "lowest_risk": first_idx(np.ones(len(X_test), bool), False, y_prob),
    }
samples = {k: v for k, v in cand.items() if v is not None}
print("\nSamples selected for local explanations:", samples)
md += ["## Samples used for local explanations (rows of the test file)",
       df_to_md(pd.DataFrame({"case": list(samples), "test_row": list(samples.values()),
                              "pred_prob": [y_prob[i] for i in samples.values()]})),
       "\n"]

# ---------- 8.4 Decision path -----------------------------------------
print("\n[8.4] Decision path")


def decision_path_text(clf, x_row):
    """Human-readable rules followed by one sample (uses decision_path())."""
    x_df = pd.DataFrame([x_row.values], columns=FEATURES)
    node_indicator = clf.decision_path(x_df)
    leaf = int(clf.apply(x_df)[0])
    nodes = node_indicator.indices[node_indicator.indptr[0]:node_indicator.indptr[1]]
    lines = []
    for n in nodes:
        if n == leaf:
            val = clf.tree_.value[n][0]
            p = val / val.sum()
            lines.append(f"  => LEAF {n}: predicted '{CLASS_NAMES[int(np.argmax(p))]}' "
                         f"(P(landslide)={p[1]:.3f})")
            continue
        f_idx = clf.tree_.feature[n]
        thr = clf.tree_.threshold[n]
        v = x_df.iloc[0, f_idx]
        sign = "<=" if v <= thr else ">"
        lines.append(f"  node {n}: {FEATURES[f_idx]} = {v:.4f} {sign} {thr:.4f}")
    return "\n".join(lines), [int(n) for n in nodes]


dp_blocks = []
for name, i in samples.items():
    txt, nodes = decision_path_text(model, X_test.iloc[i])
    actual = f", actual={int(y_test_arr[i])}" if has_labels else ""
    block = (f"[{name}] test row {i}: predicted={int(y_pred[i])} "
             f"(P={y_prob[i]:.3f}){actual}\n{txt}\n")
    dp_blocks.append(block)

    # highlight the path on the tree plot
    fig, ax = plt.subplots(figsize=(max(22, model.get_n_leaves() * 1.6), 12))
    arts = plot_tree(model, feature_names=FEATURES, class_names=["No LS", "LS"],
                     filled=False, rounded=True, fontsize=9, ax=ax)
    for node_id, art in zip(range(tree_.node_count), arts):
        if node_id in nodes:
            art.get_bbox_patch().set_facecolor("#ffd54f")
            art.get_bbox_patch().set_edgecolor("red")
    ax.set_title(f"Decision path - {name} (test row {i})")
    save_fig(f"04_decision_path_{name}.png", XAI_DIR)

with open(os.path.join(XAI_DIR, "04_decision_paths.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(dp_blocks))
print("\n".join(dp_blocks))
md += ["## 4. Decision path",
       "For each selected prediction, `decision_path()` returns the nodes visited "
       "from root to leaf. Highlighted paths: `04_decision_path_<case>.png`.\n",
       "```", "\n".join(dp_blocks), "```\n"]

# Per-sample leaf assignment for the entire test set (handy for audits)
leaf_ids = model.apply(X_test)
pd.DataFrame({"test_row": np.arange(len(X_test)), "leaf_id": leaf_ids,
              "pred": y_pred, "pred_prob": y_prob}).merge(
    rules_df[["leaf_id", "rule"]], on="leaf_id", how="left").to_csv(
    os.path.join(XAI_DIR, "04_test_rows_to_rules.csv"), index=False)

# ---------- 8.5 SHAP ---------------------------------------------------
print("\n[8.5] SHAP")
try:
    import shap

    explainer = shap.TreeExplainer(model)
    raw = explainer.shap_values(X_test)

    # Normalise output across shap versions -> (n_samples, n_features) for class 1
    if isinstance(raw, list):
        sv = np.asarray(raw[1])
    else:
        raw = np.asarray(raw)
        sv = raw[:, :, 1] if raw.ndim == 3 else raw
    ev = np.atleast_1d(explainer.expected_value)
    base_val = float(ev[1] if len(ev) > 1 else ev[0])

    shap_df = pd.DataFrame(sv, columns=FEATURES)
    shap_df.to_csv(os.path.join(XAI_DIR, "05_shap_values_test.csv"), index=False)
    mean_abs = (shap_df.abs().mean().sort_values(ascending=False)
                .rename("mean_abs_shap").reset_index()
                .rename(columns={"index": "feature"}))
    mean_abs.to_csv(os.path.join(XAI_DIR, "05_shap_mean_abs.csv"), index=False)

    # global: beeswarm + bar
    plt.figure()
    shap.summary_plot(sv, X_test, feature_names=FEATURES, show=False)
    plt.title("SHAP summary (class = Landslide, external test)")
    save_fig("05_shap_summary_beeswarm.png", XAI_DIR)

    plt.figure()
    shap.summary_plot(sv, X_test, feature_names=FEATURES, plot_type="bar", show=False)
    save_fig("05_shap_summary_bar.png", XAI_DIR)

    # dependence plots for top 3 features
    for feat in mean_abs.feature.head(3):
        plt.figure()
        shap.dependence_plot(feat, sv, X_test, feature_names=FEATURES,
                             show=False, interaction_index=None)
        save_fig(f"05_shap_dependence_{feat}.png", XAI_DIR)

    # local: waterfall + force-style table per selected sample
    shap_local_lines = []
    for name, i in samples.items():
        exp = shap.Explanation(values=sv[i], base_values=base_val,
                               data=X_test.iloc[i].values, feature_names=FEATURES)
        plt.figure()
        shap.plots.waterfall(exp, show=False, max_display=12)
        save_fig(f"05_shap_waterfall_{name}.png", XAI_DIR)

        contrib = (pd.DataFrame({"feature": FEATURES, "value": X_test.iloc[i].values,
                                 "shap": sv[i]})
                   .assign(abs_shap=lambda d: d.shap.abs())
                   .sort_values("abs_shap", ascending=False).head(8)
                   .drop(columns="abs_shap"))
        shap_local_lines.append(
            f"[{name}] test row {i}: base value={base_val:.3f}, "
            f"sum(SHAP)={sv[i].sum():.3f}, model output={base_val + sv[i].sum():.3f}\n"
            + contrib.to_string(index=False) + "\n")

    with open(os.path.join(XAI_DIR, "05_shap_local.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(shap_local_lines))
    print(mean_abs.head(10).to_string(index=False))
    md += ["## 5. SHAP (`shap.TreeExplainer`)",
           "SHAP assigns each feature a contribution (in probability units for the "
           "Landslide class) so that base value + sum of contributions = model output. "
           "Positive SHAP pushes towards Landslide, negative towards No landslide.\n",
           "**Global importance (mean |SHAP|):**\n", df_to_md(mean_abs), "",
           "Plots: `05_shap_summary_beeswarm.png`, `05_shap_summary_bar.png`, "
           "`05_shap_dependence_<feature>.png` (top 3 features).\n",
           "**Local explanations** (waterfall plots `05_shap_waterfall_<case>.png`):\n",
           "```", "\n".join(shap_local_lines), "```\n",
           "Raw values: `05_shap_values_test.csv`.\n"]
except ImportError:
    print("SHAP not installed -> skipped (pip install shap)")
    md += ["## 5. SHAP", "_Skipped: `shap` is not installed (`pip install shap`)._\n"]
except Exception as e:                                   # keep the run alive
    print("SHAP failed:", repr(e))
    md += ["## 5. SHAP", f"_Failed: `{e!r}`_\n"]

# ---------- 8.6 LIME ---------------------------------------------------
print("\n[8.6] LIME")
try:
    from lime.lime_tabular import LimeTabularExplainer

    lime_explainer = LimeTabularExplainer(
        training_data=X.values, feature_names=FEATURES,
        class_names=CLASS_NAMES, mode="classification",
        discretize_continuous=True, random_state=RANDOM_STATE)

    def predict_fn(arr):                         # LIME passes numpy; model wants names
        return model.predict_proba(pd.DataFrame(arr, columns=FEATURES))

    lime_rows, lime_lines = [], []
    n_feat = min(10, len(FEATURES))
    for name, i in samples.items():
        exp = lime_explainer.explain_instance(
            X_test.iloc[i].values, predict_fn, num_features=n_feat,
            labels=(1,), num_samples=5000)
        exp.save_to_file(os.path.join(XAI_DIR, f"06_lime_{name}.html"))
        fig = exp.as_pyplot_figure(label=1)
        fig.set_size_inches(8, 5)
        plt.title(f"LIME - {name} (test row {i})")
        save_fig(f"06_lime_{name}.png", XAI_DIR)

        items = exp.as_list(label=1)
        for rule, w in items:
            lime_rows.append({"case": name, "test_row": i, "condition": rule,
                              "weight_towards_landslide": w})
        lime_lines.append(
            f"[{name}] test row {i}: model P(landslide)={y_prob[i]:.3f}, "
            f"LIME local P={exp.predict_proba[1]:.3f}\n"
            + "\n".join(f"   {w:+.4f}  {r}" for r, w in items) + "\n")

    pd.DataFrame(lime_rows).to_csv(os.path.join(XAI_DIR, "06_lime_weights.csv"),
                                   index=False)
    print("\n".join(lime_lines))
    md += ["## 6. LIME (`LimeTabularExplainer`)",
           "LIME fits a simple local linear model around one prediction using "
           "perturbed samples. Positive weight = pushes towards Landslide, "
           "negative = towards No landslide. Interactive versions: "
           "`06_lime_<case>.html`; plots: `06_lime_<case>.png`; table: "
           "`06_lime_weights.csv`.\n", "```", "\n".join(lime_lines), "```\n",
           "_LIME is stochastic and local; weights can vary slightly between runs "
           "and should be read together with SHAP and the decision path._\n"]
except ImportError:
    print("LIME not installed -> skipped (pip install lime)")
    md += ["## 6. LIME", "_Skipped: `lime` is not installed (`pip install lime`)._\n"]
except Exception as e:
    print("LIME failed:", repr(e))
    md += ["## 6. LIME", f"_Failed: `{e!r}`_\n"]

# ---------- 8.7 Method comparison + write report ----------------------
md += ["## 7. How the methods complement each other",
       "| Method | Scope | Answers |", "|---|---|---|",
       "| plot_tree / export_text | Global | What is the full decision structure? |",
       "| feature_importances_ / permutation | Global | Which features matter overall? |",
       "| Rule extraction | Global | What exact IF-THEN rules does the model use? |",
       "| decision_path | Local | Which rules fired for this one prediction? |",
       "| SHAP | Global + local | How much did each feature push this prediction (and on average)? |",
       "| LIME | Local | What simple local model approximates this prediction? |\n"]

report_path = os.path.join(XAI_DIR, "explainability_report.md")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(md))
print("\nExplainability report:", report_path)

print("\nAll outputs saved to:", os.path.abspath(OUT_DIR))