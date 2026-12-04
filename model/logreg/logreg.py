"""
Landslide detection in North-East India (NER) - Logistic Regression
  * K-fold cross-validation + retraining on the full training set
  * Evaluation on an external synthetic test set
  * Explainability: coefficients, odds ratios, importance ranking, SHAP, LIME

Requirements:  pip install shap lime

Usage:
    python train_landslide_logreg_kfold.py
    python train_landslide_logreg_kfold.py --folds 10 --repeats 5 --threshold 0.5
    python train_landslide_logreg_kfold.py --no-explain      # skip SHAP/LIME
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import (StratifiedKFold, RepeatedStratifiedKFold,
                                     GridSearchCV, cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.utils import resample
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, accuracy_score, precision_score,
                             recall_score, f1_score, balanced_accuracy_score,
                             matthews_corrcoef, RocCurveDisplay,
                             PrecisionRecallDisplay, ConfusionMatrixDisplay)

# ----------------------------------------------------------------------------
# Paths / arguments
# ----------------------------------------------------------------------------
BASE = Path(r"C:\Users\hp\OneDrive\Desktop\Study Material\MTech\ML\LS Pred")
parser = argparse.ArgumentParser()
parser.add_argument("--train", default=str(BASE / "dataset" / "ner_train.csv"))
parser.add_argument("--test", default=str(BASE / "dataset" / "ner_synthetic_test.csv"))
parser.add_argument("--out", default=str(BASE / "model" / "logreg"))
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--folds", type=int, default=5, help="K for stratified K-fold")
parser.add_argument("--repeats", type=int, default=10, help="repeats for repeated K-fold")
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--n-boot", type=int, default=500, help="bootstrap resamples for odds-ratio CIs")
parser.add_argument("--no-explain", action="store_true", help="skip SHAP and LIME")
args = parser.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
XAI = OUT / "explainability"
XAI.mkdir(exist_ok=True)


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s)
    def flush(self):
        for st in self.streams: st.flush()


report_file = open(OUT / "report.txt", "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, report_file)

# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
TARGET = "landslide"
train = pd.read_csv(args.train, parse_dates=["date"])
test_cols = pd.read_csv(args.test, nrows=0).columns
test = pd.read_csv(args.test, parse_dates=["date"] if "date" in test_cols else None)

print(f"Train: {train.shape[0]} rows x {train.shape[1]} cols  ({args.train})")
print(f"Test : {test.shape[0]} rows x {test.shape[1]} cols  ({args.test})")
print("Train class balance:\n", train[TARGET].value_counts().to_string(), "\n")
if TARGET in test:
    print("Test class balance:\n", test[TARGET].value_counts().to_string(), "\n")

# ----------------------------------------------------------------------------
# 2. Features (neg_type = leakage, aspect_deg = circular -> sin/cos used)
# ----------------------------------------------------------------------------
DROP = ["lat", "lon", "date", "neg_type", "aspect_deg", TARGET]
features = [c for c in train.columns if c not in DROP]
missing = [c for c in features if c not in test.columns]
if missing:
    sys.exit(f"ERROR: test set is missing feature columns: {missing}")
print("Features used:", features, "\n")

X, y = train[features], train[TARGET]
X_test = test[features]
y_test = test[TARGET] if TARGET in test else None

# ----------------------------------------------------------------------------
# 3. Model + hyper-parameter search with K-fold CV on the FULL training set
# ----------------------------------------------------------------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", max_iter=5000)),
])
param_grid = {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}
cv = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

grid = GridSearchCV(pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=True)
grid.fit(X, y)   # refit=True -> best model is RETRAINED on all training data
model = grid.best_estimator_
best_C = grid.best_params_["clf__C"]
print(f"=== {args.folds}-fold CV grid search ===")
print("Best params:", grid.best_params_)
print(f"Best mean CV ROC-AUC: {grid.best_score_:.3f}\n")
pd.DataFrame(grid.cv_results_)[["param_clf__C", "mean_test_score", "std_test_score", "rank_test_score"]] \
    .to_csv(OUT / "grid_search_results.csv", index=False)

# ----------------------------------------------------------------------------
# 4. Cross-validation performance
# ----------------------------------------------------------------------------
scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "accuracy": "accuracy",
           "balanced_acc": "balanced_accuracy", "precision": "precision",
           "recall": "recall", "f1": "f1"}
cvres = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
fold_df = pd.DataFrame({k.replace("test_", ""): v for k, v in cvres.items() if k.startswith("test_")})
fold_df.index = [f"fold_{i+1}" for i in range(len(fold_df))]
fold_df.loc["mean"] = fold_df.mean()
fold_df.loc["std"] = fold_df.iloc[:-1].std()
fold_df.round(4).to_csv(OUT / "cv_fold_metrics.csv")
print(f"=== Per-fold metrics ({args.folds}-fold) ===")
print(fold_df.round(3).to_string(), "\n")

rcv = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=args.seed)
rep = cross_validate(model, X, y, cv=rcv, scoring="roc_auc", n_jobs=-1)["test_score"]
print(f"Repeated {args.folds}-fold x{args.repeats} ROC-AUC: {rep.mean():.3f} +/- {rep.std():.3f}")

outer = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + 1)
inner = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed + 2)
nested = cross_validate(GridSearchCV(pipe, param_grid, cv=inner, scoring="roc_auc"),
                        X, y, cv=outer, scoring="roc_auc", n_jobs=-1)["test_score"]
print(f"Nested CV ROC-AUC (unbiased): {nested.mean():.3f} +/- {nested.std():.3f}\n")

oof_prob = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
oof_pred = (oof_prob >= args.threshold).astype(int)
print(f"=== Out-of-fold results (threshold={args.threshold}) ===")
print(classification_report(y, oof_pred, target_names=["No landslide", "Landslide"]))
print("Confusion matrix:\n", confusion_matrix(y, oof_pred), "\n")


def summarize(y_true, prob, pred):
    return {
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "mcc": matthews_corrcoef(y_true, pred),
    }


# ----------------------------------------------------------------------------
# 5. Retrained model -> external synthetic test set
# ----------------------------------------------------------------------------
test_prob = model.predict_proba(X_test)[:, 1]
test_pred = (test_prob >= args.threshold).astype(int)

pred_df = test.copy()
pred_df["landslide_prob"] = test_prob
pred_df["landslide_pred"] = test_pred
pred_df.to_csv(OUT / "test_predictions.csv", index=False)

metrics = {
    "best_C": best_C, "folds": args.folds, "threshold": args.threshold,
    "n_train": int(len(train)), "n_test": int(len(test)),
    "cv_grid_best_roc_auc": float(grid.best_score_),
    "repeated_cv_roc_auc_mean": float(rep.mean()), "repeated_cv_roc_auc_std": float(rep.std()),
    "nested_cv_roc_auc_mean": float(nested.mean()), "nested_cv_roc_auc_std": float(nested.std()),
    "out_of_fold": summarize(y, oof_prob, oof_pred),
}

if y_test is not None:
    metrics["external_test"] = summarize(y_test, test_prob, test_pred)
    print("=== External synthetic test set results ===")
    print(classification_report(y_test, test_pred, target_names=["No landslide", "Landslide"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, test_pred))
    for k, v in metrics["external_test"].items():
        print(f"{k:18s}: {v:.3f}")
    print()
else:
    print("Test set has no 'landslide' column -> predictions saved, metrics skipped.\n")

# ----------------------------------------------------------------------------
# 6. Performance plots
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
RocCurveDisplay.from_predictions(y, oof_prob, ax=ax[0], name="Out-of-fold")
ax[0].set_title("ROC (cross-validation)")
PrecisionRecallDisplay.from_predictions(y, oof_prob, ax=ax[1], name="Out-of-fold")
ax[1].set_title("Precision-Recall (cross-validation)")
ConfusionMatrixDisplay.from_predictions(y, oof_pred, ax=ax[2], display_labels=["No LS", "LS"], colorbar=False)
ax[2].set_title("Confusion matrix (cross-validation)")
plt.tight_layout(); plt.savefig(OUT / "cv_results.png", dpi=150); plt.close()

if y_test is not None:
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    RocCurveDisplay.from_predictions(y_test, test_prob, ax=ax[0], name="Synthetic test")
    ax[0].set_title("ROC (external test)")
    PrecisionRecallDisplay.from_predictions(y_test, test_prob, ax=ax[1], name="Synthetic test")
    ax[1].set_title("Precision-Recall (external test)")
    ConfusionMatrixDisplay.from_predictions(y_test, test_pred, ax=ax[2], display_labels=["No LS", "LS"], colorbar=False)
    ax[2].set_title("Confusion matrix (external test)")
    plt.tight_layout(); plt.savefig(OUT / "test_results.png", dpi=150); plt.close()

# ============================================================================
# 7. EXPLAINABILITY
# ============================================================================
print("=" * 70)
print("EXPLAINABILITY")
print("=" * 70)
scaler = model.named_steps["scaler"]
clf = model.named_steps["clf"]


def md_table(df, floatfmt=".3f"):
    """Minimal DataFrame -> markdown table (no extra dependencies)."""
    cols = [df.index.name or "feature"] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v)
                              for v in row.values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# 7a. Coefficient analysis  (model.coef_)
# 7b. Odds ratios           (np.exp(model.coef_))
# 7c. Importance ranking    (rank of |standardised coefficient|)
# ----------------------------------------------------------------------------
coef = pd.Series(clf.coef_[0], index=features)
odds_ratio_sd = np.exp(coef)                      # per +1 standard deviation
odds_ratio_unit = np.exp(coef / scaler.scale_)    # per +1 raw unit of the feature

# Bootstrap CIs (refit the pipeline with the chosen C on resampled training data)
rng_seed = args.seed
boot = []
for b in range(args.n_boot):
    Xb, yb = resample(X, y, stratify=y, random_state=rng_seed + b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mb = clone(model).fit(Xb, yb)
    boot.append(mb.named_steps["clf"].coef_[0])
boot = np.array(boot)
ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5], axis=0)
# The sign of the coefficient is "stable" if the 95% CI excludes 0
significant = (ci_lo > 0) | (ci_hi < 0)

coef_df = pd.DataFrame({
    "coef_std": coef,
    "coef_ci_low": ci_lo,
    "coef_ci_high": ci_hi,
    "odds_ratio_per_SD": odds_ratio_sd,
    "OR_ci_low": np.exp(ci_lo),
    "OR_ci_high": np.exp(ci_hi),
    "odds_ratio_per_unit": odds_ratio_unit,
    "direction": np.where(coef > 0, "raises risk", "lowers risk"),
    "ci_excludes_0": significant,
    "abs_coef": coef.abs(),
})
coef_df["importance_rank"] = coef_df["abs_coef"].rank(ascending=False).astype(int)
coef_df["importance_pct"] = 100 * coef_df["abs_coef"] / coef_df["abs_coef"].sum()
coef_df = coef_df.sort_values("importance_rank")
coef_df.index.name = "feature"
coef_df.round(5).to_csv(XAI / "coefficients_odds_ratios_ranking.csv")

print("\n--- Coefficients, odds ratios and importance ranking ---")
print(f"(standardised coefficients; OR per +1 SD; 95% bootstrap CI from {args.n_boot} resamples)")
print(coef_df[["coef_std", "odds_ratio_per_SD", "OR_ci_low", "OR_ci_high",
               "direction", "ci_excludes_0", "importance_rank", "importance_pct"]]
      .round(3).to_string(), "\n")

# Plot: coefficients with CI | odds-ratio forest plot | importance ranking
order = coef_df.index[::-1]   # most important at the top of barh plots
fig, ax = plt.subplots(1, 3, figsize=(20, 7))
c = coef_df.loc[order]
ax[0].barh(order, c["coef_std"], color=np.where(c["coef_std"] > 0, "tab:red", "tab:blue"),
           xerr=[c["coef_std"] - c["coef_ci_low"], c["coef_ci_high"] - c["coef_std"]], capsize=3)
ax[0].axvline(0, color="k", lw=0.8)
ax[0].set_title("Standardised coefficients (95% bootstrap CI)")
ax[0].set_xlabel("coef  (+ raises / - lowers landslide log-odds)")

ax[1].errorbar(c["odds_ratio_per_SD"], range(len(c)),
               xerr=[c["odds_ratio_per_SD"] - c["OR_ci_low"], c["OR_ci_high"] - c["odds_ratio_per_SD"]],
               fmt="o", color="k", capsize=3)
ax[1].axvline(1, color="r", ls="--", lw=1)
ax[1].set_yticks(range(len(c))); ax[1].set_yticklabels(order)
ax[1].set_xscale("log")
ax[1].set_title("Odds ratio per +1 SD (log scale; 1 = no effect)")
ax[1].set_xlabel("odds ratio")

ax[2].barh(order, c["importance_pct"], color="tab:green")
ax[2].set_title("Importance ranking (|standardised coef|, % of total)")
ax[2].set_xlabel("% of total |coef|")
plt.tight_layout(); plt.savefig(XAI / "coef_oddsratio_importance.png", dpi=150); plt.close()

# ----------------------------------------------------------------------------
# Choose individual test instances to explain (used by SHAP + LIME)
# ----------------------------------------------------------------------------
def pick_cases():
    cases = {}
    p = pd.Series(test_prob, index=range(len(test)))
    if y_test is not None:
        yt = y_test.reset_index(drop=True)
        pr = pd.Series(test_pred)
        tp = p[(yt == 1) & (pr == 1)]
        tn = p[(yt == 0) & (pr == 0)]
        fp = p[(yt == 0) & (pr == 1)]
        fn = p[(yt == 1) & (pr == 0)]
        if len(tp): cases["true_positive_most_confident"] = int(tp.idxmax())
        if len(tn): cases["true_negative_most_confident"] = int(tn.idxmin())
        if len(fp): cases["false_positive_worst"] = int(fp.idxmax())
        if len(fn): cases["false_negative_worst"] = int(fn.idxmin())
    else:
        cases["highest_risk"] = int(p.idxmax())
        cases["lowest_risk"] = int(p.idxmin())
        cases["most_uncertain"] = int((p - 0.5).abs().idxmin())
    return cases


cases = pick_cases()
pd.Series(cases, name="test_row_index").to_csv(XAI / "explained_cases.csv")
print("Instances selected for local explanation (test-set row index):", cases, "\n")

shap_rank_df = None
lime_summary = {}

if args.no_explain:
    print("--no-explain given: skipping SHAP and LIME.\n")
else:
    # ------------------------------------------------------------------------
    # 7d. SHAP  (shap.LinearExplainer) - works in the *standardised* space
    # ------------------------------------------------------------------------
    try:
        import shap
        Xs_train = pd.DataFrame(scaler.transform(X), columns=features)
        Xs_test = pd.DataFrame(scaler.transform(X_test), columns=features)

        masker = shap.maskers.Independent(Xs_train, max_samples=len(Xs_train))  # use ALL training rows as background
        explainer = shap.LinearExplainer(clf, masker)
        sv = explainer.shap_values(Xs_test)
        if isinstance(sv, list):          # older shap versions return a list per class
            sv = sv[1]
        sv = np.asarray(sv)
        base = float(np.ravel(explainer.expected_value)[-1])

        # Sanity check: base + sum(SHAP) must equal the model's log-odds
        logit = clf.decision_function(Xs_test.values)
        err = np.abs(base + sv.sum(axis=1) - logit).max()
        print(f"--- SHAP (LinearExplainer) ---\nbase value (mean log-odds) = {base:.3f}; "
              f"max |base+sum(SHAP) - logit| = {err:.2e}")

        shap_df = pd.DataFrame(sv, columns=features)
        shap_df.insert(0, "base_value", base)
        shap_df["logit"] = logit
        shap_df["landslide_prob"] = test_prob
        shap_df.to_csv(XAI / "shap_values_test.csv", index=False)

        shap_global = pd.DataFrame({
            "mean_abs_shap": np.abs(sv).mean(axis=0),
            "mean_shap": sv.mean(axis=0),
        }, index=features)
        shap_global["shap_rank"] = shap_global["mean_abs_shap"].rank(ascending=False).astype(int)
        shap_global = shap_global.sort_values("shap_rank")
        shap_global.index.name = "feature"
        shap_global.round(5).to_csv(XAI / "shap_global_importance.csv")
        shap_rank_df = shap_global
        print(shap_global.round(3).to_string(), "\n")

        # Global plots
        plt.figure()
        shap.summary_plot(sv, X_test, feature_names=features, show=False)
        plt.title("SHAP summary (test set; log-odds contribution)")
        plt.tight_layout(); plt.savefig(XAI / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight"); plt.close()

        plt.figure()
        shap.summary_plot(sv, X_test, feature_names=features, plot_type="bar", show=False)
        plt.title("SHAP global importance (mean |SHAP|)")
        plt.tight_layout(); plt.savefig(XAI / "shap_global_bar.png", dpi=150, bbox_inches="tight"); plt.close()

        # Local plots (waterfall per selected case)
        for name, i in cases.items():
            expl = shap.Explanation(values=sv[i], base_values=base,
                                    data=X_test.iloc[i].values, feature_names=features)
            plt.figure()
            shap.plots.waterfall(expl, max_display=len(features), show=False)
            plt.title(f"SHAP - {name} (row {i}, p={test_prob[i]:.2f})", fontsize=10)
            plt.savefig(XAI / f"shap_waterfall_{name}.png", dpi=150, bbox_inches="tight"); plt.close()
    except ImportError:
        print("shap not installed -> skipping SHAP (pip install shap)\n")
        sv = None

    # ------------------------------------------------------------------------
    # 7e. LIME  (LimeTabularExplainer) - local surrogate on the full pipeline
    # ------------------------------------------------------------------------
    try:
        from lime.lime_tabular import LimeTabularExplainer

        lime_explainer = LimeTabularExplainer(
            training_data=X.values, feature_names=features,
            class_names=["No landslide", "Landslide"], mode="classification",
            discretize_continuous=True, random_state=args.seed)

        def predict_fn(arr):
            return model.predict_proba(pd.DataFrame(arr, columns=features))

        print("--- LIME (LimeTabularExplainer) ---")
        lime_rows = []
        for name, i in cases.items():
            exp = lime_explainer.explain_instance(
                X_test.iloc[i].values, predict_fn, num_features=len(features),
                num_samples=5000)
            exp.save_to_file(str(XAI / f"lime_{name}.html"))
            fig = exp.as_pyplot_figure()
            fig.set_size_inches(9, 6)
            plt.title(f"LIME - {name} (row {i}, p={test_prob[i]:.2f}, local R2={exp.score:.2f})", fontsize=10)
            plt.tight_layout(); plt.savefig(XAI / f"lime_{name}.png", dpi=150); plt.close(fig)

            lst = exp.as_list(label=1)
            lime_summary[name] = {"row": i, "prob": float(test_prob[i]), "local_r2": float(exp.score),
                                  "top": lst[:5]}
            for rule, w in lst:
                lime_rows.append({"case": name, "row": i, "rule": rule, "weight": w})
            print(f"{name:32s} row={i:4d} p={test_prob[i]:.3f} local R2={exp.score:.2f}")
            for rule, w in lst[:5]:
                print(f"     {w:+.3f}  {rule}")
        pd.DataFrame(lime_rows).to_csv(XAI / "lime_explanations.csv", index=False)
        print()
    except ImportError:
        print("lime not installed -> skipping LIME (pip install lime)\n")

# ----------------------------------------------------------------------------
# 7f. Explainability report (markdown)
# ----------------------------------------------------------------------------
top = coef_df.head(5)
lines = [
    "# Explainability report - Logistic Regression landslide model (NER)\n",
    f"Model: StandardScaler + LogisticRegression(class_weight='balanced', C={best_C}), "
    f"trained on {len(train)} rows; explained on the {len(test)}-row external test set.\n",
    "## 1. Coefficient analysis and odds ratios\n",
    "Coefficients are for **standardised** features, so they are directly comparable. "
    "A positive coefficient raises the log-odds of a landslide; the odds ratio (OR = exp(coef)) is the "
    "multiplicative change in the odds for a +1 standard-deviation increase in that feature, "
    "holding the others fixed. CIs are 95% percentile bootstrap intervals "
    f"({args.n_boot} resamples).\n",
    md_table(coef_df[["coef_std", "coef_ci_low", "coef_ci_high", "odds_ratio_per_SD",
                      "OR_ci_low", "OR_ci_high", "direction", "ci_excludes_0"]]),
    "\n![coef](coef_oddsratio_importance.png)\n",
    "**Key reading:**\n",
]
for f_, r in top.iterrows():
    lines.append(f"- `{f_}`: {r['direction']}; +1 SD multiplies landslide odds by "
                 f"{r['odds_ratio_per_SD']:.2f} (95% CI {r['OR_ci_low']:.2f}-{r['OR_ci_high']:.2f})"
                 f"{'' if r['ci_excludes_0'] else ' - CI includes 1, effect not reliably non-zero'}.")
unstable = coef_df.index[~coef_df["ci_excludes_0"]].tolist()
if unstable:
    lines.append(f"\nFeatures whose CI spans 0 (sign not reliable, often due to correlated predictors "
                 f"such as multi-day rainfall): {', '.join(unstable)}.")

lines += ["\n## 2. Feature importance ranking\n",
          "Rank of |standardised coefficient|.\n",
          md_table(coef_df[["abs_coef", "importance_rank", "importance_pct"]]), ""]

if shap_rank_df is not None:
    comp = coef_df[["importance_rank"]].join(shap_rank_df[["shap_rank", "mean_abs_shap", "mean_shap"]])
    comp = comp.rename(columns={"importance_rank": "coef_rank"})
    rho = comp["coef_rank"].corr(comp["shap_rank"], method="spearman")
    lines += ["## 3. SHAP (shap.LinearExplainer)\n",
              "SHAP values are each feature's contribution (in log-odds) to a prediction relative to the "
              "training-set average. base value + sum(SHAP) = model log-odds exactly. "
              "Because the model is linear, SHAP = coef x (x - mean) in standardised units, so "
              "global SHAP importance mostly agrees with coefficient ranking but also reflects how "
              "much each feature actually varies in the *test* data.\n",
              f"Spearman correlation between coefficient rank and SHAP rank: **{rho:.2f}**.\n",
              md_table(comp), "",
              "![shap summary](shap_summary_beeswarm.png)\n",
              "![shap bar](shap_global_bar.png)\n"]
    for name in cases:
        lines.append(f"**{name}** (test row {cases[name]}, p={test_prob[cases[name]]:.2f})\n\n"
                     f"![](shap_waterfall_{name}.png)\n")

if lime_summary:
    lines += ["## 4. LIME (LimeTabularExplainer)\n",
              "LIME fits a small weighted linear model around one instance using perturbed samples; "
              "weights show which feature ranges push that prediction towards (+) or away from (-) "
              "'Landslide'. The local R2 says how faithful the surrogate is (low = treat with caution). "
              "LIME is stochastic and uses discretised feature ranges, so it can differ slightly from SHAP.\n"]
    for name, d in lime_summary.items():
        lines.append(f"**{name}** (row {d['row']}, p={d['prob']:.2f}, local R2={d['local_r2']:.2f})\n")
        for rule, w in d["top"]:
            lines.append(f"- {w:+.3f}: `{rule}`")
        lines.append(f"\n![](lime_{name}.png)  (interactive: `lime_{name}.html`)\n")

lines += ["## Caveats\n",
          "- Coefficients/ORs describe association in this dataset, not causation.",
          "- Correlated predictors share credit unpredictably; read individual coefficients with the CIs.",
          "- The test set is synthetic, so local explanations show how the model behaves on it, "
          "not necessarily on real terrain.",
          "- LIME/SHAP explain the *model*, not the physical process."]
(XAI / "explainability_report.md").write_text("\n".join(lines), encoding="utf-8")
print(f"Explainability report: {XAI / 'explainability_report.md'}")

# ----------------------------------------------------------------------------
# 8. Save metrics + model
# ----------------------------------------------------------------------------
metrics["top_features_by_abs_coef"] = coef_df.index[:5].tolist()
with open(OUT / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
joblib.dump({"model": model, "features": features, "threshold": args.threshold,
             "best_C": best_C}, OUT / "landslide_logreg.joblib")
print(f"\nAll outputs saved to: {OUT}")
print("  landslide_logreg.joblib, report.txt, metrics.json, cv_fold_metrics.csv,")
print("  grid_search_results.csv, test_predictions.csv, cv_results.png, test_results.png")
print(f"  explainability/: coefficients_odds_ratios_ranking.csv, coef_oddsratio_importance.png,")
print("     shap_*.csv/png, lime_*.html/png/csv, explained_cases.csv, explainability_report.md")

sys.stdout = sys.__stdout__
report_file.close()