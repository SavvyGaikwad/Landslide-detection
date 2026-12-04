"""
Landslide detection in North-East India (NER) - Random Forest
  1. Train on ner_train.csv using stratified K-fold CV (GridSearchCV) on the FULL training set
  2. Report out-of-fold (cross-validated) performance
  3. Retrain the best model on all training data
  4. Test on ner_synthetic_test.csv and save all reports/plots/model
  5. Explainability: built-in & permutation importance, SHAP, LIME, PDP, ICE
     (requires: pip install shap lime)
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay,
                             accuracy_score, roc_auc_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, RocCurveDisplay,
                             PrecisionRecallDisplay, average_precision_score)

# ------------------------------------------------------------------ paths
BASE = r"C:\Users\hp\OneDrive\Desktop\Study Material\MTech\ML\LS Pred"
TRAIN_PATH = os.path.join(BASE, "dataset", "ner_train.csv")
TEST_PATH = os.path.join(BASE, "dataset", "ner_synthetic_test.csv")
OUT_DIR = os.path.join(BASE, "model", "randomforest")
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
LABELS = ["No landslide", "Landslide"]
DROP_COLS = ["landslide", "neg_type", "date", "aspect_deg"]   # same as original script


def out(name):
    return os.path.join(OUT_DIR, name)


def prepare(path, name):
    """Load a CSV, add 'month', return (X, y or None, raw df)."""
    df = pd.read_csv(path, parse_dates=["date"])
    df["month"] = df["date"].dt.month
    y = df["landslide"] if "landslide" in df.columns else None
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    print(f"{name}: shape={df.shape}")
    if y is not None:
        print(f"{name} class balance:\n{y.value_counts().to_string()}\n")
    return X, y, df


def metrics_dict(y_true, y_pred, y_prob):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "avg_precision": average_precision_score(y_true, y_prob),
    }


def eval_plots(y_true, y_pred, y_prob, title, fname):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=LABELS).plot(
        ax=ax[0], cmap="Blues", colorbar=False)
    ax[0].set_title(f"Confusion matrix ({title})")
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax[1])
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[1].set_title(f"ROC curve ({title})")
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=ax[2])
    ax[2].set_title(f"Precision-Recall ({title})")
    plt.tight_layout()
    plt.savefig(out(fname), dpi=150)
    plt.close(fig)


report_lines = []
def log(msg=""):
    print(msg)
    report_lines.append(str(msg))


# ------------------------------------------------------------------ 1. data
X, y, _ = prepare(TRAIN_PATH, "TRAIN")
features = list(X.columns)
log(f"Features used ({len(features)}): {features}\n")

# ------------------------------------------------------------------ 2. K-fold tuning on ALL training data
param_grid = {
    "n_estimators": [200, 500],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
}
cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

grid = GridSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
    param_grid, cv=cv, scoring={"roc_auc": "roc_auc", "accuracy": "accuracy", "f1": "f1"},
    refit="roc_auc",            # refit=best model retrained on the FULL training set
    return_train_score=True, n_jobs=-1, verbose=1)
grid.fit(X, y)
rf = grid.best_estimator_

log(f"Best parameters: {grid.best_params_}")
log(f"Best mean CV ROC-AUC: {grid.best_score_:.4f}\n")
pd.DataFrame(grid.cv_results_).sort_values("rank_test_roc_auc").to_csv(
    out("gridsearch_cv_results.csv"), index=False)

# ------------------------------------------------------------------ 3. Out-of-fold (K-fold) evaluation of best params
oof_prob = cross_val_predict(rf, X, y, cv=cv, method="predict_proba")[:, 1]
oof_pred = (oof_prob >= 0.5).astype(int)
cv_metrics = metrics_dict(y, oof_pred, oof_prob)

fold_rows = []
for k, (_, val_idx) in enumerate(cv.split(X, y), 1):
    m = metrics_dict(y.iloc[val_idx], oof_pred[val_idx], oof_prob[val_idx])
    m["fold"] = k
    fold_rows.append(m)
fold_df = pd.DataFrame(fold_rows).set_index("fold")
fold_df.loc["mean"] = fold_df.mean()
fold_df.loc["std"] = fold_df.iloc[:-1].std()
fold_df.to_csv(out("kfold_per_fold_metrics.csv"))

log(f"===== {N_SPLITS}-FOLD CROSS-VALIDATION (out-of-fold predictions, training data) =====")
log(fold_df.round(4).to_string())
log("")
log(classification_report(y, oof_pred, target_names=LABELS))
eval_plots(y, oof_pred, oof_prob, f"{N_SPLITS}-fold CV", "rf_cv_evaluation.png")
pd.DataFrame({"y_true": y, "oof_pred": oof_pred, "oof_prob": oof_prob}).to_csv(
    out("cv_oof_predictions.csv"), index=False)

# ------------------------------------------------------------------ 4. Final model = already refit on all training data
log("Final model retrained on 100% of ner_train.csv with best parameters.\n")

# ------------------------------------------------------------------ 5. Test on ner_synthetic_test.csv
Xt, yt, dft = prepare(TEST_PATH, "TEST")
missing = [c for c in features if c not in Xt.columns]
if missing:
    raise ValueError(f"Test file is missing training features: {missing}")
Xt = Xt[features]                           # same columns, same order

test_prob = rf.predict_proba(Xt)[:, 1]
test_pred = rf.predict(Xt)
pred_df = dft.copy()
pred_df["landslide_pred"] = test_pred
pred_df["landslide_prob"] = test_prob
pred_df.to_csv(out("test_predictions.csv"), index=False)

test_metrics = None
if yt is not None:
    test_metrics = metrics_dict(yt, test_pred, test_prob)
    log("===== TEST SET (ner_synthetic_test.csv) =====")
    for k, v in test_metrics.items():
        log(f"{k:>14}: {v:.4f}")
    log("")
    log(classification_report(yt, test_pred, target_names=LABELS))
    cm = confusion_matrix(yt, test_pred)
    log("Confusion matrix [[TN FP],[FN TP]]:\n" + str(cm) + "\n")
    eval_plots(yt, test_pred, test_prob, "synthetic test", "rf_test_evaluation.png")
else:
    log("Test file has no 'landslide' column -> predictions saved, no metrics computed.\n")

# ------------------------------------------------------------------ 6. Feature importance
imp = pd.Series(rf.feature_importances_, index=features).sort_values()
imp.sort_values(ascending=False).to_csv(out("feature_importance.csv"), header=["importance"])
plt.figure(figsize=(7, 8))
imp.plot(kind="barh", color="teal")
plt.title("Random Forest feature importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(out("rf_feature_importance.png"), dpi=150)
plt.close()
log("Top 10 features:\n" + imp.sort_values(ascending=False).head(10).to_string() + "\n")

# ------------------------------------------------------------------ 6b. EXPLAINABILITY
# pip install shap lime
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

EXPL_DIR = os.path.join(OUT_DIR, "explainability")
os.makedirs(EXPL_DIR, exist_ok=True)
def ex(name):
    return os.path.join(EXPL_DIR, name)

N_TOP_PDP = 6          # number of top features for PDP / ICE plots
N_PERM_REPEATS = 30
expl_report = ["EXPLAINABILITY REPORT - Random Forest landslide model", "=" * 60, ""]
def elog(msg=""):
    print(msg); expl_report.append(str(msg))

# data used for explanations: the synthetic test set (labels if available), else training data
X_ex, y_ex = (Xt, yt) if yt is not None else (X, y)
ex_name = "synthetic test set" if yt is not None else "training set"
elog(f"Explanations computed on: {ex_name} ({len(X_ex)} rows)\n")

def run_safely(label, fn):
    try:
        fn()
    except Exception as e:                      # one failing method must not stop the others
        elog(f"[{label}] FAILED: {type(e).__name__}: {e}\n")

# ---- (1) Built-in (impurity-based) feature importance -> already computed above
def builtin_fi():
    s = imp.sort_values(ascending=False)
    s.to_csv(ex("1_builtin_importance.csv"), header=["importance"])
    plt.figure(figsize=(7, 8)); s.sort_values().plot(kind="barh", color="teal")
    plt.title("1. Built-in (Gini) feature importance"); plt.xlabel("Mean decrease in impurity")
    plt.tight_layout(); plt.savefig(ex("1_builtin_importance.png"), dpi=150); plt.close()
    elog("1. BUILT-IN IMPORTANCE (impurity based; can favour high-cardinality features)")
    elog(s.round(4).to_string() + "\n")
run_safely("Built-in importance", builtin_fi)

# ---- (2) Permutation importance
perm_df = None
def perm():
    global perm_df
    r = permutation_importance(rf, X_ex, y_ex, scoring="roc_auc", n_repeats=N_PERM_REPEATS,
                               random_state=RANDOM_STATE, n_jobs=-1)
    perm_df = pd.DataFrame({"feature": features, "importance_mean": r.importances_mean,
                            "importance_std": r.importances_std}
                           ).sort_values("importance_mean", ascending=False)
    perm_df.to_csv(ex("2_permutation_importance.csv"), index=False)
    p = perm_df.sort_values("importance_mean")
    plt.figure(figsize=(7, 8))
    plt.barh(p["feature"], p["importance_mean"], xerr=p["importance_std"], color="darkorange")
    plt.title(f"2. Permutation importance (drop in ROC-AUC, {ex_name})")
    plt.xlabel("Decrease in ROC-AUC when feature is shuffled")
    plt.tight_layout(); plt.savefig(ex("2_permutation_importance.png"), dpi=150); plt.close()
    elog(f"2. PERMUTATION IMPORTANCE (drop in ROC-AUC, {N_PERM_REPEATS} repeats, {ex_name})")
    elog(perm_df.round(4).to_string(index=False) + "\n")
if y_ex is not None:
    run_safely("Permutation importance", perm)

# ---- (3) SHAP (TreeExplainer)
shap_vals = None
def shap_part():
    global shap_vals
    import shap
    explainer = shap.TreeExplainer(rf)
    sv = explainer.shap_values(X_ex)
    # handle different shap versions: list of arrays / 3-D array -> take the "landslide" class
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    shap_vals = np.asarray(sv)
    base = explainer.expected_value
    base = float(np.ravel(base)[-1])
    pd.DataFrame(shap_vals, columns=features).to_csv(ex("3_shap_values_per_sample.csv"), index=False)
    ms = pd.Series(np.abs(shap_vals).mean(axis=0), index=features).sort_values(ascending=False)
    ms.to_csv(ex("3_shap_mean_abs.csv"), header=["mean_abs_shap"])

    shap.summary_plot(shap_vals, X_ex, show=False)                       # beeswarm
    plt.title("3a. SHAP summary (impact on P(landslide))"); plt.tight_layout()
    plt.savefig(ex("3a_shap_summary_beeswarm.png"), dpi=150, bbox_inches="tight"); plt.close()
    shap.summary_plot(shap_vals, X_ex, plot_type="bar", show=False)
    plt.title("3b. SHAP mean |value|"); plt.tight_layout()
    plt.savefig(ex("3b_shap_bar.png"), dpi=150, bbox_inches="tight"); plt.close()

    # local explanations: waterfall for the highest-risk, lowest-risk and one borderline sample
    order = np.argsort(test_prob if yt is not None else rf.predict_proba(X_ex)[:, 1])
    probs_ex = (test_prob if yt is not None else rf.predict_proba(X_ex)[:, 1])
    picks = {"highest_risk": order[-1], "lowest_risk": order[0],
             "borderline": int(np.argmin(np.abs(probs_ex - 0.5)))}
    for tag, i in picks.items():
        e = shap.Explanation(values=shap_vals[i], base_values=base,
                             data=X_ex.iloc[i].values, feature_names=features)
        shap.plots.waterfall(e, show=False)
        plt.title(f"3c. SHAP waterfall - {tag} (row {i}, P={probs_ex[i]:.2f})")
        plt.savefig(ex(f"3c_shap_waterfall_{tag}.png"), dpi=150, bbox_inches="tight"); plt.close()
    # dependence plots for top 3 features
    for f in ms.index[:3]:
        shap.dependence_plot(f, shap_vals, X_ex, show=False)
        plt.savefig(ex(f"3d_shap_dependence_{f}.png"), dpi=150, bbox_inches="tight"); plt.close()
    elog("3. SHAP (TreeExplainer, class = landslide; positive value pushes towards landslide)")
    elog(ms.round(4).to_string() + "\n")
run_safely("SHAP", shap_part)

# ---- (4) LIME - individual predictions
def lime_part():
    from lime.lime_tabular import LimeTabularExplainer
    explainer = LimeTabularExplainer(X.values, feature_names=features,
                                     class_names=LABELS, mode="classification",
                                     discretize_continuous=True, random_state=RANDOM_STATE)
    probs_ex = rf.predict_proba(X_ex)[:, 1]
    preds_ex = (probs_ex >= 0.5).astype(int)
    cases = {}
    if y_ex is not None:
        yv = np.asarray(y_ex)
        for tag, mask in {"true_positive": (yv == 1) & (preds_ex == 1),
                          "true_negative": (yv == 0) & (preds_ex == 0),
                          "false_positive": (yv == 0) & (preds_ex == 1),
                          "false_negative": (yv == 1) & (preds_ex == 0)}.items():
            idx = np.where(mask)[0]
            if len(idx):   # most confident example of each case type
                if tag in ("true_positive", "false_positive"):
                    cases[tag] = idx[np.argmax(probs_ex[idx])]
                else:
                    cases[tag] = idx[np.argmin(probs_ex[idx])]
    else:
        cases = {"highest_risk": int(np.argmax(probs_ex)), "lowest_risk": int(np.argmin(probs_ex))}
    rows = []
    for tag, i in cases.items():
        exp = explainer.explain_instance(X_ex.iloc[i].values,
                                         lambda a: rf.predict_proba(pd.DataFrame(a, columns=features)),
                                         num_features=min(10, len(features)), labels=(1,))
        exp.save_to_file(ex(f"4_lime_{tag}.html"))
        fig = exp.as_pyplot_figure(label=1)
        fig.suptitle(f"4. LIME - {tag} (row {i}, P(landslide)={probs_ex[i]:.2f})")
        fig.tight_layout(); fig.savefig(ex(f"4_lime_{tag}.png"), dpi=150); plt.close(fig)
        for rule, w in exp.as_list(label=1):
            rows.append({"case": tag, "row": i, "p_landslide": probs_ex[i], "rule": rule, "weight": w})
    lime_df = pd.DataFrame(rows)
    lime_df.to_csv(ex("4_lime_explanations.csv"), index=False)
    elog("4. LIME (local linear surrogate; weight>0 pushes towards landslide)")
    elog(lime_df.round(4).to_string(index=False) + "\n")
run_safely("LIME", lime_part)

# ---- (5) Partial Dependence + (6) ICE for the top features
def pdp_ice():
    top = (perm_df["feature"].head(N_TOP_PDP).tolist() if perm_df is not None
           else imp.sort_values(ascending=False).head(N_TOP_PDP).index.tolist())
    X_f = X_ex.astype(float)            # PDP does not accept integer columns (e.g. month)
    n = len(top); ncols = 3; nrows = int(np.ceil(n / ncols))
    for kind, fname, title in [("average", "5_pdp.png", "5. Partial dependence (average)"),
                               ("individual", "6_ice.png", "6. ICE (individual curves)"),
                               ("both", "6_ice_with_pdp.png", "6. ICE + PDP overlay")]:
        fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows))
        Xs = X_f if kind == "average" else X_f.sample(min(150, len(X_f)), random_state=RANDOM_STATE)
        PartialDependenceDisplay.from_estimator(rf, Xs, top, kind=kind, ax=axs.ravel()[:n],
                                                random_state=RANDOM_STATE)
        for a in axs.ravel()[n:]:
            a.axis("off")
        fig.suptitle(title); fig.tight_layout()
        fig.savefig(ex(fname), dpi=150); plt.close(fig)
    # numeric PDP table
    rows = []
    from sklearn.inspection import partial_dependence
    for f in top:
        r = partial_dependence(rf, X_f, [f], kind="average")
        for g, v in zip(r["grid_values"][0], r["average"][0]):
            rows.append({"feature": f, "value": g, "avg_p_landslide": v})
    pd.DataFrame(rows).to_csv(ex("5_pdp_values.csv"), index=False)
    elog(f"5/6. PDP & ICE plotted for top {n} features: {top}")
    elog("PDP = average effect on P(landslide); ICE = one curve per sample (diverging curves => interactions).\n")
run_safely("PDP/ICE", pdp_ice)

# ---- consensus ranking across methods
def consensus():
    cols = {"builtin": imp}
    if perm_df is not None:
        cols["permutation"] = perm_df.set_index("feature")["importance_mean"]
    if shap_vals is not None:
        cols["shap"] = pd.Series(np.abs(shap_vals).mean(axis=0), index=features)
    tab = pd.DataFrame(cols)
    ranks = tab.rank(ascending=False)
    out_tab = tab.join(ranks.add_suffix("_rank"))
    out_tab["mean_rank"] = ranks.mean(axis=1)
    out_tab = out_tab.sort_values("mean_rank")
    out_tab.to_csv(ex("7_importance_comparison.csv"))
    elog("7. IMPORTANCE COMPARISON ACROSS METHODS (lower mean_rank = more important)")
    elog(out_tab.round(4).to_string() + "\n")
run_safely("Comparison", consensus)

with open(ex("explainability_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(expl_report))

# ------------------------------------------------------------------ 7. Save model + reports
joblib.dump({"model": rf, "features": features}, out("rf_landslide_model.joblib"))
with open(out("evaluation_report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))
with open(out("summary_metrics.json"), "w") as f:
    json.dump({"best_params": grid.best_params_,
               "best_cv_roc_auc": grid.best_score_,
               "kfold_oof_metrics": cv_metrics,
               "test_metrics": test_metrics}, f, indent=2, default=float)

print(f"All outputs saved to: {OUT_DIR}")