"""
Landslide detection in North-East India (NER) using LightGBM
Pipeline:
  1. Load ner_train.csv
  2. Stratified K-fold CV (out-of-fold predictions, per-fold metrics)
  3. Retrain final model on ALL training data
  4. Test on ner_synthetic_test.csv
  5. Save model, metrics, predictions, plots and a text report

Install:  pip install lightgbm scikit-learn pandas numpy matplotlib joblib shap lime scipy tabulate
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             balanced_accuracy_score, matthews_corrcoef,
                             confusion_matrix, classification_report,
                             roc_curve, precision_recall_curve,
                             ConfusionMatrixDisplay)

# --------------------------------------------------------------------------
# 1. Config
# --------------------------------------------------------------------------
BASE = os.environ.get("LS_BASE", r"C:\Users\hp\OneDrive\Desktop\Study Material\MTech\ML\LS Pred")
TRAIN_PATH = os.path.join(BASE, "dataset", "ner_train.csv")
TEST_PATH = os.path.join(BASE, "dataset", "ner_synthetic_test.csv")
OUT_DIR = os.path.join(BASE, "model", "lightgbm")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
N_SPLITS = 5
USE_LAT_LON = False   # False = purely physical/rainfall features
TARGET = "landslide"


def out(name):
    return os.path.join(OUT_DIR, name)


# Tee all printed output to a report file as well
report_lines = []


def log(*args):
    msg = " ".join(str(a) for a in args)
    print(msg)
    report_lines.append(msg)


# --------------------------------------------------------------------------
# 2. Feature preparation (same rules for train and test)
#    'neg_type' is dropped (label leakage), 'date' -> month, aspect_deg dropped
# --------------------------------------------------------------------------
def prepare(df):
    df = df.copy()
    if "date" in df.columns:
        df["month"] = pd.to_datetime(df["date"]).dt.month
    drop_cols = [TARGET, "neg_type", "date", "aspect_deg"]
    if not USE_LAT_LON:
        drop_cols += ["lat", "lon"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[TARGET] if TARGET in df.columns else None
    return X, y


def make_model():
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=8,
        max_depth=4,
        min_child_samples=5,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight="balanced",
        random_state=SEED,
        verbose=-1,
    )


def metrics_dict(y_true, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {
        "threshold": float(thr),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


# --------------------------------------------------------------------------
# 3. Load training data
# --------------------------------------------------------------------------
train_df = pd.read_csv(TRAIN_PATH, parse_dates=["date"])
X, y = prepare(train_df)
features = list(X.columns)

log("=" * 70)
log("LANDSLIDE DETECTION - LightGBM (NER India)")
log("=" * 70)
log(f"Train file : {TRAIN_PATH}")
log(f"Train shape: {train_df.shape}")
log(f"Class counts:\n{y.value_counts().to_string()}")
log(f"Features ({len(features)}): {features}\n")

# --------------------------------------------------------------------------
# 4. Stratified K-fold CV with out-of-fold predictions
# --------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_proba = np.zeros(len(X))
fold_rows = []

for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y), start=1):
    m = make_model().fit(X.iloc[tr_idx], y.iloc[tr_idx])
    p = m.predict_proba(X.iloc[va_idx])[:, 1]
    oof_proba[va_idx] = p
    row = metrics_dict(y.iloc[va_idx], p)
    row["fold"] = fold
    fold_rows.append(row)

fold_df = pd.DataFrame(fold_rows).set_index("fold").drop(columns="threshold")
fold_df.to_csv(out("cv_fold_metrics.csv"))

log(f"=== {N_SPLITS}-fold stratified CV (per fold) ===")
log(fold_df.round(3).to_string())
log("\n=== CV summary (mean +/- std across folds) ===")
for c in fold_df.columns:
    log(f"{c:18s}: {fold_df[c].mean():.3f} +/- {fold_df[c].std():.3f}")

# Pooled out-of-fold metrics at 0.5 and at the F1-optimal threshold
prec, rec, thr_grid = precision_recall_curve(y, oof_proba)
f1_grid = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
best_thr = float(thr_grid[np.argmax(f1_grid)])

oof_05 = metrics_dict(y, oof_proba, 0.5)
oof_best = metrics_dict(y, oof_proba, best_thr)
log("\n=== Pooled out-of-fold metrics ===")
log(f"@ threshold 0.50   : {json.dumps({k: round(v, 3) for k, v in oof_05.items()})}")
log(f"@ CV-optimal thr   : {json.dumps({k: round(v, 3) for k, v in oof_best.items()})}")
log("Confusion matrix OOF @0.5 [[TN FP] [FN TP]]:")
log(confusion_matrix(y, (oof_proba >= 0.5).astype(int)))

pd.DataFrame({"y_true": y.values, "oof_proba": oof_proba}).to_csv(
    out("cv_oof_predictions.csv"), index=False)

# --------------------------------------------------------------------------
# 5. Retrain on ALL training data + save
# --------------------------------------------------------------------------
final_model = make_model().fit(X, y)
joblib.dump({"model": final_model, "features": features,
             "cv_threshold": best_thr, "use_lat_lon": USE_LAT_LON},
            out("lgbm_landslide_model.joblib"))
log(f"\nRetrained on all {len(X)} rows. Model saved -> {out('lgbm_landslide_model.joblib')}")

# --------------------------------------------------------------------------
# 6. Test on synthetic test set
# --------------------------------------------------------------------------
test_df = pd.read_csv(TEST_PATH)
X_test, y_test = prepare(test_df)

missing = [c for c in features if c not in X_test.columns]
if missing:
    raise ValueError(f"Test file is missing required feature columns: {missing}")
X_test = X_test[features]          # same columns, same order as training

test_proba = final_model.predict_proba(X_test)[:, 1]

pred_df = test_df.copy()
pred_df["landslide_prob"] = test_proba
pred_df["pred_0.5"] = (test_proba >= 0.5).astype(int)
pred_df["pred_cv_thr"] = (test_proba >= best_thr).astype(int)
pred_df.to_csv(out("test_predictions.csv"), index=False)

log("\n" + "=" * 70)
log(f"TEST on: {TEST_PATH}")
log(f"Test shape: {test_df.shape}")
log("=" * 70)

all_results = {"cv_folds_mean": fold_df.mean().to_dict(),
               "cv_folds_std": fold_df.std().to_dict(),
               "cv_oof_thr_0.5": oof_05, "cv_oof_best_thr": oof_best,
               "cv_best_threshold": best_thr}

if y_test is not None and y_test.nunique() == 2:
    log(f"Test class counts:\n{y_test.value_counts().to_string()}")
    t05 = metrics_dict(y_test, test_proba, 0.5)
    tbest = metrics_dict(y_test, test_proba, best_thr)
    all_results["test_thr_0.5"] = t05
    all_results["test_cv_thr"] = tbest

    for name, thr, res in [("0.50", 0.5, t05), (f"{best_thr:.3f} (CV-optimal)", best_thr, tbest)]:
        p = (test_proba >= thr).astype(int)
        log(f"\n--- Test metrics @ threshold {name} ---")
        for k, v in res.items():
            if k != "threshold":
                log(f"{k:18s}: {v:.3f}")
        log("Confusion matrix [[TN FP] [FN TP]]:")
        log(confusion_matrix(y_test, p))
        log(classification_report(y_test, p,
                                  target_names=["No landslide", "Landslide"],
                                  zero_division=0))

    # ---- Plots (test) ----
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_test, (test_proba >= 0.5).astype(int)),
                           display_labels=["No LS", "LS"]).plot(ax=ax, colorbar=False)
    ax.set_title("Test confusion matrix (thr=0.5)")
    fig.tight_layout(); fig.savefig(out("test_confusion_matrix.png"), dpi=150); plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, test_proba)
    ofpr, otpr, _ = roc_curve(y, oof_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"Test (AUC={t05['roc_auc']:.3f})")
    ax.plot(ofpr, otpr, "--", label=f"CV OOF (AUC={oof_05['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=.5)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve"); ax.legend()
    fig.tight_layout(); fig.savefig(out("roc_curve.png"), dpi=150); plt.close(fig)

    pp, rr, _ = precision_recall_curve(y_test, test_proba)
    opp, orr, _ = precision_recall_curve(y, oof_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rr, pp, label=f"Test (AP={t05['pr_auc']:.3f})")
    ax.plot(orr, opp, "--", label=f"CV OOF (AP={oof_05['pr_auc']:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve"); ax.legend()
    fig.tight_layout(); fig.savefig(out("pr_curve.png"), dpi=150); plt.close(fig)
else:
    log("Test file has no usable 'landslide' column -> predictions saved, "
        "metrics skipped.")

# CV confusion matrix + CV fold metric plot
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(confusion_matrix(y, (oof_proba >= 0.5).astype(int)),
                       display_labels=["No LS", "LS"]).plot(ax=ax, colorbar=False)
ax.set_title("CV out-of-fold confusion matrix (thr=0.5)")
fig.tight_layout(); fig.savefig(out("cv_confusion_matrix.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.5))
fold_df[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]].plot.bar(ax=ax)
ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.set_title(f"{N_SPLITS}-fold CV metrics per fold")
ax.legend(ncol=3, fontsize=8, loc="lower center")
fig.tight_layout(); fig.savefig(out("cv_fold_metrics.png"), dpi=150); plt.close(fig)

# Feature importance
imp = pd.Series(final_model.booster_.feature_importance(importance_type="gain"),
                index=features).sort_values()
imp.to_csv(out("feature_importance.csv"), header=["gain"])
fig, ax = plt.subplots(figsize=(8, 7))
imp.plot(kind="barh", ax=ax)
ax.set_xlabel("Importance (gain)")
ax.set_title("LightGBM feature importance - landslide (NER India)")
fig.tight_layout(); fig.savefig(out("feature_importance.png"), dpi=150); plt.close(fig)

# --------------------------------------------------------------------------
# 7. EXPLAINABILITY
#    Split / Gain importance, SHAP, Permutation importance, PDP, LIME,
#    SHAP interaction values. Everything goes to  <OUT_DIR>/explainability/
# --------------------------------------------------------------------------
import warnings
import shap
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from lime.lime_tabular import LimeTabularExplainer

warnings.filterwarnings("ignore")
EXP_DIR = os.path.join(OUT_DIR, "explainability")
os.makedirs(EXP_DIR, exist_ok=True)


def eout(name):
    return os.path.join(EXP_DIR, name)


TOP_N = 6                     # how many top features for PDP / dependence plots
N_LIME_GLOBAL = 30            # instances used for the aggregated LIME summary
MAX_SHAP_ROWS = 1000          # cap rows for SHAP / interaction on large test sets
has_test_labels = (y_test is not None) and (y_test.nunique() == 2)

log("\n" + "=" * 70)
log("EXPLAINABILITY")
log("=" * 70)

importance_tables = {}        # method -> Series (feature -> importance), for comparison

# ---- 7.1 Split & Gain importance ------------------------------------------
split_imp = pd.Series(final_model.booster_.feature_importance(importance_type="split"),
                      index=features, dtype=float)
gain_imp = pd.Series(final_model.booster_.feature_importance(importance_type="gain"),
                     index=features, dtype=float)
pd.DataFrame({"split": split_imp, "gain": gain_imp,
              "gain_pct": 100 * gain_imp / gain_imp.sum()}
             ).sort_values("gain", ascending=False).to_csv(eout("split_gain_importance.csv"))
importance_tables["Split"] = split_imp
importance_tables["Gain"] = gain_imp

fig, axes = plt.subplots(1, 2, figsize=(14, 7))
split_imp.sort_values().plot(kind="barh", ax=axes[0], color="tab:blue")
axes[0].set_title("Split importance (times used in a split)")
gain_imp.sort_values().plot(kind="barh", ax=axes[1], color="tab:orange")
axes[1].set_title("Gain importance (total gain)")
fig.tight_layout(); fig.savefig(eout("split_gain_importance.png"), dpi=150); plt.close(fig)
log("[done] Split & Gain importance")


# ---- 7.2 SHAP (TreeExplainer) ---------------------------------------------
def _pos_class(sv):
    """Return SHAP values for the positive class as (n, n_features)."""
    if isinstance(sv, list):
        return np.asarray(sv[1] if len(sv) > 1 else sv[0])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv


def _pos_class_inter(iv):
    """Return SHAP interaction values for positive class: (n, f, f)."""
    if isinstance(iv, list):
        return np.asarray(iv[1] if len(iv) > 1 else iv[0])
    iv = np.asarray(iv)
    return iv[..., 1] if iv.ndim == 4 else iv


explainer = shap.TreeExplainer(final_model)

datasets = {"train": X}
if len(X_test) > 0:
    datasets["test"] = X_test.sample(min(len(X_test), MAX_SHAP_ROWS), random_state=SEED)

shap_vals = {}
for tag, data in datasets.items():
    sv = _pos_class(explainer.shap_values(data))
    shap_vals[tag] = sv
    pd.DataFrame(sv, columns=features, index=data.index).to_csv(eout(f"shap_values_{tag}.csv"))

    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=features).sort_values(ascending=False)
    mean_abs.to_csv(eout(f"shap_mean_abs_{tag}.csv"), header=["mean_abs_shap"])
    if tag == "train":
        importance_tables["SHAP (mean abs)"] = mean_abs

    plt.figure(figsize=(9, 7))
    shap.summary_plot(sv, data, show=False, max_display=len(features))
    plt.title(f"SHAP summary (beeswarm) - {tag}")
    plt.tight_layout(); plt.savefig(eout(f"shap_summary_beeswarm_{tag}.png"), dpi=150); plt.close()

    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv, data, plot_type="bar", show=False, max_display=len(features))
    plt.title(f"SHAP mean |value| - {tag}")
    plt.tight_layout(); plt.savefig(eout(f"shap_bar_{tag}.png"), dpi=150); plt.close()

# dependence plots for top features (train)
top_feats = list(importance_tables["SHAP (mean abs)"].index[:TOP_N])
ncol = 3
nrow = int(np.ceil(len(top_feats) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow))
for ax, f in zip(np.atleast_1d(axes).ravel(), top_feats):
    shap.dependence_plot(f, shap_vals["train"], X, ax=ax, show=False)
for ax in np.atleast_1d(axes).ravel()[len(top_feats):]:
    ax.axis("off")
fig.suptitle("SHAP dependence plots (train, top features)")
fig.tight_layout(); fig.savefig(eout("shap_dependence_top_features.png"), dpi=150); plt.close(fig)

# local explanation: waterfall for highest-probability sample
try:
    ev = explainer.expected_value
    ev = float(np.atleast_1d(ev)[-1]) if np.ndim(ev) else float(ev)
    i_top = int(np.argmax(final_model.predict_proba(X)[:, 1]))
    plt.figure()
    shap.plots.waterfall(shap.Explanation(values=shap_vals["train"][i_top], base_values=ev,
                                          data=X.iloc[i_top].values, feature_names=features),
                         show=False, max_display=12)
    plt.tight_layout(); plt.savefig(eout("shap_waterfall_top_train_sample.png"), dpi=150,
                                    bbox_inches="tight"); plt.close()
except Exception as e:
    log(f"[warn] SHAP waterfall skipped: {e}")
log("[done] SHAP")

# ---- 7.3 Permutation importance -------------------------------------------
def run_perm(Xd, yd, tag):
    r = permutation_importance(final_model, Xd, yd, scoring="roc_auc",
                               n_repeats=30, random_state=SEED, n_jobs=1)
    df_ = pd.DataFrame({"importance_mean": r.importances_mean,
                        "importance_std": r.importances_std}, index=features
                       ).sort_values("importance_mean", ascending=False)
    df_.to_csv(eout(f"permutation_importance_{tag}.csv"))
    d = df_.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(d.index, d["importance_mean"], xerr=d["importance_std"], color="tab:green")
    ax.set_xlabel("Drop in ROC-AUC when feature is shuffled")
    ax.set_title(f"Permutation importance ({tag})")
    fig.tight_layout(); fig.savefig(eout(f"permutation_importance_{tag}.png"), dpi=150)
    plt.close(fig)
    return df_["importance_mean"]


perm_train = run_perm(X, y, "train")          # optimistic: model saw this data
importance_tables["Permutation (train)"] = perm_train
if has_test_labels:
    perm_test = run_perm(X_test, y_test, "test")
    importance_tables["Permutation (test)"] = perm_test
log("[done] Permutation importance")

# ---- 7.4 Partial dependence plots -----------------------------------------
pdp_feats = list(importance_tables["SHAP (mean abs)"].index[:TOP_N])


def manual_pdp(model, data, feat, grid=30):
    qs = np.unique(np.quantile(data[feat], np.linspace(0.05, 0.95, grid)))
    avg = []
    for v in qs:
        tmp = data.copy(); tmp[feat] = v
        avg.append(model.predict_proba(tmp)[:, 1].mean())
    return qs, np.array(avg)


try:
    fig, ax = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow))
    PartialDependenceDisplay.from_estimator(final_model, X.astype(float), pdp_feats, kind="both",
                                            subsample=50, grid_resolution=30,
                                            random_state=SEED, ax=np.atleast_1d(ax).ravel()[:len(pdp_feats)],
                                            ice_lines_kw={"alpha": 0.15, "color": "gray"},
                                            pd_line_kw={"color": "tab:red", "lw": 2})
    for a in np.atleast_1d(ax).ravel()[len(pdp_feats):]:
        a.axis("off")
    fig.suptitle("Partial dependence (red = average, grey = ICE) - P(landslide)")
    fig.tight_layout(); fig.savefig(eout("pdp_top_features.png"), dpi=150); plt.close(fig)
    plt.close("all")
except Exception as e:
    log(f"[warn] sklearn PartialDependenceDisplay failed ({e}); using manual PDP.")
    plt.close("all")
    fig, ax = plt.subplots(nrow, ncol, figsize=(5 * ncol, 4 * nrow))
    for a, f in zip(np.atleast_1d(ax).ravel(), pdp_feats):
        gx, gy = manual_pdp(final_model, X, f)
        a.plot(gx, gy, color="tab:red"); a.set_xlabel(f); a.set_ylabel("P(landslide)")
    for a in np.atleast_1d(ax).ravel()[len(pdp_feats):]:
        a.axis("off")
    fig.suptitle("Partial dependence (average) - P(landslide)")
    fig.tight_layout(); fig.savefig(eout("pdp_top_features.png"), dpi=150); plt.close(fig)

# 2-D PDP for the two most important features
try:
    fig, ax = plt.subplots(figsize=(6, 5))
    PartialDependenceDisplay.from_estimator(final_model, X.astype(float), [(pdp_feats[0], pdp_feats[1])],
                                            grid_resolution=25, ax=ax)
    fig.tight_layout(); fig.savefig(eout("pdp_2d_top2.png"), dpi=150); plt.close(fig)
except Exception as e:
    log(f"[warn] 2-D PDP skipped: {e}")
    plt.close("all")

# PDP values as CSV (manual, always works)
pdp_rows = []
for f in features:
    gx, gy = manual_pdp(final_model, X, f)
    pdp_rows += [{"feature": f, "value": a, "avg_prob": b} for a, b in zip(gx, gy)]
pd.DataFrame(pdp_rows).to_csv(eout("pdp_values.csv"), index=False)
log("[done] PDP")

# ---- 7.5 LIME -------------------------------------------------------------
lime_explainer = LimeTabularExplainer(
    X.values, feature_names=features, class_names=["No landslide", "Landslide"],
    mode="classification", discretize_continuous=True, random_state=SEED)


def predict_fn(arr):
    return final_model.predict_proba(pd.DataFrame(arr, columns=features))


# pick representative instances
if has_test_labels:
    pool, pool_y = X_test, y_test.values
    pr = test_proba
    pick = {}
    tp = np.where((pool_y == 1) & (pr >= 0.5))[0]
    fn = np.where((pool_y == 1) & (pr < 0.5))[0]
    fp = np.where((pool_y == 0) & (pr >= 0.5))[0]
    tn = np.where((pool_y == 0) & (pr < 0.5))[0]
    if len(tp): pick["true_positive"] = tp[np.argmax(pr[tp])]
    if len(fn): pick["false_negative"] = fn[np.argmin(pr[fn])]
    if len(fp): pick["false_positive"] = fp[np.argmax(pr[fp])]
    if len(tn): pick["true_negative"] = tn[np.argmin(pr[tn])]
else:
    pool = X_test
    pr = test_proba
    pick = {"highest_risk": int(np.argmax(pr)), "lowest_risk": int(np.argmin(pr))}

lime_rows = []
for name, idx in pick.items():
    exp = lime_explainer.explain_instance(pool.iloc[int(idx)].values, predict_fn,
                                          num_features=len(features), num_samples=5000)
    exp.save_to_file(eout(f"lime_{name}.html"))
    fig = exp.as_pyplot_figure()
    fig.suptitle(f"LIME - {name} (P(landslide)={pr[int(idx)]:.2f})", y=1.0)
    fig.tight_layout(); fig.savefig(eout(f"lime_{name}.png"), dpi=150); plt.close(fig)
    for rule, w in exp.as_list():
        lime_rows.append({"case": name, "test_row": int(idx),
                          "prob": float(pr[int(idx)]), "rule": rule, "weight": w})
pd.DataFrame(lime_rows).to_csv(eout("lime_local_explanations.csv"), index=False)

# aggregated LIME: mean |weight| per feature over random training instances
rng = np.random.RandomState(SEED)
agg = pd.Series(0.0, index=features)
sel = rng.choice(len(X), size=min(N_LIME_GLOBAL, len(X)), replace=False)
for i in sel:
    exp = lime_explainer.explain_instance(X.iloc[i].values, predict_fn,
                                          num_features=len(features), num_samples=2000)
    for fi, w in exp.as_map()[1]:
        agg.iloc[fi] += abs(w)
agg = (agg / len(sel)).sort_values(ascending=False)
agg.to_csv(eout("lime_mean_abs_weight.csv"), header=["mean_abs_lime_weight"])
importance_tables["LIME (mean abs)"] = agg
fig, ax = plt.subplots(figsize=(8, 7))
agg.sort_values().plot(kind="barh", ax=ax, color="tab:purple")
ax.set_title(f"LIME aggregated importance ({len(sel)} train instances)")
fig.tight_layout(); fig.savefig(eout("lime_aggregated_importance.png"), dpi=150); plt.close(fig)
log(f"[done] LIME (local cases: {list(pick.keys())})")

# ---- 7.6 SHAP interaction values ------------------------------------------
inter_summary = {}
for tag, data in datasets.items():
    iv = _pos_class_inter(explainer.shap_interaction_values(data))
    M = np.abs(iv).mean(axis=0)                     # (f, f) mean |interaction|
    pd.DataFrame(M, index=features, columns=features).to_csv(
        eout(f"shap_interaction_matrix_{tag}.csv"))

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(M, cmap="viridis")
    ax.set_xticks(range(len(features))); ax.set_xticklabels(features, rotation=90)
    ax.set_yticks(range(len(features))); ax.set_yticklabels(features)
    ax.set_title(f"Mean |SHAP interaction| - {tag} (diagonal = main effects)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout(); fig.savefig(eout(f"shap_interaction_heatmap_{tag}.png"), dpi=150)
    plt.close(fig)

    pairs = []
    for i in range(len(features)):
        for j in range(i + 1, len(features)):
            pairs.append({"feature_1": features[i], "feature_2": features[j],
                          "interaction_strength": 2 * M[i, j]})   # i->j plus j->i
    pairs = pd.DataFrame(pairs).sort_values("interaction_strength", ascending=False)
    pairs.to_csv(eout(f"shap_interaction_top_pairs_{tag}.csv"), index=False)
    inter_summary[tag] = pairs

    if tag == "train":
        f1_, f2_ = pairs.iloc[0]["feature_1"], pairs.iloc[0]["feature_2"]
        plt.figure(figsize=(6, 5))
        shap.dependence_plot((f1_, f2_), iv, data, show=False)
        plt.tight_layout(); plt.savefig(eout("shap_interaction_dependence_top_pair.png"),
                                        dpi=150); plt.close()
log("[done] SHAP interaction values")

# ---- 7.7 Cross-method comparison + consensus ranking ----------------------
imp_df = pd.DataFrame(importance_tables)
imp_df.to_csv(eout("all_importances_raw.csv"))
rank_df = imp_df.rank(ascending=False, method="average")
rank_df["mean_rank"] = rank_df.mean(axis=1)
rank_df = rank_df.sort_values("mean_rank")
rank_df.to_csv(eout("consensus_feature_ranking.csv"))
corr = imp_df.corr(method="spearman")
corr.to_csv(eout("method_agreement_spearman.csv"))

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.index)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
ax.set_title("Agreement between importance methods (Spearman)")
fig.colorbar(im, ax=ax)
fig.tight_layout(); fig.savefig(eout("method_agreement_heatmap.png"), dpi=150); plt.close(fig)

# ---- 7.8 Written explainability report ------------------------------------
def md_table(df_, digits=4):
    return df_.round(digits).to_markdown() if hasattr(df_, "to_markdown") else df_.round(digits).to_string()


try:
    import tabulate  # noqa: F401  (needed by to_markdown)
except ImportError:
    md_table = lambda df_, digits=4: "```\n" + df_.round(digits).to_string() + "\n```"

lines = ["# Explainability report - LightGBM landslide model (NER India)", ""]
lines += [f"- Training rows: {len(X)}  |  Features: {len(features)}",
          f"- Test rows: {len(X_test)}  |  Test labels available: {has_test_labels}",
          f"- SHAP values are in log-odds of the positive class (landslide).", ""]
lines += ["## 1. Consensus ranking (lower mean rank = more important)", "",
          md_table(rank_df.head(15), 2), ""]
lines += ["## 2. Split vs Gain importance", "",
          "Split = how often a feature is used; Gain = total loss reduction from its splits. "
          "Gain is usually the more meaningful measure.", "",
          "![split-gain](split_gain_importance.png)", ""]
lines += ["## 3. SHAP", "",
          "Top features by mean |SHAP| (train):", "",
          md_table(importance_tables["SHAP (mean abs)"].head(10).rename("mean_abs_shap").to_frame()), "",
          "![beeswarm](shap_summary_beeswarm_train.png)",
          "![bar](shap_bar_train.png)",
          "![dependence](shap_dependence_top_features.png)", ""]
if "test" in datasets:
    lines += ["Test set:", "", "![beeswarm test](shap_summary_beeswarm_test.png)", ""]
lines += ["## 4. Permutation importance (drop in ROC-AUC)", "",
          "Train (optimistic, model has seen this data):", "",
          md_table(perm_train.head(10).rename("auc_drop").to_frame()), "",
          "![perm train](permutation_importance_train.png)", ""]
if has_test_labels:
    lines += ["Test (more trustworthy for generalisation):", "",
              md_table(perm_test.head(10).rename("auc_drop").to_frame()), "",
              "![perm test](permutation_importance_test.png)", ""]
lines += ["## 5. Partial dependence", "",
          "![pdp](pdp_top_features.png)", "![pdp2d](pdp_2d_top2.png)", ""]
lines += ["## 6. LIME", "",
          f"Local explanations for: {', '.join(pick.keys())} "
          "(see lime_*.html / lime_*.png / lime_local_explanations.csv).", "",
          "Aggregated LIME importance:", "",
          md_table(agg.head(10).rename("mean_abs_lime_weight").to_frame()), "",
          "![lime agg](lime_aggregated_importance.png)", ""]
for name in pick:
    lines.append(f"![lime {name}](lime_{name}.png)")
lines += ["", "## 7. SHAP interaction values", "",
          "Pair strength = 2 x mean |SHAP interaction| (train). Top pairs:", "",
          md_table(inter_summary["train"].head(10).set_index(["feature_1", "feature_2"])), "",
          "![interaction heatmap](shap_interaction_heatmap_train.png)",
          "![interaction dependence](shap_interaction_dependence_top_pair.png)", ""]
lines += ["## 8. Agreement between methods (Spearman)", "",
          md_table(corr, 2), "", "![agreement](method_agreement_heatmap.png)", "",
          "## Caveats", "",
          "- Small dataset (~116 rows): importances and interactions are noisy; "
          "trust patterns that are consistent across several methods.",
          "- Correlated features split importance between them (SHAP/permutation/LIME all affected).",
          "- PDP assumes features are independent; check SHAP dependence for the realistic picture.",
          "- LIME is a local linear approximation and varies with its random sampling.",
          "- Importance describes the model's behaviour, not physical causation."]
with open(eout("explainability_report.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

log("\nTop 10 consensus features:")
log(rank_df.head(10)[["mean_rank"]].round(2).to_string())
log(f"Explainability outputs saved to: {EXP_DIR}")

# --------------------------------------------------------------------------
# 8. Save reports
# --------------------------------------------------------------------------
with open(out("metrics.json"), "w") as f:
    json.dump(all_results, f, indent=2, default=float)
with open(out("report.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

log(f"\nAll outputs saved to: {OUT_DIR}")