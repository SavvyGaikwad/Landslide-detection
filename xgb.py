"""
Landslide prediction in North-East India (NER) using XGBoost + Explainability
-----------------------------------------------------------------------------
Workflow
  1. Train on the FULL ner_train.csv (no hold-out split).
  2. Stratified K-fold CV -> grid search (ROC-AUC) -> per-fold + out-of-fold metrics.
  3. Retrain best model on ALL training rows.
  4. Test on ner_synthetic_test.csv.
  5. EXPLAINABILITY (saved in <OUT_DIR>\\explainability):
       - Gain / weight / cover importance
       - SHAP summary (beeswarm + bar), SHAP waterfall (selected test cases)
       - SHAP interaction values (heatmap, top pairs, dependence plot)
       - PDP (1-D and 2-D) with sklearn PartialDependenceDisplay
       - LIME (LimeTabularExplainer) for individual predictions
       - explainability_report.md  (auto-generated summary of everything)

Install :
  pip install xgboost scikit-learn pandas numpy matplotlib joblib shap lime
"""

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # save figures to disk, never block on a window
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import PartialDependenceDisplay, partial_dependence
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import DMatrix, XGBClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# 1. CONFIG
# ----------------------------------------------------------------------------
BASE = Path(r"C:\Users\hp\OneDrive\Desktop\Study Material\MTech\ML\LS Pred")
TRAIN_PATH = BASE / "dataset" / "ner_train.csv"
TEST_PATH = BASE / "dataset" / "ner_synthetic_test.csv"
OUT_DIR = BASE / "model" / "xgboost"
XAI_DIR = OUT_DIR / "explainability"
OUT_DIR.mkdir(parents=True, exist_ok=True)
XAI_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "landslide"
RANDOM_STATE = 42
N_SPLITS = 5
THRESHOLD = 0.5

DROP_COLS = ["neg_type", "date"]   # label leakage / non-informative
USE_LAT_LON = True
DO_TUNING = True

# Explainability settings
TOP_N_PDP = 6          # number of top features for 1-D PDP
LIME_NUM_FEATURES = 10
LIME_NUM_SAMPLES = 5000


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def compute_metrics(y_true, proba, thr=THRESHOLD):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y_true)) == 2
    return {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "f1": f1_score(y_true, pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba) if both else float("nan"),
        "pr_auc": average_precision_score(y_true, proba) if both else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def load_xy(path, feature_cols=None):
    df = pd.read_csv(path)
    y = df[TARGET].astype(int) if TARGET in df.columns else None
    drop = [c for c in DROP_COLS if c in df.columns]
    if not USE_LAT_LON:
        drop += [c for c in ("lat", "lon") if c in df.columns]
    X = df.drop(columns=([TARGET] if TARGET in df.columns else []) + drop)
    if feature_cols is not None:
        missing = [c for c in feature_cols if c not in X.columns]
        if missing:
            raise ValueError(f"Test file is missing training features: {missing}")
        X = X[feature_cols]
    return df, X, y


def md_table(df, floatfmt="{:.4f}"):
    """DataFrame -> markdown table (no 'tabulate' dependency)."""
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = []
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
                 for v in r.values]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + rows)


# ----------------------------------------------------------------------------
# 2. LOAD TRAINING DATA
# ----------------------------------------------------------------------------
train_df, X_train, y_train = load_xy(TRAIN_PATH)
FEATURES = list(X_train.columns)
print(f"Train : {X_train.shape[0]} rows x {len(FEATURES)} features")
print("Class balance (train):\n", y_train.value_counts().to_string(), "\n")

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"scale_pos_weight = {scale_pos_weight:.2f}\n")

cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def make_model(**params):
    return XGBClassifier(
        objective="binary:logistic", eval_metric="logloss",
        scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE,
        n_jobs=-1, **params,
    )


# ----------------------------------------------------------------------------
# 3. K-FOLD CV HYPER-PARAMETER SEARCH
# ----------------------------------------------------------------------------
if DO_TUNING:
    param_grid = {
        "n_estimators": [100, 200, 400],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.7, 1.0],
        "min_child_weight": [1, 3],
    }
    search = GridSearchCV(make_model(), param_grid, scoring="roc_auc",
                          cv=cv, n_jobs=-1, verbose=1)
    search.fit(X_train, y_train)
    best_params = search.best_params_
    print("\nBest params :", best_params)
    print(f"Best CV AUC : {search.best_score_:.3f}\n")
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(
        OUT_DIR / "grid_search_results.csv", index=False)
else:
    best_params = dict(n_estimators=300, max_depth=3, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8, min_child_weight=1)

model = make_model(**best_params)

# ----------------------------------------------------------------------------
# 4. K-FOLD REPORT
# ----------------------------------------------------------------------------
fold_rows = []
oof_proba = np.zeros(len(y_train))
for fold, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train), start=1):
    m = make_model(**best_params)
    m.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
    p = m.predict_proba(X_train.iloc[va_idx])[:, 1]
    oof_proba[va_idx] = p
    row = compute_metrics(y_train.iloc[va_idx], p)
    row["fold"] = fold
    fold_rows.append(row)

fold_df = pd.DataFrame(fold_rows).set_index("fold")
metric_cols = ["accuracy", "balanced_accuracy", "precision", "recall",
               "specificity", "f1", "mcc", "roc_auc", "pr_auc"]
summary = fold_df[metric_cols].agg(["mean", "std"]).T
fold_df.to_csv(OUT_DIR / "cv_fold_metrics.csv")
summary.to_csv(OUT_DIR / "cv_summary_mean_std.csv")
print(f"{N_SPLITS}-fold CV (mean +/- std over folds)")
for k, r in summary.iterrows():
    print(f"  {k:<18}: {r['mean']:.3f} +/- {r['std']:.3f}")

oof_metrics = compute_metrics(y_train, oof_proba)
pd.DataFrame({"y_true": y_train.values, "oof_proba": oof_proba,
              "oof_pred": (oof_proba >= THRESHOLD).astype(int)}).to_csv(
    OUT_DIR / "cv_oof_predictions.csv", index=False)

# ----------------------------------------------------------------------------
# 5. RETRAIN ON ALL TRAINING DATA
# ----------------------------------------------------------------------------
model.fit(X_train, y_train)

# ----------------------------------------------------------------------------
# 6. TEST ON ner_synthetic_test.csv
# ----------------------------------------------------------------------------
test_df, X_test, y_test = load_xy(TEST_PATH, feature_cols=FEATURES)
print(f"\nTest  : {X_test.shape[0]} rows")
if y_test is not None:
    print("Class balance (test):\n", y_test.value_counts().to_string())

test_proba = model.predict_proba(X_test)[:, 1]
test_pred = (test_proba >= THRESHOLD).astype(int)

pred_out = test_df.copy()
pred_out["landslide_prob"] = test_proba
pred_out["landslide_pred"] = test_pred
pred_out.to_csv(OUT_DIR / "test_predictions.csv", index=False)

test_metrics = None
if y_test is not None:
    test_metrics = compute_metrics(y_test, test_proba)
    print("\nSynthetic test-set results")
    for k in metric_cols:
        print(f"  {k:<18}: {test_metrics[k]:.3f}")
    report_txt = classification_report(
        y_test, test_pred, target_names=["No landslide", "Landslide"], zero_division=0)
    print("\n", report_txt)
    (OUT_DIR / "classification_report_test.txt").write_text(report_txt)
else:
    print(f"'{TARGET}' column not found in test file -> predictions only.")

# ----------------------------------------------------------------------------
# 7. PERFORMANCE PLOTS
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
fold_df[["roc_auc", "f1", "recall", "precision"]].plot(kind="bar", ax=ax[0], rot=0)
ax[0].set_ylim(0, 1.05)
ax[0].set_title(f"Per-fold metrics ({N_SPLITS}-fold CV)")
RocCurveDisplay.from_predictions(y_train, oof_proba, ax=ax[1])
ax[1].plot([0, 1], [0, 1], "k--", lw=1)
ax[1].set_title("ROC - out-of-fold (train)")
ConfusionMatrixDisplay.from_predictions(
    y_train, (oof_proba >= THRESHOLD).astype(int),
    display_labels=["No LS", "LS"], cmap="Blues", ax=ax[2])
ax[2].set_title("Confusion matrix - out-of-fold")
plt.tight_layout()
plt.savefig(OUT_DIR / "cv_evaluation.png", dpi=150)
plt.close()

if y_test is not None:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, test_pred, display_labels=["No LS", "LS"], cmap="Blues", ax=ax[0])
    ax[0].set_title("Confusion matrix (synthetic test)")
    if len(np.unique(y_test)) == 2:
        RocCurveDisplay.from_predictions(y_test, test_proba, ax=ax[1])
        ax[1].plot([0, 1], [0, 1], "k--", lw=1)
        PrecisionRecallDisplay.from_predictions(y_test, test_proba, ax=ax[2])
    ax[1].set_title("ROC curve (synthetic test)")
    ax[2].set_title("Precision-Recall (synthetic test)")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "test_evaluation.png", dpi=150)
    plt.close()

# ----------------------------------------------------------------------------
# 8. SAVE MODEL + METRICS (before explainability, so a failure there is harmless)
# ----------------------------------------------------------------------------
model.save_model(str(OUT_DIR / "xgb_landslide_model.json"))
joblib.dump({"model": model, "features": FEATURES, "threshold": THRESHOLD},
            OUT_DIR / "xgb_landslide.joblib")
with open(OUT_DIR / "metrics.json", "w") as f:
    json.dump({
        "best_params": best_params, "n_splits": N_SPLITS, "threshold": THRESHOLD,
        "cv_mean_std": {k: {"mean": float(r["mean"]), "std": float(r["std"])}
                        for k, r in summary.iterrows()},
        "cv_out_of_fold": oof_metrics, "synthetic_test": test_metrics,
    }, f, indent=2, default=float)
print(f"\nSaved model + performance results to: {OUT_DIR}")

# ============================================================================
# 9. EXPLAINABILITY
# ============================================================================
print("\n" + "=" * 70 + "\nEXPLAINABILITY\n" + "=" * 70)
report = []          # lines of the markdown report
errors = []          # components that failed


def safe(name, fn):
    """Run one explainability component; log failure instead of crashing."""
    try:
        return fn()
    except Exception as e:                      # noqa: BLE001
        msg = f"{name} failed: {type(e).__name__}: {e}"
        print("  [!]", msg)
        errors.append(msg)
        return None


report += [
    "# Explainability report - XGBoost landslide model (NER)",
    "",
    f"- Training rows: {len(X_train)}  |  Features: {len(FEATURES)}  |  "
    f"Test rows: {len(X_test)}",
    f"- Best hyper-parameters: `{best_params}`",
    f"- Decision threshold: {THRESHOLD}",
    "- SHAP values are in **log-odds** units of the landslide class "
    "(positive = pushes prediction towards landslide).",
    "",
]

# ---- 9.1 Gain / weight / cover importance ----------------------------------
imp_df = None


def do_gain():
    global imp_df
    booster = model.get_booster()
    cols = {}
    for t in ("gain", "total_gain", "weight", "cover"):
        cols[t] = pd.Series(booster.get_score(importance_type=t))
    imp_df = pd.DataFrame(cols).reindex(FEATURES).fillna(0)
    imp_df["gain_norm_%"] = 100 * imp_df["gain"] / imp_df["gain"].sum()
    imp_df = imp_df.sort_values("gain", ascending=False)
    imp_df.to_csv(XAI_DIR / "importance_gain_weight_cover.csv")

    s = imp_df["gain"].sort_values()
    plt.figure(figsize=(7, max(4, 0.3 * len(FEATURES))))
    s.plot(kind="barh", color="teal")
    plt.xlabel("Importance (average gain)")
    plt.title("XGBoost gain importance")
    plt.tight_layout()
    plt.savefig(XAI_DIR / "gain_importance.png", dpi=150)
    plt.close()
    print("  gain importance done")


safe("Gain importance", do_gain)

# ---- 9.2 SHAP (summary, waterfall, interaction) ----------------------------
# NOTE: shap.TreeExplainer(model) breaks with XGBoost >= 3.0 on older SHAP
# versions ("could not convert string to float: '[5E-1]'"). XGBoost's own
# TreeSHAP (pred_contribs / pred_interactions) gives the same values, so we
# use it directly and wrap the result in a shap.Explanation for the plots.
booster = model.get_booster()


def get_explanation(X):
    contrib = booster.predict(DMatrix(X), pred_contribs=True)   # (n, f+1), log-odds
    return shap.Explanation(
        values=contrib[:, :-1],
        base_values=contrib[:, -1],
        data=X.values,
        feature_names=list(X.columns),
    )


shap_tables = {}      # tag -> DataFrame (mean|SHAP| + direction)
inter_tables = {}     # tag -> DataFrame of top interaction pairs


def do_shap_global(tag, X):
    exp = get_explanation(X)
    vals = exp.values

    # --- summary beeswarm
    plt.figure()
    shap.summary_plot(vals, X, show=False, max_display=len(FEATURES))
    plt.title(f"SHAP summary (beeswarm) - {tag}")
    plt.tight_layout()
    plt.savefig(XAI_DIR / f"shap_summary_beeswarm_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- summary bar (mean |SHAP|)
    plt.figure()
    shap.summary_plot(vals, X, plot_type="bar", show=False, max_display=len(FEATURES))
    plt.title(f"SHAP mean |value| - {tag}")
    plt.tight_layout()
    plt.savefig(XAI_DIR / f"shap_summary_bar_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close()

    # --- table: importance + direction (Spearman between feature value & SHAP)
    rows = []
    for j, f in enumerate(FEATURES):
        xv, sv = X[f].values, vals[:, j]
        if np.std(xv) > 0 and np.std(sv) > 0:
            rho = pd.Series(xv).corr(pd.Series(sv), method="spearman")
        else:
            rho = np.nan
        rows.append({"feature": f, "mean_abs_shap": np.abs(sv).mean(),
                     "direction_rho": rho})
    tbl = pd.DataFrame(rows).set_index("feature").sort_values(
        "mean_abs_shap", ascending=False)
    tbl["effect"] = np.where(
        tbl["direction_rho"] > 0.2, "higher value -> higher risk",
        np.where(tbl["direction_rho"] < -0.2, "higher value -> lower risk",
                 "non-monotonic / weak"))
    tbl.to_csv(XAI_DIR / f"shap_importance_{tag}.csv")
    shap_tables[tag] = tbl
    pd.DataFrame(vals, columns=FEATURES).to_csv(XAI_DIR / f"shap_values_{tag}.csv", index=False)
    print(f"  SHAP summary done ({tag})")


def do_shap_interaction(tag, X):
    inter = booster.predict(DMatrix(X), pred_interactions=True)  # (n, f+1, f+1)
    inter = np.asarray(inter)[:, :-1, :-1]                       # drop bias row/col
    M = np.abs(inter).mean(axis=0)
    M_df = pd.DataFrame(M, index=FEATURES, columns=FEATURES)
    M_df.to_csv(XAI_DIR / f"shap_interaction_matrix_{tag}.csv")

    # heatmap (diagonal = main effect, off-diagonal = interaction)
    fig, ax = plt.subplots(figsize=(0.55 * len(FEATURES) + 3, 0.5 * len(FEATURES) + 2.5))
    im = ax.imshow(M, cmap="viridis")
    ax.set_xticks(range(len(FEATURES)))
    ax.set_yticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=90)
    ax.set_yticklabels(FEATURES)
    plt.colorbar(im, ax=ax, label="mean |SHAP interaction|")
    ax.set_title(f"SHAP interaction matrix - {tag}")
    plt.tight_layout()
    plt.savefig(XAI_DIR / f"shap_interaction_heatmap_{tag}.png", dpi=150)
    plt.close()

    # ranked off-diagonal pairs (x2: effect is split between (i,j) and (j,i))
    pairs = []
    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            pairs.append({"feature_1": FEATURES[i], "feature_2": FEATURES[j],
                          "mean_abs_interaction": 2 * M[i, j]})
    pairs = pd.DataFrame(pairs).sort_values("mean_abs_interaction", ascending=False)
    pairs.to_csv(XAI_DIR / f"shap_interaction_pairs_{tag}.csv", index=False)
    inter_tables[tag] = pairs.head(10)

    # dependence plot for the strongest pair
    top = pairs.iloc[0]
    main_vals = get_explanation(X).values
    plt.figure()
    shap.dependence_plot(top["feature_1"], main_vals, X,
                         interaction_index=top["feature_2"], show=False)
    plt.title(f"SHAP dependence: {top['feature_1']} x {top['feature_2']} ({tag})")
    plt.tight_layout()
    plt.savefig(XAI_DIR / f"shap_dependence_top_pair_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  SHAP interaction done ({tag})")


datasets = {"train": X_train, "test": X_test}
for tag, Xd in datasets.items():
    safe(f"SHAP global ({tag})", lambda t=tag, x=Xd: do_shap_global(t, x))
    safe(f"SHAP interaction ({tag})", lambda t=tag, x=Xd: do_shap_interaction(t, x))

# ---- 9.3 choose individual cases (used by waterfall + LIME) -----------------
cases = {}      # label -> positional index in X_test
if y_test is not None:
    yt = y_test.values
    sel = {
        "true_positive": np.where((yt == 1) & (test_pred == 1))[0],
        "false_negative": np.where((yt == 1) & (test_pred == 0))[0],
        "false_positive": np.where((yt == 0) & (test_pred == 1))[0],
        "true_negative": np.where((yt == 0) & (test_pred == 0))[0],
    }
    for lab, idx in sel.items():
        if len(idx) == 0:
            continue
        # most confident example of each kind
        if lab in ("true_positive", "false_positive"):
            cases[lab] = int(idx[np.argmax(test_proba[idx])])
        else:
            cases[lab] = int(idx[np.argmin(test_proba[idx])])
else:
    cases["highest_risk"] = int(np.argmax(test_proba))
    cases["lowest_risk"] = int(np.argmin(test_proba))
    cases["most_uncertain"] = int(np.argmin(np.abs(test_proba - 0.5)))
print("  cases selected:", cases)


def do_waterfall():
    exp = get_explanation(X_test)
    for lab, i in cases.items():
        plt.figure()
        shap.plots.waterfall(exp[i], max_display=12, show=False)
        plt.title(f"SHAP waterfall - {lab} (test row {i}, p={test_proba[i]:.2f})")
        plt.savefig(XAI_DIR / f"shap_waterfall_{lab}.png", dpi=150, bbox_inches="tight")
        plt.close()
    print("  SHAP waterfall done")


safe("SHAP waterfall", do_waterfall)

# ---- 9.4 Partial dependence (PDP) ------------------------------------------
pdp_top = []


def do_pdp():
    global pdp_top
    order = (imp_df["gain"].sort_values(ascending=False).index.tolist()
             if imp_df is not None else FEATURES)
    pdp_top = order[:TOP_N_PDP]

    # 1-D PDP (average) + ICE lines (sampled) on training data
    fig, ax = plt.subplots(figsize=(15, 4.2 * int(np.ceil(len(pdp_top) / 3))))
    PartialDependenceDisplay.from_estimator(
        model, X_train, features=pdp_top, kind="both", subsample=50,
        response_method="predict_proba", grid_resolution=40,
        n_cols=3, ax=ax, random_state=RANDOM_STATE,
        ice_lines_kw={"alpha": 0.15, "color": "grey"},
        pd_line_kw={"color": "red", "lw": 2.5})
    fig.suptitle("Partial dependence + ICE (P(landslide)), top features by gain")
    plt.tight_layout()
    plt.savefig(XAI_DIR / "pdp_1d_top_features.png", dpi=150)
    plt.close()

    # numeric PDP values for the report
    rows = []
    for f in pdp_top:
        r = partial_dependence(model, X_train, [f], kind="average",
                               response_method="predict_proba", grid_resolution=40)
        grid = r["grid_values"][0]
        avg = r["average"][0]
        pd.DataFrame({f: grid, "partial_dependence": avg}).to_csv(
            XAI_DIR / f"pdp_values_{f}.csv", index=False)
        rows.append({"feature": f,
                     "pdp_min": avg.min(), "pdp_max": avg.max(),
                     "pdp_range": avg.max() - avg.min(),
                     "value_at_pdp_max": grid[int(np.argmax(avg))]})
    pd.DataFrame(rows).set_index("feature").to_csv(XAI_DIR / "pdp_summary.csv")
    print("  PDP 1-D done")

    # 2-D PDP for strongest SHAP-interaction pair (if available)
    if "train" in inter_tables:
        p = inter_tables["train"].iloc[0]
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        PartialDependenceDisplay.from_estimator(
            model, X_train, features=[(p["feature_1"], p["feature_2"])],
            response_method="predict_proba", grid_resolution=30, ax=ax)
        ax.set_title(f"2-D PDP: {p['feature_1']} x {p['feature_2']}")
        plt.tight_layout()
        plt.savefig(XAI_DIR / "pdp_2d_top_interaction.png", dpi=150)
        plt.close()
        print("  PDP 2-D done")


safe("PDP", do_pdp)

# ---- 9.5 LIME ---------------------------------------------------------------
lime_results = {}


def do_lime():
    lime_explainer = LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=FEATURES,
        class_names=["No landslide", "Landslide"],
        mode="classification",
        discretize_continuous=True,
        random_state=RANDOM_STATE,
    )

    def predict_fn(arr):
        return model.predict_proba(pd.DataFrame(arr, columns=FEATURES))

    for lab, i in cases.items():
        exp = lime_explainer.explain_instance(
            X_test.iloc[i].values, predict_fn,
            num_features=LIME_NUM_FEATURES, num_samples=LIME_NUM_SAMPLES)
        exp.save_to_file(str(XAI_DIR / f"lime_{lab}.html"))
        fig = exp.as_pyplot_figure()
        fig.suptitle(f"LIME - {lab} (test row {i}, p={test_proba[i]:.2f})")
        fig.tight_layout()
        fig.savefig(XAI_DIR / f"lime_{lab}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        lw = pd.DataFrame(exp.as_list(), columns=["rule", "weight"])
        lw.to_csv(XAI_DIR / f"lime_weights_{lab}.csv", index=False)
        lime_results[lab] = {"row": i, "proba": float(test_proba[i]),
                             "local_pred": float(exp.local_pred[0]),
                             "weights": lw}
    print("  LIME done")


safe("LIME", do_lime)

# ---- 9.6 Markdown report ----------------------------------------------------
report.append("## 1. Gain importance (global, model-internal)")
if imp_df is not None:
    report += ["Average gain per split; cheap but can be biased toward features "
               "used in many/high-cardinality splits. Cross-check with SHAP below.", "",
               md_table(imp_df[["gain", "gain_norm_%", "weight", "cover"]].head(15)), "",
               "Figure: `gain_importance.png`", ""]

for tag in ("train", "test"):
    if tag in shap_tables:
        n = 15
        report += [f"## 2{'a' if tag == 'train' else 'b'}. SHAP summary - {tag} set",
                   "`mean_abs_shap` = average magnitude of a feature's contribution "
                   "(log-odds). `direction_rho` = Spearman correlation between feature "
                   "value and its SHAP value (>0: higher value raises landslide risk).", "",
                   md_table(shap_tables[tag][["mean_abs_shap", "direction_rho", "effect"]].head(n)),
                   "", f"Figures: `shap_summary_beeswarm_{tag}.png`, "
                       f"`shap_summary_bar_{tag}.png`", ""]

if len(shap_tables) == 2:
    top_tr = set(shap_tables["train"].head(5).index)
    top_te = set(shap_tables["test"].head(5).index)
    top_gain = set(imp_df.head(5).index) if imp_df is not None else set()
    report += ["### Agreement between rankings (top-5)",
               f"- SHAP train & test overlap: {sorted(top_tr & top_te)}",
               f"- Gain & SHAP(train) overlap: {sorted(top_gain & top_tr)}", ""]

if cases:
    report += ["## 3. SHAP waterfall - individual test cases",
               "Each waterfall starts at the base value E[f(x)] and adds each feature's "
               "contribution to reach the model output for that row.", ""]
    for lab, i in cases.items():
        extra = f", true label = {int(y_test.iloc[i])}" if y_test is not None else ""
        report.append(f"- **{lab}** - test row {i}, P(landslide) = {test_proba[i]:.3f}"
                      f"{extra} -> `shap_waterfall_{lab}.png`")
    report.append("")

for tag in ("train", "test"):
    if tag in inter_tables:
        report += [f"## 4. SHAP interactions - {tag} set (top 10 pairs)",
                   "Larger value = the effect of one feature depends more on the other.", "",
                   md_table(inter_tables[tag].set_index(["feature_1"])), "",
                   f"Figures: `shap_interaction_heatmap_{tag}.png`, "
                   f"`shap_dependence_top_pair_{tag}.png`", ""]

if pdp_top:
    report += ["## 5. Partial dependence (PDP / ICE)",
               f"Top {len(pdp_top)} features by gain: {pdp_top}. Red = average PDP, "
               "grey = ICE curves for individual samples (diverging ICE lines indicate "
               "interactions).", ""]
    ps = XAI_DIR / "pdp_summary.csv"
    if ps.exists():
        report += [md_table(pd.read_csv(ps).set_index("feature")), ""]
    report += ["Figures: `pdp_1d_top_features.png`, `pdp_2d_top_interaction.png`", ""]

if lime_results:
    report += ["## 6. LIME - local explanations",
               "LIME fits a local linear surrogate around each row; weights show how "
               "each (discretised) feature condition pushes P(landslide). "
               "`local_pred` should be close to the model probability - a large gap "
               "means the local explanation is unreliable.", ""]
    for lab, r in lime_results.items():
        report += [f"### {lab} (test row {r['row']})",
                   f"Model P(landslide) = {r['proba']:.3f}, LIME local_pred = "
                   f"{r['local_pred']:.3f}", "",
                   md_table(r["weights"].set_index("rule")), "",
                   f"Files: `lime_{lab}.html`, `lime_{lab}.png`", ""]

report += [
    "## 7. Interpretation notes",
    "- Explanations describe the **model**, not physical causation of landslides.",
    "- With ~116 training samples and spatially sampled negatives, check whether "
    "`lat`/`lon` dominate; if so, rerun with `USE_LAT_LON = False`.",
    "- Correlated features split credit among themselves in SHAP/gain; "
    "read groups of related features together.",
    "- PDP assumes feature independence; use ICE/SHAP dependence to confirm.",
    "- Synthetic test data: explanations on it show how the model behaves there, "
    "not necessarily on real events.",
    "",
]
if errors:
    report += ["## Components that failed", *[f"- {e}" for e in errors], ""]

(XAI_DIR / "explainability_report.md").write_text("\n".join(report), encoding="utf-8")
print(f"\nExplainability outputs + report saved to:\n  {XAI_DIR}")
if errors:
    print("\nSome components failed (see report):")
    for e in errors:
        print("  -", e)

# ----------------------------------------------------------------------------
# 10. PREDICT ON NEW DATA
# ----------------------------------------------------------------------------
# bundle = joblib.load(OUT_DIR / "xgb_landslide.joblib")
# new = pd.read_csv("new_points.csv")[bundle["features"]]
# new["landslide_prob"] = bundle["model"].predict_proba(new)[:, 1]
# new["landslide_pred"] = (new["landslide_prob"] >= bundle["threshold"]).astype(int)