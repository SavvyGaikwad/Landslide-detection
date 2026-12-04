"""
Landslide detection in North-East India using CatBoost  +  EXPLAINABILITY.
  1. Stratified K-fold CV on ner_train.csv (with small hyper-parameter grid)
  2. Retrain final model on ALL training data with best params
  3. Test on ner_synthetic_test.csv
  4. Explainability suite (saved to ...\\model\\catboost\\explainability):
       - Feature importance (PredictionValuesChange)
       - Loss function change (LossFunctionChange)
       - SHAP values (global + local + dependence plots)
       - Object importance (training samples influencing a prediction)
       - LIME (local explanations)
       - Partial dependence plots (PDP / ICE)
       - Cross-method comparison + a single HTML report
  5. Save model, metrics, predictions and plots to ...\\model\\catboost

Install:  pip install catboost scikit-learn pandas numpy matplotlib lime
Optional: pip install shap      (only used for an extra beeswarm plot)
"""
import os, json, itertools, base64, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import PartialDependenceDisplay
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, balanced_accuracy_score,
                             matthews_corrcoef, confusion_matrix, classification_report,
                             RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay,
                             precision_recall_curve)

warnings.filterwarnings("ignore")

# ----------------------------- CONFIG ---------------------------------
BASE      = r"C:\Users\hp\OneDrive\Desktop\Study Material\MTech\ML\LS Pred"
TRAIN_CSV = os.path.join(BASE, "dataset", "ner_train.csv")
TEST_CSV  = os.path.join(BASE, "dataset", "ner_synthetic_test.csv")
OUT_DIR   = os.path.join(BASE, "model", "catboost")
XAI_DIR   = os.path.join(OUT_DIR, "explainability")
TARGET    = "landslide"
USE_LATLON = True
N_SPLITS  = 5
SEED      = 42

# Explainability settings
RUN_EXPLAIN     = True
EXPLAIN_ON      = "test"   # "test" (falls back to train if no labels/test) or "train"
TOP_K_FEATURES  = 8        # features shown in PDP / dependence plots
N_LOCAL         = 4        # number of individual predictions explained locally
PDP_SAMPLE      = 1000     # rows used for PDP computation
LIME_SAMPLES    = 3000     # perturbations per LIME explanation
RUN_OBJECT_IMP  = True     # can be slow on large training sets
OBJ_TOP_SIZE    = 10       # top influential training objects per prediction

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(XAI_DIR, exist_ok=True)


# ------------------------ FEATURE ENGINEERING -------------------------
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    doy = df["date"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["rain_3d_to_30d"] = df["rain_3d_mm"] / (df["rain_30d_mm"] + 1e-6)
    df["rain_7d_to_30d"] = df["rain_7d_mm"] / (df["rain_30d_mm"] + 1e-6)
    return df


def get_X(df: pd.DataFrame) -> pd.DataFrame:
    # neg_type describes how samples were generated (leaks target) -> dropped
    drop = [TARGET, "neg_type", "date"]
    if not USE_LATLON:
        drop += ["lat", "lon"]
    return df.drop(columns=[c for c in drop if c in df.columns])


def metrics(y_true, prob, thr=0.5):
    pred = (prob >= thr).astype(int)
    return {
        "AUC": roc_auc_score(y_true, prob),
        "PR_AUC": average_precision_score(y_true, prob),
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced_Acc": balanced_accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, pred),
    }


def make_model(spw, **kw):
    p = dict(iterations=500, learning_rate=0.03, depth=4, l2_leaf_reg=5,
             scale_pos_weight=spw, eval_metric="AUC", random_seed=SEED,
             verbose=0, allow_writing_files=False)
    p.update(kw)
    return CatBoostClassifier(**p)


def spw_of(y):
    return float((y == 0).sum() / (y == 1).sum())


# ----------------------------- LOAD -----------------------------------
train = engineer(pd.read_csv(TRAIN_CSV))
X, y = get_X(train), train[TARGET].astype(int)
print("Train shape:", X.shape, "| class counts:", y.value_counts().to_dict())
print("Features:", list(X.columns), "\n")

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

# ------------- K-FOLD CV  +  small grid search (select on CV AUC) ------
grid = {"depth": [3, 4, 6], "l2_leaf_reg": [3, 5, 10], "iterations": [300, 500]}
combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]

grid_rows, best = [], None
for params in combos:
    oof = np.zeros(len(X))
    for tr_idx, va_idx in skf.split(X, y):
        m = make_model(spw_of(y.iloc[tr_idx]), **params)
        m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        oof[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
    auc = roc_auc_score(y, oof)
    grid_rows.append({**params, "cv_auc": auc, "cv_pr_auc": average_precision_score(y, oof)})
    print(f"{params} -> CV AUC {auc:.3f}")
    if best is None or auc > best[0]:
        best = (auc, params, oof)

pd.DataFrame(grid_rows).sort_values("cv_auc", ascending=False).to_csv(
    os.path.join(OUT_DIR, "grid_search_results.csv"), index=False)
best_params = best[1]
print("\nBest params:", best_params)

# Per-fold metrics with the best params
fold_rows, oof_prob = [], np.zeros(len(X))
for k, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    m = make_model(spw_of(y.iloc[tr_idx]), **best_params)
    m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    p = m.predict_proba(X.iloc[va_idx])[:, 1]
    oof_prob[va_idx] = p
    fold_rows.append({"fold": k, **metrics(y.iloc[va_idx], p)})
fold_df = pd.DataFrame(fold_rows)
summary = fold_df.drop(columns="fold").agg(["mean", "std"]).T
fold_df.to_csv(os.path.join(OUT_DIR, "cv_fold_metrics.csv"), index=False)
summary.to_csv(os.path.join(OUT_DIR, "cv_summary.csv"))
pd.DataFrame({"y_true": y, "oof_prob": oof_prob}).to_csv(
    os.path.join(OUT_DIR, "cv_oof_predictions.csv"), index=False)
print(f"\n=== {N_SPLITS}-fold CV (mean ± std over folds) ===")
print(summary.round(3).to_string(), "\n")

# F1-optimal threshold chosen from out-of-fold predictions (not from the test set)
pr, rc, th = precision_recall_curve(y, oof_prob)
f1s = 2 * pr[:-1] * rc[:-1] / (pr[:-1] + rc[:-1] + 1e-12)
opt_thr = float(th[np.argmax(f1s)])
print(f"F1-optimal threshold from CV: {opt_thr:.3f}")

# --------------------- RETRAIN FINAL MODEL ON ALL DATA ----------------
final = make_model(spw_of(y), **best_params)
final.fit(X, y)
final.save_model(os.path.join(OUT_DIR, "catboost_landslide.cbm"))

# ------------------------------ TEST ----------------------------------
test_raw = pd.read_csv(TEST_CSV)
test = engineer(test_raw)
X_te = get_X(test)
missing = [c for c in X.columns if c not in X_te.columns]
if missing:
    raise ValueError(f"Test file is missing columns: {missing}")
X_te = X_te[X.columns]
prob = final.predict_proba(X_te)[:, 1]

out_pred = test_raw.copy()
out_pred["prob_landslide"] = prob
out_pred["pred_0.5"] = (prob >= 0.5).astype(int)
out_pred["pred_cv_thr"] = (prob >= opt_thr).astype(int)
out_pred.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

results = {"best_params": best_params, "cv_mean": summary["mean"].to_dict(),
           "cv_std": summary["std"].to_dict(), "cv_f1_optimal_threshold": opt_thr}

y_te = None
if TARGET in test.columns:
    y_te = test[TARGET].astype(int)
    print("Test class counts:", y_te.value_counts().to_dict())
    results["test_thr_0.5"] = metrics(y_te, prob, 0.5)
    results["test_thr_cv"] = metrics(y_te, prob, opt_thr)
    print("\n=== Synthetic test (threshold 0.5) ===")
    for k, v in results["test_thr_0.5"].items():
        print(f"{k:13s}: {v:.3f}")
    print(f"\n=== Synthetic test (CV-derived threshold {opt_thr:.2f}) ===")
    for k, v in results["test_thr_cv"].items():
        print(f"{k:13s}: {v:.3f}")

    pred = (prob >= 0.5).astype(int)
    print("\nConfusion matrix:\n", confusion_matrix(y_te, pred))
    rep = classification_report(y_te, pred, target_names=["No landslide", "Landslide"])
    print(rep)
    with open(os.path.join(OUT_DIR, "test_classification_report.txt"), "w") as f:
        f.write(rep)

    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["No LS", "LS"])
    plt.title("Synthetic test - confusion matrix")
    plt.savefig(os.path.join(OUT_DIR, "test_confusion_matrix.png"), dpi=150); plt.close()
    RocCurveDisplay.from_predictions(y_te, prob)
    plt.title("Synthetic test - ROC")
    plt.savefig(os.path.join(OUT_DIR, "test_roc_curve.png"), dpi=150); plt.close()
    PrecisionRecallDisplay.from_predictions(y_te, prob)
    plt.title("Synthetic test - Precision/Recall")
    plt.savefig(os.path.join(OUT_DIR, "test_pr_curve.png"), dpi=150); plt.close()
else:
    print("No 'landslide' column in test file -> predictions saved, metrics skipped.")

# CV plots
RocCurveDisplay.from_predictions(y, oof_prob)
plt.title(f"ROC (out-of-fold, {N_SPLITS}-fold CV)")
plt.savefig(os.path.join(OUT_DIR, "cv_roc_curve.png"), dpi=150); plt.close()
ConfusionMatrixDisplay.from_predictions(y, (oof_prob >= 0.5).astype(int),
                                        display_labels=["No LS", "LS"])
plt.title("CV (out-of-fold) - confusion matrix")
plt.savefig(os.path.join(OUT_DIR, "cv_confusion_matrix.png"), dpi=150); plt.close()

# Feature importance (original quick version, kept)
imp = pd.Series(final.get_feature_importance(Pool(X, y)), index=X.columns).sort_values()
imp.sort_values(ascending=False).to_csv(os.path.join(OUT_DIR, "feature_importance.csv"))
imp.plot(kind="barh", figsize=(8, 8), title="CatBoost feature importance")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "feature_importance.png"), dpi=150); plt.close()
print("Top features:\n", imp.sort_values(ascending=False).head(10), "\n")

with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
    json.dump(results, f, indent=2, default=float)


# =====================================================================
#                          EXPLAINABILITY
# =====================================================================
def xp(name):
    return os.path.join(XAI_DIR, name)


def savefig(name):
    plt.tight_layout()
    plt.savefig(xp(name), dpi=150)
    plt.close()
    return name


def img_b64(name):
    path = xp(name)
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return f'<img src="data:image/png;base64,{base64.b64encode(f.read()).decode()}" style="max-width:100%;">'


def pick_local_instances(prob_e, y_e, n):
    """Pick informative rows: most confident positive, most confident negative,
    plus (if labels exist) a false negative and a false positive."""
    chosen, labels = [], []
    order = np.argsort(prob_e)
    chosen.append(int(order[-1])); labels.append("Highest-risk prediction")
    chosen.append(int(order[0]));  labels.append("Lowest-risk prediction")
    if y_e is not None:
        yv = y_e.values
        fn = np.where((yv == 1) & (prob_e < 0.5))[0]
        fp = np.where((yv == 0) & (prob_e >= 0.5))[0]
        if len(fn): chosen.append(int(fn[np.argmin(prob_e[fn])])); labels.append("Missed landslide (false negative)")
        if len(fp): chosen.append(int(fp[np.argmax(prob_e[fp])])); labels.append("False alarm (false positive)")
    # fill remaining with borderline cases
    for i in np.argsort(np.abs(prob_e - 0.5)):
        if len(chosen) >= n: break
        if int(i) not in chosen:
            chosen.append(int(i)); labels.append("Borderline prediction (p near 0.5)")
    return chosen[:max(n, 2)], labels[:max(n, 2)]


def html_table(df, floatfmt="{:.4f}"):
    return df.to_html(border=0, classes="tbl", float_format=lambda v: floatfmt.format(v))


if RUN_EXPLAIN:
    print("\n================ EXPLAINABILITY ================")
    report = {}          # section -> html fragments
    notes = []           # auto-generated interpretation bullets

    # ---- choose evaluation data for explanations -----------------------
    if EXPLAIN_ON == "test" and y_te is not None:
        X_e, y_e, src = X_te.reset_index(drop=True), y_te.reset_index(drop=True), "synthetic test set"
    else:
        X_e, y_e, src = X.reset_index(drop=True), y.reset_index(drop=True), "training set"
    prob_e = final.predict_proba(X_e)[:, 1]
    pool_e = Pool(X_e, y_e)
    pool_tr = Pool(X, y)
    print(f"Explaining on: {src}  ({len(X_e)} rows)")

    # ---- 1 & 2. Feature importance: PredictionValuesChange -------------
    pvc = None
    try:
        pvc = pd.Series(final.get_feature_importance(pool_tr, type="PredictionValuesChange"),
                        index=X.columns, name="PredictionValuesChange")
        pvc.sort_values(ascending=False).to_csv(xp("importance_prediction_values_change.csv"))
        pvc.sort_values().plot(kind="barh", figsize=(8, 7),
                               title="Feature importance - PredictionValuesChange (train)")
        plt.xlabel("Importance (%)")
        savefig("importance_prediction_values_change.png")
        print("[ok] PredictionValuesChange")
    except Exception as e:
        print("[skip] PredictionValuesChange:", e)

    # ---- 3. LossFunctionChange ------------------------------------------
    lfc = None
    try:
        lfc = pd.Series(final.get_feature_importance(pool_e, type="LossFunctionChange"),
                        index=X.columns, name="LossFunctionChange")
        lfc.sort_values(ascending=False).to_csv(xp("importance_loss_function_change.csv"))
        lfc.sort_values().plot(kind="barh", figsize=(8, 7), color="tab:orange",
                               title=f"Feature importance - LossFunctionChange ({src})")
        plt.xlabel("Increase in loss when feature is removed")
        savefig("importance_loss_function_change.png")
        print("[ok] LossFunctionChange")
    except Exception as e:
        print("[skip] LossFunctionChange:", e)

    # ---- 4. SHAP values --------------------------------------------------
    shap_df, shap_mean, base_val = None, None, None
    try:
        sv = final.get_feature_importance(pool_e, type="ShapValues")   # (n, n_features+1)
        shap_vals, base_val = sv[:, :-1], float(sv[0, -1])
        shap_df = pd.DataFrame(shap_vals, columns=X.columns)
        shap_df.to_csv(xp("shap_values.csv"), index=False)
        shap_mean = shap_df.abs().mean().rename("mean_abs_SHAP")
        shap_mean.sort_values(ascending=False).to_csv(xp("shap_mean_abs.csv"))

        # global bar
        shap_mean.sort_values().plot(kind="barh", figsize=(8, 7), color="tab:green",
                                     title="SHAP - mean |contribution| (log-odds)")
        savefig("shap_global_bar.png")

        # direction of effect per feature (Spearman of value vs SHAP)
        direction = {}
        for c in X.columns:
            r = pd.Series(X_e[c]).corr(shap_df[c], method="spearman")
            direction[c] = 0.0 if pd.isna(r) else float(r)
        direction = pd.Series(direction, name="value_vs_shap_spearman")
        direction.to_csv(xp("shap_direction.csv"))

        # manual beeswarm-like summary (strip plot ordered by importance)
        order = shap_mean.sort_values(ascending=False).index[:15][::-1]
        fig, ax = plt.subplots(figsize=(9, 7))
        rng = np.random.default_rng(SEED)
        for i, c in enumerate(order):
            v = X_e[c].values.astype(float)
            vn = (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v) + 1e-12)
            ax.scatter(shap_df[c], i + rng.normal(0, 0.08, len(v)), c=vn, cmap="coolwarm", s=8, alpha=.7)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
        ax.axvline(0, color="grey", lw=.8)
        ax.set_xlabel("SHAP value (log-odds impact on landslide)  |  red = high feature value, blue = low")
        ax.set_title("SHAP summary (strip plot)")
        savefig("shap_summary_strip.png")

        # optional official shap beeswarm
        try:
            import shap as shap_lib
            shap_lib.summary_plot(shap_vals, X_e, show=False, max_display=15)
            savefig("shap_beeswarm.png")
        except Exception:
            pass

        # dependence plots for top-K features
        top_feats = list(shap_mean.sort_values(ascending=False).index[:TOP_K_FEATURES])
        ncol = 4; nrow = int(np.ceil(len(top_feats) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow))
        for ax, c in zip(np.atleast_1d(axes).ravel(), top_feats):
            ax.scatter(X_e[c], shap_df[c], s=6, alpha=.5)
            ax.axhline(0, color="grey", lw=.8); ax.set_xlabel(c); ax.set_ylabel("SHAP")
        for ax in np.atleast_1d(axes).ravel()[len(top_feats):]:
            ax.axis("off")
        plt.suptitle("SHAP dependence plots (top features)")
        savefig("shap_dependence.png")

        # local SHAP for selected instances
        idxs, labs = pick_local_instances(prob_e, y_e, N_LOCAL)
        local_rows = []
        for j, (i, lab) in enumerate(zip(idxs, labs), 1):
            s = shap_df.iloc[i]
            top = s.reindex(s.abs().sort_values(ascending=False).index[:10]).iloc[::-1]
            colors = ["tab:red" if v > 0 else "tab:blue" for v in top.values]
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.barh([f"{k} = {X_e.iloc[i][k]:.3g}" for k in top.index], top.values, color=colors)
            ax.axvline(0, color="grey", lw=.8)
            ax.set_title(f"SHAP local - {lab}\nrow {i} | p(landslide)={prob_e[i]:.3f}"
                         + (f" | true={int(y_e.iloc[i])}" if y_e is not None else ""))
            ax.set_xlabel("Contribution to log-odds (red = towards landslide)")
            savefig(f"shap_local_{j}.png")
            local_rows.append((i, lab, f"shap_local_{j}.png"))
        report["shap_local"] = local_rows

        # model-consistency check: base + sum(SHAP) -> probability
        recon = 1 / (1 + np.exp(-(sv[:, -1] + shap_vals.sum(1))))
        notes.append(f"SHAP sanity check: max |reconstructed probability - model probability| = "
                     f"{np.max(np.abs(recon - prob_e)):.2e} (should be ~0).")
        print("[ok] SHAP")
    except Exception as e:
        print("[skip] SHAP:", e)

    # ---- 5. Object importance -------------------------------------------
    obj_tables = []
    if RUN_OBJECT_IMP:
        try:
            idxs, labs = pick_local_instances(prob_e, y_e, min(N_LOCAL, 3))
            for i, lab in zip(idxs, labs):
                one = Pool(X_e.iloc[[i]], None if y_e is None else y_e.iloc[[i]])
                tr_idx, scores = final.get_object_importance(
                    one, pool_tr, top_size=OBJ_TOP_SIZE, type="Average",
                    update_method="SinglePoint")
                t = X.iloc[tr_idx].copy()
                t.insert(0, "train_label", y.iloc[tr_idx].values)
                t.insert(0, "importance", scores)
                t.insert(0, "train_row", tr_idx)
                t.to_csv(xp(f"object_importance_row{i}.csv"), index=False)
                obj_tables.append((i, lab, prob_e[i], t))
            print("[ok] ObjectImportance")
        except Exception as e:
            print("[skip] ObjectImportance:", e)

    # ---- 6. LIME ----------------------------------------------------------
    lime_items = []
    try:
        from lime.lime_tabular import LimeTabularExplainer
        explainer = LimeTabularExplainer(
            X.values.astype(float), feature_names=list(X.columns),
            class_names=["No landslide", "Landslide"], mode="classification",
            discretize_continuous=True, random_state=SEED)
        predict_fn = lambda a: final.predict_proba(pd.DataFrame(a, columns=X.columns))
        idxs, labs = pick_local_instances(prob_e, y_e, N_LOCAL)
        lime_rows = []
        for j, (i, lab) in enumerate(zip(idxs, labs), 1):
            exp = explainer.explain_instance(X_e.iloc[i].values.astype(float), predict_fn,
                                             num_features=10, num_samples=LIME_SAMPLES)
            exp.save_to_file(xp(f"lime_row{i}.html"))
            fig = exp.as_pyplot_figure()
            fig.set_size_inches(8, 4.5)
            plt.title(f"LIME - {lab} (row {i}, p={prob_e[i]:.3f})")
            savefig(f"lime_{j}.png")
            for rule, w in exp.as_list():
                lime_rows.append({"row": i, "case": lab, "rule": rule, "weight": w})
            lime_items.append((i, lab, f"lime_{j}.png"))
        pd.DataFrame(lime_rows).to_csv(xp("lime_explanations.csv"), index=False)
        print("[ok] LIME")
    except ImportError:
        print("[skip] LIME: run  pip install lime")
    except Exception as e:
        print("[skip] LIME:", e)

    # ---- 7. Partial dependence (PDP + ICE) --------------------------------
    try:
        rank_src = shap_mean if shap_mean is not None else (pvc if pvc is not None else None)
        pdp_feats = list(rank_src.sort_values(ascending=False).index[:TOP_K_FEATURES]) \
            if rank_src is not None else list(X.columns[:TOP_K_FEATURES])
        Xs = X_e.sample(min(PDP_SAMPLE, len(X_e)), random_state=SEED).reset_index(drop=True)

        # (a) sklearn PartialDependenceDisplay (works if sklearn accepts the CatBoost estimator)
        try:
            fig, ax = plt.subplots(figsize=(16, 8))
            PartialDependenceDisplay.from_estimator(final, Xs, pdp_feats, kind="both",
                                                    subsample=50, random_state=SEED,
                                                    response_method="predict_proba", ax=ax,
                                                    n_cols=4)
            fig.suptitle("PartialDependenceDisplay - PDP (bold) + ICE (thin)")
            savefig("pdp_sklearn.png")
            print("[ok] PDP (sklearn)")
        except Exception as e:
            plt.close("all")
            print("[info] sklearn PartialDependenceDisplay failed -> using manual PDP only:", str(e)[:120])

        # (b) manual PDP/ICE (always works with CatBoost)
        ncol = 4; nrow = int(np.ceil(len(pdp_feats) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow), sharey=True)
        pdp_tab = {}
        ice_idx = np.random.default_rng(SEED).choice(len(Xs), min(40, len(Xs)), replace=False)
        for ax, c in zip(np.atleast_1d(axes).ravel(), pdp_feats):
            grid_vals = np.unique(np.percentile(Xs[c], np.linspace(2, 98, 30)))
            curves = np.zeros((len(grid_vals), len(Xs)))
            tmp = Xs.copy()
            for g, v in enumerate(grid_vals):
                tmp[c] = v
                curves[g] = final.predict_proba(tmp)[:, 1]
            ax.plot(grid_vals, curves[:, ice_idx], color="grey", alpha=.15, lw=.7)
            ax.plot(grid_vals, curves.mean(1), color="tab:red", lw=2.2)
            ax.set_xlabel(c)
            pdp_tab[c] = pd.DataFrame({"value": grid_vals, "avg_prob": curves.mean(1)})
            pdp_tab[c].to_csv(xp(f"pdp_{c}.csv"), index=False)
        for ax in np.atleast_1d(axes).ravel()[len(pdp_feats):]:
            ax.axis("off")
        np.atleast_1d(axes).ravel()[0].set_ylabel("P(landslide)")
        plt.suptitle("Manual PDP (red) + ICE (grey)")
        savefig("pdp_manual.png")

        # 2-D PDP for the top two features
        if len(pdp_feats) >= 2:
            f1, f2 = pdp_feats[:2]
            g1 = np.percentile(Xs[f1], np.linspace(2, 98, 20))
            g2 = np.percentile(Xs[f2], np.linspace(2, 98, 20))
            Z = np.zeros((len(g2), len(g1)))
            tmp = Xs.copy()
            for a, v1 in enumerate(g1):
                for b, v2 in enumerate(g2):
                    tmp[f1], tmp[f2] = v1, v2
                    Z[b, a] = final.predict_proba(tmp)[:, 1].mean()
            fig, ax = plt.subplots(figsize=(7, 5.5))
            cs = ax.contourf(g1, g2, Z, levels=15, cmap="viridis")
            plt.colorbar(cs, label="avg P(landslide)")
            ax.set_xlabel(f1); ax.set_ylabel(f2); ax.set_title(f"2-D PDP: {f1} x {f2}")
            savefig("pdp_2d.png")
        print("[ok] PDP (manual)")
    except Exception as e:
        print("[skip] PDP:", e)

    # ---- Cross-method comparison -----------------------------------------
    comp = pd.concat([s for s in [pvc, lfc, shap_mean] if s is not None], axis=1)
    if comp.shape[1] >= 1:
        comp_pct = comp / comp.clip(lower=0).sum() * 100
        comp_pct.sort_values(comp_pct.columns[-1], ascending=False).to_csv(xp("importance_comparison.csv"))
        comp_pct.sort_values(comp_pct.columns[-1]).plot(kind="barh", figsize=(9, 9),
                                                        title="Feature importance - method comparison (% of total)")
        savefig("importance_comparison.png")
        if comp.shape[1] >= 2:
            rank_corr = comp.corr(method="spearman")
            rank_corr.to_csv(xp("importance_rank_correlation.csv"))
        else:
            rank_corr = None
    else:
        comp_pct, rank_corr = None, None

    # ---- Auto-generated interpretation -----------------------------------
    if shap_mean is not None:
        top3 = list(shap_mean.sort_values(ascending=False).index[:3])
        notes.insert(0, f"Top 3 drivers by mean |SHAP|: <b>{', '.join(top3)}</b>.")
        for c in list(shap_mean.sort_values(ascending=False).index[:5]):
            r = direction[c]
            if abs(r) < 0.15:
                txt = "has a non-monotonic / weak directional effect"
            elif r > 0:
                txt = "higher values push the prediction towards <b>landslide</b>"
            else:
                txt = "higher values push the prediction towards <b>no landslide</b>"
            notes.append(f"<b>{c}</b>: {txt} (Spearman value-vs-SHAP = {r:+.2f}).")
    if rank_corr is not None:
        notes.append("Agreement between importance methods (Spearman rank correlation) is shown below; "
                     "low agreement means conclusions about a feature depend on the method used.")
    if USE_LATLON and shap_mean is not None:
        ll = [c for c in ("lat", "lon") if c in shap_mean.index]
        share = shap_mean[ll].sum() / shap_mean.sum() * 100 if ll else 0
        if share > 25:
            notes.append(f"<b>Caution:</b> lat/lon account for {share:.0f}% of total SHAP importance; "
                         "the model may be memorising location rather than physical conditions "
                         "(consider USE_LATLON=False or a spatial CV).")
    notes.append("SHAP / LossFunctionChange / PDP describe <i>model behaviour</i>, not physical causality. "
                 "The test set is synthetic, so explanations reflect how the model behaves on that data.")

    # ---- Build HTML report -------------------------------------------------
    H = []
    H.append("""<html><head><meta charset='utf-8'><title>Landslide CatBoost - Explainability Report</title>
<style>body{font-family:Segoe UI,Arial;max-width:1100px;margin:30px auto;padding:0 16px;color:#222}
h1{border-bottom:3px solid #444}h2{margin-top:40px;border-bottom:1px solid #bbb}
.tbl{border-collapse:collapse;font-size:13px}.tbl td,.tbl th{padding:4px 10px;border-bottom:1px solid #ddd;text-align:right}
.box{background:#f4f7fb;border-left:4px solid #3b7ddd;padding:8px 16px;margin:12px 0}
.small{color:#555;font-size:13px}</style></head><body>""")
    H.append("<h1>Landslide Prediction (North-East India) - CatBoost Explainability Report</h1>")
    H.append(f"<p class='small'>Explanations computed on the <b>{src}</b> ({len(X_e)} rows). "
             f"Model: CatBoost, params {best_params}. Features: {len(X.columns)}.</p>")

    H.append("<h2>0. Model performance</h2>")
    perf = pd.DataFrame({"CV mean": summary["mean"], "CV std": summary["std"]})
    if "test_thr_0.5" in results:
        perf["Test @0.5"] = pd.Series(results["test_thr_0.5"])
        perf["Test @CV-thr"] = pd.Series(results["test_thr_cv"])
    H.append(html_table(perf, "{:.3f}"))

    H.append("<h2>Key findings (auto-generated)</h2><div class='box'><ul>" +
             "".join(f"<li>{n}</li>" for n in notes) + "</ul></div>")

    H.append("<h2>1. Feature importance - PredictionValuesChange</h2>"
             "<p>How much, on average, the model's raw prediction changes when a feature's value changes. "
             "Computed on training data; sums to 100%.</p>")
    H.append(img_b64("importance_prediction_values_change.png"))

    H.append("<h2>2. LossFunctionChange</h2>"
             "<p>How much the model's loss (Logloss) worsens when the feature is excluded. "
             "Computed on the evaluation data, so it reflects <i>predictive usefulness</i> rather than just usage. "
             "Negative values suggest the feature hurts generalisation.</p>")
    H.append(img_b64("importance_loss_function_change.png"))

    H.append("<h2>3. SHAP values</h2><p>Additive per-feature contributions in log-odds space; "
             "base value + sum(SHAP) = model output.</p>")
    for n in ("shap_global_bar.png", "shap_summary_strip.png", "shap_beeswarm.png", "shap_dependence.png"):
        H.append(img_b64(n))
    if shap_df is not None and base_val is not None:
        H.append(f"<p class='small'>Expected value (base) in log-odds: {base_val:.3f}.</p>")
    H.append("<h3>Local SHAP explanations</h3>")
    for i, lab, fn in report.get("shap_local", []):
        H.append(f"<h4>{lab} (row {i})</h4>" + img_b64(fn))

    H.append("<h2>4. Object importance (influential training samples)</h2>"
             "<p>Training rows that most influenced each prediction. Positive importance = the training object "
             "helped the model reach the correct/lower loss for that sample; negative = it pulled the other way.</p>")
    if obj_tables:
        for i, lab, p_, t in obj_tables:
            H.append(f"<h4>{lab} (row {i}, p={p_:.3f})</h4>" + html_table(t.reset_index(drop=True), "{:.4g}"))
    else:
        H.append("<p class='small'>Not computed (disabled or failed - see console).</p>")

    H.append("<h2>5. LIME</h2><p>Local linear surrogate fitted around each instance; "
             "bars show which feature ranges push towards landslide (positive) or not (negative).</p>")
    for i, lab, fn in lime_items:
        H.append(f"<h4>{lab} (row {i})</h4>" + img_b64(fn) +
                 f"<p class='small'>Interactive version: lime_row{i}.html</p>")
    if not lime_items:
        H.append("<p class='small'>Not computed (install with <code>pip install lime</code>).</p>")

    H.append("<h2>6. Partial dependence (PDP / ICE)</h2><p>Average predicted probability as one "
             "feature varies, others held at observed values (red = average, grey = individual samples).</p>")
    for n in ("pdp_sklearn.png", "pdp_manual.png", "pdp_2d.png"):
        H.append(img_b64(n))

    H.append("<h2>7. Method comparison</h2>")
    if comp_pct is not None:
        H.append(img_b64("importance_comparison.png"))
        H.append(html_table(comp_pct.sort_values(comp_pct.columns[-1], ascending=False), "{:.2f}"))
        if rank_corr is not None:
            H.append("<h4>Spearman rank correlation between methods</h4>" + html_table(rank_corr, "{:.2f}"))
    H.append("</body></html>")

    with open(xp("explainability_report.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(H))
    print("\nExplainability report:", xp("explainability_report.html"))

print("All outputs saved to:", OUT_DIR)
