# Explainability report - Logistic Regression landslide model (NER)

Model: StandardScaler + LogisticRegression(class_weight='balanced', C=0.01), trained on 116 rows; explained on the 500-row external test set.

## 1. Coefficient analysis and odds ratios

Coefficients are for **standardised** features, so they are directly comparable. A positive coefficient raises the log-odds of a landslide; the odds ratio (OR = exp(coef)) is the multiplicative change in the odds for a +1 standard-deviation increase in that feature, holding the others fixed. CIs are 95% percentile bootstrap intervals (500 resamples).

| feature | coef_std | coef_ci_low | coef_ci_high | odds_ratio_per_SD | OR_ci_low | OR_ci_high | direction | ci_excludes_0 |
|---|---|---|---|---|---|---|---|---|
| rain_3d_mm | 0.120 | 0.076 | 0.163 | 1.128 | 1.079 | 1.177 | raises risk | True |
| rain_7d_mm | 0.105 | 0.057 | 0.145 | 1.111 | 1.058 | 1.157 | raises risk | True |
| elevation_m | -0.079 | -0.121 | -0.025 | 0.924 | 0.886 | 0.975 | lowers risk | True |
| aspect_cos | -0.078 | -0.156 | -0.008 | 0.925 | 0.855 | 0.992 | lowers risk | True |
| local_relief_m | -0.058 | -0.118 | 0.004 | 0.943 | 0.889 | 1.004 | lowers risk | False |
| rain_1d_mm | 0.055 | 0.006 | 0.096 | 1.056 | 1.006 | 1.101 | raises risk | True |
| rain_mean_intensity_mm_h | 0.055 | 0.006 | 0.096 | 1.056 | 1.006 | 1.101 | raises risk | True |
| rain_max_3h_mm | 0.054 | 0.006 | 0.100 | 1.056 | 1.006 | 1.105 | raises risk | True |
| rain_15d_mm | 0.053 | -0.001 | 0.106 | 1.055 | 0.999 | 1.112 | raises risk | False |
| rain_30d_mm | 0.048 | -0.010 | 0.098 | 1.049 | 0.990 | 1.103 | raises risk | False |
| soil_moist_7_28cm | 0.038 | -0.021 | 0.086 | 1.039 | 0.979 | 1.090 | raises risk | False |
| slope_deg | -0.037 | -0.097 | 0.023 | 0.964 | 0.907 | 1.023 | lowers risk | False |
| soil_moist_0_7cm | 0.037 | -0.015 | 0.078 | 1.037 | 0.985 | 1.082 | raises risk | False |
| soil_moist_0_7cm_7d | 0.031 | -0.027 | 0.077 | 1.031 | 0.973 | 1.080 | raises risk | False |
| rain_max_1h_mm | 0.030 | -0.019 | 0.073 | 1.031 | 0.981 | 1.075 | raises risk | False |
| aspect_sin | -0.028 | -0.107 | 0.059 | 0.973 | 0.899 | 1.061 | lowers risk | False |
| plan_curvature | -0.026 | -0.099 | 0.063 | 0.975 | 0.905 | 1.065 | lowers risk | False |
| antecedent_4_30d_mm | 0.025 | -0.037 | 0.081 | 1.026 | 0.964 | 1.084 | raises risk | False |
| profile_curvature | 0.001 | -0.067 | 0.072 | 1.001 | 0.935 | 1.075 | raises risk | False |

![coef](coef_oddsratio_importance.png)

**Key reading:**

- `rain_3d_mm`: raises risk; +1 SD multiplies landslide odds by 1.13 (95% CI 1.08-1.18).
- `rain_7d_mm`: raises risk; +1 SD multiplies landslide odds by 1.11 (95% CI 1.06-1.16).
- `elevation_m`: lowers risk; +1 SD multiplies landslide odds by 0.92 (95% CI 0.89-0.97).
- `aspect_cos`: lowers risk; +1 SD multiplies landslide odds by 0.93 (95% CI 0.86-0.99).
- `local_relief_m`: lowers risk; +1 SD multiplies landslide odds by 0.94 (95% CI 0.89-1.00) - CI includes 1, effect not reliably non-zero.

Features whose CI spans 0 (sign not reliable, often due to correlated predictors such as multi-day rainfall): local_relief_m, rain_15d_mm, rain_30d_mm, soil_moist_7_28cm, slope_deg, soil_moist_0_7cm, soil_moist_0_7cm_7d, rain_max_1h_mm, aspect_sin, plan_curvature, antecedent_4_30d_mm, profile_curvature.

## 2. Feature importance ranking

Rank of |standardised coefficient|.

| feature | abs_coef | importance_rank | importance_pct |
|---|---|---|---|
| rain_3d_mm | 0.120 | 1.000 | 12.560 |
| rain_7d_mm | 0.105 | 2.000 | 10.965 |
| elevation_m | 0.079 | 3.000 | 8.291 |
| aspect_cos | 0.078 | 4.000 | 8.123 |
| local_relief_m | 0.058 | 5.000 | 6.096 |
| rain_1d_mm | 0.055 | 6.000 | 5.729 |
| rain_mean_intensity_mm_h | 0.055 | 7.000 | 5.729 |
| rain_max_3h_mm | 0.054 | 8.000 | 5.655 |
| rain_15d_mm | 0.053 | 9.000 | 5.551 |
| rain_30d_mm | 0.048 | 10.000 | 4.968 |
| soil_moist_7_28cm | 0.038 | 11.000 | 3.996 |
| slope_deg | 0.037 | 12.000 | 3.822 |
| soil_moist_0_7cm | 0.037 | 13.000 | 3.819 |
| soil_moist_0_7cm_7d | 0.031 | 14.000 | 3.198 |
| rain_max_1h_mm | 0.030 | 15.000 | 3.186 |
| aspect_sin | 0.028 | 16.000 | 2.902 |
| plan_curvature | 0.026 | 17.000 | 2.692 |
| antecedent_4_30d_mm | 0.025 | 18.000 | 2.664 |
| profile_curvature | 0.001 | 19.000 | 0.054 |

## 3. SHAP (shap.LinearExplainer)

SHAP values are each feature's contribution (in log-odds) to a prediction relative to the training-set average. base value + sum(SHAP) = model log-odds exactly. Because the model is linear, SHAP = coef x (x - mean) in standardised units, so global SHAP importance mostly agrees with coefficient ranking but also reflects how much each feature actually varies in the *test* data.

Spearman correlation between coefficient rank and SHAP rank: **0.94**.

| feature | coef_rank | shap_rank | mean_abs_shap | mean_shap |
|---|---|---|---|---|
| rain_3d_mm | 1.000 | 1.000 | 0.086 | -0.039 |
| rain_7d_mm | 2.000 | 2.000 | 0.074 | -0.043 |
| elevation_m | 3.000 | 4.000 | 0.060 | 0.004 |
| aspect_cos | 4.000 | 3.000 | 0.072 | 0.010 |
| local_relief_m | 5.000 | 5.000 | 0.046 | 0.023 |
| rain_1d_mm | 6.000 | 8.000 | 0.033 | -0.012 |
| rain_mean_intensity_mm_h | 7.000 | 9.000 | 0.032 | -0.012 |
| rain_max_3h_mm | 8.000 | 10.000 | 0.031 | -0.020 |
| rain_15d_mm | 9.000 | 6.000 | 0.041 | -0.023 |
| rain_30d_mm | 10.000 | 7.000 | 0.036 | -0.020 |
| soil_moist_7_28cm | 11.000 | 14.000 | 0.024 | -0.001 |
| slope_deg | 12.000 | 11.000 | 0.027 | 0.006 |
| soil_moist_0_7cm | 13.000 | 13.000 | 0.025 | -0.001 |
| soil_moist_0_7cm_7d | 14.000 | 17.000 | 0.020 | 0.000 |
| rain_max_1h_mm | 15.000 | 16.000 | 0.020 | -0.013 |
| aspect_sin | 16.000 | 12.000 | 0.025 | -0.002 |
| plan_curvature | 17.000 | 15.000 | 0.021 | -0.007 |
| antecedent_4_30d_mm | 18.000 | 18.000 | 0.018 | -0.010 |
| profile_curvature | 19.000 | 19.000 | 0.000 | -0.000 |

![shap summary](shap_summary_beeswarm.png)

![shap bar](shap_global_bar.png)

**true_positive_most_confident** (test row 206, p=0.88)

![](shap_waterfall_true_positive_most_confident.png)

**true_negative_most_confident** (test row 370, p=0.27)

![](shap_waterfall_true_negative_most_confident.png)

**false_positive_worst** (test row 379, p=0.75)

![](shap_waterfall_false_positive_worst.png)

**false_negative_worst** (test row 470, p=0.31)

![](shap_waterfall_false_negative_worst.png)

## 4. LIME (LimeTabularExplainer)

LIME fits a small weighted linear model around one instance using perturbed samples; weights show which feature ranges push that prediction towards (+) or away from (-) 'Landslide'. The local R2 says how faithful the surrogate is (low = treat with caution). LIME is stochastic and uses discretised feature ranges, so it can differ slightly from SHAP.

**true_positive_most_confident** (row 206, p=0.88, local R2=0.66)

- +0.063: `rain_3d_mm > 62.82`
- +0.054: `rain_7d_mm > 145.47`
- +0.033: `aspect_cos <= -0.52`
- +0.030: `rain_1d_mm > 24.28`
- +0.029: `rain_mean_intensity_mm_h > 1.01`

![](lime_true_positive_most_confident.png)  (interactive: `lime_true_positive_most_confident.html`)

**true_negative_most_confident** (row 370, p=0.27, local R2=0.37)

- -0.039: `elevation_m > 1579.75`
- -0.032: `rain_3d_mm <= 15.10`
- -0.031: `rain_7d_mm <= 48.90`
- -0.028: `aspect_cos > 0.78`
- -0.028: `local_relief_m > 108.50`

![](lime_true_negative_most_confident.png)  (interactive: `lime_true_negative_most_confident.html`)

**false_positive_worst** (row 379, p=0.75, local R2=0.58)

- +0.062: `rain_3d_mm > 62.82`
- +0.051: `rain_7d_mm > 145.47`
- +0.033: `aspect_cos <= -0.52`
- +0.029: `rain_max_3h_mm > 8.33`
- +0.028: `rain_mean_intensity_mm_h > 1.01`

![](lime_false_positive_worst.png)  (interactive: `lime_false_positive_worst.html`)

**false_negative_worst** (row 470, p=0.31, local R2=0.30)

- -0.041: `elevation_m > 1579.75`
- -0.035: `rain_3d_mm <= 15.10`
- -0.034: `aspect_cos > 0.78`
- -0.034: `rain_7d_mm <= 48.90`
- -0.019: `rain_30d_mm <= 212.00`

![](lime_false_negative_worst.png)  (interactive: `lime_false_negative_worst.html`)

## Caveats

- Coefficients/ORs describe association in this dataset, not causation.
- Correlated predictors share credit unpredictably; read individual coefficients with the CIs.
- The test set is synthetic, so local explanations show how the model behaves on it, not necessarily on real terrain.
- LIME/SHAP explain the *model*, not the physical process.