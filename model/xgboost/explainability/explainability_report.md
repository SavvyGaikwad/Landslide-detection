# Explainability report - XGBoost landslide model (NER)

- Training rows: 116  |  Features: 22  |  Test rows: 500
- Best hyper-parameters: `{'colsample_bytree': 1.0, 'learning_rate': 0.03, 'max_depth': 3, 'min_child_weight': 1, 'n_estimators': 100, 'subsample': 1.0}`
- Decision threshold: 0.5
- SHAP values are in **log-odds** units of the landslide class (positive = pushes prediction towards landslide).

## 1. Gain importance (global, model-internal)
Average gain per split; cheap but can be biased toward features used in many/high-cardinality splits. Cross-check with SHAP below.

| index | gain | gain_norm_% | weight | cover |
|---|---|---|---|---|
| rain_3d_mm | 7.6734 | 13.8156 | 86.0000 | 27.2055 |
| local_relief_m | 6.2794 | 11.3059 | 33.0000 | 24.4007 |
| lon | 5.2581 | 9.4670 | 80.0000 | 13.2761 |
| rain_7d_mm | 4.8278 | 8.6924 | 63.0000 | 21.8957 |
| profile_curvature | 4.2544 | 7.6600 | 6.0000 | 18.0532 |
| rain_max_1h_mm | 3.1874 | 5.7388 | 33.0000 | 20.1289 |
| antecedent_4_30d_mm | 3.0861 | 5.5565 | 55.0000 | 10.4131 |
| aspect_cos | 3.0305 | 5.4563 | 3.0000 | 9.0464 |
| elevation_m | 2.9187 | 5.2550 | 27.0000 | 25.9113 |
| soil_moist_7_28cm | 2.4408 | 4.3946 | 4.0000 | 8.3810 |
| rain_30d_mm | 2.3976 | 4.3168 | 11.0000 | 6.9003 |
| soil_moist_0_7cm | 2.2265 | 4.0087 | 1.0000 | 17.9910 |
| soil_moist_0_7cm_7d | 2.0675 | 3.7224 | 8.0000 | 19.7699 |
| lat | 1.8889 | 3.4009 | 24.0000 | 14.1290 |
| plan_curvature | 1.5879 | 2.8589 | 21.0000 | 7.4612 |

Figure: `gain_importance.png`

## 2a. SHAP summary - train set
`mean_abs_shap` = average magnitude of a feature's contribution (log-odds). `direction_rho` = Spearman correlation between feature value and its SHAP value (>0: higher value raises landslide risk).

| feature | mean_abs_shap | direction_rho | effect |
|---|---|---|---|
| rain_3d_mm | 0.7218 | 0.7445 | higher value -> higher risk |
| rain_7d_mm | 0.4372 | 0.6802 | higher value -> higher risk |
| lon | 0.3541 | -0.6569 | higher value -> lower risk |
| local_relief_m | 0.3287 | -0.6410 | higher value -> lower risk |
| rain_max_1h_mm | 0.2219 | -0.4265 | higher value -> lower risk |
| elevation_m | 0.1495 | -0.0727 | non-monotonic / weak |
| antecedent_4_30d_mm | 0.1398 | 0.5848 | higher value -> higher risk |
| lat | 0.0692 | -0.1079 | non-monotonic / weak |
| soil_moist_0_7cm_7d | 0.0572 | -0.8009 | higher value -> lower risk |
| rain_1d_mm | 0.0497 | 0.3125 | higher value -> higher risk |
| plan_curvature | 0.0418 | 0.0215 | non-monotonic / weak |
| rain_30d_mm | 0.0411 | 0.6561 | higher value -> higher risk |
| profile_curvature | 0.0325 | -0.4941 | higher value -> lower risk |
| soil_moist_7_28cm | 0.0210 | 0.6997 | higher value -> higher risk |
| aspect_sin | 0.0194 | 0.5831 | higher value -> higher risk |

Figures: `shap_summary_beeswarm_train.png`, `shap_summary_bar_train.png`

## 2b. SHAP summary - test set
`mean_abs_shap` = average magnitude of a feature's contribution (log-odds). `direction_rho` = Spearman correlation between feature value and its SHAP value (>0: higher value raises landslide risk).

| feature | mean_abs_shap | direction_rho | effect |
|---|---|---|---|
| rain_7d_mm | 0.5885 | 0.7051 | higher value -> higher risk |
| rain_3d_mm | 0.5799 | 0.7445 | higher value -> higher risk |
| lon | 0.4102 | -0.7185 | higher value -> lower risk |
| local_relief_m | 0.2727 | -0.4205 | higher value -> lower risk |
| antecedent_4_30d_mm | 0.1893 | 0.8530 | higher value -> higher risk |
| rain_max_1h_mm | 0.1523 | 0.1281 | non-monotonic / weak |
| elevation_m | 0.1382 | 0.0721 | non-monotonic / weak |
| lat | 0.0676 | 0.0065 | non-monotonic / weak |
| soil_moist_0_7cm_7d | 0.0554 | -0.7638 | higher value -> lower risk |
| profile_curvature | 0.0462 | -0.7405 | higher value -> lower risk |
| rain_30d_mm | 0.0403 | 0.2592 | higher value -> higher risk |
| rain_1d_mm | 0.0359 | 0.4553 | higher value -> higher risk |
| plan_curvature | 0.0335 | 0.1811 | non-monotonic / weak |
| soil_moist_7_28cm | 0.0207 | 0.7584 | higher value -> higher risk |
| slope_deg | 0.0189 | 0.4754 | higher value -> higher risk |

Figures: `shap_summary_beeswarm_test.png`, `shap_summary_bar_test.png`

### Agreement between rankings (top-5)
- SHAP train & test overlap: ['local_relief_m', 'lon', 'rain_3d_mm', 'rain_7d_mm']
- Gain & SHAP(train) overlap: ['local_relief_m', 'lon', 'rain_3d_mm', 'rain_7d_mm']

## 3. SHAP waterfall - individual test cases
Each waterfall starts at the base value E[f(x)] and adds each feature's contribution to reach the model output for that row.

- **true_positive** - test row 249, P(landslide) = 0.930, true label = 1 -> `shap_waterfall_true_positive.png`
- **false_negative** - test row 49, P(landslide) = 0.086, true label = 1 -> `shap_waterfall_false_negative.png`
- **false_positive** - test row 296, P(landslide) = 0.871, true label = 0 -> `shap_waterfall_false_positive.png`
- **true_negative** - test row 84, P(landslide) = 0.041, true label = 0 -> `shap_waterfall_true_negative.png`

## 4. SHAP interactions - train set (top 10 pairs)
Larger value = the effect of one feature depends more on the other.

| feature_1 | feature_2 | mean_abs_interaction |
|---|---|---|
| lon | rain_3d_mm | 0.2454 |
| local_relief_m | rain_3d_mm | 0.1913 |
| rain_3d_mm | rain_7d_mm | 0.1197 |
| rain_7d_mm | antecedent_4_30d_mm | 0.0915 |
| local_relief_m | rain_7d_mm | 0.0879 |
| rain_3d_mm | antecedent_4_30d_mm | 0.0826 |
| lon | rain_7d_mm | 0.0711 |
| rain_3d_mm | rain_max_1h_mm | 0.0659 |
| lat | rain_3d_mm | 0.0602 |
| rain_7d_mm | rain_max_1h_mm | 0.0593 |

Figures: `shap_interaction_heatmap_train.png`, `shap_dependence_top_pair_train.png`

## 4. SHAP interactions - test set (top 10 pairs)
Larger value = the effect of one feature depends more on the other.

| feature_1 | feature_2 | mean_abs_interaction |
|---|---|---|
| lon | rain_3d_mm | 0.3333 |
| rain_3d_mm | rain_7d_mm | 0.1583 |
| local_relief_m | rain_3d_mm | 0.1378 |
| lon | rain_7d_mm | 0.1248 |
| rain_7d_mm | antecedent_4_30d_mm | 0.0962 |
| local_relief_m | rain_7d_mm | 0.0957 |
| rain_3d_mm | antecedent_4_30d_mm | 0.0802 |
| lat | rain_3d_mm | 0.0592 |
| lon | antecedent_4_30d_mm | 0.0455 |
| plan_curvature | local_relief_m | 0.0447 |

Figures: `shap_interaction_heatmap_test.png`, `shap_dependence_top_pair_test.png`

## 5. Partial dependence (PDP / ICE)
Top 6 features by gain: ['rain_3d_mm', 'local_relief_m', 'lon', 'rain_7d_mm', 'profile_curvature', 'rain_max_1h_mm']. Red = average PDP, grey = ICE curves for individual samples (diverging ICE lines indicate interactions).

| feature | pdp_min | pdp_max | pdp_range | value_at_pdp_max |
|---|---|---|---|---|
| rain_3d_mm | 0.2501 | 0.6544 | 0.4043 | 67.7237 |
| local_relief_m | 0.3192 | 0.4644 | 0.1453 | 17.0000 |
| lon | 0.2191 | 0.4711 | 0.2520 | 88.2981 |
| rain_7d_mm | 0.2609 | 0.4794 | 0.2185 | 237.9615 |
| profile_curvature | 0.4162 | 0.4341 | 0.0179 | -0.0032 |
| rain_max_1h_mm | 0.3512 | 0.4560 | 0.1048 | 1.1288 |

Figures: `pdp_1d_top_features.png`, `pdp_2d_top_interaction.png`

## 6. LIME - local explanations
LIME fits a local linear surrogate around each row; weights show how each (discretised) feature condition pushes P(landslide). `local_pred` should be close to the model probability - a large gap means the local explanation is unreliable.

### true_positive (test row 249)
Model P(landslide) = 0.930, LIME local_pred = 0.741

| rule | weight |
|---|---|
| rain_3d_mm > 62.82 | 0.3048 |
| rain_max_1h_mm > 4.12 | -0.0955 |
| rain_7d_mm > 145.47 | 0.0901 |
| 93.39 < lon <= 94.11 | 0.0611 |
| local_relief_m <= 55.50 | 0.0578 |
| elevation_m <= 546.00 | 0.0278 |
| soil_moist_0_7cm_7d > 0.47 | -0.0172 |
| rain_mean_intensity_mm_h > 1.01 | 0.0169 |
| 320.95 < antecedent_4_30d_mm <= 508.10 | 0.0121 |
| aspect_sin > 0.61 | 0.0115 |

Files: `lime_true_positive.html`, `lime_true_positive.png`

### false_negative (test row 49)
Model P(landslide) = 0.086, LIME local_pred = -0.059

| rule | weight |
|---|---|
| lon > 94.11 | -0.2169 |
| rain_7d_mm <= 48.90 | -0.2070 |
| rain_3d_mm <= 15.10 | -0.1783 |
| elevation_m > 1579.75 | -0.0920 |
| 0.60 < rain_max_1h_mm <= 2.00 | 0.0518 |
| 81.50 < local_relief_m <= 108.50 | 0.0219 |
| 173.02 < antecedent_4_30d_mm <= 320.95 | 0.0211 |
| soil_moist_0_7cm_7d <= 0.41 | 0.0185 |
| 2.85 < rain_1d_mm <= 8.80 | -0.0080 |
| -0.00 < plan_curvature <= -0.00 | -0.0065 |

Files: `lime_false_negative.html`, `lime_false_negative.png`

### false_positive (test row 296)
Model P(landslide) = 0.871, LIME local_pred = 0.805

| rule | weight |
|---|---|
| rain_3d_mm > 62.82 | 0.3270 |
| rain_max_1h_mm > 4.12 | -0.0971 |
| rain_7d_mm > 145.47 | 0.0904 |
| local_relief_m <= 55.50 | 0.0663 |
| lon <= 91.75 | 0.0575 |
| elevation_m <= 546.00 | 0.0496 |
| antecedent_4_30d_mm > 508.10 | 0.0204 |
| profile_curvature <= -0.00 | 0.0166 |
| soil_moist_7_28cm > 0.48 | 0.0142 |
| rain_30d_mm > 592.70 | 0.0131 |

Files: `lime_false_positive.html`, `lime_false_positive.png`

### true_negative (test row 84)
Model P(landslide) = 0.041, LIME local_pred = -0.262

| rule | weight |
|---|---|
| lon > 94.11 | -0.2147 |
| rain_7d_mm <= 48.90 | -0.2032 |
| rain_3d_mm <= 15.10 | -0.1710 |
| local_relief_m > 108.50 | -0.1483 |
| elevation_m > 1579.75 | -0.0954 |
| antecedent_4_30d_mm <= 173.02 | -0.0577 |
| rain_max_1h_mm <= 0.60 | 0.0370 |
| soil_moist_0_7cm_7d <= 0.41 | 0.0155 |
| rain_max_3h_mm <= 1.57 | -0.0109 |
| lat > 27.08 | -0.0108 |

Files: `lime_true_negative.html`, `lime_true_negative.png`

## 7. Interpretation notes
- Explanations describe the **model**, not physical causation of landslides.
- With ~116 training samples and spatially sampled negatives, check whether `lat`/`lon` dominate; if so, rerun with `USE_LAT_LON = False`.
- Correlated features split credit among themselves in SHAP/gain; read groups of related features together.
- PDP assumes feature independence; use ICE/SHAP dependence to confirm.
- Synthetic test data: explanations on it show how the model behaves there, not necessarily on real events.
