# Explainability report - LightGBM landslide model (NER India)

- Training rows: 116  |  Features: 20
- Test rows: 500  |  Test labels available: True
- SHAP values are in log-odds of the positive class (landslide).

## 1. Consensus ranking (lower mean rank = more important)

```
                     Split  Gain  SHAP (mean abs)  Permutation (train)  Permutation (test)  LIME (mean abs)  mean_rank
rain_3d_mm             1.0   1.0              1.0                  1.0                 1.0              1.0       1.00
local_relief_m         7.0   3.0              2.0                  2.0                 4.0              2.0       3.33
rain_7d_mm             5.0   2.0              3.0                  8.0                 2.0              4.0       4.00
rain_15d_mm            2.5   5.0              6.0                  4.0                 3.0              9.0       4.92
elevation_m            6.0   7.0              4.0                  3.0                13.0              3.0       6.00
month                  2.5   6.0              7.0                  7.0                20.0              5.0       7.92
antecedent_4_30d_mm    4.0   4.0             11.0                 14.5                 8.0             10.0       8.58
aspect_cos            11.0   8.0              5.0                 14.5                17.0              6.0      10.25
rain_1d_mm             8.0  10.0             14.0                 14.5                 5.0             13.0      10.75
soil_moist_0_7cm      12.0  14.0              9.0                  6.0                19.0              8.0      11.33
rain_max_1h_mm        14.5  12.0              8.0                 14.5                15.0              7.0      11.83
profile_curvature     14.5  15.0             10.0                  5.0                16.0             11.0      11.92
rain_30d_mm            9.0  11.0             13.0                 14.5                 7.0             17.0      11.92
soil_moist_0_7cm_7d   10.0   9.0             12.0                 14.5                18.0             15.0      13.08
aspect_sin            13.0  13.0             15.0                 14.5                14.0             12.0      13.58
```

## 2. Split vs Gain importance

Split = how often a feature is used; Gain = total loss reduction from its splits. Gain is usually the more meaningful measure.

![split-gain](split_gain_importance.png)

## 3. SHAP

Top features by mean |SHAP| (train):

```
                   mean_abs_shap
rain_3d_mm                0.7881
local_relief_m            0.5119
rain_7d_mm                0.3395
elevation_m               0.3180
aspect_cos                0.3040
rain_15d_mm               0.2906
month                     0.2855
rain_max_1h_mm            0.2362
soil_moist_0_7cm          0.2281
profile_curvature         0.2079
```

![beeswarm](shap_summary_beeswarm_train.png)
![bar](shap_bar_train.png)
![dependence](shap_dependence_top_features.png)

Test set:

![beeswarm test](shap_summary_beeswarm_test.png)

## 4. Permutation importance (drop in ROC-AUC)

Train (optimistic, model has seen this data):

```
                   auc_drop
rain_3d_mm           0.0285
local_relief_m       0.0029
elevation_m          0.0004
rain_15d_mm          0.0003
profile_curvature    0.0001
soil_moist_0_7cm     0.0001
month                0.0000
rain_7d_mm           0.0000
plan_curvature       0.0000
slope_deg            0.0000
```

![perm train](permutation_importance_train.png)

Test (more trustworthy for generalisation):

```
                          auc_drop
rain_3d_mm                  0.1257
rain_7d_mm                  0.0410
rain_15d_mm                 0.0353
local_relief_m              0.0081
rain_1d_mm                  0.0077
soil_moist_7_28cm           0.0063
rain_30d_mm                 0.0039
antecedent_4_30d_mm         0.0018
rain_mean_intensity_mm_h    0.0014
slope_deg                   0.0004
```

![perm test](permutation_importance_test.png)

## 5. Partial dependence

![pdp](pdp_top_features.png)
![pdp2d](pdp_2d_top2.png)

## 6. LIME

Local explanations for: true_positive, false_negative, false_positive, true_negative (see lime_*.html / lime_*.png / lime_local_explanations.csv).

Aggregated LIME importance:

```
                     mean_abs_lime_weight
rain_3d_mm                         0.1439
local_relief_m                     0.0820
elevation_m                        0.0655
rain_7d_mm                         0.0574
month                              0.0548
aspect_cos                         0.0525
rain_max_1h_mm                     0.0461
soil_moist_0_7cm                   0.0449
rain_15d_mm                        0.0432
antecedent_4_30d_mm                0.0407
```

![lime agg](lime_aggregated_importance.png)

![lime true_positive](lime_true_positive.png)
![lime false_negative](lime_false_negative.png)
![lime false_positive](lime_false_positive.png)
![lime true_negative](lime_true_negative.png)

## 7. SHAP interaction values

Pair strength = 2 x mean |SHAP interaction| (train). Top pairs:

```
                                       interaction_strength
feature_1         feature_2                                
aspect_sin        rain_3d_mm                         0.0911
profile_curvature local_relief_m                     0.0871
rain_3d_mm        month                              0.0777
aspect_cos        rain_3d_mm                         0.0752
local_relief_m    rain_3d_mm                         0.0691
                  soil_moist_0_7cm                   0.0526
elevation_m       antecedent_4_30d_mm                0.0524
                  rain_30d_mm                        0.0498
profile_curvature rain_3d_mm                         0.0492
soil_moist_0_7cm  soil_moist_7_28cm                  0.0490
```

![interaction heatmap](shap_interaction_heatmap_train.png)
![interaction dependence](shap_interaction_dependence_top_pair.png)

## 8. Agreement between methods (Spearman)

```
                     Split  Gain  SHAP (mean abs)  Permutation (train)  Permutation (test)  LIME (mean abs)
Split                 1.00  0.94             0.78                 0.60                0.28             0.72
Gain                  0.94  1.00             0.86                 0.57                0.33             0.80
SHAP (mean abs)       0.78  0.86             1.00                 0.76                0.15             0.95
Permutation (train)   0.60  0.57             0.76                 1.00                0.20             0.74
Permutation (test)    0.28  0.33             0.15                 0.20                1.00             0.09
LIME (mean abs)       0.72  0.80             0.95                 0.74                0.09             1.00
```

![agreement](method_agreement_heatmap.png)

## Caveats

- Small dataset (~116 rows): importances and interactions are noisy; trust patterns that are consistent across several methods.
- Correlated features split importance between them (SHAP/permutation/LIME all affected).
- PDP assumes features are independent; check SHAP dependence for the realistic picture.
- LIME is a local linear approximation and varies with its random sampling.
- Importance describes the model's behaviour, not physical causation.