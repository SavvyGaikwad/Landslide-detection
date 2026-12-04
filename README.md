# TERRAIN INTELLIGENCE

A static GIS dashboard for comparing landslide-susceptibility models on the shared 500-location synthetic test set for Northeast India.

## Run locally

Open `site/index.html` in a browser. The interactive terrain, satellite, and street basemaps use online Esri and OpenStreetMap tile services; an internet connection is required to display the map.

## Publish with GitHub Pages

1. Push this project to a GitHub repository's `main` or `master` branch.
2. In **Settings > Pages**, choose **GitHub Actions** as the deployment source.
3. The included workflow deploys only the `site/` folder on each push. GitHub displays the published URL in the workflow run and Pages settings.

## Evaluation data

The map uses the actual coordinates and observed labels from `data/ner_synthetic_test.csv` (dates 2007-2017). CatBoost, Decision Tree, LightGBM, Logistic Regression, Random Forest, and XGBoost have aligned per-location exports; their accuracy, precision, recall, F1-score, and ROC-AUC are recalculated from those predictions and labels.

ANN, Gaussian Naive Bayes, K-Nearest Neighbors, Linear Discriminant Analysis, and SVM have saved test-set confusion matrices and ROC-AUC summaries, but no per-location prediction exports. Their confusion-matrix metrics are calculated from the saved counts; their ROC-AUC is read from the saved test report. The map correctly marks their site-level predictions as unavailable.

The model outputs are bundled in `site/predictions.js` so the static site works on GitHub Pages without publishing training data or model artifacts. The results are historical research evaluation, not live monitoring or an operational early-warning system. Basemap layers are provided by Esri and OpenStreetMap with attribution shown on the map.
