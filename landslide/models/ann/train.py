# ANN - landslide prediction (run this file inside its own folder)
import pandas as pd, json, joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# 1. Load data
train = pd.read_csv('../../data/ner_train.csv')
test  = pd.read_csv('../../data/ner_synthetic_test.csv')

# 2. Features (X) and answer (y); drop non-predictor columns
drop_cols = ['landslide', 'neg_type', 'date', 'lat', 'lon']
X_train, y_train = train.drop(columns=drop_cols), train['landslide']
X_test,  y_test  = test.drop(columns=drop_cols),  test['landslide']

# 3. Model = scale the numbers, then apply the algorithm
model = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=1000, random_state=42))

# 4. Training
model.fit(X_train, y_train)

# 5. Testing
pred = model.predict(X_test)
score = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.decision_function(X_test)
print('Accuracy :', round(accuracy_score(y_test, pred), 3))
print('Precision:', round(precision_score(y_test, pred), 3))
print('Recall   :', round(recall_score(y_test, pred), 3))
print('F1       :', round(f1_score(y_test, pred), 3))
print('ROC-AUC  :', round(roc_auc_score(y_test, score), 3))

# 6. Save the trained model
joblib.dump(model, 'model.pkl')
