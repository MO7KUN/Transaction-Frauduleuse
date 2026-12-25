# Tache 4 : regression logistique (cours).
# Extension hors cours : metriques precision/rappel/F1, PR-AUC, ROC-AUC, Brier.
# Bibliotheques imposees uniquement : pandas, numpy, scikit-learn.
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             brier_score_loss, precision_recall_fscore_support)

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Standardisation ajustee sur le train uniquement (pas de fuite)
scaler = StandardScaler().fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)

# Regression logistique (cours)
model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_train_s, y_train)

# Probabilites predites sur le test
proba = model.predict_proba(X_test_s)[:, 1]

# Metriques (extensions hors cours)
pr_auc = average_precision_score(y_test, proba)
roc_auc = roc_auc_score(y_test, proba)
brier = brier_score_loss(y_test, proba)

print("PR-AUC =", round(pr_auc, 4))
print("ROC-AUC =", round(roc_auc, 4))
print("Brier =", round(brier, 4))
