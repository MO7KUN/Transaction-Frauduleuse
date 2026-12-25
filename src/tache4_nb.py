# Tache 4 : Naive Bayes gaussien (cours).
# Extension hors cours : PR-AUC, ROC-AUC, Brier.
# Bibliotheques imposees uniquement : pandas, numpy, scikit-learn.
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             brier_score_loss)

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Naive Bayes gaussien (cours) : pas de standardisation necessaire
model = GaussianNB()
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]

pr_auc = average_precision_score(y_test, proba)
roc_auc = roc_auc_score(y_test, proba)
brier = brier_score_loss(y_test, proba)

print("PR-AUC =", round(pr_auc, 4))
print("ROC-AUC =", round(roc_auc, 4))
print("Brier =", round(brier, 4))
