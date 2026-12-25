# Tache 4 : evaluation finale sur le test (extensions hors cours).
# Regle : seuils fixes sur la validation, jamais re-choisis sur le test.
# Bibliotheques imposees uniquement : pandas, numpy, scikit-learn.
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_recall_fscore_support,
                             confusion_matrix, accuracy_score)

X_tr = pd.read_csv("data/processed/X_tr.csv")
X_val = pd.read_csv("data/processed/X_val.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_tr = pd.read_csv("data/processed/y_tr.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# --- Regression logistique ---
scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr)
X_test_s = scaler.transform(X_test)
lr = LogisticRegression(random_state=42, max_iter=1000).fit(X_tr_s, y_tr)
proba_lr = lr.predict_proba(X_test_s)[:, 1]

for seuil, nom in [(0.11, "LR seuil cout 0,11"), (0.37, "LR seuil F1 0,37")]:
    pred = (proba_lr >= seuil).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average="binary")
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    print(nom, "| P =", round(p, 4), "R =", round(r, 4),
          "F1 =", round(f1, 4), "| VP =", tp, "FN =", fn, "FP =", fp)

# --- Naive Bayes ---
nb = GaussianNB().fit(X_tr, y_tr)
proba_nb = nb.predict_proba(X_test)[:, 1]
pred_nb = (proba_nb >= 0.74).astype(int)
p, r, f1, _ = precision_recall_fscore_support(y_test, pred_nb, average="binary")
tn, fp, fn, tp = confusion_matrix(y_test, pred_nb).ravel()
print("NB seuil cout 0,74 | P =", round(p, 4), "R =", round(r, 4),
      "F1 =", round(f1, 4), "| VP =", tp, "FN =", fn, "FP =", fp)

# --- Accuracy du modele naif (a rejeter comme metrique principale) ---
pred_naif = np.zeros_like(y_test)
acc_naif = accuracy_score(y_test, pred_naif)
print("Accuracy 'jamais de fraude' =", round(acc_naif, 4),
      "(metrique rejetee)")
