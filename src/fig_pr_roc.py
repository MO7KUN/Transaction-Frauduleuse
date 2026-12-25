# Figure : courbes PR et ROC (tache 4).
# Extensions hors cours : PR-AUC, ROC-AUC.
# Bibliotheques imposees uniquement : pandas, numpy, matplotlib, scikit-learn.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (precision_recall_curve, roc_curve,
                             average_precision_score, roc_auc_score)

X_tr = pd.read_csv("data/processed/X_tr.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_tr = pd.read_csv("data/processed/y_tr.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

# Regression logistique
scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr)
X_test_s = scaler.transform(X_test)
lr = LogisticRegression(random_state=42, max_iter=1000).fit(X_tr_s, y_tr)
proba_lr = lr.predict_proba(X_test_s)[:, 1]

# Naive Bayes
nb = GaussianNB().fit(X_tr, y_tr)
proba_nb = nb.predict_proba(X_test)[:, 1]

# Courbes PR
plt.figure(figsize=(8, 5))
for proba, nom in [(proba_lr, "Regression logistique"),
                   (proba_nb, "Naive Bayes")]:
    prec, rec, _ = precision_recall_curve(y_test, proba)
    ap = average_precision_score(y_test, proba)
    plt.plot(rec, prec, label=f"{nom} (PR-AUC = {ap:.3f})")
plt.xlabel("Rappel")
plt.ylabel("Precision")
plt.title("Courbe precision-rappel (test)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/fig_pr.png", dpi=150)
plt.close()

# Courbes ROC
plt.figure(figsize=(8, 5))
for proba, nom in [(proba_lr, "Regression logistique"),
                   (proba_nb, "Naive Bayes")]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    plt.plot(fpr, tpr, label=f"{nom} (ROC-AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Hasard")
plt.xlabel("Taux de faux positifs")
plt.ylabel("Taux de vrais positifs")
plt.title("Courbe ROC (test)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/fig_roc.png", dpi=150)
plt.close()

print("Figures enregistrees : figures/fig_pr.png, figures/fig_roc.png")
