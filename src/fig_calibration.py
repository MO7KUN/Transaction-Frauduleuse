# Figure : courbe de calibration (tache 4).
# Extension hors cours : calibration, courbe de fiabilite.
# Bibliotheques imposees uniquement : pandas, numpy, matplotlib, scikit-learn.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve

X_tr = pd.read_csv("data/processed/X_tr.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_tr = pd.read_csv("data/processed/y_tr.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr)
X_test_s = scaler.transform(X_test)
lr = LogisticRegression(random_state=42, max_iter=1000).fit(X_tr_s, y_tr)
proba_lr = lr.predict_proba(X_test_s)[:, 1]

nb = GaussianNB().fit(X_tr, y_tr)
proba_nb = nb.predict_proba(X_test)[:, 1]

plt.figure(figsize=(7, 6))
for proba, nom in [(proba_lr, "Regression logistique"),
                   (proba_nb, "Naive Bayes")]:
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="uniform")
    plt.plot(mean_pred, frac_pos, marker="o", label=nom)

plt.plot([0, 1], [0, 1], "k--", label="Calibration parfaite")
plt.xlabel("Probabilite predite moyenne")
plt.ylabel("Fraction de fraudes observee")
plt.title("Courbe de calibration (test)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/fig_calibration.png", dpi=150)
plt.close()
print("Figure enregistree : figures/fig_calibration.png")
