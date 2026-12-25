# Figure : matrice de confusion (tache 4, regression logistique, seuil cout 0,11).
# Extension hors cours : matrice de confusion.
# Bibliotheques imposees uniquement : pandas, numpy, matplotlib, scikit-learn.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

X_tr = pd.read_csv("data/processed/X_tr.csv")
X_test = pd.read_csv("data/processed/X_test.csv")
y_tr = pd.read_csv("data/processed/y_tr.csv").squeeze()
y_test = pd.read_csv("data/processed/y_test.csv").squeeze()

scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr)
X_test_s = scaler.transform(X_test)
lr = LogisticRegression(random_state=42, max_iter=1000).fit(X_tr_s, y_tr)
proba = lr.predict_proba(X_test_s)[:, 1]

pred = (proba >= 0.11).astype(int)
cm = confusion_matrix(y_test, pred)

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Matrice de confusion — Regression logistique (seuil 0,11)")
plt.xlabel("Prediction")
plt.ylabel("Verite")
plt.xticks([0, 1], ["Legitime", "Fraude"])
plt.yticks([0, 1], ["Legitime", "Fraude"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                 color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.tight_layout()
plt.savefig("figures/fig_confusion.png", dpi=150)
plt.close()
print("Figure enregistree : figures/fig_confusion.png")
print("Matrice :", cm.tolist())
