# Tache 4 : seuil cout pour le Naive Bayes (extension hors cours).
# Bibliotheques imposees uniquement : pandas, numpy, scikit-learn.
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import precision_recall_fscore_support

X_tr = pd.read_csv("data/processed/X_tr.csv")
X_val = pd.read_csv("data/processed/X_val.csv")
y_tr = pd.read_csv("data/processed/y_tr.csv").squeeze()
y_val = pd.read_csv("data/processed/y_val.csv").squeeze()

model = GaussianNB()
model.fit(X_tr, y_tr)
proba_val = model.predict_proba(X_val)[:, 1]

C_FP = 1.0
C_FN = 20.0
seuils = np.linspace(0.01, 0.99, 99)
couts = []
for s in seuils:
    pred = (proba_val >= s).astype(int)
    fp = int(((pred == 1) & (y_val == 0)).sum())
    fn = int(((pred == 0) & (y_val == 1)).sum())
    couts.append(C_FP * fp + C_FN * fn)

seuil_cout = seuils[int(np.argmin(couts))]
pred_cout = (proba_val >= seuil_cout).astype(int)
p, r, f1, _ = precision_recall_fscore_support(y_val, pred_cout, average="binary")

print("Seuil cout optimal NB =", round(seuil_cout, 3))
print("Precision =", round(p, 4), "Rappel =", round(r, 4), "F1 =", round(f1, 4))
