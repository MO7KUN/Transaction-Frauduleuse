# Tache 4 : seuil F1 sur la validation (extension hors cours).
# Bibliotheques imposees uniquement : pandas, numpy, scikit-learn.
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support

X_tr = pd.read_csv("data/processed/X_tr.csv")
X_val = pd.read_csv("data/processed/X_val.csv")
y_tr = pd.read_csv("data/processed/y_tr.csv").squeeze()
y_val = pd.read_csv("data/processed/y_val.csv").squeeze()

scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr)
X_val_s = scaler.transform(X_val)

model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_tr_s, y_tr)
proba_val = model.predict_proba(X_val_s)[:, 1]

seuils = np.linspace(0.01, 0.99, 99)
f1s = []
for s in seuils:
    pred = (proba_val >= s).astype(int)
    _, _, f1, _ = precision_recall_fscore_support(y_val, pred, average="binary")
    f1s.append(f1)

seuil_f1 = seuils[int(np.argmax(f1s))]
pred_f1 = (proba_val >= seuil_f1).astype(int)
p, r, f1, _ = precision_recall_fscore_support(y_val, pred_f1, average="binary")

print("Seuil F1 optimal =", round(seuil_f1, 3))
print("Precision =", round(p, 4), "Rappel =", round(r, 4), "F1 =", round(f1, 4))
