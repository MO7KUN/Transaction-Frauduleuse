# Tache 4 : creation de l'ensemble de validation (extension hors cours).
# Regle : le seuil se choisit sur la validation, jamais sur le test.
# Bibliotheques imposees uniquement : pandas, scikit-learn.
import pandas as pd
from sklearn.model_selection import train_test_split

X_train = pd.read_csv("data/processed/X_train.csv")
y_train = pd.read_csv("data/processed/y_train.csv").squeeze()

# Decoupage stratifie 80/20 du train : 32 000 train, 8 000 validation
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
)

print("Train interne :", X_tr.shape, "fraudes =", int(y_tr.sum()))
print("Validation    :", X_val.shape, "fraudes =", int(y_val.sum()))

X_tr.to_csv("data/processed/X_tr.csv", index=False)
X_val.to_csv("data/processed/X_val.csv", index=False)
y_tr.to_csv("data/processed/y_tr.csv", index=False)
y_val.to_csv("data/processed/y_val.csv", index=False)
