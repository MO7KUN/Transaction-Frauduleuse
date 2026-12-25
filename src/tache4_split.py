# Tache 4 : decoupage stratifie (extension hors cours).
# Regle : aucun pretraitement, aucune normalisation, aucun reequilibrage
# avant ce decoupage (guardrail methodologique).
# Bibliotheques imposees uniquement : pandas, scikit-learn.
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/raw/transactions_synthetiques.csv")

X = df.drop(columns=["isFraud"])
y = df["isFraud"]

# Decoupage stratifie 80/20, graine 42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Train :", X_train.shape, "fraudes =", int(y_train.sum()))
print("Test  :", X_test.shape, "fraudes =", int(y_test.sum()))

# Sauvegarde dans data/processed/
X_train.to_csv("data/processed/X_train.csv", index=False)
X_test.to_csv("data/processed/X_test.csv", index=False)
y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)
