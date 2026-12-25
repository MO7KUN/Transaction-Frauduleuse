# Vérification des statistiques de base après génération.
# Bibliothèques imposées uniquement : pandas.
import pandas as pd

df = pd.read_csv("data/raw/transactions_synthetiques.csv")

print("N =", len(df))
print("fraudes =", int(df["isFraud"].sum()))
print("taux =", df["isFraud"].mean())
print("P(fraude | changement) =",
      df.loc[df["device_change"], "isFraud"].mean())
print("lambda fraudes/jour =",
      df.groupby("day")["isFraud"].sum().mean())
