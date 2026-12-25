# Tache 1 : comptages de fraudes par jour.
# Extension hors cours : loi de Poisson pour les comptages, indice de dispersion.
# Bibliotheques imposees uniquement : numpy, pandas.
import numpy as np
import pandas as pd

df = pd.read_csv("data/raw/transactions_synthetiques.csv")

# Nombre de fraudes par jour
fraudes_par_jour = df.groupby("day")["isFraud"].sum()

lam = fraudes_par_jour.mean()
var = fraudes_par_jour.var(ddof=1)
dispersion = var / lam

print("Nombre de jours =", len(fraudes_par_jour))
print("lambda (moyenne fraudes/jour) =", round(lam, 4))
print("variance =", round(var, 4))
print("indice de dispersion (var/lambda) =", round(dispersion, 4))
