# Tache 2 : modelisation des evenements rares.
# Cours : theoreme de Bayes, probabilites conditionnelles, estimation,
#         intervalles de confiance, evenement rare a prior faible.
# Extension hors cours : intervalle de Wilson.
# Bibliotheques imposees uniquement : numpy, pandas.
import numpy as np
import pandas as pd

df = pd.read_csv("data/raw/transactions_synthetiques.csv")

n = len(df)
k = int(df["isFraud"].sum())
p_hat = k / n

# Intervalle de Wilson a 95 % (extension hors cours)
z = 1.959963984540054  # quantile normal a 95 %
denom = 1 + z**2 / n
centre = (p_hat + z**2 / (2 * n)) / denom
demi = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denom
ic_bas = centre - demi
ic_haut = centre + demi

print("n =", n, "k =", k, "p_hat =", round(p_hat, 6))
print("IC Wilson 95% = [", round(ic_bas, 6), ";", round(ic_haut, 6), "]")

# Bayes : P(fraude | changement d'appareil)
chgt = df["device_change"]
p_f = df.loc[df["isFraud"] == 1, "device_change"].mean()
p_l = df.loc[df["isFraud"] == 0, "device_change"].mean()
p_chgt = chgt.mean()
p_fraude_et_chgt = (df["isFraud"] * df["device_change"]).mean()
p_fraude_si_chgt = p_fraude_et_chgt / p_chgt

print("P(changement | fraude) =", round(p_f, 4))
print("P(changement | legitime) =", round(p_l, 4))
print("P(changement) =", round(p_chgt, 4))
print("P(fraude | changement) =", round(p_fraude_si_chgt, 4))
