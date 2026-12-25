# Tache 3 : distributions de probabilite.
# Cours : Bernoulli, binomiale, normale, approximation normale de la binomiale.
# Bibliotheques imposees uniquement : numpy, pandas, scipy.
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/raw/transactions_synthetiques.csv")

n = len(df)
k = int(df["isFraud"].sum())
p = k / n

# Conditions de l'approximation normale de la binomiale (cours)
print("n =", n, "| n >= 30 :", n >= 30)
print("np =", round(n * p, 2), "| np >= 15 :", n * p >= 15)
print("n(1-p) =", round(n * (1 - p), 2), "| n(1-p) >= 15 :", n * (1 - p) >= 15)

# Approximation normale de la binomiale (cours)
mu = n * p
sigma = np.sqrt(n * p * (1 - p))
print("Approximation normale : mu =", round(mu, 2),
      "sigma =", round(sigma, 2))

# Comparaison binomiale exacte vs approximation normale
# P(X <= k) selon la binomiale exacte et selon la normale (avec correction de continuite)
p_binom = stats.binom.cdf(k, n, p)
p_norm = stats.norm.cdf(k + 0.5, mu, sigma)
print("P(X <= k) binomiale exacte =", round(p_binom, 6))
print("P(X <= k) approximation normale =", round(p_norm, 6))

# Loi de Bernoulli : esperance et variance theoriques
print("Bernoulli : E[X] = p =", round(p, 6),
      "Var(X) = p(1-p) =", round(p * (1 - p), 6))
