# Tache 1 : analyse statistique des montants.
# Extension hors cours : test de Kolmogorov-Smirnov, ajustement log-normal.
# Cours : estimation, maximum de vraisemblance.
# Bibliotheques imposees uniquement : numpy, pandas, scipy.
import numpy as np
import pandas as pd
from scipy import stats

df = pd.read_csv("data/raw/transactions_synthetiques.csv")

log_legit = np.log(df.loc[df["isFraud"] == 0, "amount"])
log_fraud = np.log(df.loc[df["isFraud"] == 1, "amount"])

# Test KS de normalite sur le log-montant (extension hors cours)
ks_legit = stats.kstest(log_legit, stats.norm(loc=log_legit.mean(),
                        scale=log_legit.std(ddof=1)).cdf)
ks_fraud = stats.kstest(log_fraud, stats.norm(loc=log_fraud.mean(),
                        scale=log_fraud.std(ddof=1)).cdf)

print("Legitimes : n =", len(log_legit),
      "moyenne =", round(log_legit.mean(), 4),
      "ecart-type =", round(log_legit.std(ddof=1), 4))
print("KS legitimes : statistique =", round(ks_legit.statistic, 4),
      "p-value =", round(ks_legit.pvalue, 4))
print("Fraudes : n =", len(log_fraud),
      "moyenne =", round(log_fraud.mean(), 4),
      "ecart-type =", round(log_fraud.std(ddof=1), 4))
print("KS fraudes : statistique =", round(ks_fraud.statistic, 4),
      "p-value =", round(ks_fraud.pvalue, 4))
