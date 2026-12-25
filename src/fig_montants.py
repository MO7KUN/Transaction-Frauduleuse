# Figure : distribution des montants (tache 1).
# Extension hors cours : ajustement log-normal, echelle log.
# Bibliotheques imposees uniquement : pandas, numpy, matplotlib.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/raw/transactions_synthetiques.csv")

log_legit = np.log(df.loc[df["isFraud"] == 0, "amount"])
log_fraud = np.log(df.loc[df["isFraud"] == 1, "amount"])

plt.figure(figsize=(8, 5))
plt.hist(log_legit, bins=60, density=True, alpha=0.6,
         label="Legitimes (n = 49617)")
plt.hist(log_fraud, bins=30, density=True, alpha=0.6,
         label="Fraudes (n = 383)")
plt.xlabel("log(montant)")
plt.ylabel("Densite")
plt.title("Distribution du log-montant par classe")
plt.legend()
plt.tight_layout()
plt.savefig("figures/fig_montants.png", dpi=150)
plt.close()
print("Figure enregistree : figures/fig_montants.png")
