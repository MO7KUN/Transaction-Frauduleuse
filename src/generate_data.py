# Extension hors cours : generation synthetique de transactions.
# Bibliotheques imposees uniquement : numpy, pandas.
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 50_000
N_FRAUD = 383
P_FRAUD = N_FRAUD / N

# Cible de classe, definie une seule fois
is_fraud = np.concatenate([np.zeros(N - N_FRAUD, dtype=int),
                           np.ones(N_FRAUD, dtype=int)])

# --- Montants log-normaux (extension hors cours) ---
# Melange a deux composantes pour les fraudes (KS rejete, cf. tache 1)
amt_legit = RNG.lognormal(mean=4.0, sigma=1.0, size=N - N_FRAUD)
n1 = int(0.7 * N_FRAUD)
amt_fraud = np.concatenate([
    RNG.lognormal(mean=3.0, sigma=0.4, size=n1),
    RNG.lognormal(mean=5.5, sigma=0.7, size=N_FRAUD - n1),
])
amount = np.concatenate([amt_legit, amt_fraud])

# --- Changement d'appareil (calibre : P(fraude|changement) ~ 11,8 %) ---
device_change = np.zeros(N, dtype=bool)
device_change[N - N_FRAUD:] = RNG.random(N_FRAUD) < 0.37
device_change[:N - N_FRAUD] = RNG.random(N - N_FRAUD) < 0.02

# --- Jours : sur-dispersion moderee (calibre : dispersion ~ 1,51) ---
taux_jour = RNG.gamma(shape=10.0, scale=1.0, size=30)
poids_jour = taux_jour / taux_jour.sum()
days = RNG.choice(30, size=N, p=poids_jour)
hours = RNG.integers(0, 24, size=N)

# --- Features discriminantes (extension hors cours) ---
# Separation intermediaire : entre la version trop parfaite et la version trop faible.
risk_score = np.where(is_fraud == 1,
                      RNG.normal(1.0, 0.6, size=N),
                      RNG.normal(0.0, 0.6, size=N))
tx_per_hour = np.where(is_fraud == 1,
                       RNG.poisson(5, size=N),
                       RNG.poisson(1, size=N))
distance_km = np.where(is_fraud == 1,
                       RNG.gamma(4.0, 25.0, size=N),
                       RNG.gamma(2.0, 10.0, size=N))

df = pd.DataFrame({
    "amount": amount,
    "device_change": device_change,
    "day": days,
    "hour": hours,
    "risk_score": risk_score,
    "tx_per_hour": tx_per_hour,
    "distance_km": distance_km,
    "isFraud": is_fraud,
})

df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
df.to_csv("data/raw/transactions_synthetiques.csv", index=False)

print(df.shape)
print(df["isFraud"].mean())