# Soutenance — Projet 2 : Detection probabiliste des transactions frauduleuses

Mohamed Laaribi — Statistiques et Optimisation pour Machine Learning
Universite Ibn Tofail — Encadrant : [a completer] — 31 decembre 2026

## 1. Probleme
Attribuer a chaque transaction une probabilite de fraude (pas une etiquette
binaire). Donnees : 50 000 transactions synthetiques, 383 fraudes, taux
0,77 %, graine 42.

## 2. Tache 1 — Analyse statistique
- Montants log-normaux (extensions : ajustement log-normal, test KS).
- Legitimes : log-montant moyenne 3,9998, ecart-type 1,0024 ; KS p = 0,589
  (non rejet ; cible 0,237, ecart signale).
- Fraudes : log-montant moyenne 3,7329, ecart-type 1,2623 ; KS p = 0,0
  (rejet, melange a deux composantes).
- Comptages : lambda = 12,77 fraudes/jour (cible 12,8), dispersion 1,68
  (cible 1,51, ecart signale).
- Figure : figures/fig_montants.png.

## 3. Tache 2 — Evenements rares
- Bayes et probabilites conditionnelles (cours).
- Prior 0,766 % ; IC Wilson 95 % [0,693 % ; 0,846 %] (extension).
- P(fraude | changement d'appareil) = 0,1171 (cible 11,8 %, ecart signale).
- Analogie du cours : test medical, P(malade | +) ~ 9 %.

## 4. Tache 3 — Distributions
- Bernoulli : E[X] = 0,00766, Var(X) = 0,007601.
- Binomiale : n = 50 000, p = 0,00766, mu = 383,0, sigma = 19,5.
- Approximation normale justifiee (n >= 30, np >= 15, n(1-p) >= 15).
- P(X <= k) : binomiale 0,5136 vs normale 0,5102.

## 5. Tache 4 — Classification
Decoupage stratifie 80/20 : train 40 000 (306 fraudes), test 10 000 (77 fraudes).

| Modele | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| Regression logistique | 0,96 (cible 0,947) | 0,9992 (cible 0,999) | 0,0011 (cible 0,0092) |
| Naive Bayes gaussien | 0,673 (cible 0,848) | 0,9922 (cible 0,989) | 0,0255 (cible 0,0410) |

- Seuil choisi sur la validation (cout FN:FP = 20:1), applique au test.
- LR seuil cout 0,11 : precision 73,7 %, rappel 94,8 %, F1 0,8295,
  VP 73 / FN 4 / FP 26.
- Accuracy « jamais de fraude » : 99,23 % -> rejetee comme metrique principale.
- Figures : fig_pr.png, fig_roc.png, fig_confusion.png, fig_calibration.png.

## 6. A retenir
- Donnees synthetiques, pas bancaires reelles.
- Cours et extensions systematiquement distingues.
- Tous les ecarts signales, aucun chiffre de reference remplace.
- Reproductibilite : graine 42, scripts relances dans l'ordre.

## 7. Questions probables a l'oral
- Pourquoi rejeter l'accuracy ? (99,23 % en predisant « jamais de fraude ».)
- Pourquoi PR-AUC en metrique principale ? (classes desequilibrees.)
- Pourquoi le seuil sur validation et pas sur test ?
- Pourquoi le Naive Bayes est mal calibre ? (independance conditionnelle
  violee par des features correlees.)
- Que signifie un Brier plus bas que la reference ? (modele trop confiant.)
