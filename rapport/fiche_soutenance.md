# Fiche de soutenance — Projet 2
## Detection probabiliste des transactions frauduleuses

Module : Statistiques et Optimisation pour Machine Learning
Universite Ibn Tofail
Etudiant : Mohamed Laaribi
Encadrant : [a completer]
Date limite : 31 decembre 2026

---

### 1. Probleme et donnees

- Objectif : construire un modele qui attribue a chaque transaction une
  probabilite de fraude, plutot qu'une simple etiquette binaire.
- Donnees : 50 000 transactions synthetiques, 383 fraudes, taux 0,77 %,
  graine 42. Tous les resultats portent sur ces donnees synthetiques.
- Les 4 taches imposees : (1) analyse statistique, (2) evenements rares,
  (3) distributions de probabilite, (4) classification et evaluation.

---

### 2. Tache 1 — Analyse statistique

- Montants log-normaux dans les deux classes (extension hors cours :
  ajustement log-normal, test KS).
- Legitimes : log-montant moyenne 3,9998, ecart-type 1,0024 ; KS p = 0,589
  (normalite non rejetee ; cible de reference p = 0,237, ecart signale).
- Fraudes : log-montant moyenne 3,7329, ecart-type 1,2623 ; KS p = 0,0
  (normalite rejetee, melange a deux composantes).
- Comptages : lambda = 12,77 fraudes/jour (cible 12,8), indice de dispersion
  1,68 (cible 1,51, ecart signale).
- Figure : figures/fig_montants.png.

---

### 3. Tache 2 — Evenements rares

- Theoreme de Bayes et probabilites conditionnelles (cours).
- Prior de fraude : 0,766 % (383 / 50 000).
- Intervalle de confiance de Wilson a 95 % (extension hors cours) :
  [0,693 % ; 0,846 %], coherent avec la cible [0,69 % ; 0,85 %].
- P(fraude | changement d'appareil) = 0,1171 (cible 11,8 %, ecart signale).
- Analogie du cours : test medical, P(malade | +) ~ 9 %.

---

### 4. Tache 3 — Distributions de probabilite

- Bernoulli : E[X] = p = 0,00766, Var(X) = p(1-p) = 0,007601 (cours).
- Binomiale : n = 50 000, p = 0,00766, mu = 383,0, sigma = 19,5 (cours).
- Approximation normale de la binomiale : conditions verifiees
  (n >= 30, np = 383 >= 15, n(1-p) = 49 617 >= 15) -> justifiee.
- Comparaison : P(X <= k) binomiale exacte = 0,5136 ;
  approximation normale = 0,5102 (ecart 0,0034).

---

### 5. Tache 4 — Classification et evaluation

- Decoupage stratifie 80/20, graine 42 : train 40 000 (306 fraudes),
  test 10 000 (77 fraudes).
- Regression logistique (cours) : PR-AUC 0,96 (cible 0,947),
  ROC-AUC 0,9992 (cible 0,999), Brier 0,0011 (cible 0,0092, ecart signale).
- Naive Bayes gaussien (cours) : PR-AUC 0,673 (cible 0,848, ecart signale),
  ROC-AUC 0,9922 (cible 0,989), Brier 0,0255 (cible 0,0410).
- Seuil choisi sur la validation, jamais sur le test (cout FN:FP = 20:1).
- Regression logistique au seuil cout 0,11 (test) : precision 73,7 %,
  rappel 94,8 %, F1 0,8295, VP 73 / FN 4 / FP 26.
- Accuracy du modele naif « jamais de fraude » : 99,23 % -> rejetee comme
  metrique principale sur classes desequilibrees.
- Figures : figures/fig_pr.png, fig_roc.png, fig_confusion.png,
  fig_calibration.png.

---

### 6. Points forts et limites

Points forts :
- Distinction systematique cours / extensions hors cours.
- Tous les ecarts par rapport aux valeurs de reference sont signales,
  aucun chiffre n'est remplace.
- Reproductibilite : graine 42 partout, scripts relances dans l'ordre.

Limites (a discuter en soutenance) :
- Donnees synthetiques : les resultats ne sont pas ceux de donnees bancaires
  reelles.
- Brier de la regression logistique plus bas que la reference (modele trop
  confiant) ; PR-AUC du Naive Bayes plus bas (violation de l'independance
  conditionnelle).
- Seuils optimaux differents des references (0,11 vs 0,933 ; 0,37 vs 0,989) :
  dependent de la distribution des probabilites predites.

---

### 7. Ce que je peux defendre a l'oral

- Pourquoi l'accuracy est rejetee (99,23 % en predisant « jamais de fraude »).
- Pourquoi PR-AUC est la metrique principale (classes desequilibrees).
- Pourquoi le seuil se choisit sur la validation et pas sur le test.
- Pourquoi le Naive Bayes est mal calibre (hypothese d'independance
  conditionnelle violee par des features correlees).
- Ce que signifie un Brier plus bas que la reference (modele trop confiant).
