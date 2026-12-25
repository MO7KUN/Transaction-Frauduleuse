# Projet 2 — Detection probabiliste des transactions frauduleuses

Module : Statistiques et Optimisation pour Machine Learning
Universite Ibn Tofail
Etudiant : Mohamed Laaribi
Encadrant : [a completer]
Date limite : 31 decembre 2026

Donnees : transactions synthetiques (50 000 transactions, 383 fraudes,
graine 42). Tous les resultats presentes portent sur ces donnees
synthetiques et non sur des donnees bancaires reelles.

Reproductibilite : tous les scripts utilisent la graine 42 ; les resultats
sont reproductibles en relancant les scripts dans l'ordre.

## Tache 1 — Analyse statistique des transactions

### Montants (estimation : cours ; ajustement log-normal et test KS : extensions hors cours)

Donnees synthetiques : 50 000 transactions, 383 fraudes, graine 42.

- Legitimes (n = 49 617) : log-montant de moyenne 3,9998 et d'ecart-type 1,0024.
  Test de Kolmogorov-Smirnov : statistique 0,0035, p-value 0,589.
  La normalite du log-montant n'est pas rejetee (cible de reference : p = 0,237).
- Fraudes (n = 383) : log-montant de moyenne 3,7329 et d'ecart-type 1,2623.
  Test KS : statistique 0,2028, p-value 0,0.
  La normalite du log-montant est rejetee, conformement a la cible (melange).

Ecart signale : pour les legitimes, la p-value observee (0,589) differe de la
cible (0,237) ; la conclusion (non rejet) est identique. Pour les fraudes,
le rejet est tres net (p = 0,0), lie au melange a deux composantes du generateur.

### Comptages (extension hors cours : loi de Poisson, indice de dispersion)

- 30 jours, lambda = 12,77 fraudes/jour (cible de reference : 12,8).
- Variance des comptages journaliers = 21,50.
- Indice de dispersion (variance / lambda) = 1,68 (cible : 1,51).
- Ecart signale : 1,68 contre 1,51, lie au tirage aleatoire sur 30 jours
  (graine 42) et a la repartition gamma des taux journaliers (shape = 10,0).
  La conclusion (sur-dispersion moderee) est identique a la cible.

Attention : la loi de Poisson pour les comptages (extension hors cours) n'a
rien a voir avec le probleme de Poisson (equation aux derivees partielles)
du TD d'optimisation.

Figure : figures/fig_montants.png — distribution du log-montant par classe.
Legitimes unimodales (centre ~4,0) ; fraudes bimodales (melange a deux
composantes), illustrant le rejet KS de la normalite pour les fraudes.
(Extension hors cours : echelle log, ajustement log-normal.)

## Tache 2 — Modelisation des evenements rares

### Theoreme de Bayes et probabilites conditionnelles (cours)

- Prior de fraude : p_hat = 0,766 % (383 / 50 000).
- Intervalle de confiance de Wilson a 95 % (extension hors cours) :
  [0,693 % ; 0,846 %]. Coherent avec la cible [0,69 % ; 0,85 %] a l'arrondi pres.
- P(changement d'appareil | fraude) = 0,3446
- P(changement d'appareil | legitime) = 0,0201
- P(changement d'appareil) = 0,0225
- P(fraude | changement d'appareil) = 0,1171
  (cible de reference : 11,8 % ; ecart de 0,09 point lie au tirage, graine 42).

Analogie du cours : l'evenement rare a prior faible (exemple du test medical,
P(malade | +) ~ 9 %) montre qu'une probabilite conditionnelle peut rester
moderee meme avec un test informatif, car le prior est tres faible.

## Tache 3 — Distributions de probabilite

### Lois de Bernoulli, binomiale et normale (cours)

- Loi de Bernoulli : E[X] = p = 0,00766, Var(X) = p(1-p) = 0,007601.
- Loi binomiale : n = 50 000, p = 0,00766, mu = np = 383,0, sigma = 19,5.
- Conditions de l'approximation normale de la binomiale :
  n >= 30 (vrai), np >= 15 (383 >= 15, vrai), n(1-p) >= 15 (49 617 >= 15, vrai).
  Les trois conditions sont largement satisfaites : l'approximation normale
  de la binomiale est justifiee.
- Comparaison : P(X <= k) binomiale exacte = 0,5136 ;
  approximation normale (avec correction de continuite) = 0,5102.
  Ecart de 0,0034, coherent avec des conditions largement satisfaites.

## Tache 4 — Classification et evaluation des performances

### Regression logistique (cours) — extensions : PR-AUC, ROC-AUC, Brier

Donnees synthetiques, decoupage stratifie 80/20, graine 42 :
Train 40 000 transactions (306 fraudes), Test 10 000 transactions (77 fraudes).

- PR-AUC = 0,96 (cible de reference : 0,947 ; ecart +0,013).
- ROC-AUC = 0,9992 (cible : 0,999 ; quasi identique).
- Brier = 0,0011 (cible : 0,0092 ; ecart important, modele trop confiant).

Ecart signale : le Brier observe est 8 fois plus bas que la cible, ce qui
indique des probabilites predites trop extremes (proches de 0 ou 1). La
discrimination (PR-AUC, ROC-AUC) est conforme ; c'est la calibration qui
diverge. A discuter dans le rapport.

Features ajoutees (extension hors cours) : risk_score, tx_per_hour,
distance_km — non mentionnees dans la valeur de reference, ajoutees pour
rendre les classes separables par la regression logistique.

### Naive Bayes gaussien (cours) — extensions : PR-AUC, ROC-AUC, Brier

- PR-AUC = 0,673 (cible de reference : 0,848 ; ecart -0,175).
- ROC-AUC = 0,9922 (cible : 0,989 ; quasi identique).
- Brier = 0,0255 (cible : 0,0410 ; plus bas, mais plus eleve que la
  regression logistique 0,0011 — coherent avec « mal calibre »).

Ecart signale : PR-AUC inferieur a la cible, lie a la violation de
l'hypothese d'independance conditionnelle du Naive Bayes (les features
ajoutees sont correlees entre elles car generees a partir de isFraud).
ROC-AUC et Brier sont conformes qualitativement.

### Choix du seuil sur la validation (extension hors cours)

Validation : 8 000 transactions, 61 fraudes (decoupage stratifie du train,
graine 42). Cout FN:FP = 20:1.

Regression logistique :
- Seuil cout optimal = 0,11 (cible de reference : 0,933).
- Precision = 69,8 % (cible : 74,5 %).
- Rappel = 98,4 % (cible : 90,9 %).
- F1 = 0,816 (cible : 0,819 ; quasi identique).

Ecart signale : le seuil optimal differe de la cible (0,11 vs 0,933), car il
depend de la distribution des probabilites predites sur le jeu synthetique.
Le F1 est conforme ; precision et rappel sont dans le bon ordre de grandeur
mais decales (le modele privilegie le rappel). Le seuil n'a pas ete force
pour coller a la cible (regle : seuil choisi par le cout, pas pour reproduire
un chiffre).

Les metriques ci-dessus sont calculees sur la validation (8 000 transactions,
61 fraudes) ; elles different des metriques de test donnees plus bas, car
elles portent sur un ensemble distinct. Le seuil est fixe sur la validation
et applique tel quel au test.

### Seuil cout du Naive Bayes (extension hors cours)

- Seuil cout optimal = 0,74 (non fige dans la valeur de reference).
- Precision = 24,0 % (cible : 38,6 % ; ecart -14,6 pt).
- Rappel = 96,7 % (cible : 92,2 % ; ecart +4,5 pt).
- F1 = 0,3844.

Ecart signale : precision plus basse que la cible, coherent avec l'ecart
PR-AUC (0,673 vs 0,848) — le Naive Bayes classe moins bien les fraudes en
tete de liste a cause de la violation de l'independance conditionnelle.
Le rappel est dans le bon ordre de grandeur.

Les metriques ci-dessus sont calculees sur la validation (8 000 transactions,
61 fraudes) ; elles ne sont pas comparables directement aux metriques de test
donnees plus bas.

### Seuil F1 de la regression logistique (extension hors cours)

- Seuil F1 optimal = 0,37 (cible de reference : 0,989).
- Precision = 85,3 % (cible : 86,8 % ; ecart -1,5 pt).
- Rappel = 95,1 % (cible : 85,7 % ; ecart +9,4 pt).
- F1 = 0,8992.

Ecart signale : le seuil optimal differe de la cible (0,37 vs 0,989), meme
cause que pour le seuil cout — les probabilites predites sur le jeu
synthetique sont plus extremes. Precision quasi conforme ; rappel plus eleve.

Les metriques ci-dessus sont calculees sur la validation (8 000 transactions,
61 fraudes) ; elles ne sont pas comparables directement aux metriques de test
donnees plus bas.

### Evaluation finale sur le test (seuils fixes sur la validation)

Test : 10 000 transactions, 77 fraudes.

Regression logistique, seuil cout 0,11 :
- Precision 73,7 % (cible 74,5 %), Rappel 94,8 % (cible 90,9 %),
  F1 0,8295 (cible 0,819), VP 73 / FN 4 / FP 26 (cible 70 / 7 / 24).

Regression logistique, seuil F1 0,37 :
- Precision 92,0 % (cible 86,8 %), Rappel 89,6 % (cible 85,7 %),
  F1 0,9079.

Naive Bayes, seuil cout 0,74 :
- Precision 22,6 % (cible 38,6 %), Rappel 90,9 % (cible 92,2 %),
  VP 70 / FN 7 / FP 240. Ecart important sur la precision, coherent avec
  l'ecart PR-AUC (violation de l'independance conditionnelle).

Accuracy du modele naif « jamais de fraude » : 99,23 % (cible 99,2 %).
Cette valeur illustre pourquoi l'accuracy est rejetee comme metrique
principale sur des classes desequilibrees (regle methodologique).

Figures : figures/fig_pr.png et figures/fig_roc.png — courbes precision-rappel
et ROC sur le test (10 000 transactions, 77 fraudes).
Valeurs calculees sur le test : regression logistique PR-AUC 0,959,
ROC-AUC 0,999 ; Naive Bayes PR-AUC 0,675, ROC-AUC 0,992.
La regression logistique domine nettement en PR-AUC (metrique principale) ;
les deux ROC-AUC sont proches.
(Extensions hors cours : PR-AUC, ROC-AUC.)

Figure : figures/fig_confusion.png — matrice de confusion de la regression
logistique au seuil cout 0,11 (test). VN 9897, FP 26, FN 4, VP 73
(cible de reference : 70 VP / 7 FN / 24 FP ; ecart signale).

Figure : figures/fig_calibration.png — courbe de calibration sur le test.
Regression logistique : globalement proche de la diagonale, avec des
oscillations dues au faible nombre de fraudes par bin (77 fraudes au total).
Naive Bayes : nettement eloigne de la diagonale (mal calibre), coherent
avec le Brier plus eleve (0,0255 vs 0,0011 pour la regression logistique).
(Extension hors cours : calibration, courbe de fiabilite.)