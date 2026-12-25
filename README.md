# Projet 2 — Detection probabiliste des transactions frauduleuses

Module : Statistiques et Optimisation pour Machine Learning
Universite Ibn Tofail
Etudiant : Mohamed Laaribi
Encadrant : [a completer]
Date limite : 31 decembre 2026

## Objet

Construire un modele qui attribue a chaque transaction une probabilite de
fraude (plutot qu'une etiquette binaire), sur des donnees synthetiques :
50 000 transactions, 383 fraudes, taux 0,77 %, graine 42.

Les 4 taches imposees : (1) analyse statistique, (2) modelisation des
evenements rares, (3) distributions de probabilite, (4) classification et
evaluation des performances.

## Structure du depot

    src/        scripts Python (generation, analyse, modeles, figures)
    rapport/    rapport.md, fiche_soutenance.md, fiche_soutenance_courte.md
    figures/    figures PNG produites par les scripts
    data/       non versionne (regenere par src/generate_data.py)

## Relancer le projet

    python3 -m venv .venv
    source .venv/bin/activate
    pip install numpy pandas scipy matplotlib scikit-learn

Puis, dans l'ordre :

    python src/generate_data.py
    python src/verify_data.py
    python src/test_amounts.py
    python src/test_poisson.py
    python src/tache2_evenements_rares.py
    python src/tache3_distributions.py
    python src/tache4_split.py
    python src/tache4_logreg.py
    python src/tache4_nb.py
    python src/tache4_validation.py
    python src/tache4_seuil.py
    python src/tache4_seuil_f1.py
    python src/tache4_seuil_nb.py
    python src/tache4_test_final.py
    python src/fig_montants.py
    python src/fig_pr_roc.py
    python src/fig_confusion.py
    python src/fig_calibration.py

Tous les scripts utilisent la graine 42 ; les resultats sont reproductibles.

## Documents

- Rapport complet : `rapport/rapport.md`
- Fiche de soutenance : `rapport/fiche_soutenance.md`
- Fiche de soutenance courte : `rapport/fiche_soutenance_courte.md`

## Donnees

Toutes les donnees sont synthetiques (50 000 transactions, 383 fraudes,
graine 42). Aucun resultat ne porte sur des donnees bancaires reelles.
