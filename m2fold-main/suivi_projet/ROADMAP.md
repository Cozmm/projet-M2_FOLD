# ROADMAP — Prédiction de structures de protéines par IA
*Projet M2 — basé sur OpenFold (https://openfold.io/)*

---

## Résumé des sprints

| Sprint | Date | Scrum Master | Résumé |
|--------|------|--------------|--------|
| 1 | 02/02/2025 | Dylan | Lancement du projet, constitution de l'équipe, définition des rôles. |
| 2 | 05/02/2025 | Fridolin | Kanban, Gantt, début de l'embedding Python, architecture réseau, structure du notebook, exploration de Galaxy. |
| 3 | 10/02/2026 | Côme | Complétion de l'architecture du transformer, mise en commun des fonctions de préparation des données, avancement plugin Galaxy, réflexion sur les tests unitaires. |
| 4 | 11/02/2026 | Maxime | Premier entraînement (loss élevée), résolution problèmes PATH/embedding, lancement CI/CD, réorganisation du dépôt et des licences. |
| 5 | 12/02/2026 | Hala | Poursuite entraînement et prédiction, intégration modèle dans Galaxy, tests CI/CD bloqués (problème packages GitLab). |
| 6 | 16/02/2026 | Sonhibou | Reprise des tests CI/CD, documentation technique, notebook en attente de la finalisation du code. |
| 7 | 18/02/2026 | Maïrame | Convergence : déploiement, tests du pipeline CI/CD, documentation, notebook storytelling. |
| 8 | 19/02/2026 | Sarah | Sprint final : rapport, notebook, déploiement, consolidation du dépôt. |

---

## Vers une v1 (version fonctionnelle minimale)

- **Modèle** : réduire la loss, valider la convergence, rendre l'inférence utilisable, ajouter une métrique de qualité (TM-score, RMSD).
- **CI/CD** : débloquer les tests sur GitLab, compléter les tests unitaires, valider le pipeline de bout en bout.
- **Galaxy** : finaliser le fichier XML, tester l'intégration complète.
- **Dépôt** : finaliser les licences, publier le dépôt public, déposer le rapport sur HAL.

## Vers une v2 (améliorations futures)

- Entraîner sur un dataset plus large, benchmarker contre AlphaFold2 / OpenFold.
- Publier un package pip sur PyPI, proposer une interface légère.
- Déposer les poids du modèle.
