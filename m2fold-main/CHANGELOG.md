# Changelog

Ce fichier documente l’évolution du projet au fil des sprints, sur la base du Kanban de suivi.

---

## Sprint 1 — 02/02/2025

### Organisation

* Mise en place du cadre Scrum
* Désignation du Scrum Master : Dylan
* Constitution de l’équipe (membres à définir)

---

## Sprint 2 — 05/02/2025

### Terminé

* Mise en place du Kanban (Scrum Master) — *Fridolin*

### En cours / Ébauche

* Diagramme de Gantt (ébauche) — *Fridolin*
* Embedding Python — *Côme Sonhibou*
* Architecture réseau — *Maïrame*
* Tutoriel Notebook : structure, utilisation et exemples (création de la branche `notebook` et ajout des images) — *Dylan*
* Notebook : storytelling (finalisation de la description) — *Sarah*

### Exploration / Préparation

* Galaxy : exploration du fonctionnement technique et de la structure
  
  * Analyse du wrapper AlphaFold2
  * Étude des paramètres d’entrée
  * Premiers tests avec Planemo pour le plugin Galaxy

* Environnement et standards :
  
  * Construction d’un conteneur Docker
  * Définition des critères de qualité pour publication
  * Exploration du Tool Shed
  * *Hala, Maxime*

---

## Sprint 3 — 10/02/2026

### Organisation

* Scrum Master : *Côme*
* Suivi des activités de chaque équipe

### Développement

* Développement 1 : complétion de l’architecture du transformer — *Fridolin, Maïrame*
* Développement 2 : mise en commun des fonctions de préparation des données pour l’entraînement du transformer — *Sonhibou*

### Plugin Galaxy

* Traitement des informations regroupées
* Réflexion sur la mise en place d’un fichier XML pour l’intégration du projet dans Galaxy — *Maxime, Hala*

### Tests et documentation

* Réflexion sur la mise en place de tests unitaires
* Début de la documentation technique du projet — *Dylan, Sarah*

---

## Sprint 4 — 11/02/2026

### Organisation

* Scrum Master : *Maxime*

### Développement

* Résolution des problèmes de PATH et de chemins d'import — *Fridolin, Maïrame, Côme*
* Modèle Transformer : architecture terminée — *Maïrame, Fridolin*
* Embedding unifié (`embedding.py`) : terminé — *Côme, Sonhibou*
* Entraînement du premier modèle en cours (loss 48→43, plateau) — *Côme*

### Tests et documentation

* Tests unitaires sur l'embedding en cours — *Dylan*
* Intégration CI/CD en cours — *Dylan*
* Documentation technique en cours (architecture et contexte) — *Sarah*

### Plugin Galaxy

* Implémentation terminée : tests, citations, Conda, ToolShed, visualisation 3D — *Hala*

### Suivi projet

* Ajout des licences : GPL v3 (code), CC-BY-SA 4.0 (docs), CC-BY 4.0 (données), Apache 2.0 (modèle) — *Maxime, Hala*
* Création de `suivi_projet/11_02_26/` avec Kanban et Gantt actualisés (PDF)
* Ajout de `CITATION.cff` pour conformité FAIR
* Enrichissement `.gitignore`, renommage `requirements.txt`, provenance données dans `data/README.md`
* Import des courbes d'apprentissage (loss_curve.png, loss_history.csv) — *Fridolin*

---

## Sprint 5 — 12/02/2026

### Organisation

* Scrum Master : *Hala*

### Développement

* Modèle : tourne bien, fait des petites prédictions, pas encore exploitable — *Maïrame, Côme, Fridolin*
* Augmentation du jeu de données (ajout de 15 nouvelles structures) —  *Maïrame, Côme, Fridolin*

### Plugin Galaxy

* Intégration du modèle dans le plugin Galaxy (test du pipeline même sans prédiction complète) — *Maxime, Sonhibou*
* Création du script `predict.py` : pont entre le module de prédiction et Galaxy — *Sonhibou, Maxime*
  * Le package modèle ne produit pas toutes les sorties attendues par Galaxy
  * Le script doit adapter les sorties : PDB avec B-factor/pLDDT, scores TSV, métriques JSON, visualisation HTML
  * Gestion du parsing FASTA, scores de confiance et mode multimère
* Mode mock intégré dans `predict.py` : génère une hélice alpha idéalisée quand aucun modèle `.keras` n'est disponible, permet de tester le workflow Galaxy complet sans modèle — *Sonhibou, Maxime*


### Tests et CI/CD

*  Problème de pipeline CI/CD : TensorFlow est trop lourd pour la machine GitLab  — *Dylan*
* Tests basiques sur 2-3 fonctions qui n'importent pas TensorFlow — *Dylan*
* Problème non résolu pour l'instant, pas de solution — *Dylan*

---

## Sprint 6 — 16/02/2026

### Organisation

* Scrum Master : *Sonhibou*

### Développement
L'Implémentation du modele et l'Entraînement du modèle sont terminé bien que les metriques ne sont pas très bonnes *Dylan* et *Côme*

### Plugin Galaxy
Le modele est integré dans le plugin Galaxy  *Maxime*
### Tests et CI/CD
Le test et le pipeline d'intégration continue est en vert  *Dylan* et *Côme*
### Documentation technique 
La documentation est en cours *Sarah*

---
## Sprint 7 — 18/02/2026

### Organisation

* Scrum Master : *Maïrame*

### Développement
* L'implémentation du model est terminé, un nouvel entrainement a été effectué , tout est fonctionnel même si pas très optimal . *Côme*  

### Plugin Galaxy
* Intégration terminée : Le modèle est désormais intégré dans le plugin Galaxy  *Maxime*
* À prévoir : Rédaction d'un tutoriel utilisateur pour faciliter la prise en main du plugin *Hala*

### Tests et CI/CD
* Tests unitaires : Les tests pytest sont fonctionnels *Dylan*
* Intégration continue : Pipeline CI mis en place et opérationnel en local validation externe en attente (à tester sur un environnement distant) *Dylan & Maxime*

### Documentation technique 
* Documentation Sphinx mise en place et terminée *Fridolin et Sarah*

### Déploiement 
* Pas encore démarré. À planifier pour le prochain sprint

### Notebook Jupyter & storytelling
* En cours  : Notebook de démonstration avec storytelling expliquant le fonctionnement du modèle *Dylan & Sarah*

### Rapport Final 
* Fichier google doc initié et partagé à tous 

### A faire 
* Document Google Docs créé et partagé avec l'équipe
* Rédaction collaborative en cours

---


## Sprint 8 — 19/02/2026

### Organisation

* Scrum Master : *Sarah*

---

## Notes

* Les statuts *À faire*, *En cours* et *Terminé* sont issus du Kanban projet.
* Ce changelog est destiné à fournir une vue chronologique synthétique de l’avancement du projet, le fichier kanban associé est accessible depuis le drive partagé Uncloud de l'UE FAIR.
