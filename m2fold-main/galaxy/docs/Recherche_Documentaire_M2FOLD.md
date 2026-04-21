---
title: "Recherche Documentaire : Développement d'un Plugin Galaxy pour M2FOLD"
authors:
  - name: Maxime Biedrzycki
    affiliation: M2 Bioinformatique - Nantes Université
  - name: Hala Jabar
    affiliation: M2 Bioinformatique - Nantes Université
date: 2026-02-10
version: "1.2.0"
status: final
lang: fr
keywords:
  - Galaxy
  - plugin
  - M2FOLD
  - prédiction de structure protéique
  - bioinformatique
  - AlphaFold
abstract: >
  Cette recherche documentaire identifie les exigences et bonnes pratiques
  pour le développement d'un outil (plugin) Galaxy destiné au projet IA M2FOLD,
  en s'inspirant du wrapper AlphaFold2 disponible sur usegalaxy.org.
license: CC-BY-4.0
repository: https://gitlab.univ-nantes.fr/m2bi-alt/m2fold
---

# Recherche Documentaire : Développement d'un Plugin Galaxy pour M2FOLD

## Introduction

Cette recherche documentaire vise à identifier les exigences et bonnes pratiques pour le développement d'un outil (plugin) Galaxy destiné au projet IA M2FOLD. L'objectif est de répliquer le modèle de l'outil AlphaFold2 disponible sur usegalaxy.org pour permettre la prédiction de structures protéiques 3D.

**Référence principale** : Wrapper AlphaFold2 v2.3.2+galaxy0 (Galaxy Australia)

---

## 1. Qu'est-ce qu'un Plugin Galaxy ?

### 1.1 Terminologie

Dans l'écosystème Galaxy, un "plugin" est officiellement appelé **tool** (outil). Il s'agit d'un fichier de configuration XML (wrapper) qui :

- Définit l'interface utilisateur (formulaires, paramètres)
- Encapsule un programme externe (script Python, logiciel bioinformatique)
- Spécifie les formats d'entrée et de sortie
- Permet l'exécution reproductible sur l'infrastructure Galaxy

### 1.2 Composants d'un Outil Galaxy

| Fichier         | Rôle                                                    |
| --------------- | ------------------------------------------------------- |
| `tool.xml`      | Wrapper principal définissant l'interface et la logique |
| `scripts/*.py`  | Scripts auxiliaires (validation, génération de sorties) |
| `static/*.html` | Interface de visualisation des résultats                |
| `.shed.yml`     | Métadonnées pour publication sur le Tool Shed           |
| `test-data/`    | Fichiers de test pour validation automatisée            |

### 1.3 Éléments XML Obligatoires

Un wrapper Galaxy doit contenir les éléments suivants :

- **Identifiant** (`id`) : nom technique unique en minuscules
- **Nom** (`name`) : titre affiché à l'utilisateur
- **Version** : format `X.Y.Z+galaxyN` (version outil + version wrapper)
- **Profil** (`profile`) : version Galaxy minimale requise
- **Dépendances** (`requirements`) : logiciels requis via Conda ou Docker
- **Commande** (`command`) : instructions d'exécution
- **Entrées** (`inputs`) : paramètres et fichiers acceptés
- **Sorties** (`outputs`) : fichiers générés
- **Tests** (`tests`) : cas de validation automatisés
- **Documentation** (`help`) : aide utilisateur
- **Citations** (`citations`) : références bibliographiques

---

## 2. Entrées Possibles pour M2FOLD

### 2.1 Entrée Principale : Séquence FASTA

**L'utilisation de séquences FASTA en entrée constitue le cas d'usage standard**, identique à AlphaFold2. L'outil peut accepter :

- Un fichier FASTA depuis l'historique Galaxy de l'utilisateur
- Une séquence collée directement dans un champ texte

### 2.2 Autres Types d'Entrées à Prévoir

| Type d'entrée              | Format            | Caractère   | Usage                                      |
| -------------------------- | ----------------- | ----------- | ------------------------------------------ |
| **Structure existante**    | CIF/mmCIF         | Obligatoire | Entrée principale, extraction auto FASTA   |
| **Séquence protéique**     | FASTA             | Optionnel   | Alternative si pas de structure CIF        |
| **Mode de prédiction**     | Sélection         | Obligatoire | Monomère vs Multimère                      |
| **Base de données**        | Sélection         | Optionnel   | Réduite (rapide) vs Complète (précise)     |
| **Date limite templates**  | Date (yyyy-mm-dd) | Optionnel   | Pour reproductibilité scientifique         |
| **MSA personnalisé**       | A3M/Stockholm     | Optionnel   | Alignements pré-calculés par l'utilisateur |
| **Templates de structure** | PDB/mmCIF         | Optionnel   | Structures de référence connues            |

**Note** : Le fichier CIF/mmCIF constitue l'entrée principale de M2FOLD. La séquence FASTA est automatiquement extraite de la structure et utilisée pour la prédiction. Un fichier FASTA peut être fourni en alternative si aucune structure n'est disponible.

### 2.3 Validation des Entrées

AlphaFold2 inclut un script de validation (`validate_fasta.py`) qui vérifie :

- La validité du format FASTA
- Les caractères autorisés (acides aminés standards)
- La longueur de la séquence (limites min/max)
- La cohérence avec le mode choisi (monomère/multimère)

**Recommandation** : Implémenter une validation similaire pour M2FOLD.

---

## 3. Sorties Attendues

### 3.1 Types de Sorties

| Sortie                  | Format  | Description                               | Caractère   |
| ----------------------- | ------- | ----------------------------------------- | ----------- |
| **Structures prédites** | `.pdb`  | 5 modèles classés par score de confiance  | Obligatoire |
| **Visualisation 3D**    | `.html` | Page interactive avec viewer moléculaire  | Obligatoire |
| **Scores pLDDT**        | `.tsv`  | Confiance locale par résidu (0-100)       | Optionnel   |
| **Matrice PAE**         | `.csv`  | Erreur d'alignement prédite entre résidus | Optionnel   |
| **Graphiques**          | `.png`  | Visualisation des scores de confiance     | Optionnel   |
| **Métriques**           | `.json` | Données techniques détaillées             | Optionnel   |

### 3.2 Scores de Confiance

Les outils de prédiction de structure génèrent des métriques de qualité :

| Score     | Signification                   | Interprétation                                         |
| --------- | ------------------------------- | ------------------------------------------------------ |
| **pLDDT** | Confiance locale par résidu     | > 90 : très fiable / 70-90 : fiable / < 50 : incertain |
| **PAE**   | Erreur d'alignement prédite     | Valeurs basses = haute confiance inter-résidus         |
| **pTM**   | Score de confiance globale      | 0-1 (plus élevé = meilleur)                            |
| **ipTM**  | Confiance interface (multimère) | 0-1 (spécifique aux complexes)                         |

---

## 4. Implémentation Concrète

### 4.1 Outils de Développement

| Outil              | Fonction                                                                |
| ------------------ | ----------------------------------------------------------------------- |
| **Planemo**        | Framework officiel pour développer, tester et publier des outils Galaxy |
| **Galaxy local**   | Instance de test pour valider l'interface utilisateur                   |
| **Docker**         | Conteneurisation recommandée pour les outils nécessitant GPU            |
| **Conda/Bioconda** | Gestion des dépendances logicielles                                     |

### 4.2 Workflow de Développement

Le développement d'un outil Galaxy suit un workflow structuré avec Planemo :

1. **Initialisation** : Création de la structure de base du projet
2. **Développement** : Édition du wrapper XML et des scripts auxiliaires
3. **Validation** : Vérification syntaxique et respect des bonnes pratiques
4. **Tests** : Exécution des tests fonctionnels automatisés
5. **Test interface** : Validation de l'expérience utilisateur sur Galaxy local
6. **Publication Test** : Soumission au Test Tool Shed pour validation
7. **Publication finale** : Soumission au Tool Shed principal

### 4.3 Structure de Fichiers Recommandée

```
galaxy/
├── m2fold.xml                 # Wrapper principal
├── macros.xml                 # Macros réutilisables
├── .shed.yml                  # Configuration Tool Shed
├── scripts/
│   └── extract_fasta_from_cif.py  # Extraction FASTA depuis CIF
├── static/
│   └── visualization.html     # Template de visualisation 3D
├── test-data/
│   ├── test_monomer.fasta     # Séquence monomère de test
│   ├── test_multimer.fasta    # Séquence multimère de test
│   ├── test_structure.cif     # Structure CIF de test
│   └── expected_output.pdb    # Sortie PDB attendue
├── docs/
│   ├── GALAXY_INTERFACE.md    # Contrat d'interface CLI
│   └── Recherche_Documentaire_M2FOLD.md  # Ce document
└── README.md                  # Point d'entrée du plugin
```

### 4.4 Choix Techniques pour M2FOLD

| Aspect                  | Recommandation              | Justification                   |
| ----------------------- | --------------------------- | ------------------------------- |
| **Conteneurisation**    | Docker                      | Requis pour GPU (deep learning) |
| **Gestion dépendances** | Image Docker pré-configurée | Simplifie le déploiement        |
| **Format entrée**       | FASTA standard              | Interopérabilité maximale       |
| **Formats sortie**      | PDB + HTML + JSON           | Standards de la communauté      |

---

## 5. Bonnes Pratiques et Standards

### 5.1 Standards IUC (Intergalactic Utilities Commission)

L'IUC définit les standards de qualité pour les outils Galaxy :

- Versionnement sémantique obligatoire (`X.Y.Z+galaxyN`)
- Au moins un test fonctionnel par outil
- Documentation utilisateur complète (section `<help>`)
- Citations des publications associées (DOI)
- Annotation avec les ontologies EDAM

### 5.2 Principes FAIR

| Principe          | Application pour M2FOLD                                 |
| ----------------- | ------------------------------------------------------- |
| **Findable**      | Publication sur le Tool Shed avec métadonnées complètes |
| **Accessible**    | Interface web Galaxy accessible sans installation       |
| **Interoperable** | Formats standards (FASTA, PDB, JSON)                    |
| **Reusable**      | Versionnement strict, conteneur Docker reproductible    |

### 5.3 Documentation Requise

La documentation doit inclure :

- Description de l'outil et de son utilité scientifique
- Liste des entrées acceptées avec leurs formats
- Description des sorties générées
- Exemples d'utilisation
- Limites connues et avertissements
- Références bibliographiques

---

## 6. Ressources et Références

### Documentation Officielle

- Galaxy Tool XML Schema : https://docs.galaxyproject.org/en/latest/dev/schema.html
- Planemo Documentation : https://planemo.readthedocs.io/en/latest/
- Galaxy IUC Best Practices : https://galaxy-iuc-standards.readthedocs.io/
- Galaxy Training Network : https://training.galaxyproject.org/

### Exemples de Référence

- AlphaFold2 sur Galaxy : https://usegalaxy.org (rechercher "AlphaFold")
- Dépôt AlphaFold2 Tool Shed : https://toolshed.g2.bx.psu.edu/repos/galaxy-australia/alphafold2
- Galaxy Australia Tools : https://github.com/usegalaxy-au/tools-au

### Communauté

- Galaxy Community Hub : https://galaxyproject.org/
- Forum d'aide Galaxy : https://help.galaxyproject.org/
- Formation AlphaFold EBI : https://www.ebi.ac.uk/training/online/courses/alphafold/

---

## 7. Synthèse des Points Clés

| Aspect                            | Description                                                                                                                                                           |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Création d'un plugin Galaxy**   | Développement d'un wrapper XML définissant l'interface et la commande, utilisation de Planemo pour le développement et les tests, publication sur le Galaxy Tool Shed |
| **Format d'entrée principal**     | Le format FASTA constitue le cas d'usage standard pour les séquences protéiques, identique à AlphaFold2                                                               |
| **Entrées complémentaires**       | Mode monomère/multimère, sélection de base de données, date limite pour templates, MSA personnalisés                                                                  |
| **Formats de sortie**             | PDB (structures), HTML (visualisation), TSV/CSV (scores), JSON (métriques), PNG (graphiques)                                                                          |
| **Méthodologie d'implémentation** | Workflow Planemo, conteneurisation Docker pour GPU, tests automatisés, respect des standards IUC et principes FAIR                                                    |

---

