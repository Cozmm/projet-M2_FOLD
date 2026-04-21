# Plugin Galaxy — M2FOLD

Plugin Galaxy pour la prédiction de structure protéique 3D par IA.

## Structure du répertoire

| Fichier / Répertoire                    | Description                                                              |
| --------------------------------------- | ------------------------------------------------------------------------ |
| `m2fold.xml`                            | Wrapper principal Galaxy (3 cas de test, annotations EDAM)               |
| `macros.xml`                            | Macros XML réutilisables (version, profil, dépendances Conda, citations) |
| `.shed.yml`                             | Métadonnées pour publication sur le Galaxy Tool Shed                     |
| `scripts/extract_fasta_from_cif.py`     | Extraction de séquences FASTA depuis des fichiers CIF                    |
| `scripts/predict.py`                    | Wrapper de prédiction Galaxy (mode réel + mode mock)                     |
| `static/visualization.html`             | Visualisation 3D des structures prédites (3Dmol.js)                      |
| `test-data/`                            | Données de test pour validation automatisée (Planemo)                    |
| `docs/GALAXY_INTERFACE.md`              | Contrat d'interface CLI pour l'équipe de développement                   |
| `docs/Recherche_Documentaire_M2FOLD.md` | Recherche documentaire                                                   |

## Statut des composants

| Composant                                                                      | Statut |
| ------------------------------------------------------------------------------ | ------ |
| Wrapper XML (`m2fold.xml`)                                                     | FAIT   |
| Script extraction CIF                                                          | FAIT   |
| Module de prédiction (`scripts/predict.py`)                                    | FAIT   |
| Données de test (4 fichiers)                                                   | FAIT   |
| Tests Planemo (3 cas)                                                          | FAIT   |
| Métadonnées Tool Shed (`.shed.yml`)                                            | FAIT   |
| Dépendances Conda (Python 3.11, TensorFlow 2.17.1, Biopython 1.83, NumPy 1.26) | FAIT   |
| Citations (Biopython)                                                          | FAIT   |
| Visualisation 3D (3Dmol.js)                                                    | FAIT   |

## Utilisation

> **Note :** Ces commandes servent au test local en ligne de commande.
> Dans Galaxy, l'utilisateur lance l'outil via l'interface web.
> Toutes les commandes ci-dessous s'exécutent depuis la **racine du dépôt** (`m2fold/`).

### Mode mock (sans modèle .keras)

Le mode mock s'active automatiquement si aucun fichier `M2FOLD_model.keras` n'est trouvé.
Il génère une hélice alpha idéalisée avec des scores pLDDT synthétiques.

```bash
python galaxy/scripts/predict.py \
    --input galaxy/test-data/test_monomer.fasta \
    --mode monomer \
    --output_pdb /tmp/test.pdb \
    --output_scores /tmp/test.tsv \
    --output_metrics /tmp/test.json \
    --tool_dir galaxy/
```

Sorties produites :
- `/tmp/test.pdb` — Structure PDB (hélice alpha mock)
- `/tmp/test.tsv` — Scores pLDDT par résidu
- `/tmp/test.json` — Métriques de qualité
- `visualization_report.html` — Rapport HTML interactif (dans le répertoire courant)

### Mode réel (avec modèle .keras)

Nécessite TensorFlow et un modèle entraîné.

```bash
python galaxy/scripts/predict.py \
    --input galaxy/test-data/test_monomer.fasta \
    --mode monomer \
    --output_pdb /tmp/test.pdb \
    --output_scores /tmp/test.tsv \
    --output_metrics /tmp/test.json \
    --model_path script/model/M2FOLD_model.keras \
    --tool_dir galaxy/
```

Les sorties sont identiques au mode mock, mais basées sur le modèle réel.

## Prérequis

Le modèle `.keras` n'est pas versionné (fichier lourd). Pour l'obtenir :

```bash
pip install -r requirements.txt
python -m script.model.main
```

Le modèle sera généré dans `script/model/M2FOLD_model.keras`.

## Tests

> Les commandes ci-dessous s'exécutent depuis la **racine du dépôt** (`m2fold/`).

### Tests unitaires (pytest)

Les tests unitaires vérifient le module de prédiction en mode mock
(sans TensorFlow ni GPU).

```bash
python -m pytest script/Tests/test_predict.py -v
```

14 tests couvrent : parsing FASTA, encodage des séquences, prédiction mock,
génération PDB/TSV/JSON, et pipelines end-to-end monomère et multimère.

### Validation Galaxy (Planemo)

```bash
planemo lint galaxy/m2fold.xml
planemo test galaxy/m2fold.xml
```

### Prérequis pour les tests

- **pytest** : `pip install pytest`
- **Planemo** (optionnel) : `pip install planemo`
- Aucun GPU ni modèle `.keras` requis (mode mock automatique)

## Lancer Galaxy en local (mode réel avec le modèle .keras)

> Toutes les commandes s'exécutent depuis la **racine du dépôt** (`m2fold/`).

### Étape 1 — Installer les dépendances

```bash
pip3 install "numpy==1.26.4" tensorflow==2.17.1 biopython planemo
```

### Étape 2 — Vérifier que TensorFlow est disponible

```bash
python3 -c "import tensorflow; print('TF OK:', tensorflow.__version__)"
```

### Étape 3 — Vérifier le mode réel en ligne de commande

```bash
python3 galaxy/scripts/predict.py \
    --input galaxy/test-data/test_monomer.fasta \
    --mode monomer \
    --output_pdb /tmp/test.pdb \
    --output_scores /tmp/test.tsv \
    --output_metrics /tmp/test.json \
    --tool_dir galaxy/
```

La sortie doit contenir `Chargement du modèle:` et `Mode reel: prediction terminee.`
Si vous voyez `Mode mock activé`, TensorFlow n'est pas trouvé.

### Étape 4 — Lancer l'interface Galaxy (Planemo)

```bash
echo '<dependency_resolvers></dependency_resolvers>' > /tmp/no_conda.xml

planemo serve --dependency_resolvers_config_file /tmp/no_conda.xml galaxy/m2fold.xml
```

Ouvrir ensuite **http://127.0.0.1:9090** dans le navigateur.

### Étape 5 — Utiliser l'outil dans Galaxy

1. Sélectionner **M2FOLD** dans la liste des outils
2. Choisir le type d'entrée : **FASTA** ou **CIF**
3. Charger un fichier (ex : `galaxy/test-data/test_monomer.fasta`)
4. Choisir le mode : **Monomère** ou **Multimère**
5. Cliquer **Execute**
6. Vérifier le mode réel : clic sur le job → **View details** → **Tool Standard Output** → chercher `Chargement du modèle:`

### ⚠️ Note importante — chemin Python

Le fichier `m2fold.xml` utilise la commande `python` (générique, portable).
Si votre `python` système ne contient pas TensorFlow, Galaxy basculera en mode mock.

**Solution locale** : remplacer temporairement `python` par le chemin complet
de votre environnement Python dans les lignes de commande de `m2fold.xml` :

```xml
<!-- Remplacer : -->
python '$__tool_directory__/scripts/predict.py'

<!-- Par le chemin de votre Python avec TF, exemple : -->
/home/user/miniconda3/envs/MON_ENV/bin/python3 '$__tool_directory__/scripts/predict.py'
```

> **Ne pas committer ce changement** — il est spécifique à votre machine.
> Pour un déploiement Galaxy de production, utiliser Conda ou Docker.

---

## Documentation

- [Contrat d'interface Galaxy](docs/GALAXY_INTERFACE.md) — Référence technique de l'intégration
- [Recherche Documentaire](docs/Recherche_Documentaire_M2FOLD.md) — Exigences et bonnes pratiques

## Auteurs

- **Maxime Biedrzycki** — wrapper, interface, documentation, module de prédiction Galaxy
- **Hala Jabar** — tests, citations, Conda, ToolShed, visualisation 3D
