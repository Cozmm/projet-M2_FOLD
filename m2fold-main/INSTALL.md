# Guide d'installation M2FOLD

Ce document décrit les étapes pour installer M2FOLD, un prédicteur de structures protéiques basé sur OpenFold.

## Table des matières

1. [Prérequis](#prérequis)
2. [Installation](#installation)
3. [Vérification de l'installation](#vérification-de-linstallation)
4. [Configuration avancée](#configuration-avancée)
5. [Résolution de problèmes](#résolution-de-problèmes)
6. [Lancement des prédictions](#lancement-des-prédictions)
7. [Réentraînement du modèle](#réentraînement-du-modèle)

## Prérequis

### Configuration système minimale pour l'entrainement du modèle

- **Système d'exploitation** : Linux (Ubuntu 20.04+, Debian 10+) / macOS 10.15+ / Windows 10+ avec WSL2
- **RAM** : 8 GB minimum (16 GB recommandé)
- **Espace disque** : 5 GB minimum
- **GPU** : Recommandé pour des prédictions rapides (compatible CUDA)

### Logiciels requis

- **Python** : Version 3.8 ou supérieure
- **pip** : Gestionnaire de paquets Python
- **Git** : Pour cloner le dépôt

Pour vérifier vos versions :

```bash
python --version    # ou python3 --version
pip --version       # ou pip3 --version
git --version
```

## Installation

### 1. Cloner le dépôt

```bash
git clone https://gitlab.univ-nantes.fr/m2bi-alt/m2fold.git
cd m2fold
```

Si vous avez déjà téléchargé le projet, naviguez simplement dans le répertoire :

```bash
cd /chemin/vers/m2fold
```

### 2. Créer un environnement virtuel (recommandé)

Il est fortement recommandé d'utiliser un environnement virtuel pour isoler les dépendances :

#### Avec venv (intégré à Python)

```bash
python -m venv m2fold_env
source m2fold_env/bin/activate  # Sur Linux/macOS
# ou
m2fold_env\Scripts\activate     # Sur Windows
```

### 3. Installer les dépendances

Une fois l'environnement virtuel activé, installez les packages requis :

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Les dépendances principales sont :
- `biocentral-api` : API pour l'accès aux données biologiques
- `biopython` : Outils de bioinformatique
- `tensorflow==2.17.1` : Framework d'apprentissage profond
- `numpy>=1.26` : Calcul numérique
- `pandas>=2.0` : Manipulation de données

### 4. Installation avec GPU (optionnel mais recommandé)

Si vous disposez d'un GPU NVIDIA puissant, installez les dépendances CUDA :

```bash
# Vérifier la disponibilité du GPU
nvidia-smi

# TensorFlow 2.17.1 supporte CUDA 12.x
# Assurez-vous que les drivers NVIDIA sont installés
```

Pour plus d'informations sur l'installation de TensorFlow avec GPU, consultez : 
https://www.tensorflow.org/install/gpu

### 5. Installation de Jupyter (pour les tutoriels)

Pour exécuter le notebook `M2FOLD-Manuel_&_Méthodologie.ipynb` :

Vous pouvez le consulter sur GitLab directement : [M2FOLD-Manuel_&_Méthodologie.ipynb](M2FOLD-Manuel_&_Méthodologie.ipynb)

Sinon :

```bash
pip install jupyter notebook
# ou
pip install jupyterlab
```

### 6. Rendre le script m2fold exécutable

```bash
chmod +x m2fold
```

## Vérification de l'installation

Testez que les imports fonctionnent correctement :

```bash
python -c "import tensorflow as tf; import Bio; import pandas; import numpy; print('Installation réussie!')"
```

Vérifiez la détection du GPU (si disponible) :

```bash
python -c "import tensorflow as tf; print('GPUs:', len(tf.config.list_physical_devices('GPU')))"
```

## Configuration avancée

### Plugin Galaxy

Pour utiliser M2FOLD via l'interface Galaxy, consultez la documentation dans le dossier `galaxy/`.

### Modèles pré-entraînés

Les modèles pré-entraînés sont disponibles dans `script/model/`.

## Résolution de problèmes

### Conflit de dépendances

Si vous rencontrez des conflits entre packages :

```bash
# Réinitialisez l'environnement
deactivate
rm -rf m2fold_env
python -m venv m2fold_env
source m2fold_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Erreur GPU/CUDA

Vérifiez vos drivers : `nvidia-smi`  
Consultez la documentation TensorFlow : https://www.tensorflow.org/install/gpu

### Manque de mémoire

Réduisez la taille du batch dans les paramètres ou traitez les séquences par lots plus petits.

## Lancement des prédictions

M2FOLD dispose d'un script bash simple pour lancer les prédictions :

```bash
./m2fold prediction -s "ACDEFGHIKLMNPQRSTVWY" -o resultat.pdb -f pdb
```

**Paramètres :**
- `-s` : Séquence protéique (ex: "ACDEFGHIKLMNPQRSTVWY")
- `-o` : Nom du fichier de sortie (sans extension)
- `-f` : Format de sortie (`pdb` ou `npz`)

Plus d'exemples sur [M2FOLD-Manuel_&_Méthodologie.ipynb](M2FOLD-Manuel_&_Méthodologie.ipynb)

## Réentraînement du modèle

Pour réentraîner le modèle avec vos propres données :

### 1. Préparer les données

Placez vos données dans le dossier `data/` et 'script/processed' :
- `protein_vectors.csv` : Séquences encodées
- `dataset_backbone_Lmax.npz` : Structures 3D du backbone

### 2. Configurer les paramètres

Modifiez les hyperparamètres dans `script/utils/constants.py` :
- `EMBEDDING_DIM` : Dimension des embeddings
- `NUM_LAYERS` : Nombre de couches Transformer
- `NUM_HEADS` : Nombre de têtes d'attention
- `LEARNING_RATE` : Taux d'apprentissage
- `BATCH_SIZE` : Taille des batchs
- `NUM_EPOCHS` : Nombre d'époques

### 3. Lancer l'entraînement

**Avec le script bash :**

```bash
./m2fold entrainement
```

**Ou directement en Python :**

```bash
python -m script.model.main
```

Le modèle sera sauvegardé dans `script/model/M2FOLD_model.keras`.

### 4. Utiliser le GPU (recommandé)

Pour activer l'entraînement sur GPU, commentez cette ligne dans `script/model/main.py` :

```python
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
```

---

**Licence :** GPL v3 (code), CC BY-SA 4.0 (documentation)  
**Documentation complète :** [README.md](README.md) | [M2FOLD-Manuel_&_Méthodologie.ipynb](M2FOLD-Manuel_&_Méthodologie.ipynb)