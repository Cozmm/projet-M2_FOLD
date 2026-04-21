=================================
Documentation Technique - M2FOLD
=================================

M2FOLD est un projet de prédiction de protéines structurales basé sur le logiciel AlphaFold ainsi que son homologue OpenFold. 
Ce projet est une alternative locale réalisée par les étudiants en alternance du Master 2 de Bioinformatique de Nantes.

**Objectif principal** : Réaliser un code fonctionnel ainsi que sa documentation et une utilisation optimale dans le cadre de la prédiction structurale via le machine learning et l'encodage.


1. Architecture globale
=======================

1.1 Structure du projet
-----------------------

.. code-block:: text

    m2fold/
    ├── script/
    │   ├── Docs/              # Documentation Sphinx
    │   ├── Tests/             # Tests unitaires
    │   ├── model/             # Modèles et scripts principaux
    │   ├── processed/         # Données prétraitées
    │   └── utils/             # Constantes
    ├── Images/
    ├── data/                  # Fichiers CIF
    ├── galaxy/                # Plugin Galaxy
    │   ├── docs/              # Documentation Galaxy
    │   ├── scripts/
    │   ├── static/            # Template de visualisation
    │   └── test-data/         # Tests pour le plugin
    └── suivi_projet/          # Gantt


2. Référence API
================

2.1 script.model.transformer
----------------------------

Cette section détaille l'architecture Transformer utilisée dans notre projet.

**Principe du Transformer**

Le Transformer utilise des mécanismes d'attention pour modéliser les dépendances entre toutes les positions d'une séquence.

**Attention multi-têtes**

L'attention permet à chaque position de distinguer toutes les autres positions de la séquence.

.. code-block:: python

    from script.model.transformer import MultiHeadAttention
    import tensorflow as tf

    mha = MultiHeadAttention(embedding_dim=128, num_heads=8)
    x = tf.random.normal((2, 10, 128))
    output = mha(x, x, x)

**Couche de l'encodeur**

Chaque couche contient :

1. Self-Attention avec connexion résiduelle
2. Layer Normalization
3. Feed-Forward Network avec ReLU
4. Layer Normalization

.. code-block:: python

    from script.model.transformer import TransformerEncoderLayer

    layer = TransformerEncoderLayer(
        embedding_dim=200,
        num_heads=8,
        ff_dim=512,
        dropout_rate=0.1
    )

**Encodeur complet**

L'encodeur empile 8 couches (configurable, max 16) :

.. code-block:: python

    from script.model.transformer import TransformerEncoder

    encoder = TransformerEncoder(
        num_layers=8,
        embedding_dim=128,
        num_heads=8
    )

**Classes disponibles :**

- ``ProteinTransformer`` : Modèle complet
- ``ProteinEmbedding`` : Embedding enrichi avec features biochimiques
- ``TransformerEncoder`` : Encodeur Transformer
- ``TransformerEncoderLayer`` : Couche d'encodeur
- ``MultiHeadAttention`` : Attention multi-têtes
- ``PositionalEncoding`` : Encodage positionnel sinusoïdal


2.2 script.model.embedding
--------------------------

Ce module gère le prétraitement des données : extraction des séquences et des coordonnées.

**Extraction FASTA depuis CIF**

Extrait les séquences protéiques depuis les fichiers CIF :

.. code-block:: python

    from script.model.embedding import extract_fasta_from_cif_directory

    # Extraire toutes les séquences du dossier data/
    n_sequences = extract_fasta_from_cif_directory(
        cif_dir="data/",
        output_fasta="all_sequences.fasta"
    )
    print(f"{n_sequences} séquences extraites")

**Encodage des séquences**

Convertit une séquence d'acides aminés en vecteur d'entiers :

.. code-block:: python

    from script.model.embedding import encode_sequence

    sequence = "ACDEFGHIKLMNPQRSTVWY"
    encoded = encode_sequence(sequence, max_len=500)
    # encoded = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 0, 0, ...]

**Encodage batch depuis FASTA**

Encode toutes les séquences d'un fichier FASTA et sauvegarde en CSV :

.. code-block:: python

    from script.model.embedding import encode_sequences_from_fasta

    df = encode_sequences_from_fasta(
        fasta_file="all_sequences.fasta",
        output_csv="protein_vectors.csv",
        max_len=500
    )

**Extraction des coordonnées backbone**

Extrait les coordonnées 3D des atomes N, CA, C depuis un fichier CIF :

.. code-block:: python

    from script.model.embedding import extract_first_chain_backbone

    chain_id, coords = extract_first_chain_backbone("data/1ABC.cif", center=True)
    # coords.shape = (L, 3, 3) où L = nombre de résidus

**Pipeline complet**

Traite tous les fichiers CIF et génère un dataset :

.. code-block:: python

    from script.model.embedding import process_all_cif_files

    process_all_cif_files(
        input_dir="data/",
        output_dir="processed/"
    )
    # Génère : processed/dataset_backbone_Lmax.npz

**Fonctions disponibles :**

- ``extract_fasta_from_cif_directory()`` : CIF → FASTA
- ``encode_sequence()`` : Séquence → entiers
- ``encode_sequences_from_fasta()`` : FASTA → CSV
- ``extract_first_chain_backbone()`` : CIF → coordonnées
- ``pad_backbone()`` : Padding des coordonnées
- ``process_all_cif_files()`` : Pipeline complet


2.3 script.model.prediction
---------------------------

Ce module permet de charger un modèle entraîné et de prédire des structures 3D.

**Charger un modèle**

.. code-block:: python

    from script.model.prediction import load_model

    model = load_model("script/model/M2FOLD_model.keras")

**Prédire une structure**

.. code-block:: python

    from script.model.prediction import load_model, predict_structure

    model = load_model("script/model/M2FOLD_model.keras")
    coords = predict_structure(model, "NLYIQWLKDGGPSSGRPPPS")
    # coords.shape = (20, 3, 3) pour 20 résidus

**Sauvegarder en PDB**

.. code-block:: python

    from script.model.prediction import save_prediction

    save_prediction(
        coords=coords,
        sequence="NLYIQWLKDGGPSSGRPPPS",
        output_path="prediction.pdb",
        format="pdb"
    )

**Utilisation en ligne de commande**

.. code-block:: bash

    python -m script.model.prediction \
        --sequence "NLYIQWLKDGGPSSGRPPPS" \
        --output prediction.pdb \
        --format pdb

**Fonctions disponibles :**

- ``load_model()`` : Charger un modèle entraîné
- ``predict_structure()`` : Prédire les coordonnées 3D
- ``save_prediction()`` : Export en PDB ou NPZ


2.4 script.model.main
---------------------

Ce module contient le pipeline d'entraînement du modèle.

**Lancer l'entraînement**

.. code-block:: bash

    python -m script.model.main

**Processus d'entraînement**

1. Chargement des séquences encodées (``protein_vectors.csv``)
2. Chargement des coordonnées backbone (``dataset_backbone_Lmax.npz``)
3. Construction du modèle ``ProteinTransformer``
4. Entraînement avec early stopping
5. Sauvegarde du meilleur modèle

**Fonctions disponibles :**

- ``load_encoded_sequences()`` : Charger les séquences depuis CSV
- ``load_backbone()`` : Charger les coordonnées depuis NPZ
- ``main()`` : Pipeline complet d'entraînement


2.5 script.utils.constants
--------------------------

Ce module centralise tous les hyperparamètres du modèle.

**Hyperparamètres de l'architecture**

.. code-block:: python

    from script.utils.constants import (
        EMBEDDING_DIM,  # 128 - Dimension des embeddings
        NUM_LAYERS,     # 4   - Nombre de couches Transformer
        NUM_HEADS,      # 4   - Nombre de têtes d'attention
        FF_DIM,         # 256 - Dimension du feed-forward
        DROPOUT_RATE,   # 0.2 - Taux de dropout
    )

**Hyperparamètres d'entraînement**

.. code-block:: python

    from script.utils.constants import (
        LEARNING_RATE,            # 1e-3 - Taux d'apprentissage
        BATCH_SIZE,               # 1    - Taille des batchs
        NUM_EPOCHS,               # 50   - Nombre d'époques max
        EARLY_STOPPING_PATIENCE,  # 30   - Patience early stopping
    )

**Tableau récapitulatif**

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Constante
     - Valeur
     - Description
   * - ``EMBEDDING_DIM``
     - 64
     - Dimension des embeddings
   * - ``NUM_LAYERS``
     - 2
     - Couches Transformer
   * - ``NUM_HEADS``
     - 4
     - Têtes d'attention
   * - ``FF_DIM``
     - 128
     - Dimension feed-forward
   * - ``DROPOUT_RATE``
     - 0.3
     - Taux de dropout
   * - ``LEARNING_RATE``
     - 1e-3
     - Taux d'apprentissage
   * - ``BATCH_SIZE``
     - 1
     - Taille des batchs
   * - ``NUM_EPOCHS``
     - 50
     - Nombre d'époques

**Profils de configuration**

.. code-block:: text

    ┌─────────────┬──────────┬────────┬────────┐
    │ Paramètre   │ PETIT    │ MOYEN  │ GRAND  │
    ├─────────────┼──────────┼────────┼────────┤
    │ EMBEDDING   │ 64       │ 128    │ 256    │
    │ NUM_LAYERS  │ 2        │ 4      │ 6      │
    │ NUM_HEADS   │ 4        │ 8      │ 16     │
    │ FF_DIM      │ 128      │ 256    │ 512    │
    │ DROPOUT     │ 0.3      │ 0.2    │ 0.1    │
    └─────────────┴──────────┴────────┴────────┘

    PETIT (~100K params)  : Pour 10-50 protéines
    MOYEN (~500K params)  : Pour 100-500 protéines
    GRAND (~2M+ params)   : Pour 1000+ protéines


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`