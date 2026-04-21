"""
main.py

Pipeline complet pour entraîner un modèle Transformer
pour prédire les vecteurs du backbone à partir des embeddings initiaux.

Données :
- X : embeddings initiaux des protéines (protein_vector.csv)
- Y : embeddings du backbone (dataset_backbone_Lmax.npz)

Le modèle :
- TransformerEncoder (transformer.py)
- Couche finale Dense pour prédire le backbone
"""

import numpy as np
import pandas as pd
import os
import tensorflow as tf
from pathlib import Path

# Configuration CPU/GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Désactive GPU, force CPU (commenter pour utiliser GPU)
num_threads = len(os.sched_getaffinity(0))  # Détecte les CPU disponibles
tf.config.threading.set_intra_op_parallelism_threads(num_threads)
tf.config.threading.set_inter_op_parallelism_threads(num_threads)

from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from .transformer import ProteinTransformer
from script.utils.constants import (
    EMBEDDING_DIM, NUM_LAYERS, NUM_HEADS, FF_DIM, DROPOUT_RATE,
    LEARNING_RATE, BATCH_SIZE, NUM_EPOCHS, EARLY_STOPPING_PATIENCE
)

# Chemins absolus basés sur l'emplacement de ce fichier
SCRIPT_DIR = Path(__file__).parent.parent.resolve()  # /home/comzy/M2BI/S2/FAIR/m2fold/script
PROJECT_DIR = SCRIPT_DIR.parent  # /home/comzy/M2BI/S2/FAIR/m2fold
DATA_DIR = PROJECT_DIR / "data"
PROCESSED_DIR = SCRIPT_DIR / "processed"

def load_encoded_sequences(csv_path: str) -> np.ndarray:
    """Charge les séquences encodées en entiers depuis CSV.
    
    Returns:
        np.ndarray: Array (n_proteins, seq_len) d'entiers (0-21)
    """
    df = pd.read_csv(csv_path)
    sequences = df.iloc[:, 1:].values.astype(np.int32)  # Skip protein_id column
    print(f"Séquences encodées chargées: {sequences.shape}")
    return sequences

def load_backbone(npz_path: str) -> tuple:
    """Charge les vecteurs du backbone depuis un fichier .npz
    
    Returns:
        tuple: (coords, Lmax)
    """
    data = np.load(npz_path, allow_pickle=True)
    print("Clés dans le npz :", data.files)
    coords = data["coords"]  # (n_proteins, Lmax, 3, 3)
    Lmax = int(data["Lmax"][0])
    return coords, Lmax

def main():
    # 1. Charger les séquences encodées (entiers)
    X = load_encoded_sequences(str(DATA_DIR / "protein_vectors.csv"))
    print("Séquences encodées :", X.shape)
    
    # 2. Charger les coordonnées du backbone
    Y, Lmax = load_backbone(str(PROCESSED_DIR / "dataset_backbone_Lmax.npz"))
    print("Backbone :", Y.shape)
    print("Lmax :", Lmax)
    
    # 3. Adapter X à la longueur Lmax (padding/troncature)
    n_proteins = X.shape[0]
    X_padded = np.zeros((n_proteins, Lmax), dtype=np.int32)
    
    for i in range(n_proteins):
        seq_len_original = min(X.shape[1], Lmax)
        X_padded[i, :seq_len_original] = X[i, :seq_len_original]
    
    print("Séquences alignées :", X_padded.shape)
    
    # 4. Construire le modèle modulaire (paramètres centralisés dans constants.py)
    model = ProteinTransformer(
        seq_len=Lmax,
        vocab_size=22,
        embedding_dim=EMBEDDING_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout_rate=DROPOUT_RATE
    )
    
    # Compiler le modèle
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="mse",
        metrics=["mae"]
    )
    
    # Construire le modèle avec un forward pass dummy
    # Nécessaire pour instancier toutes les couches imbriquées
    dummy_input = tf.zeros((1, Lmax), dtype=tf.int32)
    _ = model(dummy_input, training=False)
    
    model.summary()
    
    # 5. Callbacks pour améliorer l'entraînement
    model_dir = Path(__file__).parent
    callbacks = [
        ModelCheckpoint(
            filepath=str(model_dir / "M2FOLD_model.keras"),
            save_best_only=True,
            monitor="val_loss",  # Surveille la loss de validation
            mode='min',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",  # Surveille la validation
            factor=0.5,
            patience=10,
            min_lr=1e-6,
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",  # Surveille la validation
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=0.001,  # Ne stoppe que si amélioration < 0.001
            restore_best_weights=True,
            verbose=1
        )
    ]
    
    # 6. Entraîner le modèle avec validation split
    history = model.fit(
        X_padded, Y,
        epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,  # 2 protéines pour validation
        callbacks=callbacks,
        verbose=1
    )

    print(f"\nEntraînement terminé !")
    print(f"Meilleur modèle sauvegardé : {model_dir / 'M2FOLD_model.keras'}")
    print(f"Pour charger : model = keras.models.load_model('M2FOLD_model.keras')")

    # Vérification simple : comparer prédictions et vraies valeurs
    print("\nVérification du modèle sur 2 exemples :")
    sample_idx = np.random.choice(len(X_padded), 2, replace=False)
    X_sample = X_padded[sample_idx]
    Y_true = Y[sample_idx]
    Y_pred = model.predict(X_sample)
    for i in range(2):
        print(f"\nExemple {i+1}:")
        print("Vraies valeurs (Y_true):\n", Y_true[i])
        print("Prédictions (Y_pred):\n", Y_pred[i])

if __name__ == "__main__":
    main()

