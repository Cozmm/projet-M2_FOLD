"""
Constantes utilisées pour le projet

Hyperparamètres centralisés du modèle Transformer.
Tous les fichiers (main.py, transformer.py) utilisent ces valeurs.

PROFILS RECOMMANDÉS:
┌─────────────┬──────────┬────────┬────────┬────────┐
│ Paramètre   │ PETIT    │ MOYEN  │ GRAND  │ ACTUEL │
├─────────────┼──────────┼────────┼────────┼────────┤
│ EMBEDDING   │ 64       │ 128    │ 256    │ 64     │
│ NUM_LAYERS  │ 2        │ 4      │ 6      │ 2      │
│ NUM_HEADS   │ 4        │ 8      │ 16     │ 4      │
│ FF_DIM      │ 128      │ 256    │ 512    │ 128    │
│ DROPOUT     │ 0.3      │ 0.2    │ 0.1    │ 0.3    │
├─────────────┼──────────┼────────┼────────┼────────┤
│ PRED_D1     │ 128      │ 256    │ 512    │ 128    │
│ PRED_D2     │ 64       │ 128    │ 256    │ 64     │
│ PRED_D3     │ None     │ 64     │ 128    │ None   │
│ PRED_DROP   │ 0.3      │ 0.2    │ 0.1    │ 0.3    │
└─────────────┴──────────┴────────┴────────┴────────┘

PETIT (~100K params)  : Pour 10-50 protéines
MOYEN (~500K params)  : Pour 100-500 protéines  
GRAND (~2M+ params)   : Pour 1000+ protéines
"""

# ============================================================================
# ARCHITECTURE DU TRANSFORMER
# ============================================================================

# Dimension des vecteurs d'embedding 
EMBEDDING_DIM = 64  # PETIT: 64 | MOYEN: 128 | GRAND: 256

# Nombre de couches du transformer
NUM_LAYERS = 2  # PETIT: 2 | MOYEN: 4 | GRAND: 6

# Nombre de têtes d'attention 
NUM_HEADS = 4  # PETIT: 4 | MOYEN: 8 | GRAND: 16

# Dimension du feed-forward network
FF_DIM = 128  # PETIT: 128 | MOYEN: 256 | GRAND: 512

# Dropout rate (plus élevé = plus de régularisation)
DROPOUT_RATE = 0.3  # PETIT: 0.3 | MOYEN: 0.2 | GRAND: 0.1

# ============================================================================
# TÊTE DE PRÉDICTION (couches denses finales)
# ============================================================================

# Nombre de neurones dans chaque couche dense de prédiction
PRED_DENSE_1 = 128  # PETIT: 128 | MOYEN: 256 | GRAND: 512
PRED_DENSE_2 = 64   # PETIT: 64  | MOYEN: 128 | GRAND: 256
PRED_DENSE_3 = None # PETIT: None | MOYEN: 64 | GRAND: 128

# Dropout pour les couches de prédiction
PRED_DROPOUT = 0.3  # PETIT: 0.3 | MOYEN: 0.2 | GRAND: 0.1

# ============================================================================
# CONFIGURATION DE L'ENTRAÎNEMENT
# ============================================================================

# Taux d'apprentissage
LEARNING_RATE = 1e-3

# Taille des batchs
BATCH_SIZE = 1

# Nombre d'époques
NUM_EPOCHS = 50

# Patience pour early stopping
EARLY_STOPPING_PATIENCE = 30



