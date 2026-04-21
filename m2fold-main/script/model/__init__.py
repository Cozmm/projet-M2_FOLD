"""
Module de modèles pour m2fold

Ce module expose les composants du modèle de prédiction de structure.
Organisation :
- embedding.py : Preprocessing (encodage séquences + extraction coordonnées)
- transformer.py : Architecture complète du modèle
- main.py : Script d'entraînement
"""

from .transformer import (
    PositionalEncoding,
    MultiHeadAttention,
    TransformerEncoderLayer,
    TransformerEncoder,
    ProteinEmbedding,
    ProteinTransformer,
)

__all__ = [
    "PositionalEncoding",
    "MultiHeadAttention",
    "TransformerEncoderLayer",
    "TransformerEncoder",
    "ProteinEmbedding",
    "ProteinTransformer",
]
