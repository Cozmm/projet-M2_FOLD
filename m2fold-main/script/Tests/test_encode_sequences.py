import random
import numpy as np
import pytest
import sys
from pathlib import Path
from unittest.mock import MagicMock

# Ajoute le chemin parent pour les imports
sys.path.append(str(Path(__file__).parent.parent))

# Mock tensorflow et TOUS ses sous-modules avant tout import du package model
tf_mock = MagicMock()
sys.modules['tensorflow'] = tf_mock
sys.modules['tensorflow.keras'] = MagicMock()
sys.modules['tensorflow.keras.layers'] = MagicMock()
sys.modules['tensorflow.keras.models'] = MagicMock()
sys.modules['tensorflow.keras.optimizers'] = MagicMock()
sys.modules['tensorflow.keras.callbacks'] = MagicMock()

# Maintenant on peut importer depuis model.embedding sans dépendre de tensorflow
from model.embedding import encode_sequence, MAX_LEN 

#### TESTS ####
def test_encode_sequence_basic():
    """Teste l'encodage d'une séquence simple (ex: 'AR' → [1, 15] suivi de padding)."""
    result = encode_sequence("AR")
    assert len(result) == MAX_LEN  # Vérifie la longueur totale
    assert result[0] == 1  # Vérifie la première valeur
    assert result[1] == 15  # Vérifie la deuxième valeur
    assert (np.asarray(result[2:]) == 0).all()

def test_encode_sequence_empty():
    """Teste l'encodage d'une séquence vide (doit retourner un tableau de zéros de longueur MAX_LEN)."""
    result = encode_sequence("")
    assert len(result) == MAX_LEN
    assert (np.asarray(result) == np.zeros(MAX_LEN, dtype=np.int32)).all()

def test_encode_sequence_unknown():
    """Teste l'encodage avec un acide aminé inconnu."""
    result = encode_sequence("Z")
    assert result[0] == 21  # Vérifie que 'Z' est encodé comme 'X' (valeur 21)


def test_encode_sequence_padding():
    """Teste l'encodage d'une séquence plus courte que max_len (doit ajouter du padding)."""
    result = encode_sequence("AC", max_len=5)
    expected = np.array([1, 2, 0, 0, 0], dtype=np.int32)
    assert (np.asarray(result) == expected).all()

def test_encode_sequence_truncation():
    """Teste l'encodage d'une séquence plus longue que max_len (doit être tronquée)."""
    seq = "ACDEFGHIKLMNPQRSTVWY" * 10  # 200 AA
    random.seed(42)  # Fixe la graine pour un découpage reproductible
    result = encode_sequence(seq, max_len=50)
    assert len(result) == 50
    assert (np.asarray(result) != 0).any()
