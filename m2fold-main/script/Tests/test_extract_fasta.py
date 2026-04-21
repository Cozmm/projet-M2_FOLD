"""
Tests unitaires pour les fonctions d'extraction et d'encodage de sequences.

Teste les fonctions disponibles dans script.model.embedding :
  - encode_sequence : encodage AA -> entiers avec padding/troncature

Les tests ne dependent d'aucun fichier CIF externe (fixtures inexistantes supprimees).
"""

import sys
import os

# Import direct de embedding.py pour eviter que __init__.py ne charge TensorFlow
_model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'model'))
if _model_dir not in sys.path:
    sys.path.insert(0, _model_dir)

import embedding as _emb
encode_sequence = _emb.encode_sequence
AA_TO_INT = _emb.AA_TO_INT
MAX_LEN = _emb.MAX_LEN


# ---------------------------------------------------------------------------
# Tests encode_sequence
# ---------------------------------------------------------------------------

def test_encode_sequence_basic():
    """Sequence simple : chaque AA mappe au bon entier."""
    result = encode_sequence("ACD", max_len=5)
    assert result[0] == AA_TO_INT['A']
    assert result[1] == AA_TO_INT['C']
    assert result[2] == AA_TO_INT['D']


def test_encode_sequence_padding():
    """Les positions apres la sequence sont remplies de zeros (padding)."""
    result = encode_sequence("AG", max_len=5)
    assert len(result) == 5
    assert result[2] == 0
    assert result[3] == 0
    assert result[4] == 0


def test_encode_sequence_truncation():
    """Les sequences trop longues sont tronquees depuis le debut."""
    seq = "ACDEFGHIKL"   # 10 AA
    result = encode_sequence(seq, max_len=5)
    assert len(result) == 5
    # Verifier que seuls les 5 premiers AA sont encodes
    expected = [AA_TO_INT[aa] for aa in "ACDEF"]
    assert result == expected


def test_encode_sequence_exact_length():
    """Une sequence de longueur exactement max_len ne subit ni padding ni troncature."""
    seq = "ACDE"
    result = encode_sequence(seq, max_len=4)
    assert len(result) == 4
    assert 0 not in result


def test_encode_sequence_unknown_aa():
    """Les acides amines inconnus sont mappes sur 'X' (valeur 21)."""
    result = encode_sequence("ABZ", max_len=5)
    assert result[0] == AA_TO_INT['A']
    assert result[1] == AA_TO_INT['X']  # B inconnu -> X
    assert result[2] == AA_TO_INT['X']  # Z inconnu -> X


def test_encode_sequence_case_insensitive():
    """L'encodage est insensible a la casse."""
    result_upper = encode_sequence("ACD", max_len=5)
    result_lower = encode_sequence("acd", max_len=5)
    assert result_upper == result_lower


def test_encode_sequence_default_max_len():
    """Sans max_len explicite, la longueur par defaut est MAX_LEN (500)."""
    result = encode_sequence("ACG")
    assert len(result) == MAX_LEN


def test_encode_sequence_empty():
    """Une sequence vide produit un vecteur entierement padde."""
    result = encode_sequence("", max_len=4)
    assert result == [0, 0, 0, 0]
