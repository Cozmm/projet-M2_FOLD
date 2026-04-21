#!/usr/bin/env python3

"""
M2FOLD : Prédiction de structure 3D à partir d'une séquence

Usage:
    python -m script.model.prediction --sequence "ACDEFGHIKLMNPQRSTVWY"
    python -m script.model.prediction --sequence "ACDEF..." --output prediction.npz
"""

import numpy as np
import tensorflow as tf
from pathlib import Path
from .embedding import encode_sequence
from .transformer import (
    ProteinTransformer,
    ProteinEmbedding,
    TransformerEncoder,
    TransformerEncoderLayer,
    MultiHeadAttention,
    PositionalEncoding
)


def load_model(model_path):
    """Charge un modèle M2FOLD."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Modèle introuvable: {model_path}")
    
    print(f"Chargement du modèle: {model_path}")
    
    # Custom objects pour le chargement
    custom_objects = {
        'ProteinTransformer': ProteinTransformer,
        'ProteinEmbedding': ProteinEmbedding,
        'TransformerEncoder': TransformerEncoder,
        'TransformerEncoderLayer': TransformerEncoderLayer,
        'MultiHeadAttention': MultiHeadAttention,
        'PositionalEncoding': PositionalEncoding,
    }
    
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)
    return model


def predict_structure(model, sequence):
    """Prédit la structure 3D d'une séquence."""
    # Récupérer la longueur max depuis le modèle
    max_len = model.seq_len
    
    # Encoder (réutilise embedding.py)
    encoded = encode_sequence(sequence, max_len)
    encoded_batch = np.array([encoded], dtype=np.int32)
    
    # Prédiction
    print(f"Prédiction en cours ({len(sequence)} résidus)...")
    coords = model.predict(encoded_batch, verbose=0)
    
    # Extraire longueur réelle
    seq_len = min(len(sequence), max_len)
    coords = coords[0, :seq_len, :, :]
    
    print(f"Shape prédite: {coords.shape}")
    return coords


def save_prediction(coords, sequence, output_path, format='npz'):
    """Sauvegarde les coordonnées prédites (NPZ ou PDB)."""
    output_path = Path(output_path)
    
    if format == 'npz':
        np.savez(
            output_path,
            coords=coords,
            sequence=sequence,
            atoms=['N', 'CA', 'C']
        )
        print(f"Sauvegarde NPZ: {output_path}")
    
    elif format == 'pdb':
        with open(output_path, 'w') as f:
            f.write("HEADER    M2FOLD PREDICTION\n")
            f.write(f"REMARK    Sequence: {sequence}\n")
            
            atom_num = 1
            for res_idx, (n, ca, c) in enumerate(coords, start=1):
                aa = sequence[res_idx-1] if res_idx-1 < len(sequence) else 'X'
                
                f.write(f"ATOM  {atom_num:5d}  N   {aa:3s} A{res_idx:4d}    "
                       f"{n[0]:8.3f}{n[1]:8.3f}{n[2]:8.3f}  1.00  0.00           N\n")
                atom_num += 1
                
                f.write(f"ATOM  {atom_num:5d}  CA  {aa:3s} A{res_idx:4d}    "
                       f"{ca[0]:8.3f}{ca[1]:8.3f}{ca[2]:8.3f}  1.00  0.00           C\n")
                atom_num += 1
                
                f.write(f"ATOM  {atom_num:5d}  C   {aa:3s} A{res_idx:4d}    "
                       f"{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00  0.00           C\n")
                atom_num += 1
            
            f.write("END\n")
        
        print(f"Sauvegarde PDB: {output_path}")
    
    else:
        raise ValueError(f"Format non supporté: {format}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="M2FOLD - Prédiction de structure 3D")
    parser.add_argument('--model', default='script/model/M2FOLD_model.keras',
                        help='Chemin vers le modèle .keras')
    parser.add_argument('--sequence', '-s', required=True,
                        help='Séquence protéique')
    parser.add_argument('--output', '-o', 
                        help='Fichier de sortie')
    parser.add_argument('--format', '-f', 
                        choices=['npz', 'pdb'],
                        default='npz',
                        help='Format de sortie (npz ou pdb)')
    
    args = parser.parse_args()
    
    # Charger et prédire
    model = load_model(args.model)
    coords = predict_structure(model, args.sequence)
    
    # Sauvegarder si demandé
    if args.output:
        save_prediction(coords, args.sequence, args.output, format=args.format)
    
    print(f"\nStatistiques:")
    print(f"  Longueur: {len(coords)} résidus")
    print(f"  Coords min: {coords.min():.2f}")
    print(f"  Coords max: {coords.max():.2f}")


if __name__ == "__main__":
    main()