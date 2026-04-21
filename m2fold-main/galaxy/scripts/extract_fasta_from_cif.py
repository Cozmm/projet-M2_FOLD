#!/usr/bin/env python
"""Extraire la sequence proteique depuis un fichier CIF/mmCIF pour Galaxy.

Lit le champ _entity_poly.pdbx_seq_one_letter_code du CIF et produit
un fichier FASTA avec une entree par chaine proteique.

Usage :
    python extract_fasta_from_cif.py --input <fichier.cif> --output <fichier.fasta>
"""

import argparse
import os
import re
import sys

from Bio.PDB.MMCIF2Dict import MMCIF2Dict

# Mapping des residus modifies courants vers leur acide amine parent
MODIFIED_RESIDUES = {
    "MSE": "M",  # selenomethionine -> methionine
    "CSE": "C",  # selenocysteine -> cysteine
    "SEC": "U",  # selenocysteine (code standard)
    "PTR": "Y",  # phosphotyrosine -> tyrosine
    "TPO": "T",  # phosphothreonine -> threonine
    "SEP": "S",  # phosphoserine -> serine
    "HYP": "P",  # hydroxyproline -> proline
    "MLY": "K",  # methylated lysine -> lysine
}


def clean_sequence(raw_seq):
    """Nettoyer la sequence CIF : retirer sauts de ligne, gerer les residus modifies."""
    seq = raw_seq.replace("\n", "").replace(" ", "")
    # Remplacer les residus modifies (XXX) par leur equivalent 1 lettre
    seq = re.sub(
        r"\(([A-Z0-9]{2,3})\)",
        lambda m: MODIFIED_RESIDUES.get(m.group(1), "X"),
        seq,
    )
    return seq


def main():
    parser = argparse.ArgumentParser(
        description="Extraire la sequence proteique depuis un fichier CIF/mmCIF"
    )
    parser.add_argument("--input", required=True, help="Fichier CIF/mmCIF en entree")
    parser.add_argument("--output", required=True, help="Fichier FASTA en sortie")
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Erreur : fichier introuvable : {args.input}", file=sys.stderr)
        sys.exit(1)

    filename = os.path.basename(args.input)

    try:
        cif_dict = MMCIF2Dict(args.input)
    except Exception as e:
        print(f"Erreur : impossible de lire le fichier CIF : {e}", file=sys.stderr)
        sys.exit(1)

    # Extraire les sequences depuis _entity_poly.pdbx_seq_one_letter_code
    sequences = cif_dict.get("_entity_poly.pdbx_seq_one_letter_code")
    if sequences is None:
        print(
            "Erreur : champ _entity_poly.pdbx_seq_one_letter_code absent du CIF",
            file=sys.stderr,
        )
        sys.exit(1)

    # Recuperer les identifiants de chaine et les types de polymere
    strand_ids = cif_dict.get("_entity_poly.pdbx_strand_id")
    poly_types = cif_dict.get("_entity_poly.type")

    # Normaliser en listes (un seul entity = str, plusieurs = list)
    if isinstance(sequences, str):
        sequences = [sequences]
    if isinstance(strand_ids, str):
        strand_ids = [strand_ids]
    if isinstance(poly_types, str):
        poly_types = [poly_types]

    chain_count = 0
    with open(args.output, "w") as fasta_out:
        for i, raw_seq in enumerate(sequences):
            # Filtrer : ne garder que les polypeptides (ignorer ADN/ARN)
            if poly_types and i < len(poly_types):
                if "polypeptide" not in poly_types[i].lower():
                    continue
            seq_clean = clean_sequence(raw_seq)
            if not seq_clean:
                continue

            # Determiner les chaines associees a cette entite
            if strand_ids and i < len(strand_ids):
                chains = [c.strip() for c in strand_ids[i].split(",")]
            else:
                chains = [chr(ord("A") + i)]

            # Ecrire une entree FASTA par chaine
            for chain_id in chains:
                header = f">chain_{chain_id} | extracted from {filename}"
                fasta_out.write(f"{header}\n{seq_clean}\n")
                chain_count += 1

    if chain_count == 0:
        print("Erreur : aucune sequence proteique trouvee", file=sys.stderr)
        sys.exit(1)

    print(f"{chain_count} chaine(s) extraite(s) vers {args.output}")


if __name__ == "__main__":
    main()
