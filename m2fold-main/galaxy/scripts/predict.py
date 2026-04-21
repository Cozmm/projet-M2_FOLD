#!/usr/bin/env python3
"""
M2FOLD Galaxy Wrapper — Prediction de structure proteique 3D

Script wrapper pour l'integration Galaxy du modele M2FOLD.
Ajoute le parsing FASTA, le mode multimere, les sorties TSV/JSON/HTML,
et un format PDB conforme (4 atomes : N, CA, C, O).

Mode reel : importe script.model.prediction (necessite TensorFlow + modele .keras)
Mode mock : helice alpha idealisee (active automatiquement si pas de modele)

Usage:
    python predict.py \\
        --input <fichier.fasta> \\
        --mode <monomer|multimer> \\
        --output_pdb <sortie.pdb> \\
        --output_scores <sortie.tsv> \\
        --output_metrics <sortie.json> \\
        [--model_path <chemin.keras>] \\
        [--tool_dir <chemin_galaxy/>]
"""

import argparse
import json
import math
import os
import sys
import numpy as np

# ---------------------------------------------------------------------------
# Mapping AA 1-lettre -> entier (identique a script.model.embedding)
# ---------------------------------------------------------------------------
AA_TO_INT = {
    'A': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5,
    'G': 6, 'H': 7, 'I': 8, 'K': 9, 'L': 10,
    'M': 11, 'N': 12, 'P': 13, 'Q': 14, 'R': 15,
    'S': 16, 'T': 17, 'V': 18, 'W': 19, 'Y': 20,
    'X': 21  # 0 = padding
}

MAX_LEN = 500

# Mapping 1-lettre -> 3-lettres (standard PDB)
AA_1TO3 = {
    'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE',
    'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU',
    'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN', 'R': 'ARG',
    'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR',
    'X': 'UNK'
}

# ---------------------------------------------------------------------------
# 1. Parsing FASTA (standalone, sans BioPython)
# ---------------------------------------------------------------------------


def parse_fasta(path):
    """Parse un fichier FASTA et retourne une liste de (header, sequence).

    Args:
        path: Chemin vers le fichier FASTA.

    Returns:
        Liste de tuples (header, sequence).
    """
    entries = []
    header = None
    seq_lines = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if header is not None:
                    entries.append((header, ''.join(seq_lines)))
                header = line[1:]
                seq_lines = []
            else:
                seq_lines.append(line)
    if header is not None:
        entries.append((header, ''.join(seq_lines)))
    return entries


# ---------------------------------------------------------------------------
# 2. Encodage de sequence (standalone, pas de TF)
# ---------------------------------------------------------------------------


def encode_sequence(sequence, max_len=MAX_LEN):
    """Encode une sequence AA en entiers avec padding/troncature.

    Identique a script.model.embedding.encode_sequence.

    Args:
        sequence: Sequence d'acides amines (str).
        max_len: Longueur maximale (troncature deterministe depuis le debut).

    Returns:
        Liste d'entiers de longueur max_len.
    """
    if len(sequence) > max_len:
        sequence = sequence[:max_len]
    encoded = [AA_TO_INT.get(aa.upper(), AA_TO_INT['X']) for aa in sequence]
    if len(encoded) < max_len:
        encoded += [0] * (max_len - len(encoded))
    return encoded


# ---------------------------------------------------------------------------
# 3. Mode mock : helice alpha idealisee
# ---------------------------------------------------------------------------


def mock_predict(sequence):
    """Genere une helice alpha idealisee avec scores pLDDT synthetiques.

    Parametres geometriques :
        rise = 1.5 A par residu le long de l'axe
        rayon = 2.3 A
        angle = 100 degres par residu

    Args:
        sequence: Sequence d'acides amines (str).

    Returns:
        coords: ndarray (L, 3, 3) — coordonnees N, CA, C par residu
        plddt: ndarray (L,) — scores pLDDT synthetiques (0-100)
    """
    L = min(len(sequence), MAX_LEN)
    rise = 1.5
    radius = 2.3
    angle_per_res = math.radians(100)

    coords = np.zeros((L, 3, 3), dtype=np.float64)
    for i in range(L):
        theta = i * angle_per_res
        x_ca = radius * math.cos(theta)
        y_ca = radius * math.sin(theta)
        z_ca = i * rise

        # N : legere perturbation avant CA (direction -z)
        coords[i, 0] = [x_ca - 0.5 * math.cos(theta + 0.3),
                         y_ca - 0.5 * math.sin(theta + 0.3),
                         z_ca - 0.7]
        # CA
        coords[i, 1] = [x_ca, y_ca, z_ca]
        # C : legere perturbation apres CA (direction +z)
        coords[i, 2] = [x_ca + 0.5 * math.cos(theta - 0.3),
                         y_ca + 0.5 * math.sin(theta - 0.3),
                         z_ca + 0.5]

    # pLDDT synthetiques : plus eleves au centre, plus bas aux extremites
    center = L / 2.0
    plddt = np.array([
        min(95.0, max(40.0, 85.0 - 30.0 * abs(i - center) / max(center, 1)))
        for i in range(L)
    ])

    return coords, plddt


# ---------------------------------------------------------------------------
# 4. Calcul pLDDT heuristique (pour le mode reel)
# ---------------------------------------------------------------------------


def compute_plddt(coords):
    """Heuristique pLDDT basee sur la coherence des longueurs de liaison.

    Evalue la qualite de chaque residu en comparant les distances N-CA et
    CA-C aux valeurs ideales (1.47 A et 1.53 A respectivement).

    Args:
        coords: ndarray (L, 3, 3) — coordonnees N, CA, C.

    Returns:
        ndarray (L,) — scores pLDDT (0-100).
    """
    L = coords.shape[0]
    plddt = np.zeros(L)
    ideal_n_ca = 1.47
    ideal_ca_c = 1.53

    for i in range(L):
        n, ca, c = coords[i]
        d_n_ca = np.linalg.norm(ca - n)
        d_ca_c = np.linalg.norm(c - ca)
        # Ecart relatif moyen par rapport aux longueurs ideales
        err_n = abs(d_n_ca - ideal_n_ca) / ideal_n_ca
        err_c = abs(d_ca_c - ideal_ca_c) / ideal_ca_c
        err_mean = (err_n + err_c) / 2.0
        # Score : 100 si parfait, diminue avec l'erreur
        score = max(0.0, min(100.0, 100.0 * (1.0 - err_mean * 5.0)))
        plddt[i] = score

    return plddt


# ---------------------------------------------------------------------------
# 5. Calcul geometrique de l'atome O
# ---------------------------------------------------------------------------


def calculate_oxygen(n, ca, c):
    """Calcule la position de l'atome O du carbonyle a partir de N, CA, C.

    L'oxygene du carbonyle est place a ~1.23 A du C, dans le plan N-CA-C,
    du cote oppose au CA par rapport a l'axe C->N(+1).

    Args:
        n, ca, c: ndarray (3,) — coordonnees des atomes backbone.

    Returns:
        ndarray (3,) — coordonnees de l'atome O.
    """
    # Vecteur CA -> C
    ca_c = c - ca
    # Vecteur C -> N (approximation direction peptide)
    c_n = n - c
    # Normale au plan
    normal = np.cross(ca_c, c_n)
    norm_val = np.linalg.norm(normal)
    if norm_val < 1e-8:
        # Plan degenere : placer O arbitrairement
        return c + np.array([1.23, 0.0, 0.0])
    normal = normal / norm_val
    # Direction O : perpendiculaire a CA-C dans le plan, cote oppose au N
    # Rotation du vecteur CA->C de ~120 degres autour de la normale
    u = ca_c / np.linalg.norm(ca_c)
    # Rodrigues rotation (120 degres)
    theta = math.radians(120)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    o_dir = u * cos_t + np.cross(normal, u) * sin_t + normal * np.dot(normal, u) * (1 - cos_t)
    o_pos = c + o_dir * 1.23
    return o_pos


# ---------------------------------------------------------------------------
# 6. Generation PDB conforme
# ---------------------------------------------------------------------------


def coords_to_pdb(sequences, all_coords, all_plddt, mode='monomer'):
    """Genere un fichier PDB conforme avec 4 atomes par residu (N, CA, C, O).

    Args:
        sequences: Liste de tuples (header, sequence).
        all_coords: Liste de ndarray (L, 3, 3) — coordonnees N, CA, C.
        all_plddt: Liste de ndarray (L,) — scores pLDDT.
        mode: 'monomer' ou 'multimer'.

    Returns:
        Contenu PDB (str).
    """
    lines = []
    lines.append("HEADER    M2FOLD PREDICTED STRUCTURE")
    lines.append("TITLE     M2FOLD PREDICTED STRUCTURE")
    lines.append("REMARK   1 PREDICTED BY M2FOLD")
    lines.append("REMARK   2 B-FACTOR COLUMN CONTAINS PLDDT CONFIDENCE SCORES (0-100)")

    use_model = mode == 'multimer' and len(sequences) > 1
    chain_ids = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    for chain_idx, ((header, seq), coords, plddt) in enumerate(
            zip(sequences, all_coords, all_plddt)):
        chain_id = chain_ids[chain_idx % len(chain_ids)]
        seq_len = min(len(seq), coords.shape[0])

        if use_model:
            lines.append(f"MODEL     {chain_idx + 1:4d}")

        atom_num = 1
        for res_idx in range(seq_len):
            aa1 = seq[res_idx] if res_idx < len(seq) else 'X'
            aa3 = AA_1TO3.get(aa1.upper(), 'UNK')
            n_coord = coords[res_idx, 0]
            ca_coord = coords[res_idx, 1]
            c_coord = coords[res_idx, 2]
            o_coord = calculate_oxygen(n_coord, ca_coord, c_coord)
            bfactor = plddt[res_idx]
            res_num = res_idx + 1

            for atom_name, coord, element in [
                (' N  ', n_coord, 'N'),
                (' CA ', ca_coord, 'C'),
                (' C  ', c_coord, 'C'),
                (' O  ', o_coord, 'O'),
            ]:
                lines.append(
                    f"ATOM  {atom_num:5d} {atom_name} {aa3:>3s} {chain_id}{res_num:4d}    "
                    f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}"
                    f"  1.00{bfactor:6.2f}           {element}"
                )
                atom_num += 1

        lines.append(f"TER   {atom_num:5d}      {AA_1TO3.get(seq[seq_len - 1].upper(), 'UNK'):>3s} "
                     f"{chain_id}{seq_len:4d}")

        if use_model:
            lines.append("ENDMDL")

    lines.append("END")
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# 7. Sortie TSV
# ---------------------------------------------------------------------------


def write_scores_tsv(path, sequence, plddt):
    """Ecrit un fichier TSV avec les scores pLDDT par residu.

    Args:
        path: Chemin du fichier de sortie.
        sequence: Sequence AA (str).
        plddt: ndarray (L,) — scores pLDDT.
    """
    with open(path, 'w') as fh:
        fh.write("residue_index\tresidue_name\tpLDDT\n")
        for i, score in enumerate(plddt):
            aa1 = sequence[i] if i < len(sequence) else 'X'
            aa3 = AA_1TO3.get(aa1.upper(), 'UNK')
            fh.write(f"{i + 1}\t{aa3}\t{score:.2f}\n")


# ---------------------------------------------------------------------------
# 8. Sortie JSON
# ---------------------------------------------------------------------------


def write_metrics_json(path, sequence, plddt):
    """Ecrit un fichier JSON avec les metriques de qualite.

    Args:
        path: Chemin du fichier de sortie.
        sequence: Sequence AA (str).
        plddt: ndarray (L,) — scores pLDDT.
    """
    mean_plddt = float(np.mean(plddt))
    # pTM synthetique : derivee du pLDDT moyen (pas de vrai score pTM sans modele)
    ptm_score = round(min(1.0, mean_plddt / 100.0), 3)

    if mean_plddt > 70:
        confidence = "high"
    elif mean_plddt > 50:
        confidence = "medium"
    else:
        confidence = "low"

    metrics = {
        "plddt_mean": round(mean_plddt, 2),
        "ptm_score": ptm_score,
        "pae_matrix": None,
        "sequence_length": len(sequence),
        "model_confidence": confidence
    }
    with open(path, 'w') as fh:
        json.dump(metrics, fh, indent=2)


# ---------------------------------------------------------------------------
# 9. Generation HTML (injection dans visualization.html)
# ---------------------------------------------------------------------------


def generate_visualization_html(pdb_content, metrics_path, tool_dir):
    """Injecte les donnees PDB et metriques dans le template HTML.

    Le fichier est ecrit dans le repertoire courant sous le nom
    'visualization_report.html' (Galaxy from_work_dir).

    Args:
        pdb_content: Contenu PDB (str).
        metrics_path: Chemin vers le fichier JSON des metriques.
        tool_dir: Repertoire de l'outil Galaxy (contient static/visualization.html).
    """
    template_path = os.path.join(tool_dir, 'static', 'visualization.html')
    if not os.path.exists(template_path):
        print(f"WARNING: Template HTML introuvable: {template_path}", file=sys.stderr)
        return

    with open(template_path) as fh:
        html = fh.read()

    with open(metrics_path) as fh:
        metrics = json.load(fh)

    # Echapper les retours a la ligne et les quotes pour l'injection JS
    pdb_escaped = pdb_content.replace('\\', '\\\\').replace("'", "\\'").replace('\n', '\\n')

    # Injection des variables JS via le marqueur dedie dans visualization.html
    js_injection = (
        f"<script>\n"
        f"    var pdb_data = '{pdb_escaped}';\n"
        f"    var metrics_data = {json.dumps(metrics)};\n"
        f"</script>"
    )
    # Cibler le marqueur semantique (robuste aux changements de formatage)
    html = html.replace("<!-- M2FOLD_DATA_INJECTION_POINT -->", js_injection)

    with open('visualization_report.html', 'w') as fh:
        fh.write(html)


# ---------------------------------------------------------------------------
# 10. Mode reel : import dynamique de script.model.prediction
# ---------------------------------------------------------------------------


def try_real_predict(model_path, sequences):
    """Tente d'utiliser le modele reel M2FOLD.

    Ajoute la racine du projet au sys.path puis importe
    script.model.prediction.

    Args:
        model_path: Chemin vers le modele .keras.
        sequences: Liste de tuples (header, sequence).

    Returns:
        (all_coords, all_plddt) ou None si echec.
    """
    if not os.path.exists(model_path):
        return None

    try:
        # Ajouter la racine du projet au path
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        from script.model.prediction import load_model, predict_structure

        model = load_model(model_path)
        all_coords = []
        all_plddt = []
        for header, seq in sequences:
            coords = predict_structure(model, seq)
            plddt = compute_plddt(coords)
            all_coords.append(coords)
            all_plddt.append(plddt)
        return all_coords, all_plddt
    except Exception as e:
        print(f"WARNING: Mode reel echoue ({e}). Bascule en mode mock.", file=sys.stderr)
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="M2FOLD Galaxy - Prediction de structure 3D")
    parser.add_argument('--input', required=True, help='Fichier FASTA en entree')
    parser.add_argument('--mode', choices=['monomer', 'multimer'], default='monomer',
                        help='Mode de prediction')
    parser.add_argument('--output_pdb', required=True, help='Fichier PDB de sortie')
    parser.add_argument('--output_scores', required=True, help='Fichier TSV de sortie (pLDDT)')
    parser.add_argument('--output_metrics', required=True, help='Fichier JSON de sortie (metriques)')
    parser.add_argument('--model_path', default=None,
                        help='Chemin vers le modele .keras')
    parser.add_argument('--tool_dir', default=os.path.dirname(os.path.dirname(
                        os.path.abspath(__file__))),
                        help='Repertoire de l\'outil Galaxy')
    args = parser.parse_args()

    # --- Parsing FASTA ---
    sequences = parse_fasta(args.input)
    if not sequences:
        print("ERREUR: Aucune sequence trouvee dans le fichier FASTA.", file=sys.stderr)
        sys.exit(1)

    print(f"Sequences chargees: {len(sequences)}")
    for header, seq in sequences:
        print(f"  {header[:50]}{'...' if len(header) > 50 else ''} ({len(seq)} AA)")

    # --- Recherche du modele ---
    model_path = args.model_path
    if model_path is None:
        # Chercher le modele dans les emplacements standards
        candidates = [
            os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))), 'script', 'model', 'M2FOLD_model.keras'),
            'M2FOLD_model.keras',
            'script/model/M2FOLD_model.keras',
        ]
        for candidate in candidates:
            if os.path.exists(candidate):
                model_path = candidate
                break

    # --- Prediction ---
    result = None
    if model_path:
        result = try_real_predict(model_path, sequences)

    if result is not None:
        all_coords, all_plddt = result
        print("Mode reel: prediction terminee.")
    else:
        print("WARNING: Aucun modele trouve. Mode mock active (helice alpha idealisee).",
              file=sys.stderr)
        all_coords = []
        all_plddt = []
        for header, seq in sequences:
            coords, plddt = mock_predict(seq)
            all_coords.append(coords)
            all_plddt.append(plddt)

    # --- Generation des sorties ---

    # PDB
    pdb_content = coords_to_pdb(sequences, all_coords, all_plddt, mode=args.mode)
    with open(args.output_pdb, 'w') as fh:
        fh.write(pdb_content)
    print(f"PDB: {args.output_pdb}")

    # TSV (scores par residu, toutes les chaines avec colonne chain_id)
    _chain_ids = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    with open(args.output_scores, 'w') as _tsv_fh:
        _tsv_fh.write("chain_id\tresidue_index\tresidue_name\tpLDDT\n")
        for _ci, ((_, _seq), _plddt) in enumerate(zip(sequences, all_plddt)):
            _cid = _chain_ids[_ci % len(_chain_ids)]
            for _i, _score in enumerate(_plddt):
                _aa1 = _seq[_i] if _i < len(_seq) else 'X'
                _aa3 = AA_1TO3.get(_aa1.upper(), 'UNK')
                _tsv_fh.write(f"{_cid}\t{_i + 1}\t{_aa3}\t{_score:.2f}\n")
    print(f"TSV: {args.output_scores}")

    # JSON (metriques de la premiere chaine)
    write_metrics_json(args.output_metrics, sequences[0][1], all_plddt[0])
    print(f"JSON: {args.output_metrics}")

    # HTML (visualisation)
    generate_visualization_html(pdb_content, args.output_metrics, args.tool_dir)
    print("HTML: visualization_report.html")


if __name__ == '__main__':
    main()
