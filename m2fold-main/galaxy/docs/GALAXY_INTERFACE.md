---
title: "Interface Galaxy — Contrat pour l'equipe de developpement M2FOLD"
authors:
  - name: Maxime Biedrzycki
    affiliation: M2 Bioinformatique - Nantes Universite
  - name: Hala Jabar
    affiliation: M2 Bioinformatique - Nantes Universite
date: 2026-02-12
version: "1.0.0"
status: implemented
lang: fr
keywords:
  - Galaxy
  - wrapper
  - M2FOLD
  - interface CLI
  - contrat developpement
---

# Interface Galaxy — Contrat pour l'equipe de developpement M2FOLD

> Ce document decrit les scripts et modules que le wrapper Galaxy M2FOLD
> (`m2fold.xml`) utilise dans l'environnement d'execution.
>
> Responsables du wrapper Galaxy : Maxime Biedrzycki, Hala Jabar
> Date : 2026-02-12

## 1. Script : `scripts/extract_fasta_from_cif.py` — IMPLEMENTE

> **Statut** : Implemente dans `galaxy/scripts/extract_fasta_from_cif.py` (2026-02-10)

**Role :** Extraire la sequence proteique depuis un fichier CIF/mmCIF.

**Interface CLI :**

```bash
python scripts/extract_fasta_from_cif.py --input <fichier.cif> --output <fichier.fasta>
```

**Comportement attendu :**

- Lit le champ `_entity_poly.pdbx_seq_one_letter_code` du CIF
- Ecrit un fichier FASTA valide avec une entree par chaine
- Header FASTA : `>chain_<ID> | extracted from <nom_fichier>`
- Exit code 0 en cas de succes, 1 en cas d'erreur (message sur stderr)

---

## 2. Script : `scripts/predict.py` — IMPLEMENTE

> **Statut** : Implemente dans `galaxy/scripts/predict.py` (2026-02-12)

**Role :** Executer la prediction de structure proteique 3D.

**Interface CLI :**

```bash
python scripts/predict.py \
    --input <fichier.fasta> \
    --mode <monomer|multimer> \
    --output_pdb <sortie.pdb> \
    --output_scores <sortie.tsv> \
    --output_metrics <sortie.json> \
    [--model_path <chemin.keras>] \
    [--tool_dir <chemin_galaxy/>]
```

**Modes de fonctionnement :**

- **Mode reel** : Si un modele `.keras` est trouve (via `--model_path` ou recherche automatique), importe `script.model.prediction` et utilise le modele TensorFlow.
- **Mode mock** : Si aucun modele n'est trouve ou si TensorFlow est absent, genere une helice alpha idealisee avec des scores pLDDT synthetiques. Un avertissement est emis sur stderr.

**Choix de design :**

| Decision | Justification |
|----------|---------------|
| Parsing FASTA sans BioPython | Evite une dependance lourde pour une operation simple |
| Mode mock automatique | Permet les tests Planemo sans GPU ni modele |
| pLDDT heuristique (mode reel) | Basee sur la coherence des longueurs N-CA/CA-C |
| Atome O calcule geometriquement | Rotation de 120 degres du vecteur CA->C autour de la normale au plan |
| AA_TO_INT identique a embedding.py | Coherence avec le pipeline d'entrainement |

### Formats de sortie

#### `output_pdb` (PDB)

- Format PDB standard avec 4 atomes par residu : N, CA, C, O
- Noms d'acides amines en 3 lettres (MET, ALA, GLY...)
- B-factor = score pLDDT (0-100)
- En-tete HEADER/TITLE/REMARK
- Modeles multiples separes par `MODEL`/`ENDMDL` (mode multimere)
- Ligne `TER` et `END` conformes

#### `output_scores` (TSV)

- Fichier tabulaire separe par tabulations
- Colonnes : `residue_index` (int), `residue_name` (str 3 lettres), `pLDDT` (float 0-100)

#### `output_metrics` (JSON)

```json
{
  "plddt_mean": 78.5,
  "ptm_score": 0.82,
  "pae_matrix": null,
  "sequence_length": 150,
  "model_confidence": "high"
}
```

- `pae_matrix` : `null` (non implemente)
- `model_confidence` : `"high"` (pLDDT > 70), `"medium"` (50-70), `"low"` (< 50)

#### `output_html` (HTML, `from_work_dir`)

- Fichier `visualization_report.html` ecrit dans le repertoire de travail courant
- Injecte les donnees PDB et metriques dans le template `static/visualization.html`
- Variables JS injectees : `pdb_data` (string PDB) et `metrics_data` (objet JSON)

---

## 3. Remarques

- Le mode mock permet de tester le plugin sans TensorFlow ni GPU.
- Le module `script.model.prediction` de l'equipe dev est importe dynamiquement via `sys.path`.
- **Contact :** Maxime Biedrzycki / Hala Jabar pour toute question sur le plugin Galaxy.

---

## Documents lies

- [Recherche Documentaire M2FOLD](Recherche_Documentaire_M2FOLD.md) — Exigences et bonnes pratiques pour le plugin Galaxy
