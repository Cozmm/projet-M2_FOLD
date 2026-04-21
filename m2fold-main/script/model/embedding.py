#!/usr/bin/env python3

"""
M2FOLD : Preprocessing - Préparation des données d'entraînement

Ce script prépare les données nécessaires pour l'entraînement du modèle :

1. EXTRACTION FASTA :
   - Lecture des fichiers CIF
   - Extraction des séquences de la première chaîne
   - Sauvegarde en FASTA (all_sequences.fasta)

2. ENCODAGE DES SÉQUENCES :
   - Lecture des séquences FASTA
   - Encodage des acides aminés en indices (0-21)
   - Padding/troncature à une longueur max (MAX_LEN)
   - Sauvegarde en CSV (protein_vectors.csv)

3. EXTRACTION DES COORDONNÉES :
   - Lecture des fichiers CIF
   - Extraction des coordonnées backbone (N, CA, C)
   - Calcul de Lmax (longueur max)
   - Padding/masking
   - Sauvegarde en NPZ (dataset_backbone_Lmax.npz)

Usage:
    # Tout faire en une fois (recommandé)
    python -m script.model.embedding --mode all --cif-dir data/
    
    # Extraire uniquement les séquences FASTA depuis CIF
    python -m script.model.embedding --mode extract --cif-dir data/
    
    # Encoder uniquement les séquences
    python -m script.model.embedding --mode encode --fasta all_sequences.fasta
    
    # Extraire uniquement les coordonnées
    python -m script.model.embedding --mode coords --cif-dir data/
"""

import os
import random
import numpy as np
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
import pandas as pd
from Bio.PDB import MMCIFParser
from Bio.Data import IUPACData

# Constantes

AA_TO_INT = {
	'A': 1, 'C': 2, 'D': 3, 'E': 4, 'F': 5,
	'G': 6, 'H': 7, 'I': 8, 'K': 9, 'L': 10,
	'M': 11, 'N': 12, 'P': 13, 'Q': 14, 'R': 15,
	'S': 16, 'T': 17, 'V': 18, 'W': 19, 'Y': 20,
	'X': 21
}
INT_TO_AA = {v: k for k, v in AA_TO_INT.items()}
INT_TO_AA[0] = "<PAD>"

# MAX_LEN doit être >= à la plus longue protéine
# Mettre une valeur large pour éviter la troncature
MAX_LEN = 500  # Peut accueillir des protéines jusqu'à 500 résidus
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# ============================================================================
# EXTRACTION DES SÉQUENCES DEPUIS CIF
# ============================================================================

def extract_fasta_from_cif_directory(cif_dir, output_fasta):
	"""
	Extrait les séquences FASTA depuis tous les fichiers CIF d'un dossier.
	
	Prend la première chaîne du premier modèle de chaque structure CIF et
	convertit les résidus en séquence FASTA.
	
	Args:
		cif_dir (str): Dossier contenant les fichiers .cif
		output_fasta (str): Chemin du fichier FASTA de sortie
		
	Returns:
		int: Nombre de séquences extraites
	"""

	# Parser CIF de Biopython
	parser = MMCIFParser(QUIET=True)
	all_sequences = []
	
	for filename in os.listdir(cif_dir):
		# Ignorer les fichiers non-CIF
		if not filename.endswith(".cif"):
			continue
			
		filepath = os.path.join(cif_dir, filename)
		structure_id = os.path.splitext(filename)[0]
		
		try:
			# Chargement de la structure depuis le fichier CIF
			structure = parser.get_structure(structure_id, filepath)
			
			# Première chaîne du premier modèle
			first_model = next(structure.get_models())
			first_chain = next(first_model.get_chains())
			
			# Convertir résidus en séquence (3 lettres -> 1 lettre)
			seq_str = ""
			for residue in first_chain:
				# Ne prendre que les résidus standards (type ' ' dans CIF) et qui ont un atome CA
				if residue.get_id()[0] == ' ' and residue.has_id('CA'):
					resname = residue.get_resname()
					res1 = IUPACData.protein_letters_3to1.get(resname.capitalize(), 'X')
					seq_str += res1
			
			if seq_str:  # Ne sauvegarder que si séquence non vide
				seq_record = SeqRecord(Seq(seq_str), id=structure_id, description="")
				all_sequences.append(seq_record)
				print(f"  {structure_id}: {len(seq_str)} résidus")
		
		except Exception as e:
			print(f"  Erreur avec {filename}: {e}")
			continue
	
	# Écrire dans un FASTA
	with open(output_fasta, "w") as fasta_out:
		SeqIO.write(all_sequences, fasta_out, "fasta")
	
	print(f"\n{len(all_sequences)} séquences extraites → {output_fasta}")
	return len(all_sequences)


# ============================================================================
# ENCODAGE DES SÉQUENCES
# ============================================================================

def encode_sequence(sequence, max_len=MAX_LEN):
	"""
	Encode une séquence d'AA en entiers avec padding/troncature.

	Args::
		sequence (str): Séquence d'acides aminés
		max_len (int): Longueur maximale

	Returns
		list: Séquence encodée de longueur max_len
	"""
	L = len(sequence)

	# Troncature DÉTERMINISTE depuis le début (pas aléatoire !)
	# Important : doit correspondre à la troncature des structures CIF
	if L > max_len:
		sequence = sequence[:max_len]  # Prend les max_len premiers résidus

	# Encodage AA → entiers
	encoded = [AA_TO_INT.get(aa.upper(), AA_TO_INT['X']) for aa in sequence]

	# Padding si trop court
	if len(encoded) < max_len:
		encoded += [0] * (max_len - len(encoded))

	return encoded


def encode_sequences_from_fasta(fasta_file, output_csv, max_len=MAX_LEN):
	
	"""
	Encode les séquences depuis un fichier FASTA et sauvegarde en CSV.

	Args:
		fasta_file (str): Chemin vers le fichier FASTA
		output_csv (str): Chemin de sortie CSV
		max_len (int): Longueur maximale

	Returns:
		pd.DataFrame: DataFrame avec les séquences encodées
	"""
	rows = []

	for record in SeqIO.parse(fasta_file, "fasta"):
		seq = str(record.seq)
		encoded = encode_sequence(seq, max_len)
		row = [record.id] + encoded
		rows.append(row)

	columns = ["protein_id"] + [f"pos_{i+1}" for i in range(max_len)]
	df = pd.DataFrame(rows, columns=columns)
	df.to_csv(output_csv, index=False)

	print("Encodage terminé")
	print(f"Nombre de protéines : {df.shape[0]}")
	print(f"Shape finale : {df.shape}")
	print(f"Fichier CSV créé : {output_csv}")

	return df


# EXTRACTION COORDONNÉES BACKBONE

def extract_first_chain_backbone(file_path, center=True):
	"""
	Extrait la première chaîne (modèle 1) et les coordonnées backbone (N, CA, C).

	Args:
		file_path (str): Chemin vers le fichier CIF de la protéine
		center (bool): Centre les coordonnées par chaîne si True

	Returns:
		tuple: (chain_id, coords (L, 3, 3)) ou (None, None)
	"""
	parser = MMCIFParser(QUIET=True)
	structure_id = os.path.basename(file_path).replace(".cif", "")
	structure = parser.get_structure(structure_id, file_path)

	# On ne garde que le premier modèle, puis on parcourt les chaînes
	for model in structure:
		for chain in model:
			residues = [res for res in chain if res.has_id("N") and res.has_id("CA") and res.has_id("C")]
			if not residues:
				continue
			
			# Construction du tenseur coords: (L, 3, 3)
			coords = np.array([
				[res["N"].coord, res["CA"].coord, res["C"].coord]
				for res in residues
			])

			# Option: centrer la chaîne (soustraction de la moyenne) pour enlever la translation globale
			if center:
				coords = coords - coords.mean(axis=(0, 1))
			return chain.id, coords
		break  # Premier modèle seulement
	return None, None


def pad_backbone(coords, max_len):
	"""
	Pad ou tronque les coordonnées backbone à une longueur fixe.

	Args:
		coords (np.ndarray): Array (L, 3, 3)
		max_len (int): Longueur cible

	Returns:
		tuple: (coords_pad (max_len, 3, 3), mask (max_len,))
	"""
	length = coords.shape[0]
	if length > max_len:
		coords = coords[:max_len]
		length = max_len

	coords_pad = np.zeros((max_len, 3, 3), dtype=coords.dtype)
	coords_pad[:length] = coords

	mask = np.zeros((max_len,), dtype=np.float32)
	mask[:length] = 1.0

	return coords_pad, mask

def process_all_cif_files(input_dir, output_dir):
	"""
	Traite tous les fichiers CIF et sauvegarde un dataset .npz.

	Args:
		input_dir (str): Dossier contenant les fichiers CIF
		output_dir (str): Dossier de sortie
	"""
	os.makedirs(output_dir, exist_ok=True)

	# 1) Calculer Lmax (percentile 95)
	lengths = []
	cif_paths = []

	for fname in os.listdir(input_dir):
		if not fname.endswith(".cif"):
			continue
		path = os.path.join(input_dir, fname)
		cif_paths.append(path)
		_, coords = extract_first_chain_backbone(path, center=True)
		if coords is not None:
			lengths.append(coords.shape[0])

	if not lengths:
		print("Aucune structure valide trouvée.")
		return

	# Utiliser la longueur MAXIMALE (pas percentile 95)
	# Permet de garder TOUTE l'information sans perte
	Lmax = int(np.max(lengths))
	print(f"\nLongueur max trouvée : {Lmax} résidus")
	print(f"Longueur min : {np.min(lengths)} résidus")
	print(f"Longueur moyenne : {np.mean(lengths):.1f} résidus")
	Lmax = max(Lmax, 1)

	# 2) Traiter chaque fichier
	ids = []
	coords_list = []
	masks_list = []
	lengths_list = []

	for path in cif_paths:
		base = os.path.basename(path).replace(".cif", "")
		chain_id, coords = extract_first_chain_backbone(path, center=True)
		if coords is None:
			continue

		coords_pad, mask = pad_backbone(coords, Lmax)

		ids.append(f"{base}_{chain_id}")
		coords_list.append(coords_pad)
		masks_list.append(mask)
		lengths_list.append(coords.shape[0])
		print(f"{base} (chain {chain_id}) -> coords {coords_pad.shape}, L={coords.shape[0]}")

	# 3) Sauvegarder en NPZ
	coords_array = np.stack(coords_list) if coords_list else np.zeros((0, Lmax, 3, 3), dtype=np.float32)
	masks_array = np.stack(masks_list) if masks_list else np.zeros((0, Lmax), dtype=np.float32)
	lengths_array = np.array(lengths_list, dtype=np.int32)
	ids_array = np.array(ids, dtype=object)

	out_path = os.path.join(output_dir, "dataset_backbone_Lmax.npz")
	np.savez(
		out_path,
		ids=ids_array,
		coords=coords_array,
		mask=masks_array,
		lengths=lengths_array,
		Lmax=np.array([Lmax], dtype=np.int32),
	)
	print(f"Dataset sauvegardé: {out_path} ({len(ids)} entrées)")
	
#Main pour le test
if __name__=="__main__":
	import argparse

	parser = argparse.ArgumentParser(description="M2FOLD - Preprocessing")
	parser.add_argument('--mode', choices=['extract', 'encode', 'coords', 'all'], default='all',
	                    help='extract: CIF→FASTA | encode: FASTA→CSV | coords: CIF→NPZ | all: tout')
	parser.add_argument('--cif-dir', default='data/', help='Dossier contenant les fichiers CIF')
	parser.add_argument('--fasta', default='data/all_sequences.fasta', help='Fichier FASTA de sortie/entrée')
	parser.add_argument('--csv', default='data/protein_vectors.csv', help='Fichier CSV de sortie (séquences encodées)')
	parser.add_argument('--output-dir', default='script/processed/', help='Dossier de sortie pour NPZ')

	args = parser.parse_args()

	if args.mode in ['extract', 'all']:
		print("\n[1] Extraction FASTA depuis CIF...")
		extract_fasta_from_cif_directory(args.cif_dir, args.fasta)

	if args.mode in ['encode', 'all']:
		print("\n[2] Encodage des séquences...")
		encode_sequences_from_fasta(args.fasta, args.csv)

	if args.mode in ['coords', 'all']:
		print("\n[3] Extraction des coordonnées...")
		process_all_cif_files(args.cif_dir, args.output_dir)
