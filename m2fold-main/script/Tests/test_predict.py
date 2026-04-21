#!/usr/bin/env python3
"""
Tests unitaires pour galaxy/scripts/predict.py

Tous les tests fonctionnent en mode mock (pas besoin de TensorFlow ni de GPU).
Lancer avec : python -m pytest script/Tests/test_predict.py -v
"""

import json
import os
import sys
import tempfile

import numpy as np
import pytest

# Ajouter galaxy/scripts/ au path pour importer predict.py
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS_DIR = os.path.join(REPO_ROOT, 'galaxy', 'scripts')
sys.path.insert(0, SCRIPTS_DIR)

import predict  # noqa: E402

# Chemins vers les fichiers de test
TEST_DATA = os.path.join(REPO_ROOT, 'galaxy', 'test-data')
MONOMER_FASTA = os.path.join(TEST_DATA, 'test_monomer.fasta')
MULTIMER_FASTA = os.path.join(TEST_DATA, 'test_multimer.fasta')


class TestParseFasta:
    """Tests du parsing FASTA standalone."""

    def test_parse_fasta_monomer(self):
        """parse_fasta() retourne 1 sequence depuis test_monomer.fasta (insuline, 110 AA)."""
        entries = predict.parse_fasta(MONOMER_FASTA)
        assert len(entries) == 1
        header, seq = entries[0]
        assert len(seq) == 110
        assert seq.startswith('MALWMR')

    def test_parse_fasta_multimer(self):
        """parse_fasta() retourne 2 sequences depuis test_multimer.fasta (hemoglobine)."""
        entries = predict.parse_fasta(MULTIMER_FASTA)
        assert len(entries) == 2
        assert 'alpha' in entries[0][0].lower() or 'chain_A' in entries[0][0]
        assert 'beta' in entries[1][0].lower() or 'chain_B' in entries[1][0]


class TestEncodeSequence:
    """Tests de l'encodage AA -> entiers."""

    def test_encode_sequence(self):
        """encode_sequence() produit un vecteur d'entiers de longueur fixe."""
        encoded = predict.encode_sequence('ACDEF', max_len=10)
        assert len(encoded) == 10
        assert encoded[0] == 1   # A -> 1
        assert encoded[1] == 2   # C -> 2
        assert encoded[5] == 0   # padding
        assert all(isinstance(v, int) for v in encoded)

    def test_encode_truncation(self):
        """encode_sequence() tronque les sequences trop longues."""
        long_seq = 'A' * 600
        encoded = predict.encode_sequence(long_seq, max_len=500)
        assert len(encoded) == 500


class TestMockPredict:
    """Tests de la prediction mock (helice alpha idealisee)."""

    def test_mock_predict_shape(self):
        """mock_predict() retourne coords (L, 3, 3) et plddt (L,) avec bonnes dimensions."""
        seq = 'ACDEFGHIKLMNPQRSTVWY'
        coords, plddt = predict.mock_predict(seq)
        assert coords.shape == (20, 3, 3)
        assert plddt.shape == (20,)

    def test_mock_predict_plddt_range(self):
        """Les scores pLDDT mock sont entre 0 et 100."""
        seq = 'A' * 50
        _, plddt = predict.mock_predict(seq)
        assert np.all(plddt >= 0)
        assert np.all(plddt <= 100)


class TestPdbGeneration:
    """Tests de la generation PDB."""

    def test_pdb_has_atom(self):
        """Le PDB genere contient des lignes ATOM."""
        seq = 'ACDEF'
        coords, plddt = predict.mock_predict(seq)
        pdb = predict.coords_to_pdb(
            [('test', seq)], [coords], [plddt], mode='monomer')
        assert 'ATOM' in pdb
        assert 'END' in pdb

    def test_pdb_bfactor_is_plddt(self):
        """La colonne B-factor du PDB contient les scores pLDDT."""
        seq = 'AC'
        coords, plddt = predict.mock_predict(seq)
        pdb = predict.coords_to_pdb(
            [('test', seq)], [coords], [plddt], mode='monomer')
        # Le B-factor du premier atome doit correspondre au pLDDT du residu 1
        lines = [l for l in pdb.split('\n') if l.startswith('ATOM')]
        first_atom = lines[0]
        # Colonnes 60-66 du format PDB contiennent le B-factor
        bfactor = float(first_atom[60:66])
        assert abs(bfactor - plddt[0]) < 0.1

    def test_pdb_has_four_atoms(self):
        """Chaque residu a 4 atomes : N, CA, C, O."""
        seq = 'A'
        coords, plddt = predict.mock_predict(seq)
        pdb = predict.coords_to_pdb(
            [('test', seq)], [coords], [plddt], mode='monomer')
        atom_lines = [l for l in pdb.split('\n') if l.startswith('ATOM')]
        assert len(atom_lines) == 4
        atoms = [l[12:16].strip() for l in atom_lines]
        assert atoms == ['N', 'CA', 'C', 'O']

    def test_pdb_multimer_has_model(self):
        """Le PDB multimere contient MODEL et ENDMDL."""
        seq1 = 'ACDEF'
        seq2 = 'GHIKL'
        coords1, plddt1 = predict.mock_predict(seq1)
        coords2, plddt2 = predict.mock_predict(seq2)
        pdb = predict.coords_to_pdb(
            [('chain_A', seq1), ('chain_B', seq2)],
            [coords1, coords2], [plddt1, plddt2], mode='multimer')
        assert 'MODEL' in pdb
        assert 'ENDMDL' in pdb


class TestOutputFiles:
    """Tests des fichiers de sortie TSV et JSON."""

    def test_tsv_columns(self):
        """Le TSV a 3 colonnes : residue_index, residue_name, pLDDT."""
        seq = 'ACDEF'
        _, plddt = predict.mock_predict(seq)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.tsv', delete=False) as f:
            tsv_path = f.name
        try:
            predict.write_scores_tsv(tsv_path, seq, plddt)
            with open(tsv_path) as fh:
                lines = fh.readlines()
            assert lines[0].strip() == 'residue_index\tresidue_name\tpLDDT'
            assert len(lines) == 6  # header + 5 residus
            cols = lines[1].strip().split('\t')
            assert len(cols) == 3
            assert cols[0] == '1'
            assert cols[1] == 'ALA'
        finally:
            os.unlink(tsv_path)

    def test_json_fields(self):
        """Le JSON contient : plddt_mean, ptm_score, sequence_length, model_confidence."""
        seq = 'ACDEFGHIKL'
        _, plddt = predict.mock_predict(seq)
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json_path = f.name
        try:
            predict.write_metrics_json(json_path, seq, plddt)
            with open(json_path) as fh:
                data = json.load(fh)
            assert 'plddt_mean' in data
            assert 'ptm_score' in data
            assert 'sequence_length' in data
            assert 'model_confidence' in data
            assert data['sequence_length'] == 10
            assert 0 <= data['ptm_score'] <= 1
        finally:
            os.unlink(json_path)


class TestEndToEnd:
    """Tests de bout en bout (pipeline complet en mode mock)."""

    def test_e2e_mock_monomer(self):
        """Pipeline complet mock avec test_monomer.fasta -> verifie 4 sorties."""
        with tempfile.TemporaryDirectory() as tmpdir:
            pdb_path = os.path.join(tmpdir, 'out.pdb')
            tsv_path = os.path.join(tmpdir, 'out.tsv')
            json_path = os.path.join(tmpdir, 'out.json')

            sequences = predict.parse_fasta(MONOMER_FASTA)
            coords, plddt = predict.mock_predict(sequences[0][1])

            pdb_content = predict.coords_to_pdb(
                sequences, [coords], [plddt], mode='monomer')
            with open(pdb_path, 'w') as fh:
                fh.write(pdb_content)
            predict.write_scores_tsv(tsv_path, sequences[0][1], plddt)
            predict.write_metrics_json(json_path, sequences[0][1], plddt)

            # Verifications
            assert os.path.exists(pdb_path)
            assert os.path.exists(tsv_path)
            assert os.path.exists(json_path)

            with open(pdb_path) as fh:
                pdb = fh.read()
            assert 'ATOM' in pdb
            assert 'HEADER' in pdb

            with open(json_path) as fh:
                metrics = json.load(fh)
            assert metrics['sequence_length'] == 110

    def test_e2e_mock_multimer(self):
        """Pipeline complet mock avec test_multimer.fasta -> verifie MODEL dans PDB."""
        sequences = predict.parse_fasta(MULTIMER_FASTA)
        all_coords = []
        all_plddt = []
        for _, seq in sequences:
            coords, plddt = predict.mock_predict(seq)
            all_coords.append(coords)
            all_plddt.append(plddt)

        pdb_content = predict.coords_to_pdb(
            sequences, all_coords, all_plddt, mode='multimer')
        assert 'MODEL' in pdb_content
        assert 'ENDMDL' in pdb_content
        # Doit contenir 2 modeles
        assert pdb_content.count('MODEL') == 2
