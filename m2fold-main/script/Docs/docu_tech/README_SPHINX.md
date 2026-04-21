# Documentation Sphinx M2FOLD

Ce dossier contient la documentation technique de M2FOLD au format Sphinx.

## Installation de Sphinx

```bash
pip install sphinx
```

## Génération de la documentation

### Sous Linux/macOS

```bash
make html
```

### Sous Windows

```bash
make.bat html
```

## Visualisation

La documentation générée se trouve dans le dossier `_build/html/`. 
Ouvrez le fichier `_build/html/index.html` dans votre navigateur.

## Fichiers principaux

- `index.rst` : Fichier principal de documentation
- `conf.py` : Configuration Sphinx
- `Makefile` / `make.bat` : Scripts de compilation

## Autres formats de sortie

Sphinx peut générer la documentation dans différents formats :

```bash
make html      # HTML
make latex     # LaTeX
make pdf       # PDF (nécessite LaTeX)
make epub      # EPUB
make text      # Texte brut
```
