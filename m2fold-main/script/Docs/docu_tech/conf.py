# Configuration Sphinx pour M2FOLD
# Emplacement : script/Docs/docu_tech/conf.py

import os
import sys

sys.path.insert(0, os.path.abspath('../..'))
sys.path.insert(0, os.path.abspath('../../..'))

# -- Project information -----------------------------------------------------
project = 'M2FOLD'
copyright = '2025, Équipe M2 Bioinformatique Nantes'
author = 'Fridolin, Dylan, Maïrame, Côme, Sonhibou, Sarah, Hala, Maxime'
release = '1.0.0'

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx_markdown_builder',
]

# Format Google pour les docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = False

# Mock imports
autodoc_mock_imports = ['tensorflow', 'keras', 'Bio', 'pandas', 'numpy']

templates_path = ['_templates']
exclude_patterns = ['_build']
language = 'fr'

# -- HTML output -------------------------------------------------------------
html_theme = 'sphinx_rtd_theme'
html_title = 'M2FOLD Documentation'

# -- LaTeX/PDF output --------------------------------------------------------
latex_elements = {
    'papersize': 'a4paper',
    'pointsize': '11pt',
}

latex_documents = [
    ('index', 'm2fold.tex', 'M2FOLD - Documentation Technique',
     'Équipe M2 Bioinformatique Nantes', 'manual'),
]
