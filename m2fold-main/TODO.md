# TODO — Feuille de Route du Projet

---

## Corrections de bugs critiques

- **Agrégation sphérique des acides aminés :** Le modèle agrège systématiquement les acides aminés en forme sphérique. L'entraînement doit être ajusté pour mieux prendre en compte les **distances inter-résidus**.

---

## Entraînement & architecture

- **Dataset élargi :** Entraîner sur un dataset plus large (ex. : PDB complet, UniRef50) et enregistrer plusieurs modèles selon leur **taille et spécialité** (protéines courtes, protéines membranaires, complexes multi-chaînes...).

- **Support GPU configurable :** Permettre à l'utilisateur de spécifier le **nombre de CPUs** et d'activer/désactiver l'accélération **GPU (CUDA/ROCm)** via un argument CLI.

---

## Infrastructure & DevOps

- **Pipeline CI/CD complète :** Finaliser la CI/CD pour qu'elle couvre l'intégralité du logiciel et son plugin Galaxy (tests d'intégration, tests limites, linting, packaging automatique).
- **Serveur de prédiction hébergé localement :** Mettre en place une machine virtuelle et un serveur permettant de réaliser des prédictions via un **site web hébergé en interne**, exploitant les ressources locales ou celles de l'utilisateur.


---

## Distribution & Interface Utilisateur

- **Package PyPI :** Publier un package pip sur **PyPI** et proposer une interface utilisateur légère (CLI + optionnellement une WebUI minimaliste).
- **Support de formats d'entrée variés :** Prise en charge de **FASTA, FASTQ, CSV** et d'autres formats de séquences comme inputs de prédiction.

---

## Évaluation & Benchmarking

- **Comparaison contre l'état de l'art :** Effectuer un benchmark contre **AlphaFold2** et **OpenFold** sur des jeux de données standards (CASP14/15, CAMEO).
- **Métriques de qualité structurale :** Implémenter et rapporter des métriques standardisées : **TM-score, GDT-TS, lDDT, RMSD** directement à l'utilisateur.
- **Rapport de benchmark public :** Publier les résultats de benchmark dans le dépôt Git (fichier `BENCHMARKS.md`) pour assurer la transparence et la reproductibilité.

---

## Science Ouverte & Principes FAIR

*Conformément à la politique de science ouverte et au principe FAIR (Findable, Accessible, Interoperable, Reusable) :*

- **DOI & archivage long terme :** Déposer les versions stables sur **Zenodo** pour obtenir un DOI citable, garantissant la **pérennité et la traçabilité** du projet.
- **Datasets publics & versionnés :** Publier les datasets d'entraînement et de validation sur des plateformes open data (**Hugging Face Datasets**), avec versionning et métadonnées FAIR.
- **Préprint & publication scientifique :** Rédiger un article décrivant la méthode et les résultats, à soumettre à un journal en accès ouvert.

---


