# M2FOLD : La solution ouverte et commode pour la prédiction de repliements.

## Introduction <a name="introduction"></a>
Ce logiciel à été réalisé par **Les Alternants du Master 2 Bioinformatique de Nantes** pour un projet de Science ouverte et pratiques FAIR.
Il a pour but de prédire la structure de séquences protéiques à partir d'un fichier.cif, tout en étant open source et ré-utilisable.

### Auteurs et collaborateurs
- DIOUF Sonhibou
- SY Néné Maïrame
- Fridolin HOUNNONDAHO
- BIEDRZYCKI Maxime
- MARTIN Côme
- RÉMY Dylan
- GUITTENY Sarah
- JABAR Hala
- et le professeur TELETCHEA Stéphane

## Architecture Prédictive de Structures Protéiques : OpenFold

Ce projet vise à mettre en place un prédicteur de structures protéiques en s'appuyant sur les avancées majeures de l'IA, récompensées par le **Prix Nobel de Chimie 2024**, à travers les modèles **AlphaFold** et son homologue open-source **OpenFold**.

Veuillez consulter [M2FOLD-Manuel_&_Méthodologie.ipynb](M2FOLD-Manuel_&_Méthodologie.ipynb) pour avoir des détails sur le workflow ainsi que le **manuel utilisateur et tutoriels**.
Veuillez noter que la visualisation du notebook jupyter par GitLab amène des erreurs. Pour avoir la version authentique, installez [Jupyter](https://jupyter.org/) ou son extension vscode.

## Plugin Galaxy

Un plugin Galaxy est en cours de développement pour permettre l'exécution de M2FOLD via l'interface web Galaxy. Voir [galaxy/README.md](galaxy/README.md) pour la documentation complète du plugin.

## Licences

- **Code source** : [GPL v3](LICENSE)
- **Documentation** : [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt)
- **Données** : [CC BY 4.0](LICENSES/CC-BY-4.0.txt)
- **Modèle pré-entraîné** : [Apache 2.0](LICENSES/Apache-2.0.txt)

SPDX-License-Identifier: GPL-3.0-or-later
