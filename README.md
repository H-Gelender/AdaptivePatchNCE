# AdaptivePatchNCE

Projet de traduction d'images histologiques HE vers IHC avec CycleGAN. Le modèle apprend également la traduction IHC vers HE et propose une loss expérimentale sur les distributions d'embeddings des discriminateurs.

## Installation

Le projet utilise Python 3.11 ou supérieur et [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Données

Par défaut, placer les images PNG appariées dans l'arborescence suivante. Les images HE et IHC d'une même paire doivent porter le même nom.

```text
data/BCI_dataset/
├── HE/
│   ├── train/
│   └── test/
└── IHC/
    ├── train/
    └── test/
```

Le prétraitement découpe les images en tuiles de 512 × 512 pixels dans `data/processed/`. Les chemins, les splits et la taille des tuiles sont configurables dans [preprocessing-conf.yaml](src/preprocessing/preprocessing-conf.yaml).

## Utilisation

Exécuter les commandes depuis la racine du dépôt.

```bash
make preprocess  # Créer les tuiles
make vis         # Visualiser une paire et ses tuiles
make test        # Entraîner et valider sur un batch pendant une époque
make train       # Lancer l'entraînement
```

`make all` exécute successivement le prétraitement, le test rapide et l'entraînement. Le test rapide utilise le même nom d'expérience que l'entraînement et écrit dans les mêmes dossiers de résultats et de checkpoints.

L'entraînement utilise au maximum 1 000 tuiles sélectionnées aléatoirement pour chacun des ensembles d'entraînement et de validation. Le split `test` sert à la validation, à l'arrêt anticipé et à la sélection du meilleur checkpoint. Les paramètres d'entraînement figurent dans [training_config.yaml](src/training/training_config.yaml).

## Modèle et résultats

La configuration actuelle utilise des générateurs ResNet à 6 blocs, des discriminateurs PatchGAN et une loss adversariale LSGAN. Dans [model_config.yaml](src/model/model_config.yaml), `lambda_embedding: 1.0` active la loss d'embeddings. Utiliser `0.0` pour retrouver le CycleGAN de référence.

Pour le nom d'expérience par défaut `bci_cyclegan`, les fichiers produits comprennent :

- `outputs/bci_cyclegan/history.csv` pour les losses et les métriques PSNR et SSIM.
- `outputs/bci_cyclegan/samples/` pour les images HE, IHC générées et cibles du premier batch de validation.
- `outputs/bci_cyclegan/embeddings/` pour les distributions d'activations du premier batch lorsque la loss d'embeddings est active.
- `outputs/bci_cyclegan/curves.png` pour les courbes d'entraînement, enregistrées toutes les 10 époques ou à l'arrêt anticipé.
- `checkpoints/bci_cyclegan/` pour les poids des réseaux.

Les nouveaux entraînements ajoutent des lignes à l'historique existant et peuvent remplacer les images et les checkpoints de même nom. Le nom de l'expérience et la fréquence de sauvegarde sont configurables dans le fichier d'entraînement.

La classe de base hérite de `LightningModule` et utilise le résumé de modèle de Lightning. La boucle CycleGAN actuelle utilise son propre entraînement.

Les premiers essais ont atteint un meilleur SSIM de validation de 0,5749 pour la référence et de 0,4896 avec la loss d'embeddings. Les sous-ensembles de validation ont été tirés aléatoirement. Les résultats et les limites de cette comparaison sont détaillés dans [l'ADR 001](doc/adr-001-cyclegan-embedding-loss.md).
