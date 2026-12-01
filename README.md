# AdaptivePatchNCE

Projet de traduction d'images histologiques HE vers IHC avec CycleGAN et une loss expérimentale sur les distributions d'activations des discriminateurs.

## Installation et données

Le projet utilise Python 3.11 ou supérieur et [uv](https://docs.astral.sh/uv/). Installer les dépendances avec `uv sync`, puis placer les images PNG appariées sous `data/BCI_dataset/{HE,IHC}/{train,test}/`. Les images d'une paire doivent porter le même nom. `make preprocess` découpe les images en tuiles dans `data/processed/` ; les paramètres sont dans [preprocessing-conf.yaml](src/preprocessing/preprocessing-conf.yaml).

## Entraînement

```bash
make preprocess
make test       # Un batch d'entraînement et un batch de validation
make train
```

L'entraînement utilise `lightning.Trainer` et deux optimiseurs manuels pour les générateurs et les discriminateurs. La validation est constituée à partir du split `train` : les tuiles issues d'une même image source restent dans le même ensemble. Le split `test` reste disponible pour une évaluation indépendante, qui n'est pas encore automatisée. La fraction de validation, la graine et la limite de tuiles sont configurables dans [training_config.yaml](src/training/training_config.yaml). Les comparaisons supposent des données et une configuration identiques ; le regroupement utilise le suffixe `_tile_ligne_colonne` produit par le prétraitement.

Les sorties de chaque lancement sont placées dans un dossier `outputs/<nom>/version_<n>/` : métriques moyennées par époque dans `metrics.csv` et exemples de validation dans `samples/`. Le smoke test utilise le mode rapide de Lightning et ne sauvegarde pas de checkpoint. Le meilleur checkpoint selon le SSIM et le dernier checkpoint sont enregistrés dans `checkpoints/<nom>/version_<n>/`. Pour reprendre un entraînement, renseigner `resume_from` avec le chemin d'un fichier `.ckpt` : Lightning restaure les réseaux, les optimiseurs, les schedulers et l'état des callbacks. Les anciennes sauvegardes séparées `.pth` ne sont pas directement compatibles. La reprise ne restaure pas l'historique du pool d'images générées.

## Modèle

La configuration dans [model_config.yaml](src/model/model_config.yaml) utilise des générateurs ResNet à six blocs, des discriminateurs PatchGAN et une loss adversariale LSGAN. `lambda_embedding: 1.0` active la loss d'embeddings ; `0.0` la désactive. Les résultats des expériences précédentes et leurs limites sont documentés dans [l'ADR 001](doc/adr-001-cyclegan-embedding-loss.md). Ils ont été obtenus avec l'ancienne séparation des données et ne sont donc pas directement comparables aux nouveaux entraînements.
