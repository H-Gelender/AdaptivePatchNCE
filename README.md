# AdaptivePatchNCE

Expérimentations de traduction d'images histologiques H&E vers IHC : CycleGAN, automates cellulaires neuronaux (NCA) et perte PatchNCE. Ce dépôt conserve le code et les décisions prises au cours des essais. Les données, checkpoints et sorties d'entraînement ne sont pas inclus.

## Bilan : l'approche actuelle ne donne pas un résultat visuel satisfaisant

Les variantes NCA essayées préservent une partie de la structure, mais aucune n'a produit une amélioration visuelle convaincante et reproductible de la coloration IHC. Les sorties restent souvent trop sombres ou grisâtres, avec des couleurs peu fidèles ; le marquage IHC n'est pas reproduit de manière satisfaisante. Une amélioration ponctuelle du FID ne suffit donc pas à valider ces images. La piste NCA/PatchNCE est mise de côté en attendant une nouvelle perspective.

L'objectif initial était de dépasser les résultats publiés pour UNIStainNet : FID 34,6, KID 6,5 et SSIM 0,54. **Ce résultat n'a pas été atteint.** Les mesures ci-dessous ne sont pas directement comparables à ces chiffres sans reprendre exactement le même jeu de données, la même séparation et le même protocole de calcul. Le léger décalage entre les coupes H&E et IHC limite également l'interprétation du SSIM et du PSNR.

### Ce qui a été essayé

- **Reconstruction IHC par NCA :** le modèle apprend à recopier l'image. Une évaluation rapporte une L1 de 0,02111 et un SSIM de 0,97663 après 500 steps, puis une L1 de 0,00383 et un SSIM de 0,99884 après 4 500 steps. Cela valide une capacité de reconstruction, pas la traduction H&E vers IHC.
- **Cycle NCA :** une perte de cycle compare l'image reconstruite à l'image d'origine de son propre domaine. Le meilleur FID observé dans cet essai est de 135,39 au step 1 000 ; il remonte à 166,93 au step 1 500. La qualité visuelle reste insuffisante.
- **PatchNCE et variantes hiérarchiques :** les essais MedNCA et GRU ont obtenu respectivement des meilleurs FID de 167,80 et 162,62, à des steps différents. L'ajout d'embeddings d'étape et la réduction du poids de PatchNCE n'ont pas résolu le problème de rendu.
- **Essais contrôlés :** quatre variantes ont été entraînées pendant 1 500 steps pour examiner les moments couleur, la taille des patches, les embeddings et le poids de PatchNCE. Les résultats fluctuent et les images ne montrent pas d'amélioration visuelle convaincante.

À 1 500 steps, sur la validation utilisée pour ces essais :

| Variante | FID ↓ | SSIM ↑ | PSNR ↑ |
| --- | ---: | ---: | ---: |
| Sans embeddings, poids PatchNCE 1 | 182,60 | 0,395 | 16,22 |
| Référence : embeddings, poids PatchNCE 0,25 | 201,48 | 0,454 | 17,66 |
| Référence + moments couleur | 267,02 | 0,452 | 16,97 |
| Référence, patches 128 × 128 | 195,62 | 0,384 | 15,41 |
| Embeddings, poids PatchNCE 1 | 215,95 | 0,363 | 15,39 |
| Sans embeddings, poids PatchNCE 0,25 | 214,57 | 0,452 | 17,50 |

Ces valeurs correspondent à une seule graine et à 128 tuiles issues de 114 images sources. Elles sont utiles pour comprendre ces essais, mais ne permettent pas d'établir une amélioration robuste ni une fidélité biologique. Les sorties générées et les checkpoints restent locaux. Les décisions et détails expérimentaux sont documentés dans les ADR du dossier [`doc/`](doc/).

## Principe des pertes

Le générateur traduit H&E vers IHC et un discriminateur évalue le domaine cible. Selon la configuration, le modèle utilise aussi une perte PatchNCE sur des caractéristiques ou une perte de cycle qui reconstruit l'image d'origine. Aucune MSE supervisée ne compare directement l'IHC générée à l'IHC réelle correspondante pendant l'entraînement. SSIM et PSNR sont utilisés pour l'évaluation, avec les réserves liées au décalage des images.

## Organisation

```text
src/
  model/
    cyclegan/          Composants CycleGAN
    nca/               Automates et reconstruction
    nca_translation/   Modèles de traduction NCA et PatchNCE
  preprocessing/       Préparation des images et contours
  training/
    common/            Outils partagés
    cyclegan/          Entraînement CycleGAN
    nca/               Entraînement de reconstruction NCA
    nca_translation/   Entraînement et évaluation de traduction NCA
    experiments/       Configurations des expériences
doc/                   Décisions et illustrations sélectionnées
```

Les configurations YAML sous `src/training/` règlent les chemins, la durée et les paramètres des essais. Adapter les chemins des données à son environnement avant toute exécution. Le nombre de steps par époque se règle dans la configuration NCA ; les sorties et les checkpoints sont enregistrés localement.

Depuis la racine du projet, les points d'entrée correspondant aux expériences sont :

```bash
# Reconstruction IHC : identité ou altération selon la configuration
uv run python -m src.training.nca.train_nca --config src/training/med_nca_config.yaml

# Traduction H&E vers IHC : cycle, PatchNCE ou variantes GRU
uv run python -m src.training.nca_translation.train_nca_cycle --config src/training/nca_cycle_config.yaml
```

Les fichiers `nca_patchnce_config.yaml`, `nca_gru_patchnce_config.yaml`, `nca_gru_hybrid_config.yaml` et `nca_gru_stepemb_config.yaml` sélectionnent les variantes de traduction documentées ci-dessus. Les quatre configurations du dossier `experiments/` correspondent aux essais contrôlés de l'ADR 008. Ces commandes lancent un entraînement ; elles ne sont pas nécessaires pour lire les résultats.

Les fichiers de dépendances et le `Makefile` à la racine décrivent l'installation et les commandes disponibles. Les jeux de données, fichiers de journal et sorties volumineuses ne font pas partie des résultats versionnés de ces expériences.

## Historique des décisions

- [ADR 003 — Reconstruction et couleur avec MedNCA](doc/adr-003-med-nca-reconstruction-couleur.md)
- [ADR 004 — Traduction NCA et PatchNCE](doc/adr-004-nca-translation-patchnce.md)
- [ADR 005 — NCA hiérarchique avec porte GRU](doc/adr-005-hierarchical-gru-nca.md)
- [ADR 006 — Cycle et PatchNCE](doc/adr-006-nca-cycle-patchnce.md)
- [ADR 007 — Embeddings d'étape et poids PatchNCE](doc/adr-007-step-embeddings-nce.md)
- [ADR 008 — Essais contrôlés sur la couleur](doc/adr-008-controlled-color-tests.md)
