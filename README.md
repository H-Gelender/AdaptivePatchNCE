# AdaptivePatchNCE

Projet de traduction d'images histologiques HE vers IHC avec CycleGAN et une loss expérimentale sur les distributions d'activations des discriminateurs.

## Installation et données

Le projet utilise Python 3.11 ou supérieur et [uv](https://docs.astral.sh/uv/) ; `.python-version` sélectionne Python 3.13 pour l'environnement de développement. Installer les dépendances avec `uv sync`, puis placer les images PNG appariées sous `data/BCI_dataset/{HE,IHC}/{train,test}/`. Les images d'une paire doivent porter le même nom. `make preprocess` découpe les images en tuiles dans `data/processed/` ; les paramètres sont dans [preprocessing-conf.yaml](src/preprocessing/preprocessing-conf.yaml).

Sous Windows et Linux, `uv sync` installe les versions CUDA 13.2 de PyTorch et torchvision depuis l'index officiel PyTorch ; un pilote NVIDIA compatible est nécessaire pour utiliser le GPU. L'installation télécharge plusieurs gigaoctets. Vérifier la détection avec :

```bash
uv run python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU disponible:', torch.cuda.is_available())"
```

Avec `accelerator: auto`, Lightning sélectionne le GPU s'il est disponible et sinon le CPU. Pour imposer le GPU et obtenir une erreur au lieu d'un basculement sur CPU, régler `accelerator: gpu` dans [training_config.yaml](src/training/training_config.yaml).

### Recherche d'hyperparamètres avec Optuna

```bash
make optuna STAGE=1
make optuna STAGE=2
make optuna STAGE=3
make optuna STAGE=4
# Exemple pour ajouter 5 essais à l'étape 1 :
uv run python -m src.training.optuna_search --stage 1 --n-trials 5
```

Le banc utilise [optuna_config.yaml](src/training/optuna_config.yaml) et lance une étape à la fois. Par défaut : 30 essais pour les paramètres globaux, 40 pour les rythmes des blocs, 40 pour leurs losses locales et 20 pour le gel différé. Chaque commande ajoute ce nombre d'essais à l'étape correspondante. Une étape suivante reprend automatiquement les paramètres du meilleur essai terminé de la précédente ; pour choisir un autre essai terminé, ajouter `--from-trial <numéro>` à la commande Python. L'essai parent est ensuite fixé pour permettre la reprise de l'étape.

Chaque essai dure au maximum 10 époques. Le FID est évalué toutes les 2 époques sur un sous-ensemble fixe de 128 paires de validation au maximum. Le pruner médian d'Optuna peut interrompre les essais à partir de l'époque 4 ; par défaut il attend aussi 5 essais terminés avant d'élaguer. Il n'y a pas d'arrêt anticipé à patience fixe dans ce banc. L'objectif est le **FID minimal** parmi les validations respectant `ssim_min` ; la valeur, le SSIM, le PSNR et la WD correspondent à cette même époque et sont enregistrés pour l'essai. Les validations sous le seuil ne sont pas soumises au pruner. Un essai sans validation admissible est élagué. `ssim_min: 0.0` est provisoire : le fixer à partir d'une baseline mesurée sur le même sous-ensemble avant de l'interpréter comme une contrainte utile.

L'étape 1 varie les taux d'apprentissage des générateurs et discriminateurs, `beta1` et les poids des losses globales. L'étape 2 varie, par bloc, la période, la phase calculée par modulo, le multiplicateur de taux d'apprentissage et le cumul des gradients. L'étape 3 varie la loss locale et son poids. L'étape 4 teste le gel de chaque bloc après 3 ou 6 époques, ou l'absence de gel ; les blocs homologues de `G_A` et `G_B` partagent leurs réglages. Les paramètres des convolutions internes ne sont pas recherchés individuellement.

Avec l'accumulation, chaque bloc cumule les gradients entre deux mises à jour et les moyenne selon le nombre d'images, puis les applique quand sa période et sa phase l'autorisent. Les losses locales ne sont calculées qu'aux pas actifs ; leur contribution est donc aussi moyennée sur la fenêtre d'accumulation. Les gradients en attente sont abandonnés si le bloc est gelé ou si l'essai s'arrête avant son prochain pas. Le gel après l'époque 3 laisse le bloc entraînable pendant les époques 1 à 3 et le bloque à partir de l'époque 4. La CKA est désactivée par défaut pendant ces essais.

Le FID utilise les features Inception v3 2048 dimensions de `torch-fidelity` : le premier lancement télécharge ses poids préentraînés. Le nombre limité de tuiles de validation peut rendre le FID instable, et Inception n'est pas spécialisé en histologie. La WD correspond ici à la moyenne, sur les canaux RGB, des distances de Wasserstein 1D entre les histogrammes d'intensité à 256 classes de l'ensemble des images générées et cibles, dans `[0, 1]`. Elle ignore la disposition spatiale et ne mesure pas directement la fidélité des structures. Ces deux métriques comparent des distributions ; le SSIM compare les images appariées. Augmenter le nombre d'essais et confirmer les configurations candidates sur plusieurs graines et sur le jeu test indépendant avant de conclure.

Chaque étape dispose de son propre dossier `outputs/optuna/<study_name>/stage_<n>_<nom>/`, avec son journal `study.log`, `trials.csv`, la configuration complète du meilleur essai dans `best_options.json` et les métriques et courbes de chaque essai. **Aucun checkpoint n'est enregistré pendant la recherche** : il faudra réentraîner une configuration sélectionnée pour obtenir un modèle sauvegardé. Les études créées par l'ancien banc multiobjectif restent intactes et ne sont pas reprises par ces étapes. Pour modifier la configuration scientifique après le début d'une étape, choisir un nouveau `study_name` ; le banc vérifie une empreinte pour éviter de mélanger des essais non comparables.

Après une interruption, `--n-trials` désigne le nombre d'essais supplémentaires, pas le total cible. Si un essai est resté marqué `RUNNING`, et seulement après avoir vérifié qu'aucun autre processus de cette étude ne tourne, l'option `--retry-interrupted` le marque en échec puis le remet en attente avec les mêmes paramètres. Il repart de la première époque puisqu'aucun checkpoint n'est conservé.

## Entraînement

```bash
make preprocess
make test       # Un batch d'entraînement et un batch de validation
make train
```

L'entraînement utilise `lightning.Trainer` et deux optimiseurs manuels pour les générateurs et les discriminateurs. La validation est constituée à partir du split `train` : les tuiles issues d'une même image source restent dans le même ensemble. Le split `test` reste disponible pour une évaluation indépendante, qui n'est pas encore automatisée. La fraction de validation, la graine et la limite de tuiles sont configurables dans [training_config.yaml](src/training/training_config.yaml). Les comparaisons supposent des données et une configuration identiques ; le regroupement utilise le suffixe `_tile_ligne_colonne` produit par le prétraitement.

### Paires HE/IHC et choix des pertes

Les images HE et IHC appariées proviennent de coupes d'un même tissu, mais elles ne sont pas exactement superposables : des cellules ou des structures peuvent être décalées, apparaître ou disparaître d'une coupe à l'autre. Le nom commun permet d'associer les images et les crops sont prélevés aux mêmes coordonnées ; cela ne garantit pas une correspondance exacte pixel par pixel.

**Choix à préserver : ne pas imposer pendant l'entraînement une loss directe pixel par pixel ou un SSIM direct entre l'IHC générée et l'IHC réelle associée.** Une telle contrainte pénaliserait aussi les différences dues aux coupes, et pourrait inciter le modèle à reproduire des structures absentes de l'image HE. Toute modification de ce choix doit tenir compte de cette limite des données.

L'IHC réelle associée participe néanmoins à l'entraînement : le discriminateur apprend à distinguer les images IHC réelles des images générées. Lorsque `lambda_embedding` est non nul, la loss d'embedding compare aussi, pour chaque paire, les moyennes et écarts types par canal des activations du discriminateur ; elle ne compare pas les structures position par position. Les losses de cycle, y compris les losses globales de contenu et de SSIM lorsqu'elles sont activées, comparent chaque image reconstruite après le cycle à son image d'origine. Les losses locales comparent quant à elles les activations de l'image d'origine et de sa reconstruction.

En validation, le SSIM et le PSNR comparent directement l'IHC générée à l'IHC associée. Ils sont donc sensibles aux décalages et aux structures différentes entre coupes : leur valeur ne mesure pas uniquement les erreurs du modèle. Le SSIM peut servir à sélectionner un checkpoint, mais ne transmet pas directement de gradient pendant cette validation.

À chaque lecture d'une tuile d'entraînement, une zone carrée de 256 × 256 pixels est choisie aléatoirement et découpée aux mêmes coordonnées dans les images HE et IHC. Les pixels ne sont pas redimensionnés et aucun fichier supplémentaire n'est créé. Une seule zone est tirée par tuile et par lecture : les quatre quarts ne sont pas systématiquement parcourus à chaque époque. `crop_size` est modifiable dans la configuration (`null` désactive le découpage). La validation utilise les tuiles complètes pour conserver une évaluation stable.

Les sorties de chaque lancement sont placées dans un dossier `outputs/<nom>/version_<n>/` : métriques moyennées par époque dans `metrics.csv` et exemples de validation dans `samples/`. Le smoke test utilise le mode rapide de Lightning et ne sauvegarde pas de checkpoint. Le meilleur checkpoint selon le SSIM et le dernier checkpoint sont enregistrés dans `checkpoints/<nom>/version_<n>/`. Pour reprendre un entraînement, renseigner `resume_from` avec le chemin d'un fichier `.ckpt` : Lightning restaure les réseaux, les optimiseurs, les schedulers et l'état des callbacks. Les anciennes sauvegardes séparées `.pth` ne sont pas directement compatibles. La reprise ne restaure pas l'historique du pool d'images générées.

Les normes L2 des gradients des cinq blocs de chaque générateur sont enregistrées dans `metrics.csv` sous `train/grad_A/<bloc>` et `train/grad_B/<bloc>`. Pour chaque bloc, la norme porte sur l'ensemble de ses paramètres et inclut les contributions des losses globales et locales. La valeur enregistrée est la moyenne des batches où ce bloc est actif, pondérée par la taille du batch ; un bloc inactif ne contribue pas de zéro à la moyenne. Le graphique `gradients.png` est mis à jour au début de l'époque suivante et à la fin de l'entraînement. Les anciens entraînements ne contiennent pas ces mesures et ne peuvent pas produire ces courbes rétroactivement.

### Similarité des blocs avec CKA

Pendant `make train`, une matrice CKA est calculée sur les paires de validation à la fin de chaque époque. Les fichiers `cka.png`, `cka.csv` et `metadata.json` sont enregistrés dans `outputs/<nom>/version_<n>/cka/epoch_<n>/`. Les courbes de gradients restent dans `gradients.png` et `metrics.csv` du même dossier. Les résultats d'une époque sont disponibles après sa validation ; les graphiques de gradients sont actualisés au début de l'époque suivante et en fin d'entraînement.

Dans [training_config.yaml](src/training/training_config.yaml), `cka_enabled` active cette analyse, `cka_every_n_epochs` règle sa fréquence, `cka_max_samples` limite le nombre de paires et `cka_pool_size` la taille de la grille de pooling. Par défaut : toutes les époques, 128 paires au maximum et une grille 4 × 4. Le calcul ajoute deux passages de générateur par batch retenu et peut donc ralentir la validation ; augmenter la période ou réduire le nombre de paires permet de limiter ce coût. Il est ignoré lors du smoke test et si la validation contient moins de quatre paires. Pour le moment, l'analyse pendant l'entraînement utilise un seul processus.

Pour analyser séparément un checkpoint Lightning existant après son enregistrement :

```bash
uv run python -m src.training.cka checkpoints/bci_cyclegan/version_5/last.ckpt --max-samples 128
```

L'outil crée `cka.png`, `cka.csv` et `metadata.json` dans `outputs/cka/<version>/<checkpoint>/`. `--output <dossier>` choisit une autre destination, `--device cpu` évite d'utiliser le GPU, et `--batch-size` règle le nombre d'images traitées simultanément. Il utilise la configuration enregistrée dans le checkpoint pour reconstruire le sous-ensemble de validation, puis prend au maximum 128 paires par défaut. Les données doivent être présentes et inchangées pour retrouver le même ensemble. Les checkpoints produits avant le découpage actuel des blocs peuvent être incompatibles.

La carte compare les cinq blocs de chaque générateur, y compris les comparaisons entre `G_A` et `G_B` sur les images HE/IHC appariées. Chaque carte d'activation est moyennée sur une grille spatiale 4 × 4 (`--pool-size` permet de la modifier), puis les représentations de tous les exemples sont comparées par **CKA linéaire**, à l'aide de matrices de Gram centrées. Une valeur proche de 1 indique que les blocs organisent de manière similaire les exemples retenus, pas que leurs sorties ou leur qualité sont identiques. Les valeurs sont indéfinies si une représentation ne varie pas entre les images ; elles apparaissent en gris. L'estimateur utilisé est biaisé : les scores, surtout sur peu de paires ou des tuiles corrélées d'une même image, doivent être interprétés avec prudence et comparés avec les mêmes données et réglages. La méthode est décrite par [Kornblith et al., 2019](https://proceedings.mlr.press/v97/kornblith19a.html).

## Modèle

La configuration dans [model_config.yaml](src/model/model_config.yaml) utilise des générateurs ResNet à six blocs, des discriminateurs PatchGAN et une loss adversariale LSGAN. `lambda_embedding: 1.0` active la loss d'embeddings ; `0.0` la désactive. Les résultats des expériences précédentes et leurs limites sont documentés dans [l'ADR 001](doc/adr-001-cyclegan-embedding-loss.md). Ils ont été obtenus avec l'ancienne séparation des données et ne sont donc pas directement comparables aux nouveaux entraînements.

Le compte rendu de l'architecture en blocs, des pertes locales et de l'essai à plusieurs rythmes est disponible dans [l'ADR 002](doc/adr-002-cyclegan-blocs-et-apprentissage-multirythme.md).

### Architecture du CycleGAN

Avec la configuration actuelle, le domaine A correspond à HE et le domaine B à IHC. Les deux générateurs ont la même architecture et des poids distincts. Chaque discriminateur évalue une carte de patches de son domaine cible.

```mermaid
flowchart LR
    A["Image réelle A · HE"] --> GA["G_A : HE → IHC"]
    GA --> FB["Image générée B"]
    FB --> GB["G_B : IHC → HE"]
    GB --> RA["Reconstruction A"]
    B["Image réelle B · IHC"] --> GB2["G_B : IHC → HE"]
    GB2 --> FA["Image générée A"]
    FA --> GA2["G_A : HE → IHC"]
    GA2 --> RB["Reconstruction B"]
    B --> DA["D_A : PatchGAN IHC"]
    FB --> DA
    A --> DB["D_B : PatchGAN HE"]
    FA --> DB
```

`G_A` et `G_B` apparaissent deux fois dans le schéma pour représenter les deux passages des cycles : chaque paire partage les mêmes poids. Les losses de cycle comparent A à sa reconstruction et B à sa reconstruction.

### Détail d'un générateur

Pour un crop d'entraînement RGB de **256 × 256**, avec `ngf: 16`, `norm: instance` et `netG: resnet_6blocks` :

| Bloc | Couches principales | Sortie (canaux × hauteur × largeur) | Loss locale | Période |
| --- | --- | --- | --- | --- |
| Entrée | Image normalisée dans `[-1, 1]` | 3 × 256 × 256 | — | — |
| `encoder_low_features` | Conv 7 × 7, puis conv 3 × 3 à stride 2 ; instance norm et ReLU | 32 × 128 × 128 | `gradient`, poids 0,1 | 1 batch |
| `encoder_high_features` | Conv 3 × 3 à stride 2, instance norm, ReLU | 64 × 64 × 64 | `embedding_distribution`, poids 0,1 | 2 batches |
| `bottleneck` | 6 blocs résiduels, chacun avec 2 convolutions 3 × 3 | 64 × 64 × 64 | `feature_matching`, poids 0,1 | 4 batches |
| `decoder_high_features` | Conv transposée 3 × 3 à stride 2, instance norm, ReLU | 32 × 128 × 128 | `embedding_distribution`, poids 0,1 | 2 batches |
| `decoder_low_features` | Conv transposée 3 × 3 à stride 2, puis conv 7 × 7 et Tanh | 3 × 256 × 256 | `edge`, poids 0,1 | 1 batch |

Le dropout est désactivé. Les dimensions et les réglages ci-dessus reflètent les fichiers de configuration actuels. Chaque PatchGAN utilise `ndf: 16` : trois convolutions à stride 2, une convolution à stride 1 pour produire les features, puis une dernière convolution qui produit la carte de scores. Pour une entrée de 256 × 256, cette carte comporte **1 × 30 × 30** scores.

### Déroulement d'un batch d'entraînement

```mermaid
flowchart TD
    DATA["Batch HE et IHC"] --> TRANS["Traduire A → B et B → A"]
    TRANS --> CYCLE["Reconstruire A → B → A et B → A → B"]
    TRANS --> ADV["Loss adversariale et distributions des features des discriminateurs"]
    CYCLE --> GLOBAL["Loss L1 du cycle et SSIM global"]
    CYCLE --> LOCAL["Losses locales sur les features de chaque bloc actif"]
    ADV --> GLOSS["Loss totale des générateurs"]
    GLOBAL --> GLOSS
    LOCAL --> GLOSS
    GLOSS --> GSTEP["Adam générateurs : mise à jour des blocs selon période et phase"]
    GSTEP --> DLOSS["Loss des discriminateurs : images réelles et images générées du pool"]
    DLOSS --> DSTEP["Adam discriminateurs : mise à jour"]
    DSTEP --> COUNT["Incrémenter le compteur de batches"]
```

1. `lightning.Trainer` transmet un batch aux deux générateurs ; leurs sorties alimentent les cycles et les discriminateurs.
2. La loss des générateurs additionne la loss adversariale LSGAN, les losses de cycle L1 (`lambda_A = lambda_B = 10`), la loss de distribution des embeddings des discriminateurs (`lambda_embedding = 1`), le SSIM sur les reconstructions (poids `0,1`) et les losses locales pondérées. La loss d'identité est désactivée (`lambda_identity = 0`).
3. Les générateurs partagent un optimiseur Adam à groupes de paramètres. Un bloc n'est mis à jour que lorsque `compteur_de_batches % période == phase` ; les phases actuelles valent toutes 0. Les gradients des blocs inactifs sont ignorés, sans accumulation.
4. Les discriminateurs sont ensuite mis à jour par un second Adam, avec les images réelles et des images générées issues des pools. Leurs losses adversariales sont moyennées entre réel et généré.
5. En fin d'époque, Lightning calcule le SSIM et le PSNR de validation pour A → B, ajuste le scheduler et utilise le SSIM pour le checkpoint et l'arrêt anticipé. Les réglages actuels sont dans [training_config.yaml](src/training/training_config.yaml).

Chaque générateur expose cinq blocs dans `blocks` : `encoder_low_features`, `encoder_high_features`, `bottleneck`, `decoder_high_features` et `decoder_low_features`. Les blocs bas niveau sont proches de l'image ; les blocs haut niveau sont proches du bottleneck. `BlockConfig` et `BlockSpec`, validés par Pydantic, décrivent leurs réglages et couches. Le `Block` PyTorch transmet son entrée sans conserver les tenseurs entre deux appels.

Le module [losses.py](src/model/losses.py) rassemble les objectifs. La configuration `blocks` dans [model_config.yaml](src/model/model_config.yaml) définit pour chaque bloc sa loss locale (`feature_matching`, `embedding_distribution`, `gradient`, `edge` ou `none`), son poids, sa période, sa phase, et éventuellement son `lr` et `requires_grad`. Ces pertes comparent les activations d'une image à celles de sa reconstruction après le cycle : la cible est détachée et chaque loss locale ne propage son gradient que dans son propre bloc. `feature_matching` compare les cartes point par point ; `embedding_distribution` compare leurs moyennes et écarts types ; `gradient` compare les différences spatiales signées et `edge` leur amplitude. `cycle_features` est un alias de `feature_matching`.

La configuration propose des gradients et contours près de l'image, des distributions dans les couches profondes et du feature matching au bottleneck. `global_losses` permet en complément de comparer les images reconstruites avec une loss de contenu L1, SSIM, de gradients ou de contours. Le SSIM est actuellement activé avec un poids de `0,1` ; les autres pertes additionnelles sont désactivées et le L1 du cycle reste déjà actif via `lambda_A` et `lambda_B`. Le SSIM utilise la plage d'image `[-1, 1]`, et n'est donc pas appliqué directement aux features de plage non bornée. Les choix et poids proposés sont expérimentaux, à comparer à une référence sans ces pertes.

Les deux générateurs utilisent un seul Adam, avec un groupe de paramètres par paire de blocs homologues et un état Adam propre à chaque paramètre. Un bloc est mis à jour si `batch % period == phase` : les gradients locaux et globaux des autres blocs sont alors ignorés pour ce pas, sans accumulation. Le compteur de batches est conservé dans les checkpoints. Les périodes proposées sont de 1, 2 et 4 batches selon la profondeur. Les noms des paramètres et le compteur ayant changé, les checkpoints issus de l'ancienne architecture ne peuvent pas être repris directement.
