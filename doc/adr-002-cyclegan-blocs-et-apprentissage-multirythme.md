# ADR 002 — CycleGAN en blocs et apprentissage à plusieurs rythmes

Date : 1 décembre 2026
Statut : expérimental

## Contexte

L'objectif reste la traduction d'images histologiques HE vers IHC. Les premiers essais du CycleGAN et de la loss d'embeddings n'ont pas donné des résultats visuels suffisamment satisfaisants ; ils sont décrits dans [l'ADR 001](adr-001-cyclegan-embedding-loss.md).

Nous souhaitons explorer un apprentissage inspiré du nested learning, dans lequel les parties du générateur disposent d'objectifs et de rythmes de mise à jour distincts. L'entraînement doit aussi tenir dans la mémoire de la carte NVIDIA GeForce RTX 4070 Ti de 12 Go utilisée pour ces essais.

## Modifications et choix expérimentaux

- La boucle d'entraînement et la validation utilisent `lightning.Trainer`. Les générateurs et les discriminateurs disposent de deux optimiseurs Adam ; l'optimisation adversariale reste manuelle.
- Chaque générateur ResNet est découpé en cinq blocs : encodeur bas niveau, encodeur haut niveau, bottleneck, décodeur haut niveau et décodeur bas niveau. Les couches sont des modules PyTorch et leurs réglages sont validés avec Pydantic.
- Les losses locales comparent les activations d'une image à celles de sa reconstruction après le cycle. Leur gradient est limité au bloc concerné. Dans l'essai étudié : gradient pour l'encodeur bas niveau, distributions d'embeddings pour les blocs haut niveau, feature matching pour le bottleneck et contours pour le décodeur bas niveau. Leur poids vaut 0,1. Les périodes respectives sont de 1, 2, 4, 2 et 1 batches, avec une phase de 0.
- Les blocs homologues des deux générateurs partagent un groupe de paramètres de l'optimiseur Adam. Aux pas où un bloc est inactif, ses gradients locaux et globaux ne sont pas appliqués ni accumulés. Les pertes adversariales, de cycle, d'embeddings des discriminateurs et de SSIM global complètent les objectifs locaux.
- Le partage entraînement/validation se fait par image source : les tuiles d'une même image restent dans le même ensemble. Le split test reste indépendant et n'est pas utilisé pour la sélection des checkpoints.
- En raison des contraintes de mémoire, une configuration intermédiaire a réduit `ngf` et `ndf` de 32 à 16. Ensuite, un crop aléatoire apparié de 256 × 256 pixels a été ajouté à la lecture des tuiles d'entraînement, sans redimensionnement ni création d'un dataset sur disque. Un seul crop par tuile est tiré à chaque lecture ; la validation conserve les tuiles complètes. Cela a permis de revenir à `ngf = ndf = 32` dans l'essai `version_4`. Ces largeurs indiquent les filtres initiaux, pas le nombre total de paramètres.

## Configuration et résultats observés

L'instantané ci-dessous concerne `outputs/bci_cyclegan/version_4`, en cours au moment de la consultation le 1 décembre 2026. Le fichier `hparams.yaml` de cet essai indique `ngf = ndf = 32`, un batch de 4, des crops d'entraînement de 256 × 256, un taux d'apprentissage de 0,002, `lambda_A = lambda_B = 10`, `lambda_embedding = 1`, une loss d'identité désactivée et une loss SSIM globale de poids 0,1. Les cinq losses et périodes locales sont celles décrites ci-dessus.

| Mesure de validation HE → IHC | Instantané de `version_4` |
| --- | ---: |
| Meilleur SSIM enregistré jusqu'à l'époque 21 | 0,6338 à l'époque 15 |
| PSNR à l'époque du meilleur SSIM | 10,46 dB |
| SSIM à l'époque 21 | 0,1099 |
| PSNR à l'époque 21 | 12,27 dB |

Le CSV Lightning indexe les époques à partir de zéro : sa ligne `epoch = 20` correspond donc à l'image `epoch_021.png`. Les métriques résument le sous-ensemble de validation ; le meilleur SSIM observé ne suffit pas à établir que la qualité visuelle est satisfaisante. L'entraînement pouvant continuer après cet instantané, des résultats ultérieurs peuvent différer.

![Validation de l'essai version 4 à l'époque 21](../results/cyclegan_nested_version4_epoch021.png)

**Lecture de l'image :** chaque colonne représente une paire du premier batch de validation. Les lignes montrent, de haut en bas, l'entrée HE, l'image IHC générée et la cible IHC. À cette époque, les sorties générées présentent une forte dominante rose, des motifs périodiques et des structures qui ne correspondent pas bien aux cibles. Cette illustration porte sur quatre exemples, pas sur l'ensemble de validation. Les résultats restent insatisfaisants au regard de l'objectif visuel ; aucun seuil d'acceptation chiffré n'a encore été établi.

## Décision et suites

Conserver l'architecture en blocs et les mises à jour à plusieurs rythmes comme variante expérimentale. Le résultat actuel ne démontre pas à lui seul un bénéfice du nested learning : plusieurs aspects ont changé depuis les essais de l'ADR 001, notamment le découpage des données, les crops, les losses et les fréquences. Les scores ne sont donc pas directement comparables.

Un travail important de réglage des hyperparamètres est encore nécessaire, bloc par bloc : choix de la loss, poids, taux d'apprentissage, période et phase, ainsi que leur interaction avec les losses globales. Pour attribuer les effets observés, comparer d'abord une référence sans losses locales puis modifier un nombre limité de paramètres à la fois, avec les mêmes données, graine et protocole. Suivre à la fois les courbes et les images, puis réserver le jeu test à une évaluation indépendante après sélection.

## Éléments consultés

- `outputs/bci_cyclegan/version_4/hparams.yaml`, `metrics.csv` et `samples/epoch_021.png`, consultés le 1 décembre 2026 ; le dossier `outputs` est local et ignoré par Git.
- [Image de validation conservée dans le dépôt](../results/cyclegan_nested_version4_epoch021.png).
- [Configuration du modèle](../src/model/model_config.yaml), [configuration d'entraînement](../src/training/training_config.yaml), [losses](../src/model/losses.py) et [modèle Lightning](../src/model/cycle_gan_model.py).
