# ADR 001 — Évaluation du CycleGAN de référence et de la loss d'embeddings

Date : 1 décembre 2026  
Statut : proposé

## Contexte

L'objectif est de traduire des images histologiques HE en images IHC avec CycleGAN et de comparer les images produites aux cibles IHC correspondantes. Deux entraînements ont été étudiés. Le premier utilise un CycleGAN de référence. Le second ajoute une loss qui rapproche les distributions des embeddings des images générées et cibles.

Les résultats observés ne répondent pas à l'objectif de similarité attendu. Sur les séries disponibles, les meilleurs SSIM de validation sont respectivement de 0,575 et 0,490. Aucun seuil d'acceptation chiffré n'a été consigné.

## Choix expérimentaux

Les fichiers de configuration et les versions du code associées aux résultats indiquent les choix suivants.

| Élément | CycleGAN de référence | CycleGAN avec loss d'embeddings |
| --- | --- | --- |
| Générateurs | ResNet à 6 blocs, 32 filtres initiaux | Identique |
| Discriminateurs | PatchGAN basic, 32 filtres initiaux | Identique |
| Normalisation et dropout | Instance normalization, dropout désactivé | Identiques |
| Loss adversariale | Least-squares GAN (lsgan) | Identique |
| Loss de cycle | L1, poids de 10 dans chaque direction | Identique |
| Loss d'identité | Désactivée | Désactivée |
| Loss d'embeddings | Absente | Activée, poids lambda_embedding = 1,0 |
| Optimisation | Adam, taux d'apprentissage initial de 0,002, beta1 = 0,5 | Identique |
| Données | Tuiles HE/IHC de 512 × 512 pixels, batch de 4 | Identiques d'après la configuration |

Les générateurs apprennent les deux directions HE → IHC et IHC → HE. Les entrées HE et IHC sont appariées par nom de fichier. L'entraînement sélectionne au maximum 1 000 tuiles d'entraînement et 1 000 tuiles du split test par tirage aléatoire. Ce split sert ici de validation pour calculer les métriques et choisir le meilleur checkpoint.

La configuration prévoit 100 époques à taux fixe, puis 100 époques de décroissance, ainsi qu'un arrêt anticipé sur le SSIM avec une patience de 15 époques.

La loss d'embeddings compare, pour chaque image et chaque canal, la moyenne et l'écart-type des activations intermédiaires obtenues pour l'image générée et la cible. Les écarts absolus sont ajoutés pour les deux sens de traduction et pondérés par lambda_embedding dans la loss des générateurs.

Le discriminateur évolue pendant l'entraînement, donc l'espace d'embeddings évolue également. Les histogrammes de validation regroupent les activations des canaux et des positions du premier batch. Ils permettent de suivre leur distribution globale, mais ne représentent ni les statistiques par canal de la loss ni la correspondance spatiale entre les images.

## Résultats

Le tableau reprend les deux séries continues du fichier local outputs/bci_cyclegan/history.csv. Le PSNR indiqué à la meilleure époque correspond à l'époque où le SSIM est maximal.

| Mesure | Référence | Avec loss d'embeddings |
| --- | ---: | ---: |
| Époques enregistrées | 1 à 33 | 1 à 21 |
| Meilleur SSIM de validation | 0,5749 à l'époque 18 | 0,4896 à l'époque 6 |
| PSNR à la meilleure époque SSIM | 15,08 dB | 14,80 dB |
| SSIM à la dernière époque enregistrée | 0,5234 à l'époque 33 | 0,3532 à l'époque 21 |
| PSNR à la dernière époque enregistrée | 13,58 dB | 13,76 dB |

Dans ces séries, le meilleur SSIM obtenu avec la loss d'embeddings est inférieur de 0,0852 à celui de la référence. Le SSIM calculé dans le code compare l'image IHC générée à la cible après remise à l'échelle dans [0, 1]. Le score est agrégé sur le sous-ensemble de validation, alors que les images et les histogrammes montrent le premier batch seulement.

Les deux exemples conservés dans le dépôt présentent quatre paires, une par colonne. Les lignes montrent successivement l'entrée HE, l'IHC générée et la cible IHC.

- [CycleGAN de référence, époque 30](../results/simple_cycle_gan/epoch_030.png) — SSIM de validation de l'époque 30 de 0,5174. Cette image ne correspond pas à la meilleure époque SSIM de la référence.
- [CycleGAN avec loss d'embeddings, époque 6](../results/simple_cycle_gan_embeddingLoss/epoch_006.png) — SSIM de validation de l'époque 6 de 0,4896.

Sur ces exemples, les images générées sont pâles et le marquage brun visible dans certaines cibles est peu reproduit. Les images présentées proviennent d'époques et de lots différents. Elles illustrent les résultats de chaque essai sans permettre une comparaison visuelle paire à paire entre les méthodes.

## Décision proposée

Conserver le CycleGAN de base comme référence expérimentale. Le test réalisé ne démontre pas d'amélioration du SSIM par l'ajout de la loss d'embeddings avec le poids choisi. Les résultats disponibles justifient de garder cette variante au stade expérimental.

## Éléments consultés

- [Configuration du modèle](../src/model/model_config.yaml)
- [Configuration de l'entraînement](../src/training/training_config.yaml)
- [Boucle d'entraînement et validation](../src/training/train.py)
- [Définition des métriques](../src/training/metrics.py)
- Historique local outputs/bci_cyclegan/history.csv, consulté le 1 décembre 2026
