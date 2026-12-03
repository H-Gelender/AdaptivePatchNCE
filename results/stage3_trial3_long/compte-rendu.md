# Entraînement long de l'essai 3 — compte rendu

## Contexte et arrêt

La configuration de l'essai 3 de l'étape 3 Optuna a été réentraînée depuis zéro sur 12 468 tuiles d'entraînement, avec des crops HE/IHC appariés de 256 × 256 et une graine de 42. La validation utilise les mêmes 128 paires de tuiles complètes retenues pour l'essai Optuna. Les 10 époques d'Optuna constituaient un budget de recherche court ; ce lancement prévoyait 100 époques à taux d'apprentissage constant puis 100 de décroissance linéaire, sans arrêt anticipé.

L'entraînement sur RTX 4070 Ti a été arrêté à la demande de l'utilisateur le 3 décembre 2026 pendant l'époque 63, après 62 validations complètes. L'arrêt a été forcé et n'a pas enregistré de nouveau checkpoint. La phase de décroissance prévue après l'époque 100 n'a donc pas été observée : ce résultat ne permet pas de conclure à son effet, ni à une convergence complète.

## Images

Dans les grilles, chaque colonne est une paire : HE en haut, IHC générée au milieu et IHC réelle en bas. Les quatre paires sont identiques d'une époque à l'autre.

- À [l'époque 2](samples/epoch_002.png), des détails bleutés apparaissent, mais la quatrième sortie est déjà très brune par rapport à la cible, et la zone presque vide de la troisième colonne contient une texture artificielle.
- À [l'époque 48](samples/epoch_048.png), qui présente le meilleur SSIM, les images générées sont très pâles et les structures bleues restent peu visibles. Le meilleur score SSIM n'est donc pas synonyme ici de meilleure restitution visuelle des couleurs.
- À [l'époque 62](samples/epoch_062.png), les deux premières sorties sont toujours ternes et la quatrième est largement beige ou brune ; les noyaux bleus de la cible ne ressortent pas de façon satisfaisante. Les motifs dans la troisième sortie presque vide sont plus discrets qu'à l'époque 2, mais des traces demeurent.

Ces observations sont qualitatives et portent sur quatre paires seulement. Les images HE et IHC étant des coupes différentes, leurs cellules et structures ne correspondent pas toutes exactement : un écart local à la cible ne prouve pas à lui seul une erreur du générateur.

## Métriques de validation

| Époque | SSIM ↑ | PSNR (dB) ↑ | FID ↓ | Wasserstein ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,4599 | 14,53 | **122,93** | 0,0506 |
| 2 | 0,4526 | 13,74 | 138,15 | **0,0193** |
| 30 | 0,5357 | 14,49 | 146,38 | 0,0691 |
| 48 | **0,5545** | 14,73 | 172,87 | 0,0933 |
| 61 | 0,5153 | 15,14 | 144,32 | 0,0795 |
| 62 | 0,5132 | 14,06 | 156,39 | 0,1091 |

Le meilleur PSNR est de 15,27 dB à l'époque 36. Les extrêmes de chaque métrique correspondent donc à des époques différentes. Les [métriques complètes](metrics.csv) contiennent toutes les validations et les valeurs d'entraînement.

| Époques | SSIM moyen ↑ | PSNR moyenne ↑ | FID moyen ↓ | WD moyenne ↓ |
| --- | ---: | ---: | ---: | ---: |
| 1–10 | 0,488 | 13,37 | 140,59 | 0,073 |
| 21–30 | 0,515 | 14,43 | 155,08 | 0,071 |
| 31–40 | 0,530 | 14,51 | 155,01 | 0,088 |
| 41–50 | 0,520 | 14,48 | 157,38 | 0,085 |
| 51–60 | 0,517 | 14,98 | 153,04 | 0,076 |

Le SSIM et la PSNR s'améliorent globalement au début ; le SSIM plafonne ensuite alors que la PSNR moyenne augmente légèrement. FID et WD oscillent sans amélioration régulière. Le FID porte sur 128 paires et des features Inception non spécialisées en histologie. La WD mesure les histogrammes RGB et ignore la position des couleurs. Le SSIM et la PSNR comparent les paires réelles et générées malgré les différences entre coupes. Aucune de ces métriques ne mesure directement la bonne coloration bleue des noyaux ; une partie des images est constituée de fond clair.

## Gradients et CKA

Les [courbes de gradients](gradients.png) donnent la norme L2 moyenne des paramètres de chaque bloc sur les batches où il est actif, sans normalisation par nombre de paramètres. Pour `G_B/encoder_low_features`, elle passe de 45,99 à l'époque 1 à 16,39 à l'époque 48 et 13,99 à l'époque 62. Pour `G_A/decoder_low_features`, elle passe respectivement de 16,52 à 4,38 puis 4,11. Ces moyennes mélangent les losses et ne montrent pas les pics par batch ; elles ne suffisent pas à attribuer la dérive des couleurs à un bloc.

La CKA linéaire est calculée sur les mêmes 128 paires avec pooling 4 × 4. Les deux blocs d'encodage restent très similaires à l'époque 62 : 0,941 pour G_A et 0,938 pour G_B. La similarité bottleneck/décodeur haut diminue entre les époques 1 et 62 : de 0,794 à 0,419 pour G_A et de 0,906 à 0,464 pour G_B. Les [matrices des époques 1, 48 et 62](cka/) décrivent l'organisation relative des exemples, sans démontrer de redondance fonctionnelle ni de causalité avec la couleur.

## Checkpoints et bilan

Les checkpoints restent locaux et ne sont pas inclus dans ce compte rendu :

- `checkpoints/stage3_trial3_long/version_0/best-ssim-epoch=047-ssim=0.5545.ckpt` : meilleur SSIM, époque 48 ; le nom utilise l'indexation à partir de zéro.
- `checkpoints/stage3_trial3_long/version_0/best-wd-epoch=001-wd=0.0193.ckpt` : meilleure WD, époque 2.
- `checkpoints/stage3_trial3_long/version_0/last.ckpt` : dernière modification à l'époque 48, et non à l'époque 62. Dans ce lancement Lightning, il n'a pas été actualisé à chaque validation. L'état des poids à l'arrêt pendant l'époque 63 n'a pas été sauvegardé.

La raison de l'arrêt est la qualité visuelle insuffisante de la coloration, malgré certains progrès des scores. Le modèle tend sur les exemples observés vers des couleurs atténuées, avec des noyaux bleus trop peu visibles et des structures sombres tirant vers le brun ou le gris. Le protocole représente une seule exécution sur un sous-ensemble de validation déjà utilisé pour la sélection ; il ne constitue pas une évaluation indépendante ni une validation histologique.
