# ADR 008 — Essais contrôlés sur la couleur et ablations NCA

- **Statut :** terminé ; la piste actuelle ne donne pas de résultat visuel satisfaisant.
- **Date :** 2026-12-04

## Protocole

Quatre variantes sont comparées après 1 500 steps, avec une seule graine et les mêmes 128 tuiles de validation. La référence utilise un NCA hiérarchique à porte GRU, des embeddings d'étape et un poids PatchNCE de 0,25. Les variantes modifient les moments de couleur Lab, la taille des patches ou les paramètres de l'ablation embeddings/PatchNCE. Les configurations sont conservées dans `src/training/experiments/`.

Les 128 tuiles proviennent de 114 images sources : 9 de classe 0, 24 de classe 1+, 66 de classe 2+ et 29 de classe 3+, d'après les noms de fichiers. Ce comptage ne vérifie ni les étiquettes ni une séparation par patient. Les diagnostics de couleur portent sur l'image entière ; le masque de tissu par seuil est approximatif et les composantes HED ne sont pas une mesure validée du biomarqueur. Les sorties et diagnostics complets restent locaux sous `outputs/`.

## Résultats à 1 500 steps

| Configuration | FID ↓ | SSIM ↑ | PSNR (dB) ↑ |
| --- | ---: | ---: | ---: |
| Sans embeddings, NCE 1,0 | 182,60 | 0,3954 | 16,22 |
| Embeddings, NCE 0,25 (référence) | 201,48 | 0,4542 | 17,66 |
| Moments Lab, poids 0,1 | 267,02 | 0,4520 | 16,97 |
| Patches 128 × 128 | 195,62 | 0,3845 | 15,41 |
| Embeddings, NCE 1,0 | 215,95 | 0,3633 | 15,39 |
| Sans embeddings, NCE 0,25 | 214,57 | 0,4520 | 17,50 |

Les patches 128 obtiennent un FID légèrement inférieur à la référence à ce step, mais un SSIM et un PSNR plus faibles. Leur luminosité L* moyenne est de 66,45 contre 78,42 pour les IHC, et leur saturation HSV de 0,1638 contre 0,0774. Avec la perte de moments, la saturation moyenne est de 0,0805 et la luminosité de 69,94 ; le FID est plus élevé à ce step. Ces moyennes comprennent les fonds et ne prouvent pas la fidélité locale de la couleur ou du marquage.

L'ablation ne montre pas d'effet simple isolé des embeddings ou du poids PatchNCE. Les FID varient fortement selon le step ; une seule graine et des initialisations différentes limitent les conclusions. Les décalages entre coupes limitent également l'interprétation du SSIM et du PSNR.

Sur l'exemple inspecté, la perte de moments donne un fond gris bleuté et des zones vertes ; les patches 128 donnent une apparence plus brune et saturée. Ces observations portent sur une image. Globalement, aucune variante ne fournit une amélioration visuelle convaincante : la piste est mise de côté avant de rechercher une nouvelle approche.
