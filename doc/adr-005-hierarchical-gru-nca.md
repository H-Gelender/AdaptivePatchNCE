# ADR 005 — Portes GRU et étages hiérarchiques NCA pour la traduction

- **Statut :** expérimental, nouvel entraînement en cours.
- **Date :** 2026-12-04

## Contexte

Le dernier essai PatchNCE et les chiffres du CycleGAN à MSE de cycle sont conservés
dans [l'ADR 004](adr-004-nca-translation-patchnce.md). L'article local
`text NCA.pdf` correspond à [TextNCA: Neural Cellular Automata for Language Modeling
via Hierarchical Local Attention](https://arxiv.org/abs/2608.02050v1). Il étudie
des séquences de texte, pas des images histologiques. Les mécanismes retenus ici
sont les portes de type GRU et des étages séquentiels à paramètres distincts, avec
poids partagés entre les itérations d'un même étage et transmission de l'état sans
réinitialisation entre étages.

## Décision

Les deux générateurs NCA de l'expérience PatchNCE sont remplacés par des automates
à trois étages de 4 itérations chacun. La formule locale reprend la porte de mise à
jour `z`, la porte de réinitialisation `r` et l'état candidat :

```text
z = sigmoid(Wz([h, u]))
r = sigmoid(Wr([h, u]))
candidat = tanh(Wh([r * h, u]))
h_suivant = (1 - z) * h + z * candidat
```

L'état initial est calculé à partir de la HE ou IHC réduite d'un facteur 4. Le
premier étage travaille à cette résolution ; son état est agrandi puis recadré pour
l'entraînement et transmis aux deuxième et troisième étages, sans être remis à zéro.
Les trois étages utilisent des convolutions locales 3 × 3 de dilatations 1, 2 et 4 ;
les entrées restent disponibles comme condition. En validation, l'image entière est
traitée à la résolution finale. Les portes sont appliquées de façon déterministe à
toutes les cellules : `fire_rate` reste présent pour compatibilité de configuration,
mais n'est pas utilisé par ce générateur.

Il s'agit d'une **adaptation d'idées** de TextNCA, pas d'une reproduction : l'attention
causale 1D, la normalisation et les embeddings de pas de l'article ne sont pas repris ;
une perception convolutive 2D et un changement de résolution sont utilisés pour les
images. La granularité et les tâches diffèrent également. Cette modification ne
prouve pas que le gain observé sur le langage se transférera à l'histologie.

La perte reste adversariale + PatchNCE dans les deux sens, sans MSE de cycle ni loss
pixel à pixel entre l'IHC générée et la cible appariée. Le split, les 128 tuiles de
validation, FID/SSIM/PSNR, le nombre d'époques et les autres paramètres sont conservés.
L'ancien générateur utilisait 8 itérations ; le nouveau en utilise 12 : la comparaison
initiale entre les deux essais change donc à la fois l'architecture et le nombre de
pas. Pour isoler l'effet des portes, une ablation à budget de pas égal sera nécessaire.

## Vérification

Des tests vérifient la transmission exacte de l'état entre les deux premiers étages,
la propagation du gradient jusqu'au premier étage et la possibilité pour la porte de
préserver l'état. Un test sur GPU avec un batch et deux images de validation a exécuté
les deux directions, PatchNCE, FID, la création d'une planche et la sauvegarde puis
le rechargement d'un checkpoint. Le FID de ce test de fonctionnement n'est pas un
résultat scientifique. Un nouvel entraînement part de poids neufs.

## Première validation du nouvel entraînement

Le nouvel entraînement a démarré depuis des poids neufs. Au step 250, sur les
128 tuiles de validation retenues pour les essais précédents, le FID est 254,72,
le SSIM 0,4208 et le PSNR 15,69 dB. Ces résultats sont préliminaires : ils ne
permettent pas de conclure sur la contribution des portes ou des étages. La planche
et les checkpoints sont enregistrés dans `outputs/nca_gru_patchnce/version_0/` et
`checkpoints/nca_gru_patchnce/version_0/`.
