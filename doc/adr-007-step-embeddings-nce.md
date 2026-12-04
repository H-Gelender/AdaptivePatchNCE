# ADR 007 — Embeddings d'itération et réduction de PatchNCE

- **Statut :** hypothèse expérimentale ; essai en cours.
- **Date :** 2026-12-04

## Contexte

L'essai précédent combinait PatchNCE et MSE de cycle avec des générateurs NCA
hiérarchiques à portes GRU. Il a été arrêté au profit du nouvel essai. Son meilleur
FID sur les 128 tuiles de validation était 182,60 au step 1 500 ; le dernier point,
au step 1 750, donnait FID 207,88, SSIM 0,4434 et PSNR 16,85 dB. Le dernier
checkpoint est au step 1 750 ; les courbes et images sont conservées dans
`outputs/nca_gru_hybrid/version_0/`. Le détail des essais précédents se trouve dans
les ADR 004 à 006.

La sortie semble manquer de luminosité. Une pondération trop forte de PatchNCE
est une hypothèse : l'observation visuelle et les métriques disponibles ne
permettent pas d'établir à elles seules que cette loss en est la cause.

## Décision

Baisser `lambda_nce` de 1,0 à 0,25 et conserver `lambda_cycle: 10.0` ainsi que
les deux losses adversariales. Aucune loss pixel à pixel ne compare directement
l'IHC générée à l'IHC appariée. Le choix de 0,25 est un premier essai, pas une
valeur optimisée ; les losses ne sont pas directement comparables par leur poids
sans examiner leur magnitude et leurs gradients.

Ajouter un embedding appris par itération et par étage, additionné à l'état avant
la perception locale. Les portes GRU continuent à combiner la perception avec
l'état non modifié. Chaque étage possède 4 embeddings distincts, utilisés chacun
une fois ; les poids du bloc restent partagés entre les 4 pas. Les trois étages
transmettent leur état sans réinitialisation. La configuration impose 12 pas en
entraînement et validation, soit `steps_per_stage: 4` ; elle rejette tout autre
horizon. Les anciens modèles sans embeddings conservent leur comportement et leurs
checkpoints sont rechargeables.

Le choix suit une observation de l'ablation [TextNCA](https://arxiv.org/abs/2608.02050v1)
sur la modélisation de langage, pas une preuve d'optimalité pour l'histologie.
Le modèle reste une adaptation 2D à convolutions locales, sans l'attention causale,
la normalisation ou toutes les autres composantes de l'article. Il n'y a pas de
raison de supposer que 4 pas sera optimal pour ce jeu d'images sans ablation.

Les deux changements sont introduits ensemble à la demande de l'utilisateur : une
comparaison avec l'essai précédent ne permettra donc pas de déterminer lequel a
causé une éventuelle amélioration. Pour l'isoler, tester séparément des embeddings
avec `lambda_nce: 1.0` et une baisse de `lambda_nce` sans embeddings. La validation
reste identique : même split, 128 tuiles fixes, FID/SSIM/PSNR, sujettes aux mêmes
limites sur les décalages et l'échantillon. L'expérience démarre de poids neufs.

## Première validation

Au step 250, sur les 128 tuiles de validation, le FID est 288,28, le SSIM 0,5712
et le PSNR 15,97 dB. Le premier checkpoint et la première planche sont disponibles
dans les dossiers `checkpoints/nca_gru_stepemb/version_0/` et
`outputs/nca_gru_stepemb/version_0/`. C'est un point très précoce : il ne permet
pas de conclure sur l'effet de la loss ni sur la luminosité. L'entraînement continue.

## Point d'étape : couleur et limites de l'évaluation

Sur le même ensemble fixe de 128 tuiles de validation, le meilleur FID observé
jusqu'au step 3 500 est 172,87 au step 2 250 (SSIM 0,4877, PSNR 18,04 dB).
Au step 3 500, il est 191,28. Le meilleur FID de l'ancien CycleGAN NCA était
135,39, mais les architectures et les objectifs diffèrent. Les valeurs sont
issues de la validation, pas du jeu test ; aucune conclusion n'est possible sur
l'effet isolé des embeddings ou de la réduction de PatchNCE.

Un diagnostic descriptif a été calculé sur les 128 mêmes tuiles, pour le
checkpoint du step 2 250 : moyenne par image puis moyenne sur les images, tous
pixels compris. La luminosité CIE L* moyenne vaut 70,33 pour la sortie générée et
78,42 pour l'IHC réelle ; la saturation HSV moyenne vaut respectivement 0,0573 et
0,0774. Ce constat est cohérent avec une sortie plus sombre et moins saturée sur
cet ensemble ; il inclut les fonds et ne démontre ni l'origine de l'écart ni une
erreur de marquage biologique.

Les 128 tuiles proviennent de 114 images sources ; les classes inférées du nom des
fichiers se répartissent en 9 tuiles 0, 24 tuiles 1+, 66 tuiles 2+ et 29 tuiles
3+. Elles ne sont donc pas équilibrées et ne permettent pas d'interpréter de façon
fiable la performance par classe. Le découpage est fait par image source, sans
preuve de séparation au niveau patient.

Pistes à tester successivement : suivre les distributions de luminosité,
chrominance et DAB en validation et les résultats par classe ; comparer une
contrainte faible de statistiques globales sur les distributions IHC, sans
comparaison spatiale pixel à pixel et en surveillant l'impact par classe ; enfin,
tester des patches d'entraînement plus grands pour couvrir davantage de contexte.
Les champs réceptifs des encodeurs PatchNCE actuels restent locaux. Il faut isoler
les changements et comparer des budgets d'entraînement, splits et graines identiques
avant de conclure.

Correction : le premier comptage confondait les suffixes de tuiles avec la classe 0. Le tableau ci-dessus utilise le premier champ de classe dans chaque nom.
