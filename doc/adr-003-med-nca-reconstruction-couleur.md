# ADR 003 ? Med-NCA : reconstruction IHC et priorit? ? la couleur

- **Statut :** accept? pour la prochaine exp?rience ; r?sultats Lab ? mesurer.
- **Date :** 2026-12-04

## Contexte et objectif

Le projet cherche ? terme une transformation HE vers IHC. Cette exp?rience
pr?liminaire entra?ne uniquement sur des IHC r?elles : une IHC est alt?r?e puis
le mod?le tente de reconstruire cette m?me image. Aucun r?sultat de traduction
HE ? IHC n'est ?tabli ici. L'architecture reprend les deux ?chelles de l'article
[Med-NCA](https://arxiv.org/abs/2302.03473), adapt? ? la reconstruction RGB.

## Ancienne exp?rience multi-alt?rations

Le mod?le comporte deux NCA, chacun ? 32 canaux et 128 canaux cach?s, avec
64 pas par ?chelle. En entr?e : crop 256 ? 256, batch 1. L'?chelle globale traite
64 ? 64 et l'?chelle fine un patch 64 ? 64 ? l'entra?nement ; la validation
?value toute l'image. Le mod?le a ?t? entra?n? sur cinq t?ches tir?es uniform?ment :
identit?, variation de couleur, bruit, masque et Gray Canny. La perte optimis?e
?tait **L1 RGB + 0,1 ? (1 ? SSIM)**. La MSE RGB ?tait enregistr?e comme m?trique
et n'a pas ?t? optimis?e directement. La s?lection des checkpoints utilisait la
loss moyenne de validation.

La validation utilise 20 tuiles IHC fixes, issues du split de validation par image
source, avec chacune des cinq alt?rations : 100 ?valuations de tuiles. Les m?mes
r?glages et la m?me graine sont utilis?s pour les deux lancements document?s ici.
Le premier s'est arr?t? au step 500 ; le second a repris son checkpoint, avec
500 batches par ?poque, puis a ?t? arr?t? ? la demande de l'utilisateur. Les
valeurs ci-dessous correspondent aux validations termin?es, et non au test.

| Step | Loss moyenne | L1 RGB | MSE RGB | SSIM moyen | Identit? | Couleur | Bruit | Masque | Gray Canny |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 0.0653 | 0.0524 | 0.0043 | 0.8708 | 0.9348 | 0.9172 | 0.8337 | 0.9181 | 0.7499 |
| 500 | 0.0397 | 0.0311 | 0.0021 | 0.9135 | 0.9603 | 0.9439 | 0.8735 | 0.9419 | 0.8477 |
| 750 | 0.0439 | 0.0351 | 0.0023 | 0.9116 | 0.9700 | 0.9521 | 0.8198 | 0.9509 | 0.8653 |
| 1000 | 0.0343 | 0.0269 | 0.0017 | 0.9260 | 0.9653 | 0.9473 | 0.8715 | 0.9494 | 0.8962 |
| 1250 | 0.0452 | 0.0365 | 0.0027 | 0.9129 | 0.9525 | 0.9362 | 0.8357 | 0.9334 | 0.9067 |
| 1500 | 0.0292 | 0.0229 | 0.0014 | 0.9374 | 0.9805 | 0.9633 | 0.8665 | 0.9648 | 0.9121 |
| 1750 | 0.0324 | 0.0260 | 0.0021 | 0.9355 | 0.9695 | 0.9483 | 0.8539 | 0.9544 | 0.9516 |
| 2000 | 0.0326 | 0.0251 | 0.0017 | 0.9252 | 0.9802 | 0.9651 | 0.8772 | 0.9641 | 0.8394 |
| 2250 | 0.0285 | 0.0230 | 0.0015 | 0.9452 | 0.9870 | 0.9702 | 0.8619 | 0.9712 | 0.9356 |
| 2500 | 0.0288 | 0.0232 | 0.0015 | 0.9432 | 0.9778 | 0.9632 | 0.8673 | 0.9625 | 0.9454 |
| 2750 | 0.0326 | 0.0273 | 0.0017 | 0.9475 | 0.9814 | 0.9662 | 0.8703 | 0.9656 | 0.9538 |
| 3000 | 0.0295 | 0.0244 | 0.0015 | 0.9490 | 0.9840 | 0.9671 | 0.8601 | 0.9688 | 0.9649 |
| 3250 | 0.0316 | 0.0251 | 0.0015 | 0.9353 | 0.9865 | 0.9716 | 0.8140 | 0.9709 | 0.9334 |

Les colonnes Identit? ? Gray Canny sont les SSIM moyens pour chaque alt?ration.
Au step 3 250, la loss ?tait de 0,0316 et le SSIM couleur de 0,9716. Le meilleur
score de loss observ? est 0,0285 au step 2 250. Ces m?triques sont sensibles au
petit nombre de tuiles et ne prouvent ni une restitution fid?le de la couleur, ni
une performance sur des donn?es de test ou une correspondance HE/IHC.

Exemples et courbes conserv?s avant nettoyage :

- [Variation de couleur au step 3 250](assets/adr-003-med-nca/couleur-step-3250.png).
- [Gray Canny au step 3 250](assets/adr-003-med-nca/canny-step-3250.png).
- [Courbes de l'entra?nement repris](assets/adr-003-med-nca/courbes-ancien-entrainement.png).

L'exemple couleur montre une reconstruction nettement plus grise que la cible,
malgr? un SSIM ?lev? sur l'ensemble de validation. C'est une observation visuelle
sur un exemple, pas une mesure g?n?ralis?e de saturation ou d'erreur colorim?trique.
L'ancienne loss favorise la similarit? RGB et structurelle sans pond?rer explicitement
les diff?rences de chrominance.

**Limite de sauvegarde identifi?e :** sur le lancement repris, les m?triques sont
pr?sentes jusqu'au step 3 250, mais le dernier checkpoint trouv? date du step
2 250. Dans la version de Lightning utilis?e, `save_last=True` ne rafra?chissait
pas `last.ckpt` lorsque le score ne s'am?liorait pas. Les observations jusqu'au
step 3 250 sont donc issues des journaux, sans checkpoint correspondant conserv?.
Le prochain entra?nement sauvegarde explicitement le dernier ?tat ? chaque validation.

## D?cision pour la nouvelle exp?rience

Isoler une seule t?che : variation de couleur d'une IHC, reconstruction de la m?me
IHC. Conserver l'architecture Med-NCA et les m?mes splits, mais n'utiliser que
`corruptions: [color]`. Optimiser une perte L1 en CIE Lab D65 diff?rentiable :
`L1(L*) / 100 + 2 ? moyenne(L1(a*), L1(b*)) / 128`, ? laquelle s'ajoute
`0,1 ? (1 ? SSIM)`. Les poids sont configurables. Cette perte n'est pas ?E2000 ;
elle donne davantage de poids ? la chrominance mais ne garantit pas de r?sultat
biologiquement correct.

La nouvelle exp?rience repart de z?ro : son objectif et ses corruptions diff?rent
de l'ancien, les scores agr?g?s ne sont donc pas directement comparables. Les
anciennes sorties et checkpoints Med-NCA sont supprim?s apr?s conservation des
chiffres et exemples ci-dessus. La nouvelle configuration pr?voit 50 ?poques de
500 steps, une validation tous les 250 steps et 20 tuiles de validation fixes.
Le callback produit une planche par validation. Pour ?valuer l'effet sur la couleur,
examiner les courbes Lab et les exemples, puis mesurer sur un test ind?pendant.


## R?sultat de l'exp?rience couleur avec Lab

L'entra?nement exclusivement sur la variation de couleur a ?t? arr?t? ? la demande
de l'utilisateur apr?s la validation du step 3 250. La validation comporte 20 tuiles
fixes, une alt?ration couleur par tuile, et la perte est Lab pond?r?e + 0,1 ?
(1 ? SSIM). Elle n'est pas comparable directement ? la loss multi-alt?rations.

| Step | Loss | Lab pond?r? | Lab chroma normalis? | L1 RGB | SSIM |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 0.1909 | 0.1692 | 0.0309 | 0.1242 | 0.7832 |
| 500 | 0.1016 | 0.0950 | 0.0185 | 0.0647 | 0.9335 |
| 750 | 0.1003 | 0.0940 | 0.0211 | 0.0582 | 0.9375 |
| 1000 | 0.1325 | 0.1256 | 0.0385 | 0.0575 | 0.9310 |
| 1250 | 0.1382 | 0.1281 | 0.0253 | 0.0833 | 0.8994 |
| 1500 | 0.0941 | 0.0885 | 0.0166 | 0.0610 | 0.9443 |
| 1750 | 0.0848 | 0.0801 | 0.0164 | 0.0539 | 0.9529 |
| 2000 | 0.0980 | 0.0927 | 0.0178 | 0.0646 | 0.9470 |
| 2250 | 0.1341 | 0.1272 | 0.0358 | 0.0641 | 0.9312 |
| 2500 | 0.0835 | 0.0790 | 0.0156 | 0.0535 | 0.9549 |
| 2750 | 0.0979 | 0.0928 | 0.0215 | 0.0563 | 0.9497 |
| 3000 | 0.0878 | 0.0836 | 0.0160 | 0.0575 | 0.9583 |
| 3250 | 0.1394 | 0.1288 | 0.0286 | 0.0866 | 0.8948 |

La perte fluctue : le minimum observ? est 0,0835 au step 2 500 ; le score est
0,1394 au step 3 250. L'[exemple au step 3 250](assets/adr-003-med-nca/couleur-lab-step-3250.png)
montre une image trop claire et ros?e ; les [courbes](assets/adr-003-med-nca/courbes-couleur-lab.png)
rendent cette instabilit? visible. Il s'agit d'une observation sur un seul exemple ;
elle ne suffit pas ? caract?riser tout le jeu. Aucun test ind?pendant ni comparaison
au mod?le HE ? IHC n'a ?t? r?alis?.

## Nouvelle d?cision : t?che d'identit?

Pour v?rifier une capacit? de base, utiliser uniquement l'IHC d'origine comme entr?e
et comme cible (`corruptions: [identity]`). Partir d'une initialisation neuve : la
reconstruction ne peut pas b?n?ficier de la t?che couleur pr?c?dente. Le test utilise
une L1 RGB seule sur `[0, 1]`, sans SSIM dans la loss, puisque l'objectif est une
reproduction pixel ? pixel ; SSIM, MSE et L1 restent mesur?s. La validation utilise
les m?mes 20 tuiles fixes, maintenant sans alt?ration. Elle sera donc plus simple et
non directement comparable aux scores ci-dessus. L'entr?e ?tant d?j? identique ? la
cible, une copie parfaite triviale existe : ce test mesure si l'architecture et
l'optimisation apprennent une telle copie, sans d?montrer de capacit? ? corriger les
couleurs ou ? traduire HE ? IHC. Un premier essai dure une ?poque de 500 steps,
avec ?valuation aux steps 250 et 500.


### R?sultat du test d'identit?

Une ?poque de 500 mises ? jour a ?t? r?alis?e sur GPU, avec des poids initiaux neufs.
La validation porte sur 20 tuiles non alt?r?es et compare la sortie ? l'entr?e :

| Step | L1 RGB ? | MSE RGB ? | SSIM ? |
| ---: | ---: | ---: | ---: |
| 250 | 0,03298 | 0,002083 | 0,96719 |
| 500 | 0,02111 | 0,000702 | 0,97663 |

Le mod?le apprend une approximation de l'identit?, mais la copie n'est pas parfaite :
l'objectif d'une L1 nulle et d'un SSIM ?gal ? 1 n'est pas atteint apr?s 500 steps.
Sur l'[exemple sauvegard?](assets/adr-003-med-nca/identite-step-500.png), la
reconstruction pr?sente encore des diff?rences de teinte et de d?tail. Les
[courbes](assets/adr-003-med-nca/courbes-identite.png) et les deux checkpoints de
l'exp?rience sont disponibles dans les sorties du projet. Les valeurs sont des
moyennes sur le sous-ensemble de validation, pas des r?sultats sur le jeu test.

## Suite : CycleGAN avec deux NCA

La tâche d'identité seule ne répond pas à l'objectif HE → IHC. Une expérience
indépendante utilise maintenant deux générateurs Med-NCA et deux discriminateurs
PatchGAN, avec les cycles HE → IHC → HE et IHC → HE → IHC. Les pertes MSE sont
limitées à la reconstruction de chaque image dans son domaine d'origine ; aucune
MSE entre IHC générée et IHC appariée n'entre dans l'optimisation. Les discriminateurs
utilisent une loss LSGAN sur leurs scores. La validation suit FID, SSIM et PSNR ;
seul le FID sert à sélectionner le meilleur checkpoint. Les différences spatiales
entre coupes rendent SSIM et PSNR indicatifs. La configuration et le protocole sont
décrits dans le README. Les expériences d'identité précédentes restent séparées.
Aucun entraînement complet et aucun score final HE → IHC ne sont encore disponibles.
