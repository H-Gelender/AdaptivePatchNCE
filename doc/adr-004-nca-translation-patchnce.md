# ADR 004 ? Traduction bidirectionnelle NCA : de la coh?rence de cycle ? PatchNCE

- **Statut :** premi?re exp?rience cycle arr?t?e ; PatchNCE en cours d'?valuation.
- **Date :** 2026-12-04

## Contexte

L'objectif est d'adapter la coloration HE vers IHC sans appliquer de loss pixel ?
pixel entre l'IHC g?n?r?e et l'IHC appari?e : les coupes sont l?g?rement d?cal?es.
Les premiers essais de copie d'IHC ont ?t? document?s dans
[l'ADR 003](adr-003-med-nca-reconstruction-couleur.md).

## Essai pr?c?dent : CycleGAN avec NCA

Deux g?n?rateurs Med-NCA et deux discriminateurs PatchGAN traduisent dans les deux
sens. Le g?n?rateur optimise les deux losses adversariales LSGAN et une MSE de cycle
pond?r?e par 10. Les MSE sont `MSE(G_IHC?HE(G_HE?IHC(HE)), HE)` et
`MSE(G_HE?IHC(G_IHC?HE(IHC)), IHC)`, sur RGB dans [0, 1]. Elles ne comparent jamais
l'IHC g?n?r?e directement avec l'IHC r?elle appari?e. Les MSE adversariales
comparent les scores des discriminateurs avec des ?tiquettes r?el/faux.

La configuration utilise 12 canaux, 64 canaux cach?s, 8 pas par NCA, des crops
256 ? 256 et des patches 64 ? 64, batch 1. La validation compare HE ? IHC sur
128 tuiles fixes ; FID Inception 2048, SSIM et PSNR sont calcul?s sans gradient.
Le FID est calcul? sur un petit ensemble de tuiles et peut ?tre instable ; il n'est
pas directement comparable au 34,6 d'UNIStainNet sans protocole identique. SSIM et
PSNR sont sensibles au d?calage entre les coupes.

| Step | FID val ? | SSIM val ? | PSNR val (dB) ? | MSE cycle HE ? | MSE cycle IHC ? |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 192.57 | 0.4644 | 18.32 | 0.01515 | 0.00661 |
| 500 | 189.19 | 0.4624 | 17.68 | 0.01017 | 0.00953 |
| 750 | 135.85 | 0.5222 | 17.45 | 0.00644 | 0.00247 |
| 1000 | 135.39 | 0.4393 | 17.05 | 0.00306 | 0.00154 |
| 1250 | 140.42 | 0.5055 | 17.05 | 0.00322 | 0.00771 |
| 1500 | 166.93 | 0.4436 | 17.14 | 0.00396 | 0.00382 |
| 1750 | 141.40 | 0.4554 | 17.52 | 0.00263 | 0.00188 |
| 2000 | 142.98 | 0.4613 | 17.91 | 0.00509 | 0.00348 |
| 2250 | 161.67 | 0.4602 | 17.20 | 0.00404 | 0.00870 |
| 2500 | 140.22 | 0.4692 | 17.82 | 0.00436 | 0.00287 |
| 2750 | 148.62 | 0.4703 | 18.38 | 0.00355 | 0.00145 |
| 3000 | 163.27 | 0.4554 | 18.02 | 0.00537 | 0.00168 |
| 3250 | 154.29 | 0.4187 | 17.36 | 0.00071 | 0.00190 |
| 3500 | 156.03 | 0.4712 | 18.37 | 0.00785 | 0.00141 |
| 3750 | 158.49 | 0.4222 | 18.14 | 0.00236 | 0.00165 |
| 4000 | 157.97 | 0.4587 | 18.37 | 0.00216 | 0.00095 |
| 4250 | 158.29 | 0.4621 | 18.04 | 0.00247 | 0.00054 |
| 4500 | 152.94 | 0.4619 | 18.50 | 0.00146 | 0.00087 |
| 4750 | 135.46 | 0.4514 | 18.72 | 0.00432 | 0.00157 |
| 5000 | 148.86 | 0.4848 | 18.75 | 0.00354 | 0.00148 |

Les colonnes MSE de cycle sont les valeurs du **batch d'entra?nement** au step
indiqu?, pas des moyennes de validation. Le plus faible FID de validation observ?
est 135,39 au step 1 000 ; au step 5 000, FID 148,86, SSIM 0,4848 et PSNR
18,75 dB. Le dernier checkpoint enregistr? est au step 5 000. Il ne faut pas en
d?duire une performance sur le test ind?pendant ni une fid?lit? biologique.

Les [courbes](../outputs/nca_cyclegan/version_0/metrics.png), les
[exemples](../outputs/nca_cyclegan/version_0/samples/) et les checkpoints de ce
lancement restent conserv?s dans le projet.

## Nouvelle d?cision : PatchNCE au lieu de la loss de cycle

Les deux g?n?rateurs et les deux discriminateurs sont conserv?s, mais on retire
les passages de reconstruction et toute MSE de cycle. Dans chaque sens, PatchNCE
compare des repr?sentations de positions correspondantes entre l'image source et
sa traduction ; les autres positions de la m?me image servent de n?gatifs. Deux
encodeurs de caract?ristiques appris, distincts selon le sens, produisent trois
?chelles et des projections. Les cl?s de r?f?rence sont d?tach?es du gradient.
La loss totale du g?n?rateur est la somme des deux losses adversariales et des
deux PatchNCE pond?r?es par `lambda_nce`. Aucun patch de l'IHC g?n?r?e n'est compar?
? l'IHC r?elle appari?e dans une loss.

Cette m?thode s'inspire de [CUT / PatchNCE](https://arxiv.org/abs/2007.15651), mais
utilise des encodeurs d?di?s plut?t que les features internes d'un g?n?rateur CUT :
ce n'est donc pas une reproduction compl?te de CUT. Sans coh?rence de cycle, ce
mod?le est une traduction NCA bidirectionnelle adversariale avec PatchNCE. La
correspondance des patches peut aider ? pr?server les structures sans garantir la
fid?lit? du marquage ni les couleurs. L'absence de loss pixel ? pixel est un choix
exp?rimental ; la qualit? doit ?tre valid?e sur les m?triques et les images.

Le nouvel essai repart de poids neufs et conserve le m?me split, le m?me sous-ensemble
de validation et les m?mes m?triques. Les r?sultats restent ? mesurer.


### Premi?re validation PatchNCE

L'entra?nement a d?marr? depuis des poids neufs. Au step 250, sur les m?mes
128 tuiles de validation, le FID est 250,71, le SSIM 0,2872 et le PSNR 16,00 dB.
C'est un point tr?s pr?coce ; l'entra?nement continue et il ne permet pas de
conclure sur la m?thode. La premi?re planche et le checkpoint ont ?t? cr??s dans
`outputs/nca_patchnce/version_0/` et `checkpoints/nca_patchnce/version_0/`.


### R?sultats de l'exp?rience PatchNCE arr?t?e

L'entra?nement a ?t? arr?t? ? la demande de l'utilisateur. Les r?sultats ci-dessous
portent sur les m?mes 128 tuiles de validation que l'essai cycle. Les losses PatchNCE
sont celles d'un batch d'entra?nement, pas une moyenne de validation.

| Step | FID val ? | SSIM val ? | PSNR val (dB) ? | PatchNCE HE | PatchNCE IHC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 250.71 | 0.2872 | 16.00 | 3.6409 | 4.4719 |
| 500 | 209.33 | 0.3730 | 16.10 | 1.8246 | 2.1992 |
| 750 | 176.59 | 0.3804 | 16.04 | 0.9060 | 1.8216 |
| 1000 | 173.86 | 0.3870 | 15.70 | 0.8485 | 1.5358 |
| 1250 | 172.70 | 0.3825 | 16.07 | 0.7563 | 1.2383 |
| 1500 | 177.85 | 0.3828 | 16.01 | 0.8126 | 1.1686 |
| 1750 | 173.47 | 0.3852 | 15.86 | 1.7371 | 0.7868 |
| 2000 | 169.89 | 0.3841 | 15.96 | 1.5016 | 1.5547 |
| 2250 | 182.94 | 0.4125 | 16.29 | 0.7765 | 0.8675 |
| 2500 | 171.62 | 0.4049 | 16.01 | 0.5509 | 0.8824 |
| 2750 | 171.12 | 0.3843 | 16.04 | 0.4513 | 1.0828 |
| 3000 | 185.26 | 0.4046 | 16.20 | 0.9242 | 0.9512 |
| 3250 | 171.27 | 0.4044 | 16.12 | 0.7513 | 0.8731 |
| 3500 | 181.47 | 0.4007 | 16.10 | 0.9380 | 1.7219 |
| 3750 | 171.32 | 0.4108 | 16.36 | 1.1744 | 1.0818 |
| 4000 | 175.80 | 0.4042 | 16.36 | 0.4444 | 0.5608 |
| 4250 | 173.04 | 0.4079 | 16.35 | 1.6013 | 3.4115 |
| 4500 | 171.16 | 0.4107 | 16.35 | 0.2875 | 0.5279 |
| 4750 | 167.80 | 0.4232 | 16.59 | 0.6446 | 0.6258 |
| 5000 | 180.72 | 0.4167 | 16.42 | 0.4542 | 2.1544 |
| 5250 | 174.15 | 0.4233 | 16.74 | 0.5514 | 2.0391 |
| 5500 | 178.28 | 0.4194 | 16.63 | 0.4363 | 1.3063 |
| 5750 | 186.59 | 0.4203 | 16.61 | 0.4494 | 1.3961 |
| 6000 | 182.72 | 0.4188 | 16.56 | 1.5525 | 0.7748 |

Le meilleur FID observ? est 167,80 au step 4 750 ; ? la derni?re validation
termin?e, au step 6 000, FID 182,72 et SSIM 0,4188. Le dernier checkpoint enregistr?
est au step 6000. Sur ce sous-ensemble, le meilleur FID de l'essai
avec MSE de cycle ?tait 135,39 ; ces valeurs ne sont pas des scores de test et la
variabilit? reste importante. Les [courbes](../outputs/nca_patchnce/version_0/metrics.png),
les [exemples](../outputs/nca_patchnce/version_0/samples/) et les checkpoints sont
conserv?s. Les encodeurs PatchNCE de cet essai sont peu profonds : trois convolutions
avec champs r?ceptifs de 3, 5 et 9 pixels, et non un mod?le de pathologie pr?entra?n?.
