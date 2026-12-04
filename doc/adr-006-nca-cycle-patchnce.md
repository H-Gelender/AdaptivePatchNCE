# ADR 006 — Associer cohérence de cycle et PatchNCE pour la traduction NCA

- **Statut :** hypothèse expérimentale ; comparaison en cours.
- **Date :** 2026-12-04

## Observations

Sur le même sous-ensemble fixe de 128 tuiles de validation, les meilleurs FID
observés sont 135,39 pour le CycleGAN NCA avec MSE de cycle (step 1 000), 167,80
pour le NCA avec PatchNCE (step 4 750) et 162,62 pour le NCA GRU hiérarchique avec
PatchNCE (step 5 750). Au dernier point du modèle GRU + PatchNCE, step 7 250, le
FID est 167,94, le SSIM 0,4515 et le PSNR 16,91 dB. Son dernier checkpoint a été
sauvegardé à ce step avant arrêt. Les autres résultats et limites sont consignés
dans les [ADR 004](adr-004-nca-translation-patchnce.md) et
[ADR 005](adr-005-hierarchical-gru-nca.md).

Ces chiffres de validation sont instables sur 128 tuiles et ne constituent pas une
comparaison sur le test. Le modèle cycle et le modèle GRU ont des architectures et
nombres de pas différents : ils ne permettent pas d'attribuer l'écart à la seule
loss de cycle. Sur une [planche du modèle GRU au step 6 500](../outputs/nca_gru_patchnce/version_0/samples/step_00006500.png),
la sortie apparaît gris-vert par rapport à l'IHC ; cette observation visuelle ne
suffit pas à mesurer la fidélité des colorations sur tout le jeu.

## Hypothèse et protocole

Tester si réintroduire la cohérence de cycle améliore l'adaptation tout en conservant
PatchNCE. Le nouveau modèle garde exactement l'architecture GRU hiérarchique, les
poids PatchNCE, les pas NCA, le seed, les données et le sous-ensemble de validation
de l'essai GRU précédent. La seule modification de la configuration est l'ajout de
`lambda_cycle: 10.0` :

```text
loss générateurs = LSGAN_HE + LSGAN_IHC
                 + 1 × (PatchNCE_HE + PatchNCE_IHC)
                 + 10 × (MSE_cycle_HE + MSE_cycle_IHC)
```

Chaque MSE compare une reconstruction après cycle à l'image de départ de ce même
cycle. **Aucune loss ne compare pixel à pixel l'IHC générée avec l'IHC appariée.**
L'essai démarre de poids neufs pour une comparaison contrôlée avec l'essai GRU
PatchNCE ; la nouvelle loss et l'activation d'un passage de reconstruction ajoutent
cependant du temps et de la mémoire. L'hypothèse est informée par la meilleure
performance observée de l'ancien essai à cycle ; elle n'est pas encore confirmée.

Les courbes séparent les deux pertes PatchNCE, les deux MSE de cycle, les pertes
adversariales et les métriques FID/SSIM/PSNR. La validation demeure limitée à 128
tuiles : confirmer une amélioration sur plusieurs graines et le test indépendant,
et vérifier la couleur et la validité biologique avant toute conclusion.


## R?sultats provisoires

Les m?mes 128 tuiles de validation sont utilis?es dans les deux colonnes :

| Step | FID PatchNCE | FID hybride | SSIM PatchNCE | SSIM hybride | PSNR PatchNCE | PSNR hybride |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 | 254.72 | 255.41 | 0.4208 | 0.3708 | 15.69 | 15.41 |
| 500 | 221.67 | 218.12 | 0.3734 | 0.3376 | 15.01 | 14.73 |
| 750 | 212.09 | 204.57 | 0.3949 | 0.3877 | 14.69 | 15.47 |
| 1000 | 248.13 | 206.50 | 0.4065 | 0.4238 | 14.84 | 16.30 |

Au step 1 000, l'hybride obtient un FID inf?rieur et des SSIM/PSNR sup?rieurs ?
l'essai PatchNCE seul au m?me step. Ce r?sultat pr?coce sur une seule graine et un
petit sous-ensemble ne d?montre pas une am?lioration g?n?ralisable ; les sorties
demandent aussi une ?valuation visuelle et biologique. Le meilleur FID observ? dans
l'ancien CycleGAN NCA, 135,39, reste inf?rieur ? ces deux valeurs. L'entra?nement
hybride se poursuit et les checkpoints ainsi que les courbes sont conserv?s dans
`checkpoints/nca_gru_hybrid/version_0/` et `outputs/nca_gru_hybrid/version_0/`.
