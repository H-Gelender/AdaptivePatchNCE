# Réentraînement de l'essai 3 de l'étape 3

## Choix et protocole

La configuration retenue est celle de l'essai 3 de l'étape Optuna consacrée aux losses locales. À l'époque de son meilleur FID, elle offrait un compromis intéressant : FID 140,90, SSIM 0,5633, PSNR 15,13 dB et Wasserstein 0,0660, contre respectivement 138,24, 0,4980, 14,41 dB et 0,0803 pour l'essai 19. Ce choix privilégie conjointement similarité structurelle et distribution des intensités ; il ne signifie pas que l'essai 3 est le meilleur sur toutes les métriques. La configuration de l'étape 2, essai 14, affichait notamment un FID de 119,85 et une WD de 0,0615, avec un SSIM de 0,4768. Ces valeurs correspondent à l'époque du meilleur FID de chaque essai, pas nécessairement aux extrêmes individuels des autres métriques.

Le modèle a été réentraîné depuis zéro, sans checkpoint Optuna : CycleGAN à deux générateurs ResNet et deux discriminateurs PatchGAN, 5,3 millions de paramètres entraînables au total. Il utilise un crop apparié 256 × 256 sans redimensionnement, 1 000 tuiles d'entraînement, batch 4, graine 42 et 10 époques sur RTX 4070 Ti. Les 128 paires de validation sont issues de la séparation par image source et sont évaluées en pleine taille ; le jeu test indépendant n'a pas été utilisé. La configuration complète est dans [hparams.yaml](hparams.yaml) et le [script de lancement](run_stage3_trial3_training.py) conserve le protocole.

Les cinq blocs partagent leurs réglages entre les deux générateurs : encodeur bas `gradient` (0,01735), encodeur haut `gradient` (0,11104), bottleneck `edge` (0,04253), décodeur haut `feature_matching` (0,02868) et décodeur bas `gradient` (0,18484). L'encodeur haut est mis à jour tous les huit batches, phase 5 ; les autres le sont à chaque batch, sans accumulation. Aucun bloc n'est gelé.

La validation et la CKA ont lieu à chaque époque, contre une validation toutes les deux époques et aucune CKA pour l'essai Optuna. Les résultats du réentraînement et de la recherche ne sont donc pas une reproduction stricte : l'évaluation supplémentaire peut modifier la trajectoire aléatoire. Une seule graine a été observée et le même sous-ensemble de validation a servi à la recherche et à ce réentraînement.

## Performances de validation

| Époque | FID ↓ | SSIM ↑ | PSNR (dB) ↑ | WD ↓ |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 194,34 | 0,4548 | 14,36 | 0,0711 |
| 2 | 202,13 | 0,4847 | 15,17 | 0,0752 |
| 3 | 210,05 | **0,5348** | 14,63 | 0,1011 |
| 4 | 196,30 | 0,4906 | 15,36 | 0,0818 |
| 5 | 164,24 | 0,5058 | 15,16 | 0,0812 |
| 6 | 244,15 | 0,5293 | **15,49** | 0,0852 |
| 7 | 172,30 | 0,5009 | 14,62 | 0,0768 |
| 8 | 195,81 | 0,5121 | 14,59 | 0,0670 |
| 9 | 180,41 | 0,5135 | 14,56 | **0,0623** |
| 10 | **160,57** | 0,4798 | 13,69 | 0,0948 |

Le meilleur SSIM est obtenu à l'époque 3, alors que la meilleure WD apparaît à l'époque 9 et le meilleur FID à l'époque 10. Les critères ne désignent donc pas le même état du modèle. La WD mesure ici la distance de Wasserstein 1D entre histogrammes d'intensité RGB, moyennée sur les canaux : elle ne vérifie pas la disposition spatiale. Le FID sur 128 paires est sensible à l'échantillon et utilise Inception, non spécialisé en histologie. La SSIM et la PSNR évaluent les images appariées. Les [métriques complètes](metrics.csv) contiennent également les losses et gradients.

Le checkpoint sélectionné automatiquement selon le SSIM est celui de l'époque **3**. Son nom `epoch=002-ssim=0.5348.ckpt` utilise l'index Lightning commençant à zéro ; `last.ckpt` correspond à l'époque 10. Ces deux fichiers restent locaux et ne sont pas inclus dans Git.

## Images générées

Chaque [grille](samples/) montre les mêmes quatre paires de validation : entrée HE en haut, sortie générée au milieu et cible IHC en bas. À l'[époque 3](samples/epoch_003.png), les contours généraux du tissu restent perceptibles, mais les teintes et intensités des structures diffèrent de la cible. Sur la troisième colonne, l'entrée est presque uniforme et la sortie contient des motifs dans sa partie basse qui ne correspondent pas clairement à la cible. À l'[époque 10](samples/epoch_010.png), la coloration brune est plus marquée dans certaines régions, notamment la quatrième colonne, mais sa répartition et son intensité diffèrent de la cible ; la texture dans la région presque vide persiste. Ces observations portent sur quatre exemples seulement et ne constituent pas une validation histologique.

## Gradients

Les [courbes](gradients.png) représentent, par bloc et générateur, la norme L2 moyenne par époque sur les batches où le bloc est actif. Elles combinent les contributions locales et globales et ne décrivent ni les pics par batch, ni la taille effective des mises à jour Adam. Les blocs de tailles différentes ne sont pas normalisés par leur nombre de paramètres.

Pour `G_B/encoder_low_features`, la norme moyenne passe de 11,81 à l'époque 1 à 38,24 à l'époque 3, puis 76,53 à l'époque 10. Pour `G_A/encoder_low_features`, elle passe de 10,46 à 16,64 puis 20,83. À l'inverse, `G_A/decoder_low_features` augmente de 17,77 à 27,62 à l'époque 3 puis descend à 11,52 à l'époque 10. Les gradients évoluent donc de façon différente selon les blocs et les sens de traduction ; leur hausse ne garantit pas une amélioration simultanée des scores. L'encodeur haut n'est mesuré que sur ses pas actifs, ce qui doit être pris en compte dans les comparaisons.

## Similarité des représentations : CKA

Les [matrices CKA](cka/) portent sur les 128 mêmes paires de validation, avec pooling spatial sur une grille 4 × 4 et CKA linéaire centrée. Une valeur élevée traduit une organisation similaire des exemples, pas des représentations identiques ni une preuve de redondance fonctionnelle. Les valeurs sont sensibles à l'échantillon, au pooling et à l'estimateur biaisé ; la comparaison entre générateurs porte sur des entrées HE et IHC appariées mais différentes.

| Paire de blocs | Époque 1 | Époque 3 | Époque 10 |
| --- | ---: | ---: | ---: |
| G_A encodeur bas / encodeur haut | 0,973 | 0,969 | 0,940 |
| G_B encodeur bas / encodeur haut | 0,982 | 0,967 | 0,921 |
| G_A bottleneck / décodeur haut | 0,974 | 0,958 | 0,863 |
| G_B bottleneck / décodeur haut | 0,974 | 0,975 | 0,940 |
| G_A encodeur bas / décodeur bas | 0,538 | 0,197 | 0,115 |
| G_A décodeur bas / G_B décodeur bas | 0,074 | 0,121 | 0,304 |

Les deux étages d'encodage restent très similaires dans chaque générateur, tout comme le bottleneck et le décodeur haut, même si plusieurs de ces similarités baissent. Dans `G_A`, l'encodage bas et le décodage bas deviennent nettement moins similaires au cours de l'entraînement. Les décodeurs bas des deux générateurs deviennent plus similaires entre eux, mais restent modérément proches à l'époque 10. Ces tendances décrivent les représentations sur ce sous-ensemble ; elles ne permettent pas de conclure qu'un bloc peut être supprimé ou gelé, ni qu'une variation de CKA cause une variation des scores.

## Bilan

Le choix de l'essai 3 était cohérent avec le compromis recherché dans les résultats Optuna. Lors du réentraînement, les meilleurs SSIM et WD apparaissent à des époques différentes et les images conservent des écarts visibles, dont des motifs sur une zone presque vide. Les mesures de CKA révèlent des proximités fortes entre certains blocs adjacents et une différenciation progressive d'autres représentations, sans établir leur rôle causal ni la qualité histologique du modèle. La performance rapportée reste celle d'une seule exécution sur un sous-ensemble de validation déjà utilisé pour sélectionner la configuration.
