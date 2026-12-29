<!-- i18n: source=README.md sha256=95f1bd481a2c -->
# Module 16 : Apprentissage auto-supervisé et JEPA

La section 4 du [module 13](../13-inside-vision-and-jepa/README.md) sondait un
encodeur JEPA livré déjà entraîné. Ici, tu entraînes le tien. Ce module entraîne un
encodeur d'images sans aucune étiquette, de trois façons, dont un petit I-JEPA, et
demande ce que chacune lui apprend ; puis il montre comment un JEPA peut échouer. Il
a quatre sections, chacune avec une figure et les chiffres à côté :

1. **Trois objectifs, un encodeur** : SimCLR, la reconstruction masquée et un petit I-JEPA, face à un encodeur aléatoire et à un encodeur supervisé.
2. **L'effondrement** : l'échappatoire facile d'une perte JEPA, montrée puis bloquée de quatre façons.
3. **Ce que garde chaque encodeur** : des sondes pour la classe, la couleur moyenne et la rotation.
4. **À la manière de Hugging Face** : une sonde linéaire sur DINOv2-small ; LeJEPA, LeVJEPA et V-JEPA en un paragraphe.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

Pour la question du parcours 5, ce module garde le réseau et change la perte. Ce
qu'un encodeur garde dépend de ce que sa perte demande, et une perte qui a une
échappatoire facile la prend.

C'est le troisième module du parcours 5, **Comment l'apprentissage fonctionne**.
Ensuite, le [module 29](../29-learning-new-keeping-old/README.md) demande ce qu'un
modèle oublie quand il apprend du neuf. Plus tard, le
[module 25](../25-world-models-and-planning/README.md) reprend l'objectif JEPA de ce
module pour construire un modèle du monde et y planifier.

**🕹 Interactif :** [Apprentissage auto-supervisé et JEPA](../../explorables/16-self-supervised-and-jepa.html) :
entraîne un JEPA à deux dimensions dans le navigateur, active et désactive le
stop-grad, la cible EMA et le terme de variance, et surveille une jauge de l'écart
type des latents ; puis rejoue les exécutions d'effondrement et les sondes de ce
module.

**✅ Quiz :** [10 questions](../../quizzes/16.html) : teste-toi une fois les scripts lancés.

## Objectifs

À la fin, tu sauras :

- dire ce qu'est un objectif auto-supervisé, et écrire la perte de SimCLR ;
- entraîner un petit encodeur de trois façons et les comparer équitablement, entre un plancher et un plafond ;
- dire pourquoi une perte JEPA peut s'effondrer, et citer quatre façons de l'empêcher ;
- mesurer l'effondrement de deux façons (la dispersion des latents et leur rang effectif) et dire ce que chacune rate ;
- sonder un encodeur pour savoir ce qu'il garde au-delà de la classe ;
- sonder un DINOv2 pré-entraîné, pris sur le Hub de Hugging Face.

## Mise en place

Il te faut CIFAR-10 : 50 000 images d'entraînement et 10 000 images de test, de
32 × 32 pixels, en dix classes. La section 4 y ajoute DINOv2-small. Aucun script ne
lit une étiquette pendant qu'il entraîne un encodeur, sauf pour le plafond supervisé.
Chaque script reste sous les cinq minutes et plafonne sa propre mémoire ; tu peux lire
la leçon sans rien lancer. Les téléchargements, les durées et la mémoire :
[Lancer](#lancer). Le plafond de mémoire et une vérification MPS contre CPU :
[notes de labo](#notes-de-labo).

## 1 · Trois objectifs, un encodeur

Un objectif **auto-supervisé** fabrique ses propres cibles à partir de l'entrée. Trois
familles, un exemple de chacune :

- **Contrastif : SimCLR** (Chen et al., 2020). Transforme chaque image deux fois :
  recadrage aléatoire (20–100% de la surface), retournement, variation aléatoire des
  couleurs, parfois passage en gris. Les deux vues d'une image doivent tomber près
  l'une de l'autre, et loin de toutes les autres vues du lot (batch). La perte,
  NT-Xent, est une entropie croisée : chaque vue doit reconnaître sa partenaire parmi
  les 2B − 1 autres vues, par similarité cosinus divisée par une température τ = 0.2.
  La comparaison se fait après une petite tête de projection, jetée après
  l'entraînement.
- **Reconstruction masquée** (dans l'esprit de MAE, He et al., 2021). Cache 60% des
  64 patchs de 4 × 4 pixels, en les remplaçant par la moyenne du jeu de données ;
  l'encodeur voit le reste, et un petit décodeur doit redessiner les pixels cachés. La
  perte est l'erreur quadratique sur les seuls pixels cachés.
- **Prédire des latents : I-JEPA-lite** (d'après I-JEPA, Assran et al., 2023). Cache
  quatre rectangles de la grille 8 × 8 (chacun en couvre 15–20%). L'encodeur voit le
  reste ; un prédicteur doit deviner, cellule par cellule, ce qu'un second encodeur
  donne pour les cellules cachées **de l'image entière**. Le second encodeur est une
  moyenne glissante lente (EMA) du premier, avec un momentum (inertie) de 0.996
  montant à 1.0, et ne reçoit aucun gradient. La perte compare des latents, pas des pixels.

![Ce que chaque objectif voit pour une image de test](figures/views.png)

**Un seul encodeur.** Les cinq exécutions utilisent le même CNN (`ssl_core.Encoder`,
295 104 paramètres) : cinq convolutions 3 × 3 avec GroupNorm et ReLU, dont deux de
stride 2, puis une convolution 1 × 1 vers 128 nombres par cellule d'une carte 8 × 8.
La moyenne de cette carte, 128 nombres, est ce que lisent les sondes. GroupNorm
normalise les canaux de chaque image par groupes (ici 8), avec les seuls nombres de
cette image. On l'utilise ici à la place de BatchNorm : BatchNorm mélange des
statistiques à travers le lot, et cela seul peut empêcher un JEPA de s'effondrer, ce
qui cacherait la section 2. Les têtes diffèrent (la projection de SimCLR 65 920
paramètres, le décodeur 198 723, le prédicteur 313 344) et sont jetées.

**Ce que voit chaque objectif.** SimCLR reçoit ses deux vues fortement transformées.
Les autres objectifs, plafond supervisé compris, reçoivent une seule vue légère par
image : un recadrage aléatoire de 60–100% de la surface, et un retournement
(`ssl_core.light_view`). Ni variation des couleurs ni rotation, ce qui compte pour la
section 3.

**Un seul budget.** Chaque objectif s'entraîne pendant 250 secondes de temps écoulé
sur MPS : AdamW, taux d'apprentissage 10⁻³ × lot / 256, weight decay (décroissance des
poids) 0.05, warmup sur les premiers 5% du temps, puis cosinus jusqu'à zéro. Pas
cinq minutes pleines : 250 secondes gardent chaque script, chargement des données et
sondes compris, sous la limite de 5 minutes du portable. À durée égale, la
quantité d'entraînement diffère :

| Objectif | Lot | Pas | Images vues |
|---|---|---|---|
| supervisé | 256 | 7,029 | 1,799,424 |
| SimCLR | 512 (deux vues chacune) | 1,737 | 889,344 |
| reconstruction masquée | 256 | 3,264 | 835,584 |
| I-JEPA-lite | 256 | 4,655 | 1,191,680 |

**La sonde.** Gèle l'encodeur, prends les latents moyennés des 50 000 images
d'entraînement, standardise chacun des 128 nombres, et ajuste un classifieur linéaire
(Adam, 100 époques, sur le CPU, pour qu'il donne la même réponse à chaque fois).
Rapporte son exactitude sur les 10 000 images de test. Deux références l'encadrent :
le **plancher**, le même encodeur avec ses poids initiaux aléatoires, et le
**plafond**, le même encodeur entraîné sur les étiquettes pendant les mêmes
250 secondes.

**Devine d'abord.** Avant de regarder : où penses-tu que l'encodeur aléatoire se
situe, sachant que le hasard donne 10% ?

![Exactitude de la sonde linéaire pour chaque objectif](figures/probes.png)

| Encodeur | Sonde de classe, 50 000 images d'entraînement | Sonde de classe, 10 000 |
|---|---|---|
| poids aléatoires (plancher) | 41.8% | 40.1% |
| reconstruction masquée | 47.4% | 45.2% |
| I-JEPA-lite | 50.1% | 47.9% |
| SimCLR | 59.8% | 57.9% |
| supervisé (plafond) | 82.9% | 82.5% |

Les trois objectifs battent le plancher ; aucun n'approche du plafond. Un CNN aléatoire
extrait déjà des caractéristiques (features) correctes sur CIFAR-10 (41.8%, contre 10% pour le
hasard), donc le plancher compte : la reconstruction masquée lui ajoute 5.5 points,
I-JEPA-lite 8.3, SimCLR 18.0.

**Ce que cela montre, et ce que cela ne montre pas.** On voit jusqu'où va chaque
objectif en quatre minutes sur un portable, avec une seule graine et des réglages que
l'on n'a pas optimisés. Ce n'est pas un classement des méthodes. Les exécutions
publiées durent des centaines d'époques ; les nôtres ont vu l'équivalent d'environ 17 à
36 époques d'images, et I-JEPA en particulier est connu pour demander un long
entraînement. L'exécution supervisée avait les étiquettes et quatre fois plus de pas
d'optimiseur que SimCLR. Lis les écarts au plancher, sans trop t'y accrocher.

Un choix a été fait en regardant la sonde. I-JEPA fait passer ses latents cibles par
une LayerNorm ; I-JEPA-lite, non. Quelques essais de 60 secondes, notés par cette même
sonde sur le jeu de test, donnaient l'avantage à la version sans. Le chiffre d'I-JEPA-lite a donc
profité d'un petit tour de réglage sur le test qui le note ; garde-le en tête en pesant
ses 2.7 points d'avance sur la reconstruction masquée.

## 2 · L'effondrement

Une perte JEPA compare deux sorties du même encodeur. Envoie toutes les images sur un
seul point et la prédiction est parfaite : la perte est nulle et l'encodeur n'a rien
appris. C'est l'**effondrement**. Une forme plus douce, l'**effondrement
dimensionnel**, garde les latents distincts, mais le long de quelques directions
seulement.

Deux jauges, sur les latents moyennés de 2 048 images de test :

- **l'écart type normalisé** : normalise chaque latent en L2, prends l'écart type de
  chacun des 128 nombres sur l'ensemble des images, fais la moyenne, multiplie par
  √128. Environ 1 quand les latents se répartissent sur la sphère ; 0 quand ils
  pointent tous dans la même direction. Il ignore la taille : rétrécir ne suffit donc
  pas à le tromper.
- **le rang effectif** : les valeurs propres de la covariance des latents, normalisées
  pour que leur somme fasse 1 ; puis exp(entropie). 128 quand toutes les directions
  portent la même variance, 1 quand une seule la porte. Il ignore la taille lui aussi,
  mais autrement : un nuage réduit à un point minuscule a encore un rang. RankMe
  (Garrido et al., [2022](https://arxiv.org/abs/2210.02885)) est la même idée, tirée
  des valeurs singulières des latents plutôt que des valeurs propres de la covariance,
  et ses auteurs s'en servent pour choisir des réglages sans étiquettes : entre des
  exécutions d'une même méthode, un rang plus élevé allait avec une meilleure sonde.
  Les exécutions ci-dessous montrent où cela échoue.

`src/collapse.py` entraîne l'objectif I-JEPA-lite de la section 1 de cinq façons,
120 secondes chacune, avec les mêmes encodeur, prédicteur, masques, optimiseur et
graine :

| Variante | Cible pour les cellules cachées | Terme ajouté |
|---|---|---|
| no stop-grad (sans stop-grad) | la sortie de l'encodeur lui-même sur l'image entière ; le gradient y entre | aucun |
| stop-grad | la même, détachée | aucun |
| EMA | une moyenne glissante de l'encodeur (l'I-JEPA-lite de la section 1) | aucun |
| VICReg var | comme sans stop-grad | la charnière (hinge) de variance de VICReg sur les latents moyennés : moyenne sur les dimensions de max(0, 1 − écart type) |
| SIGReg | comme sans stop-grad | SIGReg sur les latents moyennés, poids λ = 0.1 : perte = 0.9 × prédiction + 0.1 × SIGReg |

**SIGReg** (Balestriero et LeCun, [LeJEPA](https://arxiv.org/abs/2511.08544), 2025)
demande aux latents de ressembler à une gaussienne standard dans toutes les directions.
Il les projette sur 256 directions unitaires aléatoires et compare chaque projection à
N(0, 1) avec la statistique d'Epps-Pulley : l'écart entre la fonction caractéristique
empirique de la projection et exp(−t²/2), pondéré et intégré sur t. `ssl_core.sigreg`
tient en une dizaine de lignes ; tu l'écris dans l'exercice (c).

**Devine d'abord.** Avant de regarder le tableau : laquelle des cinq variantes, s'il y
en a une, finira avec une sonde de classe au-dessus des 40.1% de l'encodeur aléatoire ?

![Écart type normalisé, rang effectif et perte de prédiction sur 120 secondes, cinq variantes](figures/collapse.png)

| Variante | Pas | Perte de prédiction à la fin | Écart type normalisé | Rang effectif (sur 128) | Sonde de classe, 10 000 images |
|---|---|---|---|---|---|
| no stop-grad | 1,598 | 0.00001 | 0.0015 | 17.8 | 38.1% |
| stop-grad | 2,272 | 0.055 | 0.138 | 2.9 | 35.3% |
| EMA | 2,207 | 0.038 | 0.461 | 5.6 | 44.8% |
| VICReg var | 1,529 | 0.011 | 0.882 | 1.0 | 20.3% |
| SIGReg | 1,375 | 0.285 | 0.968 | 7.8 | 22.1% |
| encodeur aléatoire, non entraîné | | | 0.162 | 16.0 | 40.1% |

Ce que montrent les exécutions :

- **Sans stop-grad, l'encodeur s'effondre.** En six secondes, l'écart type normalisé tombe de
  0.16 à 0.005, et la perte de prédiction à 0.0005 ; après 120 secondes, ils sont à
  0.0015 et 10⁻⁵. Tous les latents pointent dans la même direction. Le rang effectif,
  17.8, ne le voit pas : il mesure la forme de la minuscule dispersion qui reste, et
  ignore sa taille. La sonde lit encore 38.1%, parce qu'elle remet chaque nombre à
  l'échelle avant de classer ; l'information qui reste se trouve dans le cinquième
  chiffre.
- **Le stop-grad seul** garde un peu de dispersion, mais n'utilise qu'environ trois
  directions ; sa sonde (35.3%) est sous le plancher.
- **L'EMA** disperse moins les latents que les deux termes ajoutés, sur environ six
  directions, et c'est la seule variante dont la sonde finit au-dessus du plancher
  (44.8% contre 40.1%).
- **Le terme de variance seul** tient l'écart type près de 0.88 mais met tous les
  latents sur une même droite : rang effectif 1.0 dès le premier relevé, à six
  secondes. La charnière veut que chaque nombre varie ; peu lui importe que les 128
  varient ensemble. VICReg ajoute un terme de covariance contre cela ; cette exécution
  s'en passe exprès.
- **SIGReg** donne la plus grande dispersion (0.968) et, des quatre parades, le plus de
  directions (7.8) ; sa perte de prédiction est la plus élevée. Sa sonde, 22.1%, est
  loin sous le plancher : dispersé ne veut pas dire utile. Au dernier pas enregistré
  (1 300 sur 1 375), le terme SIGReg vaut environ 5.7 fois le terme de prédiction dans
  la perte (0.1 × SIGReg ≈ 1.46 contre 0.9 × 0.285 ≈ 0.26) : cette exécution entraîne
  donc surtout les latents moyennés à avoir l'air gaussiens. La perte multiplie la
  statistique SIGReg par la taille du lot (`ssl_core.sigreg`), donc λ = 0.1 est ici un
  poids élevé. Un λ plus petit pourrait bien donner une meilleure sonde ; on ne l'a pas
  balayé.

**Les jauges ne peuvent pas choisir l'exécution.** Choisis d'après les seules jauges et
tu te trompes : l'exécution au rang effectif le plus élevé (no stop-grad, 17.8) s'est
effondrée, et celle qui a la plus grande dispersion parmi les parades (SIGReg, 0.968) a
une sonde à 22.1%. La seule au-dessus du plancher, EMA, n'a ni l'un ni l'autre. Les
auteurs de RankMe comparent des exécutions d'une même méthode, entraînées jusqu'au bout,
qui diffèrent par leurs réglages ; des exécutions de deux minutes avec des parades
différentes, c'est un autre cadre. Ici, seule la sonde, qui a les étiquettes, départage
les exécutions.

**C'est une démonstration, pas une mesure.** Une graine, 120 secondes, un seul poids par
terme, et des réglages empruntés à des recettes pour ViT, pas ajustés à ce CNN.
L'effondrement de l'exécution sans parade est net ; l'ordre des quatre parades selon la
sonde pourrait changer avec plus de temps ou d'autres poids. LeJEPA rapporte que
l'entraînement avec SIGReg marche bien à grande échelle ; deux minutes ici ne testent pas cela.

## 3 · Ce que garde chaque encodeur

Une sonde de classe pose une question. En voici deux autres, sur les mêmes latents
gelés :

- **la couleur moyenne** : régression ridge des 128 nombres vers le rouge, le vert et le
  bleu moyens de l'image ; R² sur le jeu de test (1 = exact) ;
- **la rotation** : tourne chaque image de 0°, 90°, 180° ou 270° ; un classifieur
  linéaire doit dire de combien (hasard : 25%). Entraîné sur 10 000 images d'entraînement
  à quatre angles, testé sur les 10 000 images de test à quatre angles.

**Devine d'abord.** Avant de regarder : quel encodeur gardera le mieux la couleur
moyenne ?

![Sondes de classe, de couleur moyenne et de rotation pour chaque encodeur](figures/keeps.png)

| Encodeur | Classe | R² de la couleur moyenne | Rotation |
|---|---|---|---|
| poids aléatoires | 41.8% | 0.921 | 47.4% |
| reconstruction masquée | 47.4% | 0.987 | 49.2% |
| I-JEPA-lite | 50.1% | 0.938 | 48.1% |
| SimCLR | 59.8% | 0.775 | 53.1% |
| supervisé | 82.9% | 0.665 | 52.8% |
| DINOv2-small (section 4) | 96.6% | 0.845 | 82.6% |

- **La couleur.** Un CNN aléatoire garde bien la couleur moyenne (0.921). La
  reconstruction masquée, qui doit redessiner des pixels, la garde le mieux (0.987).
  Balestriero et LeCun ([2024](https://arxiv.org/abs/2402.11337)) expliquent pourquoi :
  une perte sur les pixels consacre la capacité du modèle aux directions où les
  pixels varient le plus, et la couleur moyenne en fait partie ; ces directions aident
  peu à nommer l'objet. Littwin et al. ([2024](https://arxiv.org/abs/2407.03475))
  montrent, dans des réseaux linéaires profonds, qu'un JEPA favorise au contraire les
  caractéristiques qui prédisent le mieux le reste de l'entrée. SimCLR, entraîné à
  donner la même réponse malgré la variation des couleurs, la garde moins (0.775), et
  l'encodeur supervisé, qui n'a besoin de la couleur que dans la mesure où elle aide à
  nommer la classe, la garde le moins (0.665). Chaque objectif garde ce que sa tâche récompense.
- **La rotation.** Aucun petit encodeur ne distingue les angles beaucoup mieux que
  l'encodeur aléatoire : de 47.4% à 53.1%. Aucun n'a vu d'image tournée à
  l'entraînement, et la moyenne de la carte garde peu d'informations sur l'emplacement des choses ;
  c'est peut-être pour cela. DINOv2 atteint 82.6%.

La lecture sur la couleur concorde avec ce que chaque perte demande. Avec une seule
graine par encodeur, on ne peut pas dire quelle part des écarts de 0.1 à 0.3 survivrait
à une nouvelle exécution.

## 4 · À la manière de Hugging Face

Des encodeurs auto-supervisés entraînés à grande échelle sont sur le Hub, prêts à être
sondés. [DINOv2](https://arxiv.org/abs/2304.07193) (Oquab et al., 2023) entraîne un ViT
avec deux pertes auto-supervisées, l'auto-distillation à partir d'un enseignant EMA
(DINO) et la prédiction masquée dans l'espace latent (iBOT), sur 142 millions d'images
sélectionnées. Le petit modèle a 22 millions de paramètres :

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
h = model(pixel_values=x)                     # x: (B, 3, 224, 224), ImageNet-normalised
feats = torch.cat([h.pooler_output, h.last_hidden_state[:, 1:].mean(1)], 1)   # (B, 768)
```

`src/dinov2_probe.py` agrandit les images de CIFAR-10 de 32 à 224 pixels (bicubique),
prend le token CLS et la moyenne des tokens de patch (768 nombres), et ajuste la sonde
de la section 1. Pour rester sous les cinq minutes, le script utilise les 10 000
premières images d'entraînement (à comparer à la colonne 10 000 images de la section 1) ;
la sonde de rotation utilise 2 000 images d'entraînement et 2 000 images de test,
chacune à quatre angles.

| | Valeur |
|---|---|
| Sonde de classe, 10 000 images d'entraînement | 96.6% |
| R² de la couleur moyenne | 0.845 |
| Sonde de rotation | 82.6% |

96.6% contre 82.5% pour notre encodeur supervisé sur les mêmes 10 000 images. Les deux
diffèrent sur tout ce qui compte (75 fois plus de paramètres, un côté d'image 7 fois plus
grand, 142 millions d'images d'entraînement) : c'est donc une référence, pas un match.
Elle montre ce que la même sonde lit dans un encodeur auto-supervisé entraîné à grande
échelle.

[DINOv3](https://arxiv.org/abs/2508.10104) (Siméoni et al., 2025) agrandit DINOv2, en
données et en taille de modèle, et y ajoute le **Gram anchoring** (ancrage de Gram), une
perte qui empêche les caractéristiques de chaque patch de se dégrader pendant un long
entraînement. C'est la version qu'un lecteur rencontre d'abord en 2026. Ce module garde
DINOv2-small : il est petit, et sa révision est fixée.

**LeJEPA, LeVJEPA et V-JEPA.** [V-JEPA](https://arxiv.org/abs/2404.08471) (Bardes et al.,
2024) et [V-JEPA 2](https://arxiv.org/abs/2506.09985) (Assran et al., 2025) étendent
I-JEPA à la vidéo : cacher des blocs d'un clip dans l'espace et le temps, et prédire
leurs latents à partir du reste avec un encodeur cible EMA, comme dans la section 1.
[LeJEPA](https://arxiv.org/abs/2511.08544) (Balestriero et LeCun, 2025) abandonne l'EMA,
le stop-grad et les planifications, et empêche l'effondrement avec SIGReg seul, comme
dans la dernière variante de la section 2. [LeVJEPA](https://arxiv.org/abs/2608.27395)
(Kuhn et al., 2026) applique l'objectif de LeJEPA à la vidéo, avec un seul encodeur, un
projecteur et SIGReg, et rapporte qu'il égale ou bat V-JEPA 2 avec 5.6 à 20.8 fois moins
de calcul de pré-entraînement, à nombre d'époques égal sur les mêmes données. Cette
dernière affirmation est celle des auteurs, dans une prépublication. Ce module ne fait
tourner aucun modèle vidéo : leurs poids sont lourds, et une API que l'on n'a pas testée
donnerait du code non testé.

## Lancer

```bash
cd modules/16-self-supervised-and-jepa/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| CIFAR-10 (`uoft-cs/cifar10`, révision `0b27149`) | 144 Mo de parquet ; un `.npz` de 185 Mo avec les images décodées | cache de Hugging Face ; le `.npz` dans `~/.cache/huggingface/mlcourse/`, à la première exécution |
| DINOv2-small (`facebook/dinov2-small`, révision `ed25f3a`) | 88 Mo (`model.safetensors` et `config.json`) | cache de Hugging Face, à la première exécution de `dinov2_probe.py` |

Chaque objectif s'entraîne pendant un budget fixe de **temps écoulé** : une autre tâche
sur le GPU réduirait donc son nombre de pas ; les pas atteints par chaque exécution sont
dans son JSON.

Chaque script note son temps et son pic de mémoire (RSS du processus d'après
`getrusage`, et `torch.mps.driver_allocated_memory()`) dans son fichier de résultats :

| Script | Minutes | Pic RSS | Pic pilote MPS |
|---|---|---|---|
| `src/pretrain.py --objective random` | 0.14 | 0.87 Go | 1.59 Go |
| `src/pretrain.py --objective supervised` | 4.34 | 0.64 Go | 1.61 Go |
| `src/pretrain.py --objective simclr` | 4.69 | 0.66 Go | 2.04 Go |
| `src/pretrain.py --objective mae` | 4.30 | 0.92 Go | 1.61 Go |
| `src/pretrain.py --objective jepa` | 4.30 | 0.91 Go | 1.61 Go |
| `src/collapse.py`, chacune des cinq variantes | 2.04 à 2.06 | 0.64 à 0.70 Go | 1.04 à 2.04 Go |
| `src/dinov2_probe.py` | 3.15 | 0.76 Go | 2.16 Go |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1, un script à la fois.

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec `--figures`,
redessine toutes les figures une fois que tous les résultats existent. Lance-les un par
un.

```bash
uv run python src/pretrain.py --objective random
```

```bash
uv run python src/pretrain.py --objective supervised
```

```bash
uv run python src/pretrain.py --objective simclr
```

```bash
uv run python src/pretrain.py --objective mae
```

```bash
uv run python src/pretrain.py --objective jepa
```

```bash
uv run python src/collapse.py --variant no-stop-grad    # also stop-grad, ema, vicreg-var, sigreg
```

```bash
uv run python src/dinov2_probe.py --figures
```

Pour un aperçu rapide, `--budget 30 --no-write` entraîne pendant 30 secondes et n'écrit
rien.

Redessine toutes les figures à partir des JSON versionnés, sans charger de modèle :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable à partir des JSON :

```bash
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer. Les trois tournent sur le CPU en une seconde.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_nt_xent.py`** : écris la perte de SimCLR. Prédis sa valeur quand tous
  les embeddings sont le même vecteur.
- **(b) `exercise_b_meters.py`** : écris l'écart type normalisé, le rang effectif et la
  charnière de variance de VICReg, puis lance-les sur trois nuages : une gaussienne, un
  point avec un bruit minuscule, et une droite. Prédis quelle jauge voit quel
  effondrement.
- **(c) `exercise_c_sigreg.py`** : écris le test d'Epps-Pulley de SIGReg. Prédis l'ordre
  de trois nuages selon leur score.

## Tests

```bash
uv run pytest
```

Vingt-quatre tests, moins de 5 secondes, aucun modèle chargé. Ils comparent nos solutions
à `src/ssl_core.py` et les résultats versionnés au budget du portable ; ils vérifient que
chaque objectif a entraîné le même encodeur pendant les mêmes secondes et que le plancher
aléatoire est là ; et ils comparent l'explorable aux résultats.

## Pour aller plus loin

- Entraîne plus longtemps. `--budget` accepte n'importe quel nombre de secondes ; les
  écarts entre sondes de la section 1 peuvent grandir ou se réduire.
- Ajoute le terme de covariance de VICReg à la variante `VICReg var`, et regarde le rang
  effectif.
- Pour la rotation, sonde la carte 8 × 8 au lieu de sa moyenne : la moyenne jette la
  disposition. Les caractéristiques de chaque patch sont ce que protège le Gram anchoring
  de DINOv3.
- Balaie le λ de SIGReg (0.005, 0.02, 0.05, 0.1), et regarde si le rang effectif choisit
  le même λ que la sonde.
- Balestriero et LeCun, [Learning by Reconstruction Produces Uninformative Features for Perception](https://arxiv.org/abs/2402.11337) (2024), et Littwin et al., [How JEPA Avoids Noisy Features](https://arxiv.org/abs/2407.03475) (2024) : pourquoi des cibles en pixels et des cibles latentes gardent des choses différentes.
- [solo-learn](https://github.com/vturrisi/solo-learn) et
  [lightly](https://github.com/lightly-ai/lightly) implémentent beaucoup de méthodes
  auto-supervisées ; la documentation de lightly contient un exemple de LeJEPA.

## Bilan : tu sais maintenant…

- écrire la perte de SimCLR et dire ce que fait la température ;
- dire pourquoi un JEPA peut s'effondrer, et comment le stop-grad, une cible EMA, un terme de variance et SIGReg s'y opposent chacun ;
- lire l'écart type normalisé et le rang effectif, et donner un cas que chacun rate ;
- expliquer pourquoi un encodeur aléatoire est le bon plancher pour une sonde ;
- dire ce que la reconstruction masquée garde et que SimCLR perd, et pourquoi ;
- sonder DINOv2 depuis le Hub, et dire pourquoi son chiffre est une référence, pas un rival.

## Suite

[Module 29](../29-learning-new-keeping-old/README.md). Tous les encodeurs entraînés ici
partaient de poids aléatoires. Le module 29 part d'un modèle qui sait déjà quelque chose,
lui apprend du neuf, et mesure ce qu'il perd.

## Liens

- Chen et al., [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709) (SimCLR, 2020)
- He et al., [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) (MAE, 2021)
- Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (I-JEPA, 2023)
- Grill et al., [Bootstrap Your Own Latent](https://arxiv.org/abs/2006.07733) (BYOL, 2020), la cible EMA
- Chen et He, [Exploring Simple Siamese Representation Learning](https://arxiv.org/abs/2011.10566) (SimSiam, 2020), le stop-grad et la jauge de l'écart type normalisé
- Bardes et al., [VICReg](https://arxiv.org/abs/2105.04906) (2021)
- Balestriero et LeCun, [LeJEPA](https://arxiv.org/abs/2511.08544) (2025), SIGReg
- Garrido et al., [RankMe](https://arxiv.org/abs/2210.02885) (2022), le rang effectif comme score sans étiquettes
- Oquab et al., [DINOv2](https://arxiv.org/abs/2304.07193) (2023) ; Siméoni et al., [DINOv3](https://arxiv.org/abs/2508.10104) (2025)
- Bardes et al., [V-JEPA](https://arxiv.org/abs/2404.08471) (2024) ; Assran et al., [V-JEPA 2](https://arxiv.org/abs/2506.09985) (2025)
- Kuhn et al., [LeVJEPA](https://arxiv.org/abs/2608.27395) (2026)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce fichier fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` : le GPU
Apple peut prendre au plus la moitié de ce que Metal recommande, et une exécution qui
dépasse cette limite s'arrête avec une erreur au lieu de pousser le Mac dans le swap. Le
temps et la mémoire de chaque script sont dans [Lancer](#lancer).

### MPS contre CPU

Une passe avant de DINOv2-small sur huit images de test, sur le CPU puis sur MPS :
différence absolue maximale de 4.4 × 10⁻⁵ dans la sortie CLS de 384 nombres (les sorties
vont jusqu'à 10.7), similarité cosinus la plus basse de 0.9999999. Dans `results/dinov2.json`,
`mps_vs_cpu`.
