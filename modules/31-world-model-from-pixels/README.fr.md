<!-- i18n: source=README.md sha256=20760d5908b8 -->
# Module 31 : Un modèle du monde à partir de pixels

Le JEPA du module 25 a appris à laisser tomber l'agent, et son planificateur
n'atteignait pas le but plus souvent que des déplacements aléatoires. Ce module pose
une seule question :

> **Un petit JEPA entraîné de bout en bout à partir d'images peut-il planifier sans
> s'effondrer, et qu'est-ce qui corrige l'échec du module 25 ?**

Il construit un modèle du monde à partir de pixels comme le fait LeWorldModel (LeWM,
2026), avec deux pertes et rien d'autre, à l'échelle d'un portable ; il s'en sert pour
planifier de trois façons ; puis il revient à la grille du module 25 et y ajoute, un par
un, les termes supplémentaires de PLDM (2025), un modèle du monde JEPA qui ajoute des
termes contre l'effondrement et un terme qui nomme l'action entre deux images. Il a cinq
sections, chacune avec une figure et les chiffres à côté :

1. **Deux pièces en 64 × 64 pixels** : un portage de la tâche TwoRoom de stable-worldmodel, ses données et ses tâches de test.
2. **Un LeWorldModel en miniature** : un encodeur, un prédicteur, une perte de prédiction et SIGReg ; quatre recettes, trois graines chacune.
3. **Planifier dans l'espace latent** : CEM, tirs aléatoires et descente de gradient, face à un expert, à des déplacements aléatoires, à un modèle parfait et à un réseau non entraîné.
4. **Retour à la grille du module 25** : dynamique inverse, variance et covariance, régularité temporelle et SIGReg, un par un.
5. **À la manière des bibliothèques** : l'environnement, les pertes et le solveur CEM de stable-worldmodel face aux nôtres.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré. Ce que l'on prévoyait, écrit avant toutes ces
exécutions, est dans [`results/expectations.json`](results/expectations.json) ;
la fin du README en fait le bilan.

Ce module appartient au parcours 9, **Agir et planifier**. Il s'appuie sur le
[module 16](../16-self-supervised-and-jepa/README.md) (JEPA, SIGReg, les jauges
d'effondrement) et sur le [module 25](../25-world-models-and-planning/README.md)
(les modèles du monde, les tirs aléatoires, le JEPA qui a laissé tomber l'agent). Lis-le
après le [module 36](../36-proofs-a-machine-can-check/README.md) ; c'est le dernier
module dans l'ordre de lecture du cours.

**🕹 Interactif :** [Un modèle du monde à partir de pixels](../../explorables/31-world-model-from-pixels.html) :
place l'agent et le but, vois le coût du planificateur sur les deux pièces, regarde les
trajets imaginés par CEM se resserrer tour après tour, et active les termes de PLDM
sur la grille du module 25.

**✅ Quiz :** [10 questions](../../quizzes/31.html) : teste-toi une fois les cinq sections lues.

## Objectifs

À la fin, tu sauras :

- écrire un petit monde, le dessiner en images, et recueillir les trajectoires d'un expert bruité ;
- entraîner un modèle du monde JEPA de bout en bout à partir de pixels avec une perte de prédiction et SIGReg, et dire ce que fait chaque terme ;
- distinguer un latent effondré d'un latent utile avec des sondes, des jauges d'effondrement et une courbe de distance ;
- planifier dans un espace latent avec CEM, des tirs aléatoires et des gradients, et lire chaque résultat face à un plancher, un plafond et des témoins ;
- dire pourquoi un latent qui contient l'agent peut quand même faire échouer un planificateur, et comment le vérifier ;
- vérifier ton propre code face à celui d'une bibliothèque, ligne à ligne.

## Mise en place

```bash
cd modules/31-world-model-from-pixels/python
```

```bash
uv sync
```

Rien à télécharger depuis le Hub. `uv sync` installe `stable-worldmodel`
0.1.1 depuis PyPI pour la section 5, avec OpenCV et imageio, dont son import a
besoin. Le monde, les données et tous les modèles sont fabriqués ici.

**Le garde-fou du portable.** Chaque script importe `src/common.py` avant torch. Ce
fichier fixe `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, comme dans tous les modules, et limite torch à
4 threads. L'entraînement tourne sur le GPU (MPS) ; la planification et la grille
tournent sur le CPU. Toute exécution de plus de 5 minutes s'enregistre et continue dans
un nouveau processus : aucun processus ne dépasse donc 5 minutes. Chaque script note son
temps et son pic de mémoire :

| Script | Processus | Le plus long | Total | Pic RSS | Pic pilote MPS |
|---|---|---|---|---|---|
| `src/world.py` | 1 | 0.0 min | 0.0 min | 0.25 Go | 0 (CPU) |
| `src/train.py --all` (12 exécutions) | 19 | 4.54 min | 59.0 min | 1.39 Go | 1.08 Go |
| `src/train.py --summary` | 1 | 2.14 min | 2.1 min | 1.60 Go | 0 (CPU) |
| `src/plan.py --all`, `--followup` (25 lignes) | 25 | 4.51 min | 68.3 min | 0.55 Go | 0 (CPU) |
| `src/grid_terms.py --all` (8 bras) | 8 | 2.69 min | 7.7 min | 0.71 Go | 0 (CPU) |
| `src/grid_terms.py --followup all` (5 bras) | 5 | 2.91 min | 5.7 min | 0.68 Go | 0 (CPU) |
| `src/library.py --checks`, `--plan` | 2 | 2.51 min | 2.5 min | 0.47 Go | 0 (CPU) |

Mesuré sur un Apple M5 avec 16 Go, Python 3.12, torch 2.14.1, pendant que d'autres
tâches se partageaient la machine. L'entraînement sur MPS n'est pas reproductible au bit
près ; les parties sur CPU le sont.

## 1 · Deux pièces en 64 × 64 pixels

[`src/tworoom.py`](python/src/tworoom.py) contient le monde. C'est un portage du
`TwoRoomEnv` de stable-worldmodel avec ses réglages par défaut, une tâche où
PLDM et DINO-WM (un modèle du monde construit sur un encodeur d'images pré-entraîné et
gelé) battent LeWM. L'état est exprimé dans les unités de la bibliothèque, une image de
224 × 224, pour que la section 5 puisse vérifier le portage pas à pas ; seul le dessin
est fait en 64 × 64, à 3.5 unités par pixel.

```python
def step(pos, action):   # move 5 units times the action (in [-1, 1]^2); border; a wall at x = 112 with one door
def render(pos):         # 64 x 64 RGB: white rooms, black wall and border, the agent a red Gaussian dot
def geodesic(p, g):      # walk length: straight within a room, through the door between rooms
def expert_action(pos, goal):  # full speed at the goal, by way of the door
```

![Deux images ; où se trouve l'agent dans les données d'entraînement ; quatre épisodes d'entraînement et l'expert sur une tâche de test](figures/world.png)

L'image ne montre que l'agent : les murs ne bougent jamais et le but n'est pas dessiné.
Le planificateur reçoit le but sous la forme d'une seconde image, avec l'agent dessiné à
l'endroit du but, comme dans LeWM.

| | Valeur |
|---|---|
| Image | 64 × 64 RGB ; 224 unités de la bibliothèque de large, 3.5 par pixel |
| Agent | se déplace d'au plus 5 unités par axe et par pas ; son centre reste dans [21, 203] |
| Mur et porte | x = 112, 10 unités d'épaisseur ; porte pour y dans [35, 63] |
| But atteint | à moins de 16 unités |
| Données d'entraînement | 4 000 épisodes × 92 pas = 368 000 déplacements (372 000 images) |
| Épisodes qui traversent le mur | 70.3% |
| Déplacement moyen | 3.99 unités ; 3.6% des déplacements sous 0.5 unité |
| Tâches de test, autre pièce | 100 (sur 101 tirages) ; marche de 64.6 à 276.3 unités, moyenne 170.6 ; expert : 34.4 pas en moyenne, 58 au plus |
| Tâches de test, même pièce | 100 (sur 171 tirages) ; marche de 60.4 à 182.6 unités, moyenne 98.1 ; expert : 16.9 pas en moyenne, 34 au plus |

**Données d'entraînement.** Les données TwoRoom de LeWM venaient d'une heuristique
bruitée : 10 000 épisodes de 92 pas en moyenne. Ici : 4 000 épisodes de 92 pas. Dans 70%
d'entre eux, un expert bruité marche vers des buts aléatoires (bruit gaussien d'écart
type 0.5 sur chaque déplacement) ; dans 30%, l'agent erre avec un déplacement qui dérive
lentement. Chaque case d'une grille de 32 × 32 posée sur le sol libre contient des images
d'entraînement. Les images sont dessinées au moment où un lot (batch) est tiré : les
données sont donc quelques mégaoctets de positions, pas 372 000 images.

**Tâches de test.** 100 avec le but dans l'autre pièce et 100 dans la même pièce,
chaque paire séparée d'au moins 60 unités de marche. Chaque agent a 150 pas par tâche.

## 2 · Un LeWorldModel en miniature

[`src/lewm.py`](python/src/lewm.py), [`src/train.py`](python/src/train.py).

**Le modèle.** Un encodeur fait de quatre convolutions avec stride (64 → 4 pixels) et d'une
couche linéaire vers 256 nombres, puis un projecteur (linéaire, BatchNorm, GELU,
linéaire) vers l'embedding z. Un prédicteur va de z et d'un bloc de 5 déplacements (10
nombres) au z suivant, par deux couches cachées de 256 et le même genre de
projecteur. L'encodeur a 904 768 paramètres, le prédicteur 245 024. LeWM a un encodeur
ViT-Tiny et un prédicteur transformer à 6 couches, environ 15 millions en
tout ; celui-ci en a 1.15 million. Contrairement à celui du module 25, le prédicteur ne
donne pas z plus un changement : « rien ne bouge » n'est donc pas gratuit.

**La perte** (l'équation 3 de LeWM), sur des lots de 128 clips de 4 images, espacées de
5 pas :

```python
z = encoder(frames)                                   # (B, 4, D), gradient flows here...
pred = predictor(z[:, :-1], actions)                  # (B, 3, D)
loss = mse(pred, z[:, 1:]) + 0.1 * sigreg(z)          # ...and here: no EMA copy, no stop-gradient
```

SIGReg ([LeJEPA](https://arxiv.org/abs/2511.08544), module 16) tire 1 024
directions aléatoires, projette le lot sur chacune, et mesure à quelle distance la
fonction caractéristique de chaque projection se trouve de celle d'une loi normale
standard. Il ne vaut zéro que si toutes les projections ressemblent à N(0, 1). C'est la
seule chose qui empêche l'encodeur d'envoyer toutes les images sur un seul point.

**Quatre recettes**, trois graines chacune, 3 000 pas d'Adam à un taux de 3 × 10⁻⁴ :

- **recette LeWM**, D = 32, λ = 0.1 ;
- **prédiction seule**, D = 32, λ = 0 : le témoin d'effondrement ;
- **D = 8** et **D = 192** (la taille de LeWM lui-même), λ = 0.1.

**Une correction avant tout chiffre.** BatchNorm garde des moyennes glissantes de la
moyenne et de la dispersion de chaque caractéristique (feature), pour s'en servir au moment
du test. Ici, les caractéristiques avant chaque BatchNorm varient très peu, et les
moyennes glissantes, accumulées pendant que les poids bougeaient encore, étaient loin des
vraies valeurs des poids finaux, à l'échelle de cette petite dispersion. Un essai
pilote l'a montré : perte sur les données mises de côté de 0.26 en mode test,
et de 0.018 une fois les moyennes recalculées (`results/expectations.json`). `lewm.recalibrate` recalcule les
moyennes avec les poids finaux sur 50 lots ; tous les chiffres ci-dessous viennent après.

![Perte d'entraînement ; R² de la sonde et jauge d'effondrement ; distance latente face à la distance de marche ; position imaginée face à la vraie](figures/train.png)

Sur des images mises de côté (500 nouveaux épisodes), trois graines chacune :

| Recette | R² de la sonde (x, y), 3 graines | Erreur de la sonde | Écart type normalisé | Rang effectif | Spearman avec la distance de marche | Perte de prédiction, données mises de côté |
|---|---|---|---|---|---|---|
| recette LeWM, D = 32 | 0.77, 0.89, 0.80 | 22.0 unités | 1.00 | 30.9 sur 32 | 0.32 | 0.0098 |
| prédiction seule, D = 32 | 0.14, 0.14, 0.13 | 54.4 unités | **0.02** | 28.9 sur 32 | 0.31 | 0.000012 |
| recette LeWM, D = 8 | 0.26, 0.28, 0.30 | 51.1 unités | 1.00 | 7.9 sur 8 | 0.34 | 0.0074 |
| recette LeWM, D = 192 | 1.00, 1.00, 1.00 | 1.4 unité | 1.00 | 41.8 sur 192 | 0.41 | 0.0131 |
| réseau non entraîné, D = 32 | 0.30 | 46.1 unités | 0.71 | 23.1 sur 32 | 0.03 | |

Sonde : régression ridge en forme close de l'embedding vers (x, y), ajustée sur 20 000
images d'entraînement, notée sur 5 000 images mises de côté ; l'erreur est la distance
moyenne entre la position lue par la sonde et la vraie. Spearman : 5 000 paires
aléatoires d'images mises de côté, distance latente face à distance de marche. Les
colonnes après la deuxième donnent la moyenne des trois graines.

Comment le lire :

- **La prédiction seule s'effondre en un point.** Sa perte de prédiction tombe à
  1.2 × 10⁻⁵, parce que toutes les images vont presque aux mêmes 32 nombres (dispersion
  d'environ 0.0004 par nombre). La jauge de l'écart type normalisé du module 16 le
  signale, à 0.02 ; le rang effectif, non (environ 29 sur 32), parce qu'il ne voit pas
  l'échelle et que la minuscule dispersion restante pointe dans toutes les directions. La
  sonde lit 14% de la position, moins que les 30% du réseau non entraîné.
- **SIGReg empêche l'effondrement pour toutes les graines et toutes les tailles.** L'écart
  type normalisé est d'environ 1.0, et le rang effectif utilise presque tout D à 8 et 32, mais
  seulement 41.8 sur 192.
- **Mais ce que le latent garde dépend de D, dans le sens inverse de ce que l'on
  prévoyait.** À D = 192, une sonde linéaire lit la position presque exactement
  (R² 0.999, 1.4 unité d'erreur) ; à D = 32, 0.82 ; à D = 8, 0.28, moins que le réseau
  non entraîné. Le monde a deux degrés de liberté ; SIGReg demande D directions
  d'allure gaussienne. Notre lecture, non testée ici : avec peu de directions à
  remplir, l'encodeur replie les pièces sur elles-mêmes, et une sonde en ligne droite ne
  peut pas les déplier ; avec 192, il peut étaler les pièces à plat dans quelques
  directions et remplir le reste autrement. Le dégradé de coût de l'explorable montre de
  tels plis : des endroits loin du but que le latent place près de lui.
- **La distance latente est locale.** Panneau 3 : la distance au carré entre les
  embeddings de deux images grandit sur les 30 premières unités de marche, puis
  s'aplatit (D = 32, graine 0 : médiane de 10.8 à moins de 10 unités, 56.6 entre 20 et
  30, 59 à 69 entre 30 et 200). La corrélation de Spearman avec la distance de marche va
  de 0.31 à 0.41 pour toutes les recettes entraînées. Un coût de planification bâti sur
  cette distance peut distinguer « près » de « loin », mais pas « loin » de « plus loin ».
- **Le prédicteur est bon.** À D = 192, la position que la sonde lit dans un
  embedding imaginé est à 6.6 unités de la vraie après un bloc et à 7.6 après six
  (la sonde sur de vraies images : 1.4) ; prédire « aucun déplacement » donne une
  erreur de 16.5 après un bloc et de 61.7 après six. À D = 32, l'erreur imaginée est de 21.5 à 22.6,
  pas pire que l'erreur de la sonde elle-même sur de vraies images (22.0).

## 3 · Planifier dans l'espace latent

[`src/plan.py`](python/src/plan.py). Chaque planificateur voit deux images, maintenant et
le but, et renvoie 5 blocs de 5 déplacements. Son coût est celui de LeWM : la distance au
carré entre l'embedding imaginé après le dernier bloc et l'embedding du but.
L'agent exécute le premier bloc, 5 déplacements, puis planifie de nouveau
(commande prédictive, ou MPC) : au plus 30 plans, 150 pas.

- **CEM**, avec les réglages de LeWM : tire 300 plans d'une gaussienne (moyenne 0,
  dispersion 1 au départ), garde les 30 moins coûteux, réajuste la gaussienne sur eux,
  10 tours ; le plan est la moyenne finale.
- **Tirs aléatoires** (random shooting) : 3 000 plans aléatoires, garde le moins
  coûteux : autant de plans imaginés que CEM.
- **Gradient** : 20 départs aléatoires, 25 pas d'Adam chacun à travers le prédicteur,
  garde le moins coûteux.

Agents fixes : l'**expert** (plafond), des **déplacements aléatoires** (plancher), **CEM
avec le vrai monde comme modèle** et la distance en ligne droite comme coût,
et **CEM sur le réseau non entraîné** (témoin).

![Buts atteints par agent et par type de tâche ; une tâche avec les plans de CEM et des tirs aléatoires](figures/plan.png)

| Agent | Même pièce, 3 graines | Moyenne | Autre pièce, 3 graines | Moyenne |
|---|---|---|---|---|
| expert (plafond) | | 100% | | 100% |
| CEM, vrai monde, coût en ligne droite | | 99% | | 49% |
| **CEM**, D = 32 | 26, 23, 29 | **26.0%** | 10, 14, 10 | **11.3%** |
| **tirs aléatoires**, D = 32 | 74, 67, 69 | **70.0%** | 30, 28, 27 | **28.3%** |
| **gradient**, D = 32 | 70, 64, 69 | **67.7%** | 34, 22, 22 | **26.0%** |
| CEM, D = 8 | 27, 25, 27 | 26.3% | 2, 1, 2 | 1.7% |
| CEM, D = 192 | 29, 28, 25 | 27.3% | 20, 18, 16 | 18.0% |
| CEM, prédiction seule | 0, 0, 0 | 0% | 0, 0, 0 | 0% |
| CEM, réseau non entraîné | | 17% | | 0% |
| actions aléatoires (plancher) | | 1% | | 0% |
| *suivi :* CEM, plan le moins coûteux vu, D = 32, graine 0 | | 58% | | 18% |
| *suivi :* CEM, réajusté sur les plans non écrêtés, D = 32, graine 0 | | 43% | | 22% |
| *suivi :* CEM, plan le moins coûteux vu, D = 192, graine 0 | | 55% | | 38% |

Les trois lignes de suivi ont été écrites après les résultats, pour tester
l'explication ci-dessous ; elles n'ont qu'une graine chacune et n'étaient pas dans les
prévisions.

Ce que montrent les exécutions :

- **Le modèle planifie, à l'intérieur d'une pièce.** Les tirs aléatoires sur le modèle
  D = 32 atteignent 70.0% des buts de la même pièce ; les déplacements aléatoires, 1%. Le
  modèle est assez bon pour que la recherche s'en serve.
- **CEM, le planificateur de LeWM, donne le pire résultat des trois recherches** : 26.0% à
  l'intérieur d'une pièce, contre 70.0% pour les tirs aléatoires avec autant de plans
  imaginés. La section 2 donne la raison : le coût est plat au-delà d'environ 30 unités.
  Quand la plupart des plans tombent sur cette partie plate, seul le bruit départage les
  30 moins coûteux, et la moyenne que CEM réajuste ne pointe nulle part en
  particulier : les exécutions de CEM finissent à une médiane de 84 à 92 unités du
  but, celles des tirs aléatoires à 15. Deux suivis, écrits après les résultats, vont dans
  ce sens. Renvoie le plan le moins coûteux que CEM a vu au lieu de sa moyenne finale, et
  CEM atteint 58% (graine 0, contre 26%). Réajuste la gaussienne sur les candidats avant
  de les écrêter à [-1, 1], comme le fait stable-worldmodel (section 5), et il
  atteint 43%. Écrêter d'abord ramène à ±1 les grands déplacements de chaque candidat
  d'élite : la moyenne réajustée, et le plan avec elle, est donc plus courte que les
  candidats d'élite dont elle vient.
- **La descente de gradient égale presque les tirs aléatoires** (67.7% et 26.0%,
  contre 70.0% et 28.3%). JEPA-WMs (2025) a constaté que les planificateurs par gradient
  se bloquent en navigation 2D ; avec 20 départs aléatoires, le nôtre ne s'est pas
  bloqué, ici.
- **De l'autre côté du mur, tous les planificateurs peinent, et le coût est en cause.**
  CEM avec un modèle parfait et le coût en ligne droite atteint 99% à l'intérieur d'une
  pièce mais 49% à travers le mur : un plan déplace l'agent d'au plus 125 unités par
  axe, et quand la porte n'est pas du côté du but, les plans les moins coûteux
  foncent dans le mur. Un coût latent a le même problème. Dans ce groupe de tâches, les
  images du but sont en moyenne à 170.6 unités de marche ; l'expert, qui vise d'abord la
  porte, a besoin de 58 pas au plus.
- **Un meilleur latent n'a pas rendu CEM meilleur à l'intérieur d'une pièce.** D = 192 lit
  la position presque exactement, mais CEM y atteint 27.3%, comme D = 32
  (26.0%) et D = 8 (26.3%). À travers le mur, il fait mieux (18.0%, contre
  11.3% et 1.7%), et en gardant le plan le moins coûteux il atteint 38%.
- **Les témoins se comportent comme il faut.** Le modèle effondré (prédiction seule)
  n'atteint rien. Le réseau non entraîné atteint 17% à l'intérieur d'une pièce : des
  convolutions aléatoires font déjà se ressembler les images dont les points sont
  proches, donc une recherche menée sur elles trouve un but proche de temps en temps.
  L'entraînement porte ce chiffre à 70% avec les tirs aléatoires.

## 4 · Retour à la grille du module 25

[`src/grid_terms.py`](python/src/grid_terms.py), avec la grille, les modèles et le
planificateur du module 25 copiés tels quels dans [`src/grid.py`](python/src/grid.py),
[`src/grid_models.py`](python/src/grid_models.py) et
[`src/grid_plan.py`](python/src/grid_plan.py). Le JEPA du module 25 (un encodeur vers 32
nombres, une cible EMA : une copie de l'encodeur, moyennée lentement, qui fabrique les
cibles, et un prédicteur qui donne z plus un changement) a appris à laisser tomber
l'agent. Chaque bras change ici une seule chose et garde le reste : les données, les
6 000 pas, les 300 arènes de test, la sonde ridge pour le décalage vers le but et
le planificateur par tirs aléatoires.

| Bras | Ce qu'il ajoute au module 25 |
|---|---|
| module 25 (EMA) | rien : la fonction d'entraînement du module 25 elle-même |
| prédicteur simple | le prédicteur donne le latent suivant, pas z plus un changement |
| + dynamique inverse | une petite tête doit nommer l'action à partir de (z, z suivant) |
| var + cov | pas d'EMA : un seul encodeur des deux côtés, avec gradient ; les termes de variance et de covariance de VICReg |
| var + cov + dynamique inverse | les deux |
| PLDM | var + cov + dynamique inverse + régularité temporelle : l'ensemble complet de PLDM |
| SIGReg | pas d'EMA ; SIGReg (256 directions) |
| SIGReg + dynamique inverse | les deux |

Poids, fixés avant toute exécution : variance 1, covariance 0.04, dynamique inverse
1, régularité temporelle 0.1, SIGReg 0.1. La graine 0 du premier bras reproduit exactement le module
25 : 11 buts sur 300 (3.7%), R² de la case de l'agent −0.015.

![Buts atteints ; R² de la sonde pour la case de l'agent ; le suivi avec le but donné](figures/grid.png)

| Bras | Buts atteints (sur 300), 3 graines | Moyenne | R² case de l'agent | R² décalage vers le but | R² nombre de murs | Rang effectif |
|---|---|---|---|---|---|---|
| module 25 (EMA) | 3.7, 3.3, 3.3% | 3.4% | −0.02 | 0.00 | 0.47 | 16.0 |
| prédicteur simple | 6.7, 4.3, 5.0% | 5.3% | −0.03 | −0.01 | 0.65 | 19.9 |
| + dynamique inverse | 6.0, 2.7, 5.7% | 4.8% | **0.97** | 0.50 | 0.66 | 2.3 |
| var + cov | 3.7, 2.3, 4.3% | 3.4% | −0.05 | −0.03 | 0.95 | 22.7 |
| var + cov + dynamique inverse | 4.7, 5.0, 5.7% | 5.1% | **0.95** | 0.49 | 0.70 | 9.5 |
| PLDM : var + cov + dynamique inverse + régularité temporelle | 2.7, 5.3, 6.3% | 4.8% | **0.95** | 0.49 | 0.69 | 10.1 |
| SIGReg | 5.3, 5.0, 5.3% | 5.2% | 0.01 | 0.01 | 0.05 | 22.8 |
| SIGReg + dynamique inverse | 5.3, 5.3, 8.0% | 6.2% | **0.92** | 0.47 | 0.06 | 23.2 |
| actions aléatoires (module 25) | | 3.7% | | | | |
| vrai monde comme modèle (module 25) | | 89.0% | | | | |

Les valeurs de R² sont des moyennes sur trois graines, sur des données mises de côté
(500 nouvelles arènes).

Ce que montrent les exécutions :

- **La dynamique inverse ramène l'agent.** Tous les bras qui l'ont lisent la case de
  l'agent à un R² de 0.92 à 0.97 ; tous ceux qui ne l'ont pas, à 0.01 ou moins.
  Ni le prédicteur simple, ni la variance et la covariance, ni SIGReg à lui seul
  ne font entrer l'agent : les deux premiers étalent plutôt le latent sur les murs
  (R² du nombre de murs de 0.65 et 0.95) ; SIGReg à lui seul, non (0.05).
- **Et la planification ne bouge pas.** Tous les bras restent entre 3.4% et 6.2%, tout
  près des actions aléatoires (3.7%). Notre prévision, que la dynamique inverse
  porterait la planification à 20% ou plus, est manquée dans tous les bras.
- **Pourquoi, dans un suivi écrit après les résultats**
  ([`results/grid_followup.json`](results/grid_followup.json)) : le planificateur
  lit dans le latent le *décalage* vers le but, donc le but doit aussi être dans le latent.
  Il n'y est pas : une sonde lit la case du but à un R² de 0.01 à 0.03 dans tous les
  bras. Le but ne bouge jamais au cours d'un épisode, donc rien dans aucune de ces
  pertes ne le réclame, tout comme rien ne réclamait l'agent dans le module 25.
  On a réentraîné les mêmes bras (CPU, mêmes graines : les mêmes poids ; chacun a
  reproduit sa réussite au dernier chiffre près) et planifié avec une sonde qui ne lit
  que l'agent, la case du but étant donnée de l'extérieur, comme la reçoit le
  planificateur one-hot : 61.0% avec la dynamique inverse sur le JEPA du module 25
  (60.0, 59.3, 63.7), 56.8% avec var + cov + dynamique inverse, 57.0%
  avec l'ensemble complet de PLDM, 49.6% avec SIGReg + dynamique inverse, et 12.8% pour
  le latent du module 25 lui-même. Le modèle one-hot du module 25 atteignait 75.7% avec le
  même planificateur, le vrai monde 89.0%.

L'échec du module 25 avait donc deux couches. Son latent laissait tomber l'agent, et le
terme de dynamique inverse corrige cela. Son planificateur avait aussi besoin du but dans
le même latent, et aucun terme ici ne l'y met ; LeWM et DINO-WM évitent le
problème en encodant le but comme une image à part, ce que fait aussi la section 3.

## 5 · À la manière des bibliothèques : stable-worldmodel

[`src/library.py`](python/src/library.py) compare
[stable-worldmodel](https://arxiv.org/abs/2605.21800) 0.1.1, le banc d'évaluation que les
auteurs de LeWM ont publié pour ce genre de travail, au code ci-dessus.

| Vérification | Résultat |
|---|---|
| Notre `step` face à `TwoRoomEnv.step`, 50 épisodes de l'expert bruité | 4 600 pas, plus grand écart de position : **0** unité |
| Notre image de 64 pixels face à l'image de 224 pixels de la bibliothèque, réduite par le filtre « area » d'OpenCV, 200 images | écart moyen par pixel 0.018 (sur 1) ; 2.7% des pixels diffèrent de plus de 0.25 |
| Notre `sigreg` face à `SIGReg`, mêmes directions aléatoires, 50 lots | plus grand écart relatif **0** |
| Les termes de variance et de covariance de la section 4 face à `VCReg` | plus grand écart relatif **0** |
| `CEMSolver` (300, 30 meilleurs, 10 tours, départ à froid) qui pilote le modèle D = 32, graine 0, dans `TwoRoomEnv`, 200 tâches | même pièce **43%**, autre pièce **22%** ; le nôtre **26%** et **10%** |

Le monde et les deux pertes concordent au bit près. Pas le planificateur,
alors que l'on prévoyait que oui (à moins de 10 points). La cause tient en une ligne. Notre CEM
écrête chaque candidat à [-1, 1] avant de réajuster la gaussienne ; la bibliothèque
réajuste sur les candidats tels qu'ils ont été tirés et laisse l'environnement écrêter
les déplacements. Fais tourner notre boucle à la façon de la bibliothèque (dans
`plan.py`, `cem_noclip`, écrit après ce résultat) et elle atteint 43% et 22%, avec la même issue que la bibliothèque sur
les 200 tâches, une par une : mêmes graines, mêmes nombres aléatoires, même modèle.
Aucune des deux n'a tort, mais la différence vaut 17 points à l'intérieur d'une pièce.

Pour donner une échelle, deux chiffres publiés sur ce genre de tâche, dont aucun n'est un
seuil pour cette exécution : EB-JEPA rapporte 97% de réussite en planification sur sa
tâche Two Rooms, et LeWM rapporte que PLDM et DINO-WM le devancent sur TwoRoom. Les deux
utilisent des modèles plus grands, leurs propres données et leurs propres tâches de test.

La bibliothèque fournit aussi le code des modèles LeWM, PLDM et TD-MPC2, et des solveurs
par gradient et MPPI ; ce module ne les a pas utilisés. Entraîner son LeWM
(un ViT-Tiny et un prédicteur transformer à 224 pixels) demande un GPU et quelques
heures : c'est au-delà du garde-fou du portable.

## Écrit avant les exécutions

[`results/expectations.json`](results/expectations.json) liste ce que l'on
prévoyait, écrit avant toute exécution dont les chiffres figurent ici, avec ce que l'on
avait déjà vu : le monde vérifié face à la bibliothèque, un essai pilote de 1 000 pas de
la recette LeWM, un essai pilote des planificateurs sur 15 tâches de chaque type, et un
test rapide de bon fonctionnement (smoke test) des bras de la grille. Les essais pilotes
ont été supprimés et aucun de leurs chiffres n'est rapporté comme résultat. Rien n'a été
changé après les exécutions, sauf deux bugs d'intendance dans `plan.py` : la ligne de
l'expert plantait sur un champ manquant avant d'avoir rien écrit, et la ligne du réseau
non entraîné prenait 6.0 minutes, au-delà du garde-fou, parce qu'elle réajustait sa
sonde ; elle lit maintenant la sonde dans `train.json`, et la nouvelle exécution a donné
la même issue sur les 200 tâches. Les suivis des sections 3, 4 et 5 ont été écrits après
les résultats et sont signalés comme tels.

Douze tenues, huit manquées.

| | Prévu | Mesuré | Verdict |
|---|---|---|---|
| E1 | la prédiction seule s'effondre : rang effectif sous 2, R² de la sonde sous 0.2 | R² 0.13 à 0.14 ; rang effectif 28.7 à 29.2 : elle s'est effondrée en un point, ce que le rang ne peut pas voir (l'écart type normalisé, 0.02, le voit) | manquée (la moitié sur le rang) |
| E2 | recette LeWM : R² de la sonde ≥ 0.9 et rang effectif ≥ 20, pour chaque graine | R² 0.77, 0.89, 0.80 ; rang 30.9 | manquée |
| E3 | D = 8 et D = 192 atteignent aussi R² ≥ 0.9 | D = 192 : 1.00 ; D = 8 : 0.26 à 0.30 | manquée |
| E4 | Spearman avec la distance de marche classe D = 8 > 32 > 192, D = 8 au moins 0.1 au-dessus de D = 192 | 0.34, 0.32, 0.41 : D = 192 en tête | manquée |
| E5 | position imaginée après 6 blocs à moins de 1.5 × l'erreur de la sonde sur de vraies images (D = 32) | 22.2 unités contre 22.0 | tenue |
| E6 | CEM à modèle parfait : ≥ 95% à l'intérieur d'une pièce, ≤ 50% à travers le mur | 99%, 49% | tenue |
| E7 | CEM sur D = 32 : 10 à 50% à l'intérieur, moins de 20% à travers | 26.0%, 11.3% | tenue |
| E8 | les tirs aléatoires battent CEM à l'intérieur d'une pièce de ≥ 20 points | 70.0% contre 26.0% | tenue |
| E9 | le planificateur par gradient sous les tirs aléatoires dans les deux groupes de tâches | 67.7% < 70.0%, 26.0% < 28.3% (graine 0 à travers : 34% > 30%) | tenue de justesse |
| E10 | prédiction seule avec CEM ≤ actions aléatoires + 5 points | 0% dans les deux | tenue |
| E11 | CEM sur D = 8 bat D = 32 d'une pièce à l'autre de ≥ 10 points | 1.7% contre 11.3% | manquée |
| E12 | expert 100% ; actions aléatoires ≤ 10% à l'intérieur, ≤ 5% à travers | 100% ; 1%, 0% | tenue |
| E13 | grille, bras du module 25 : la graine 0 reproduit 11 sur 300 et R² −0.015 | 11 sur 300 ; −0.0154 | tenue |
| E14 | grille, + dynamique inverse : R² de l'agent ≥ 0.5 et planification ≥ 20% | 0.97 ; 4.8% | manquée (la moitié sur la planification) |
| E15 | grille, prédicteur simple : R² de l'agent sous 0.1 | −0.03 | tenue |
| E16 | grille, var + cov et PLDM : R² de l'agent ≥ 0.5, planification ≥ 20%, PLDM ≥ var + cov | var + cov −0.05 ; PLDM 0.95 ; planification 3.4% et 4.8% | manquée |
| E17 | grille, SIGReg à lui seul : R² de l'agent sous 0.3 ; SIGReg + dynamique inverse ≥ 0.5 | 0.01 ; 0.92 | tenue |
| E18 | grille : aucun bras n'atteint 75.7% ; le meilleur au plus 60% | meilleur 6.2% | tenue |
| E19 | nos termes SIGReg et VC égaux à ceux de la bibliothèque à 1e-5 près en relatif | écart 0 | tenue |
| E20 | le CEMSolver de la bibliothèque à moins de 10 points de notre CEM | 43% contre 26%, 22% contre 10% (expliqué dans la section 5) | manquée |

Les prévisions manquées qui changent ce que le module enseigne : E2 à E4 (un monde 2D sous
SIGReg se lit mieux à un grand D, pas à un petit), E14 et E16 (un latent qui contient
l'agent fait quand même échouer un planificateur qui a aussi besoin d'y trouver le but), et E20
(une différence d'une ligne dans CEM déplace le résultat de 17 points).

## Lancer

Chaque script affiche ses chiffres et écrit son JSON. L'ordre compte : `plan.py`
et `library.py` chargent les checkpoints que `train.py` écrit dans `artifacts/runs/`
(18 à 22 Mo chacun, avec l'état de l'optimiseur ; pas dans git). Les étapes longues
tournent en plusieurs processus courts ; les formes `--all` les lancent l'un après l'autre.

```bash
uv run python src/world.py --figures
```

```bash
uv run python src/train.py --all                 # 12 runs, about 60 minutes on MPS
uv run python src/train.py --summary --figures
```

```bash
uv run python src/plan.py --all                  # 22 rows, about 62 minutes on the CPU
uv run python src/plan.py --followup             # 3 rows written after the results
uv run python src/plan.py --summary --figures
```

`--summary` arrondit aussi les trajets et les plans gardés pour les figures à des unités
entières de la bibliothèque (un tiers de pixel), ce qui réduit la taille des fichiers.

```bash
uv run python src/grid_terms.py --all            # 8 arms, about 8 minutes on the CPU
uv run python src/grid_terms.py --summary --figures
uv run python src/grid_terms.py --followup all && uv run python src/grid_terms.py --followup summary
```

```bash
uv run python src/library.py --checks
uv run python src/library.py --plan              # run until it prints "done"
uv run python src/library.py --summary
```

Redessine toutes les figures à partir des JSON versionnés, sans charger de modèle :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable à partir des JSON et de
`artifacts/lewm_planner.pt` (le prédicteur, la sonde et une table de 48 × 48 des
sorties de l'encodeur, 0.65 Mo) :

```bash
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer, et tourne en quelques secondes sur le CPU.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_world.py`** : écris le `step` des deux pièces, avec le bord, le mur et
  la porte ; compte combien de déplacements aléatoires le mur arrête. Le test le compare
  à `src/tworoom.py` sur 100 000 déplacements.
- **(b) `exercise_b_sigreg.py`** : écris SIGReg et la perte à deux termes de LeWM ; classe
  six latents selon SIGReg, dont deux issus d'un monde 2D. Le test compare les deux
  à `src/lewm.py`.
- **(c) `exercise_c_cem.py`** : écris la boucle de CEM avec le vrai monde comme
  modèle ; lance-la sur 20 tâches de chaque type. Le test compare tes plans à
  ceux de `src/plan.py`.

## Tests

```bash
uv run pytest
```

Vingt et un tests, quelques secondes, aucun entraînement. Ils comparent nos solutions et
les règles du monde à `src/`, chaque morceau d'exécution au garde-fou du portable, et les
résultats versionnés entre eux et au module 25 ; ils contrôlent les vérifications face à
la bibliothèque, s'assurent que les suivis sont signalés comme tels et se reproduisent, et
comparent l'explorable aux résultats.

## Pour aller plus loin

- Planifie avec le latent du modèle D = 192, mais avec un coût qui connaît la porte :
  donne à CEM un point de passage à la porte quand le but est dans l'autre pièce. C'est
  l'idée de la planification hiérarchique ([HWM](https://arxiv.org/abs/2604.03208)) :
  un modèle plus lent propose des sous-buts, le rapide les atteint.
- Entraîne le JEPA de la grille avec le but dessiné comme une image à part (l'observation
  du module 25 sans le canal du but, et une seconde observation avec l'agent
  sur le but), puis planifie avec le coût de LeWM. Écris d'abord ce que tu prévois.
- Donne à CEM un départ à chaud, comme le fait par défaut la politique de
  stable-worldmodel : commence chaque plan à partir du précédent, décalé d'un bloc.
- Balaie le λ de SIGReg à D = 8 et D = 32, trois graines chacun, et surveille le
  R² de la sonde : une attraction plus faible vers la gaussienne laisse-t-elle les pièces
  s'étaler à plat ?

## Bilan : tu sais maintenant…

- écrire un monde, le dessiner, et le vérifier pas à pas face à une bibliothèque ;
- entraîner un modèle du monde JEPA à partir de pixels avec une perte de prédiction et SIGReg ;
- repérer un latent effondré et dire quelle jauge voit quel type d'effondrement ;
- planifier avec CEM, des tirs aléatoires et des gradients, et dire ce que chacun demande au coût ;
- dire pourquoi un latent qui contient l'agent peut quand même faire échouer un planificateur ;
- dire ce que corrige le terme de dynamique inverse de PLDM, et ce qu'il ne corrige pas.

## Suite

**La réponse à la question de ce module.** Oui, à l'intérieur d'une pièce : avec SIGReg,
le JEPA à partir de pixels ne s'est effondré pour aucune graine ni aucune taille, et les
tirs aléatoires y ont atteint 70.0% des buts de la même pièce, même si, à travers le mur,
tous les planificateurs ont peiné. L'échec du module 25 avait deux couches : le terme de
dynamique inverse ramène l'agent dans le latent, mais son planificateur avait aussi
besoin du but dans le même latent, et aucun terme ici ne l'y met.

**Le parcours 9 en un coup d'œil.** *Comment un apprenant progresse-t-il sans étiquettes :
par la récompense, par un modèle de son monde, ou par un programme qui vérifie son
travail ?*
Le module 24 a appris de la seule récompense : les trois graines de REINFORCE ont atteint
un épisode de CartPole de 500 pas. Le planificateur one-hot du module 25 a atteint 75.7%
des buts, alors que son planificateur JEPA n'a pas fait mieux que des actions aléatoires.
Le vérificateur du module 26 a fait passer pass@1 de 59.1% à environ 94–95%, surtout par
un changement de style.
Le module 35 a constaté que le modèle propose et que le vérificateur garde ce qui marche :
sans le vérificateur, les deux exécutions ont fini avec des scores NaN. Le module 36 a
constaté que c'est le vérificateur qui faisait le travail. Avec six essais et l'erreur de
Lean, le modèle a démontré 5 énoncés sur 72, et onze preuves d'une ligne, sans modèle, en
ont démontré 62. Un essaim de un à huit agents a fini avec les mêmes un ou deux lemmes sur
29, seulement en moins de tours : c'est l'arithmétique du tableau d'attribution
(claim board), pas des preuves trouvées plus vite.
Aucune preuve fausse n'est entrée dans la bibliothèque que Lean gardait. La réponse de
ce module-ci est ci-dessus.

La réponse du parcours tient donc en trois parties. Avec la seule récompense (24),
l'apprenant a progressé par essais dans le monde lui-même. Là où un programme vérifie la
réponse (26, 35, 36), cette vérification est le signal qui fait le travail, et elle a tenu
même quand le modèle se trompait presque à chaque fois. Là où l'apprenant planifie dans un
modèle de son monde (25, et ce module), il ne planifie bien que dans la mesure où le latent
de ce modèle contient ce que le planificateur lit : l'agent, et le but.

C'est le dernier module du cours. La page suivante est la tienne :
[mène ta propre expérience](../../PROJECT.md), une petite question avec une
prédiction, un témoin et un résultat. Pour la suite, va voir
[Après le dernier module](../../README.md#after-the-last-module).

## Liens

- Maes et al., [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312) (2026)
- Balestriero et LeCun, [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544) (2025) : SIGReg
- Sobal et al., [Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models](https://arxiv.org/abs/2502.14819) (2025) : PLDM
- Terver et al., [What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/abs/2512.24497) (2025)
- Zhang et al., [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208) (2026) : HWM
- Maes et al., [stable-worldmodel: A Platform for Reproducible World Modeling Research and Evaluation](https://arxiv.org/abs/2605.21800) (2026)
- Terver et al., [A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2602.03604) (2026) : EB-JEPA
- Zhou et al., [DINO-WM](https://arxiv.org/abs/2411.04983) (2024)
