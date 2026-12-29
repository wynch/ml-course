<!-- i18n: source=README.md sha256=238c051b1e11 -->
# Module 15 : Géométrie des représentations

Le module 02 a construit un petit réseau et l'a entraîné. Ce module regarde les
formes en jeu : comment un réseau ReLU découpe son espace d'entrée en morceaux,
combien de place les données occupent vraiment, et si deux réseaux entraînés de
la même façon finissent par contenir la même forme. Il a quatre sections,
chacune avec une figure et les chiffres à côté :

1. **Régions linéaires** : les morceaux exacts d'un réseau ReLU en 2D, et combien de morceaux traverse une droite entre deux images quand le réseau s'élargit.
2. **Dimension intrinsèque** : deux estimateurs vérifiés sur des ensembles de dimension connue, puis FashionMNIST à travers le MLP du module 02, et ViT-base sur des photos.
3. **Voir les données comme une variété** : la PCA face à la dimension intrinsèque, et ce qui se trouve à mi-chemin entre deux images.
4. **La CKA linéaire** : deux graines du MLP du module 02, entraîné et non entraîné.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

Le module 14 suivait le chemin que prend l'entraînement ; celui-ci regarde où il
arrive. Pour la question du parcours 5, *que fait l'entraînement à un réseau ?*,
il met côte à côte le même réseau avant et après l'entraînement : ses régions, la
dimension de ce qu'il contient, et à quel point deux copies entraînées
s'accordent. La copie non entraînée se révèle être la référence (baseline) qui
compte.

C'est le deuxième module du parcours 5, **Comment l'apprentissage fonctionne**.
Ensuite, le [module 16](../16-self-supervised-and-jepa/README.md) entraîne un
encodeur sans étiquettes, de trois façons, et montre ce qui le fait s'effondrer.

**🕹 Interactif :** [Géométrie des représentations](../../explorables/15-geometry-of-representations.html) :
fais glisser un segment à travers les régions d'un réseau en 2D, change la
largeur, regarde le décompte ; avec à côté les valeurs de dimension intrinsèque
et de CKA.

**✅ Quiz :** [10 questions](../../quizzes/15.html) : teste-toi une fois que tu as lancé les quatre scripts.

## Objectifs

À la fin, tu sauras :

- dire ce qu'est une région linéaire d'un réseau ReLU, et découper exactement les régions d'un petit réseau ;
- compter exactement les régions le long d'une droite, et dire comment le décompte croît avec la largeur ;
- écrire deux estimateurs de dimension intrinsèque, TwoNN et MLE, et les vérifier sur des ensembles de dimension connue ;
- dire pourquoi, sur des données courbes, la PCA a besoin de bien plus de composantes que la dimension intrinsèque ;
- écrire la CKA linéaire, et dire pourquoi un score élevé entre deux couches ne montre pas à lui seul qu'elles ont appris la même chose.

## Mise en place

Il te faut FashionMNIST et le code du MLP du module 02 ; la section 2 télécharge
aussi ViT-base et imagenette (dix classes faciles d'ImageNet). Chaque script
prend moins de cinq minutes sur un portable de 16 Go et plafonne sa propre
mémoire. Tu peux lire la leçon sans rien lancer. Ce qu'il faut télécharger, les
durées et les pics de mémoire sont en haut de [Lancer](#lancer) ; le
fonctionnement du plafond et une vérification de MPS contre le CPU sont dans les
[notes de labo](#notes-de-labo).

## 1 · Régions linéaires

Un neurone ReLU est soit éteint (sortie 0), soit allumé (sortie = son entrée).
Décide quels neurones sont allumés, et le réseau entier est une seule application
linéaire. Une **région linéaire** est l'ensemble des entrées qui partagent un
même motif allumé/éteint. À l'intérieur, le réseau est linéaire ; à ses bords,
un neurone bascule.

**Des régions exactes en 2D.** Pour un réseau 2 → w → w → sortie, chaque neurone
de la première couche bascule le long d'une droite : la couche 1 découpe donc le
plan en morceaux convexes. Dans chaque morceau, la couche 1 est une application
linéaire fixe, et chaque neurone de la deuxième couche y bascule le long d'une
droite de plus. `src/regions.py` découpe ainsi le carré [−2.5, 2.5]², polygone
par polygone, sans échantillonnage. Le réseau est un 2 → 12 → 12 → 2 avec
l'initialisation par défaut de PyTorch, entraîné sur 400 points de deux lunes
(2 000 pas d'Adam à 0.01).

![Régions exactes d'un réseau 2-12-12-2 avant et après l'entraînement sur deux lunes, et régions le long d'une droite selon la largeur sur FashionMNIST](figures/regions.png)

| | Régions dans le carré |
|---|---|
| à l'initialisation | 158 |
| après l'entraînement (100% d'exactitude d'entraînement) | 236 |

L'entraînement a ajouté des régions et, à l'œil, déplacé des frontières vers les
données : de fines lamelles se rassemblent là où les deux lunes se rejoignent. Un
seul réseau et une seule graine ; l'explorable te laisse en dessiner d'autres.
Humayun, Balestriero et Baraniuk
([2024](https://arxiv.org/abs/2402.15555)) suivent cela pendant un long
entraînement : après un changement de phase, les régions quittent les points
d'entraînement et se rassemblent à la frontière de décision, et une
généralisation tardive (grokking) s'ensuit. Ce module ne compte que deux
instantanés : il ne peut pas montrer ce changement.

**Les régions le long d'une droite, selon la largeur.** En 784 dimensions, on ne
peut pas dessiner les régions, mais on peut compter celles qu'une droite
traverse. Le long de x(t) = (1 − t)a + tb, chaque pré-activation de la première
couche est linéaire en t : elle change donc de signe au plus une fois, en un
point qu'on peut calculer. Entre deux de ces points, les pré-activations de la
deuxième couche sont linéaires en t elles aussi. Le décompte est donc exact.
`src/regions.py` entraîne des réseaux 784 → w → w → 10 sur FashionMNIST
(initialisation du module 02, SGD à 0.1 avec un momentum (inertie) de 0.9,
5 époques sur les 60 000 images) et compte les régions le long de 30 droites, chacune entre
deux images de test :

| Largeur | Neurones cachés | Exactitude de test | Régions par droite, réseau entraîné | À l'initialisation | Découpées par la seule couche 1, réseau entraîné |
|---|---|---|---|---|---|
| 32 | 64 | 83.7% | 21.3 | 18.6 | 7.8 |
| 64 | 128 | 84.7% | 32.6 | 37.3 | 10.5 |
| 128 | 256 | 86.0% | 68.3 | 70.6 | 16.9 |
| 256 | 512 | 86.7% | 127.7 | 151.0 | 40.9 |

Doubler la largeur multiplie le décompte par 1.53, 2.09 et 1.87 sur les réseaux
entraînés (2.01, 1.89, 2.14 à l'initialisation) : à peu près au rythme du nombre
de neurones. C'est ce que Hanin et Rolnick
([2019](https://arxiv.org/abs/1901.09021)) prédisent à l'initialisation et au
début de l'entraînement pour la densité des régions le long d'une droite ; leur
article compagnon ([2019](https://arxiv.org/abs/1906.00904)) dit la même chose
des régions dans l'espace d'entrée complet. Un décompte de régions qui croîtrait
avec le *produit* des largeurs des couches, comme le fait le maximum qu'un réseau
pourrait contenir, serait ici multiplié par environ 4 à chaque doublement.
L'entraînement change le décompte d'environ 15% ou moins à ces largeurs (rapport
entraîné sur initialisation : 1.15, 0.87, 0.97, 0.85). Il change en revanche qui
fait le découpage : à partir de la largeur 64, une droite traverse environ deux fois
moins de frontières de la première couche dans un réseau entraîné que dans un
réseau non entraîné (40.9 contre 76.8 morceaux à la largeur 256), et la deuxième couche
ajoute davantage de ses propres coupes.

**C'est une démonstration, pas une mesure.** Une seule graine et 30 droites, et
le décompte varie beaucoup d'une droite à l'autre : de 6 à 40 à la largeur 32, de
40 à 233 à la largeur 256. Une mesure demande plusieurs graines, beaucoup de
droites, et une prévision écrite avant l'exécution.

## 2 · Dimension intrinsèque

Les images de FashionMNIST ont 784 pixels, mais elles ne remplissent pas 784
dimensions : aucun bruit de pixels aléatoire ne ressemble à une chaussure. La
**dimension intrinsèque** (ID) est le nombre de coordonnées dont les données
auraient besoin si tu pouvais suivre leurs courbes. Deux estimateurs la lisent
dans les seules distances aux plus proches voisins :

- **TwoNN** (Facco et al., [2017](https://www.nature.com/articles/s41598-017-11873-y)) :
  pour chaque point, μ = (distance au 2e voisin) / (distance au 1er). Sur un
  ensemble de dimension d, P(μ > m) = m⁻ᵈ. Trie les μ, retire les 10% les plus
  grands, et ajuste −log(1 − F(μ)) = d log μ par une droite passant par l'origine.
- **MLE** (Levina et Bickel, [2004](https://papers.nips.cc/paper_files/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html)) :
  avec T₁ ≤ … ≤ T_k les distances aux k plus proches voisins, 1/d est la moyenne
  de log(T_k / T_j) pour j < k. On prend cette moyenne sur tous les points, puis
  la moyenne de d sur k = 10 à 20.

**D'abord, des ensembles de dimension connue.** Les chiffres d'un estimateur sur
de vraies données ne valent quelque chose que s'il trouve la bonne réponse là où
on la connaît. `src/idest.py` fabrique un **cube courbé** : des points uniformes
dans [0, 1]ᵈ, courbés dans 784 dimensions par x = sin(zW + b) avec un W aléatoire.
L'ensemble est de dimension d par construction, mais un sous-espace plat en
demande bien plus : pour d = 10, 87 des 784 dimensions contiennent 95% de sa
variance, et 216 en contiennent 99% (section 3). Avec 10 000 points chacun :

| Dimension vraie | TwoNN | MLE |
|---|---|---|
| 2 | 1.98 | 1.98 |
| 5 | 4.86 | 4.71 |
| 10 | 9.15 | 9.06 |
| 20 | 19.96 | 20.12 |

Les deux tombent à moins de 1 de la vérité sur ces ensembles. Les tests du module
font la même vérification sur 4 000 points (d = 2, 5, 8, et un ensemble plat de
dimension 4) : un estimateur cassé fait donc échouer `pytest` avant de pouvoir
afficher un chiffre faux.

![Dimension intrinsèque : ensembles connus, FashionMNIST à travers le MLP du module 02, CLS de ViT-base bloc par bloc](figures/intrinsic_dim.png)

**FashionMNIST à travers le MLP du module 02.** Les 10 000 images de test, puis
les mêmes images lues à la couche cachée du MLP (256 sorties ReLU) et à ses
logits (10). Le MLP est le 784 → 256 → 10 du module 02, entraîné avec la recette
du module 02 (86.5% d'exactitude de test). « À l'initialisation » désigne le même
réseau avant l'entraînement.

| Couche | TwoNN | MLE | TwoNN à l'initialisation | MLE à l'initialisation |
|---|---|---|---|---|
| pixels (784) | 15.69 | 13.14 | | |
| couche cachée (256) | 10.21 | 8.47 | 15.82 | 13.34 |
| logits (10) | 6.80 | 5.95 | 9.08 | 8.27 |

Les pixels se trouvent près d'un ensemble de 13 à 16 dimensions. Le MLP entraîné
abaisse cette valeur à chaque couche. Le MLP non entraîné garde la valeur des
pixels à sa couche cachée : une couche ReLU aléatoire de 256 unités préserve à
peu près la géométrie de son entrée. La chute à 8.5–10.2 vient donc avec
l'entraînement, dans cette seule exécution. Les deux estimateurs diffèrent de 0.8 à
2.5 à chaque couche, TwoNN toujours au-dessus ; lis la paire comme une fourchette.

**ViT-base sur imagenette.** Le vecteur CLS (768 nombres) de
`google/vit-base-patch16-224` après chacun de ses 12 blocs, sur 5 000 photos
d'entraînement d'imagenette (graine numpy 0, les dix classes). Avant le bloc 1, le
token CLS est le même vecteur pour toutes les photos : il n'y a rien à y estimer.
ViT-base a été affiné sur ImageNet-1k, et les photos d'imagenette sont tirées
d'ImageNet : le modèle a vu ces images à l'entraînement.

| | TwoNN | MLE |
|---|---|---|
| pixels, redimensionnés en 64 × 64 (12,288 nombres) | 33.87 | 23.97 |
| CLS après le bloc 1 | 12.98 | 10.10 |
| CLS après le bloc 4 | 21.02 | 19.79 |
| CLS après le bloc 11 | 24.50 | 20.77 |
| CLS après le bloc 12, après la normalisation finale | 24.67 | 19.64 |

Ici, l'estimation monte dans les premiers blocs et se stabilise vers 20 à 24. Dans
le dernier bloc, le MLE baisse (de 20.77 à 18.81 avant la normalisation finale) ;
TwoNN bouge à peine (de 24.50 à 24.23). Ansuini et al.
([2019](https://arxiv.org/abs/1905.12784)) ont appliqué TwoNN à des couches
entières de CNN entraînés et trouvé une hausse sur les premières couches, puis une
baisse régulière vers la sortie. On ne peut pas mettre cette exécution en regard
de la leur : elle lit un seul token, pas une couche entière ; aucun bloc ne monte
au-dessus de l'estimation des pixels ; et avec TwoNN, leur estimateur, le dernier
bloc ne montre aucune baisse. Au bloc 1, le token CLS a encore vu peu de chose de
l'image, ce qui peut expliquer sa valeur basse ; cette exécution ne le teste pas.
La comparaison la plus proche, ce sont les transformers : Valeriani et al.
([2023](https://arxiv.org/abs/2302.00294)) trouvent que l'ID monte sur les
premières couches, chute nettement dans celles du milieu, puis reste plate ou
forme un second pic, plus petit. Cette exécution montre la hausse et la partie
plate, pas la chute du milieu. Quant à la baisse du MLE au bloc 12 : avant la
normalisation finale, quelques dimensions du flux résiduel d'un transformer
peuvent être bien plus grandes que les autres
(Darcet et al., [2023](https://arxiv.org/abs/2309.16588) ; Sun et al.,
[2024](https://arxiv.org/abs/2402.17762)), et les distances aux plus proches
voisins suivent alors ces quelques dimensions. Cette exécution ne vérifie pas cela
non plus. Un seul modèle, un seul jeu de photos. Les photos et FashionMNIST
diffèrent : ne compare donc pas les niveaux.

## 3 · Voir les données comme une variété

**La PCA face à la dimension intrinsèque.** La PCA trouve le sous-espace plat qui
contient le plus de variance. Sur un ensemble courbe, elle a besoin de bien plus
de directions que la dimension de l'ensemble :

| Données | ID (TwoNN, MLE) | Composantes PCA pour 50% | 90% | 95% | 99% |
|---|---|---|---|---|---|
| cube courbé de dimension 10 | 9.15, 9.06 | 8 | 52 | 87 | 216 |
| pixels de test de FashionMNIST | 15.69, 13.14 | 3 | 83 | 183 | 446 |

Les 10 premières composantes du cube courbé contiennent 66% de sa variance (la
partie plate du sinus), puis la courbure étale le reste en couche mince sur des
centaines d'autres. FashionMNIST se comporte de la même façon : 83 composantes
pour 90% de la variance, contre une ID de 13 à 16. Un ajustement plat paie pour
chaque courbure.

![Points milieux de deux images de test face à l'image d'entraînement la plus proche ; courbes de variance de la PCA](figures/manifold.png)

**Les lignes droites peuvent quitter les données.** Prends deux images de test a
et b et leur point milieu en pixels (a + b)/2, puis cherche la plus proche des
60 000 images d'entraînement. Si le point milieu est sur les données, cette
distance devrait ressembler à celle d'une vraie image de test à son image
d'entraînement la plus proche. 300 paires de chaque type :

| | Distance médiane à l'image d'entraînement la plus proche |
|---|---|
| une vraie image de test (2,000 images) | 3.43 |
| point milieu de deux images de la même classe | 3.54 |
| point milieu de deux images de classes différentes | 4.58 |

Dans une même classe, le point milieu reste à peu près aussi proche des vraies
images qu'une vraie image. Entre classes, il est un tiers plus loin, et 29% de ces
points milieux sont plus loin de toute image d'entraînement que ne le sont 90% des
vraies images de test (6% pour les paires d'une même classe). La figure montre
pourquoi : un point milieu sandale-robe est un fantôme des deux, et la vraie image
la plus proche est une robe. Entre classes, l'image d'entraînement la plus proche
partage quand même la classe de l'une des deux extrémités 73% du temps (79% dans
une même classe). **C'est une démonstration, pas une mesure** : la distance
euclidienne en pixels est une règle grossière, et 300 paires de chaque type font
un petit échantillon.

## 4 · CKA linéaire : deux réseaux contiennent-ils la même forme ?

Entraîne deux fois le MLP du module 02, avec les graines 0 et 1. Le neurone 17 de
l'un n'a aucune raison de correspondre au neurone 17 de l'autre. La **CKA
linéaire** (Kornblith et al., [2019](https://arxiv.org/abs/1905.00414)) compare
plutôt des couches entières. Prends les activations X et Y des deux couches sur
les mêmes n entrées, centre chaque colonne, et

```
CKA(X, Y) = ‖Yᵀ X‖²_F / (‖Xᵀ X‖_F · ‖Yᵀ Y‖_F)
```

Elle vaut 1 quand Y est une rotation de X avec changement d'échelle, quel que soit
l'ordre des neurones, et près de 0 quand les deux n'ont aucune structure linéaire
en commun. `src/cka.py` vérifie les deux : une copie tournée et mise à l'échelle
donne 1.000000, une copie permutée 1.000000, du bruit 0.01. À côté de la CKA, une
question plus étroite : pour chaque neurone du premier réseau, à quel point son
meilleur correspondant parmi les neurones du second est-il corrélé avec lui
(médiane de |corrélation|) ?

![CKA et meilleure correspondance neurone à neurone entre graines, entraîné et non entraîné](figures/cka.png)

Sur 5 000 images de test (exactitude de test de 86.5% pour la graine 0, 86.2% pour
la graine 1) :

| Paire | CKA, couche cachée | CKA, logits | Meilleure correspondance de neurones, couche cachée |
|---|---|---|---|
| graine 0 entraînée vs graine 1 entraînée | 0.93 | 0.91 | 0.64 |
| graine 0 non entraînée vs graine 1 non entraînée | 0.95 | 0.51 | 0.51 |
| graine 0 entraînée vs graine 0 non entraînée | 0.51 | 0.38 | 0.45 |
| graine 0 entraînée vs graine 1 non entraînée | 0.43 | 0.57 | 0.41 |

| | CKA avec les pixels |
|---|---|
| couche cachée, entraînée | 0.54 |
| couche cachée, non entraînée | 0.97 |

Comparés couche à couche, les deux réseaux entraînés s'accordent bien (0.93), alors
que leurs neurones pris un à un se correspondent bien moins (0.64) : la même forme,
portée par des neurones différents.

Mais les deux réseaux *non entraînés* s'accordent encore plus à la couche cachée
(0.95). Une couche ReLU aléatoire garde l'essentiel de la géométrie de l'entrée
(0.97 avec les pixels) : deux d'entre elles, quelles qu'elles soient, se
ressemblent donc pour la CKA, parce que toutes deux ressemblent aux pixels.
L'entraînement éloigne la couche cachée des pixels (0.54) et de son propre point de
départ (0.51). C'est seulement aux logits, où la paire non entraînée obtient 0.51, que le 0.91 de la
paire entraînée se détache clairement de la référence. **Une CKA élevée ne veut
dire quelque chose que comparée à la bonne référence.** La CKA linéaire pondère les
directions par leur variance : quelques grandes directions partagées peuvent donc
la dominer, et Davari et al. ([2022](https://arxiv.org/abs/2210.16156)) montrent
qu'on peut la pousser vers le haut ou vers le bas par des changements qui ne
touchent pas au comportement du réseau. Le « près de 0 » pour des couches sans
rapport demande aussi de la prudence : quand le nombre d'entrées n est petit par
rapport à la largeur, la CKA écrite ci-dessus donne des scores élevés même à des
paires de matrices aléatoires, et une version débiaisée corrige cela (Murphy et
al., [2024](https://arxiv.org/abs/2405.01012)). Avec n = 5 000 et 256 unités, le
biais est petit ici : la vérification sur du bruit donne 0.01.

**Des modèles différents contiennent-ils la même forme ?** Huh et al.
([2024](https://arxiv.org/abs/2405.07987)), avec la « Platonic Representation
Hypothesis » (hypothèse de la représentation platonicienne), soutiennent que plus
les modèles de vision et de langage grandissent, plus ils mesurent de façon
semblable les distances entre les mêmes points de données. Ils comparent les
modèles avec un score de plus proches voisins mutuels, pas avec la CKA, mais la
leçon de cette section reste valable : un score d'alignement élevé ne veut dire
quelque chose que comparé au score de la bonne référence, aléatoire ou non
entraînée.

## Lancer

```bash
cd modules/15-geometry-of-representations/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| FashionMNIST (`zalando-datasets/fashion_mnist`) | 34 Mo | cache de Hugging Face ; le module 02 l'a déjà téléchargé |
| Le code du MLP du module 02 | rien | lu dans `../02-neural-networks/python/src/` |
| ViT-base (`google/vit-base-patch16-224`) | 330 Mo | cache de Hugging Face, à la première exécution de `intrinsic_dim.py` |
| imagenette, version 160 px | archive de 99 Mo | `~/.cache/huggingface/mlcourse/`, téléchargée et décompressée à la première exécution de `intrinsic_dim.py` |

Imagenette, ce sont dix classes faciles d'ImageNet (poisson, chien, église,
parachute…), publiées par fast.ai. Les sections 2 et 4 entraînent le MLP du module
02 avec le code NumPy et la recette du module 02 lui-même : « le MLP du module 02 »
désigne donc ici le même réseau et le même entraînement, pas une copie.

Chaque script note sa durée et son pic de mémoire (le RSS du processus par
`getrusage`, et `torch.mps.driver_allocated_memory()`) dans son fichier de
résultats :

| Script | Minutes | Pic RSS | Pic pilote MPS |
|---|---|---|---|
| `src/regions.py` | 0.11 | 1.19 Go | 0 (tourne sur le CPU) |
| `src/intrinsic_dim.py` | 1.36 | 3.68 Go | 2.39 Go |
| `src/manifold.py` | 0.16 | 1.52 Go | 0 (tourne sur le CPU) |
| `src/cka.py` | 0.15 | 1.31 Go | 0 (tourne sur le CPU) |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1. L'essentiel du temps de
`intrinsic_dim.py` est la lecture de 5 000 photos par ViT-base sur le GPU (65 s).

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec
`--figures`, redessine sa figure.

```bash
uv run python src/regions.py --figures
```

```bash
uv run python src/intrinsic_dim.py --figures
```

```bash
uv run python src/manifold.py --figures
```

```bash
uv run python src/cka.py --figures
```

Redessine toutes les figures à partir des JSON versionnés, sans entraîner aucun
réseau :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable à partir des JSON :

```bash
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec des `# TODO(you):` sont dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de
prédire avant de lancer. Les trois tournent sur le CPU en quelques secondes.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_id.py`** : écris TwoNN et MLE à partir des distances aux
  voisins, et lance-les sur des cubes courbés de dimension 2, 5 et 10. Le test
  compare les deux à `src/idest.py`.
- **(b) `exercise_b_regions.py`** : compte exactement les régions qu'un segment
  traverse dans un réseau à deux couches cachées. Le test compare ton décompte à
  `src/regions.py` et à 100 001 échantillons le long du segment.
- **(c) `exercise_c_cka.py`** : écris la CKA linéaire, puis prédis lesquelles de
  quatre paires (une rotation, une application linéaire quelconque, du bruit, une
  ReLU) donnent 1. Le test la compare à `src/cka.py` et vérifie ses invariances.

## Tests

```bash
uv run pytest
```

Dix-neuf tests, environ 12 secondes sur un Mac au repos, sans GPU ni
téléchargement de modèle. Ils vérifient les estimateurs sur des ensembles de
dimension connue, comparent nos solutions aux scripts, et confrontent les
résultats versionnés au budget du portable et à l'explorable.

## Pour aller plus loin

- Hanin et Rolnick, [Deep ReLU Networks Have Surprisingly Few Activation Patterns](https://arxiv.org/abs/1906.00904) (2019), et [Complexity of Linear Regions in Deep Networks](https://arxiv.org/abs/1901.09021) (2019) : pourquoi le décompte croît avec le nombre de neurones, et non avec le produit des largeurs.
- Ansuini et al., [Intrinsic dimension of data representations in deep neural networks](https://arxiv.org/abs/1905.12784) (2019) : TwoNN à travers les couches de CNN entraînés.
- Pope et al., [The Intrinsic Dimension of Images and Its Impact on Learning](https://arxiv.org/abs/2104.08894) (2021) : le MLE sur ImageNet et d'autres jeux de données, et le lien entre l'ID et le nombre d'exemples dont un réseau a besoin.
- Kornblith et al., [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) (2019) : la CKA et ses références.
- Valeriani et al., [The geometry of hidden representations of large transformer models](https://arxiv.org/abs/2302.00294) (2023) : l'ID à travers les couches des transformers.
- Humayun, Balestriero et Baraniuk, [Deep Networks Always Grok and Here is Why](https://arxiv.org/abs/2402.15555) (2024) : comment les régions linéaires se déplacent pendant l'entraînement. Le découpage exact de la section 1 peut compter les régions près des données et près de la frontière tout au long d'un long entraînement.
- Murphy, Zylberberg et Fyshe, [Correcting Biased Centered Kernel Alignment Measures](https://arxiv.org/abs/2405.01012) (2024) : quand la CKA donne un score élevé à des matrices aléatoires.
- Huh et al., [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (2024) : des modèles entraînés sur des données et des sens différents convergent-ils ?

## Bilan : tu sais maintenant…

- dire ce qu'est une région linéaire, et pourquoi on peut découper exactement en régions une droite qui traverse un réseau ReLU ;
- dire comment le décompte le long d'une droite a augmenté ici avec la largeur, et pourquoi une seule graine et 30 droites en font une démonstration ;
- nommer deux estimateurs de dimension intrinsèque et la vérification qu'ils doivent passer d'abord ;
- expliquer pourquoi la PCA a besoin de 83 composantes là où l'ID est de 13 à 16 ;
- dire ce qui se trouve près du point milieu de deux images de classes différentes ;
- lire un score de CKA face à la bonne référence.

## Suite

Le [module 16](../16-self-supervised-and-jepa/README.md) change ce dont le réseau
apprend : il entraîne un encodeur d'images sans étiquettes, de trois façons, et
montre ce qui le fait s'effondrer.

## Liens

- Hanin et Rolnick, [Complexity of Linear Regions in Deep Networks](https://arxiv.org/abs/1901.09021) (2019)
- Hanin et Rolnick, [Deep ReLU Networks Have Surprisingly Few Activation Patterns](https://arxiv.org/abs/1906.00904) (2019)
- Facco et al., [Estimating the intrinsic dimension of datasets by a minimal neighborhood information](https://www.nature.com/articles/s41598-017-11873-y) (2017), TwoNN
- Levina et Bickel, [Maximum Likelihood Estimation of Intrinsic Dimension](https://papers.nips.cc/paper_files/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html) (2004)
- Ansuini et al., [Intrinsic dimension of data representations in deep neural networks](https://arxiv.org/abs/1905.12784) (2019)
- Kornblith et al., [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) (2019)
- [ViT-base sur le Hub](https://huggingface.co/google/vit-base-patch16-224) · [imagenette](https://github.com/fastai/imagenette) · [FashionMNIST](https://huggingface.co/datasets/zalando-datasets/fashion_mnist)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce fichier fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` :
le GPU Apple peut prendre au plus 5.92 Go sur ce Mac de 16 Go, et une exécution qui
dépasse cette limite s'arrête sur une erreur au lieu de pousser le Mac dans le
swap. La durée et la mémoire de chaque script sont en haut de [Lancer](#lancer).

### MPS contre CPU

ViT-base sur huit photos d'imagenette, sur MPS puis sur le CPU : différence absolue
maximale de 8.0 × 10⁻⁶ dans le vecteur CLS (dont les valeurs atteignent 4.24). Dans
`results/intrinsic_dim.json`, `vit.mps_vs_cpu`.
