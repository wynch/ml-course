<!-- i18n: source=README.md sha256=8079d097a0c2 -->
# Module 30 : Apprendre sans passe arrière

La rétropropagation entraîne en deux passes. La passe avant calcule chaque couche
et garde ce qu'elle a calculé ; la passe arrière fait descendre l'erreur depuis la
sortie, couche par couche, et se sert des valeurs gardées pour en tirer un gradient
pour chaque poids. Le module 29 a montré que, dans un pas de LoRA sur
SmolLM2-360M, les activations gardées pour la passe arrière coûtaient plus que le
modèle gelé lui-même, et que le gradient checkpointing (en recalculer une partie
pendant la passe arrière au lieu de tout garder) les réduisait. Ce module pose une
seule question :

**Que coûte la rétropropagation en mémoire, et que rendent les règles locales et
celles qui n'utilisent que la passe avant ?**

Il entraîne un petit réseau de six façons et mesure ce que chacune garde en
mémoire, à quel point elle apprend bien, et le temps qu'elle prend :

1. **Ce que l'entraînement garde en mémoire** : la mémoire de chaque règle au-dessus de la simple inférence, sur un réseau de 2 à 16 couches de profondeur.
2. **Six règles sur FashionMNIST** : rétropropagation, rétropropagation avec checkpointing, MeZO, forward-forward, Mono-Forward et codage prédictif, 3 graines chacune.
3. **Comment voyage l'erreur du codage prédictif** : ses mises à jour face à celles de la rétropropagation, pas après pas, couche par couche.
4. **À la manière des bibliothèques** : MeZO contre LoRA par rétropropagation sur un modèle de langage de 360 millions de paramètres.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré. La prévision de chaque expérience a été écrite
avant son exécution, dans
[`results/expectations.json`](results/expectations.json). Chaque section dit
quelles prévisions ont été manquées ; les bilans complets sont dans les
[notes de labo](#notes-de-labo).

C'est le cinquième module du parcours 5, **Comment l'apprentissage fonctionne**.
Lis-le après le [module 29](../29-learning-new-keeping-old/README.md) ; il utilise
l'autograd du [module 01](../01-autograd/README.md), le réseau FashionMNIST du
[module 02](../02-neural-networks/README.md) et l'Adam du
[module 14](../14-how-training-finds-a-solution/README.md). Ensuite, le
[module 17](../17-learning-from-preferences/README.md) ouvre le parcours 6.

**🕹 Interactif :** [Apprendre sans passe arrière](../../explorables/30-learning-without-a-backward-pass.html) :
fais courir les cinq règles sur deux spirales dans ton navigateur et regarde la
jauge de mémoire de chacune ; puis fais glisser les pas d'inférence du codage
prédictif et regarde l'erreur atteindre les couches basses.

**✅ Quiz :** [10 questions](../../quizzes/30.html) : teste-toi une fois que tu as lu les quatre sections.

## Objectifs

À la fin, tu sauras :

- dire ce que la rétropropagation garde pour sa passe arrière, et le compter pour un réseau et un lot donnés ;
- écrire un pas d'ordre zéro à deux points (MeZO) qui ne stocke ni direction aléatoire ni gradient ;
- écrire une couche qui apprend avec son propre objectif (forward-forward, Mono-Forward) ;
- écrire les pas d'inférence et d'apprentissage du codage prédictif, et dire pourquoi son erreur s'affaiblit avec la profondeur ;
- distinguer la mémoire qu'une règle d'apprentissage économise de celle que coûte son optimiseur ;
- lire une affirmation sur la mémoire avec sa jauge : les tenseurs vivants, ou ce que le processus occupe.

## Mise en place

Il te faut FashionMNIST, du module 02 ; la section 4 ajoute SmolLM2-360M-Instruct et
SST-2. Les sections 1 à 3 tournent sur le CPU, la section 4 sur le GPU. Chaque
script plafonne sa propre mémoire, et tu peux lire la leçon sans rien lancer. Les
longues exécutions vont par morceaux d'environ 4.5 minutes. Ce qu'il faut
télécharger, les temps et le pic de mémoire sont en haut de [Lancer](#lancer) ; le
fonctionnement du plafond est dans les [notes de labo](#notes-de-labo). L'énergie
n'a pas été mesurée ; le temps écoulé en tient lieu.

## 1 · Ce que l'entraînement garde en mémoire

Une couche calcule z = a Wᵀ + b, puis une ReLU. Pour obtenir le gradient de W, la
rétropropagation a besoin de l'entrée a de la couche : la passe avant la garde donc,
pour chaque couche, jusqu'à ce que la passe arrière redescende. Ce sont les
**activations gardées** : une matrice lot × largeur par couche. Ajoute les gradients
(un nombre par poids) et, pour Adam, deux moyennes mobiles par poids (module 14).
L'inférence n'a besoin de rien de tout cela : les poids, et une couche à la fois.

Les six règles, telles que [`src/rules.py`](python/src/rules.py) les écrit :

| Règle | Avec quoi elle met à jour | Ce qu'elle doit garder pendant un pas |
|---|---|---|
| **rétropropagation** | le gradient exact, tiré de la passe arrière d'autograd | l'entrée de chaque couche, puis chaque gradient |
| **checkpointing** (Chen et al., 2016 ; module 29, section 5) | le même gradient | seulement les entrées de √n segments ; chaque segment refait sa passe avant pendant la passe arrière |
| **MeZO** (Malladi et al., 2023) | la différence de perte le long d'une direction aléatoire z : g = (L(θ + εz) − L(θ − εz)) / 2ε, puis θ ← θ − lr · g · z | rien : z est tiré de nouveau à partir de sa graine chaque fois qu'il le faut |
| **forward-forward** (Hinton, 2022) | chaque couche seule : une « goodness » (qualité : la moyenne des carrés de ses sorties) haute pour une image dont la bonne étiquette est écrite dans les 10 premiers pixels, basse pour la même image avec une mauvaise étiquette | une couche, deux fois (bonne et mauvaise étiquette) |
| **Mono-Forward** (Gong et al., 2025) | chaque couche seule : sa propre tête à 10 classes et sa propre entropie croisée | une couche |
| **codage prédictif** (Whittington et Bogacz, 2017) | chaque couche garde une valeur qui peut différer de ce que prédit la couche du dessous ; les valeurs se stabilisent pendant T pas, puis chaque poids réduit l'erreur de sa propre couche | une valeur et une erreur pour chaque couche |

MeZO, forward-forward et Mono-Forward n'envoient jamais rien en arrière à travers le
réseau : deux d'entre elles calculent encore un gradient, mais à l'intérieur d'une
seule couche. Le codage prédictif fait lui aussi descendre des erreurs, par des pas
locaux au lieu d'une seule passe.

**La mesure.** [`src/memory.py`](python/src/memory.py) construit une copie plus large
du réseau de la section 2 (couches cachées de 1 024, un lot de 2 048 images
aléatoires), fait trois pas d'entraînement, et recommence dans un processus neuf
pour chaque règle à 2, 4, 8 et 16 couches cachées. Deux jauges :

- **tenseurs vivants** : un dispatch mode de torch voit chaque tenseur créé, du
  premier poids à la fin du dernier pas, et tient le total courant des octets encore
  vivants ; son pic est ce dont la règle a besoin. C'est le jumeau CPU de
  `torch.cuda.max_memory_allocated`. Un test le vérifie sur des tenseurs connus.
- **processus entier** : le pic de mémoire résidente vu par le système
  d'exploitation, qui ajoute torch lui-même et la mémoire que l'allocateur C a
  gardée après usage.

Le chiffre de chaque règle est son pic moins celui d'un processus qui ne fait que
l'inférence à la même profondeur (poids, lot, une passe avant).

![Mémoire au-dessus de l'inférence selon la profondeur ; les barres à 16 couches cachées](figures/memory.png)

| Mémoire au-dessus de l'inférence, Mio (tenseurs vivants) | 2 couches | 4 | 8 | 16 | part de la rétropropagation à 16 |
|---|---|---|---|---|---|
| rétropropagation | 22.3 | 54.3 | 118.3 | 246.4 | 100% |
| checkpointing | 22.3 | 46.3 | 98.3 | 198.4 | 81% |
| MeZO | 0.0 | 0.0 | 0.0 | 0.0 | 0% |
| forward-forward | 79.2 | 96.2 | 128.2 | 192.3 | 78% |
| Mono-Forward | 35.6 | 52.7 | 85.2 | 150.2 | 61% |
| codage prédictif | 56.3 | 118.4 | 246.4 | 502.5 | 204% |
| rétropropagation, SGD simple | 8.0 | 24.0 | 56.0 | 120.0 | 49% |
| Mono-Forward, SGD simple | 21.3 | 22.3 | 22.4 | 22.7 | 9% |

À 16 couches cachées, les poids prennent 63 Mio, donc les deux tampons d'Adam en
prennent 126 Mio, et l'entrée gardée d'une couche prend 8 Mio.

Ce que montrent les jauges :

- **MeZO occupe exactement ce qu'occupe l'inférence**, 0 Mio de plus à chaque
  profondeur : tout son coût, ce sont les poids et une couche à la fois. La tranche
  de z qu'elle tire pour une matrice de poids est plus petite que la sortie de couche
  que la passe avant garde de toute façon.
- **L'optimiseur est la moitié de la facture de la rétropropagation.** À 16 couches,
  la rétropropagation occupe 246 Mio au-dessus de l'inférence ; avec SGD simple au
  lieu d'Adam, 120. Avec SGD, elle grandit d'une entrée de couche par couche, environ
  8 Mio chacune : les activations gardées, rien d'autre.
- **Mono-Forward avec SGD est plate** : 21 Mio à 2 couches, 23 à 16. Voilà ce que la
  localité fait gagner. Avec Adam, les deux tampons par poids noient ce gain : 150 Mio à
  16 couches.
- **Le checkpointing économise moins que prévu.** Ce qu'autograd garde pour la passe
  arrière tombe de 194 Mio (dont les poids eux-mêmes, que l'inférence garde aussi) à
  38 Mio (seulement les entrées de 4 segments) à 16 couches, mais le pic se déplace
  à la fin de la passe arrière, là où tous les gradients et les tampons d'Adam sont
  présents ensemble : 198 Mio, 81% de la rétropropagation.
- **Le codage prédictif coûte le plus** : 502 Mio à 16 couches, 2.0 fois la
  rétropropagation. Il garde une valeur et une erreur pour chaque couche, plus les
  gradients et Adam.
- **La jauge du processus** indique jusqu'à 80 Mio de plus que celle des tenseurs
  vivants (MeZO environ 1 Mio, la rétropropagation 78 à 16 couches) et classe les six
  règles dans le même ordre. Seules la rétropropagation avec SGD simple et
  Mono-Forward avec Adam échangent leurs places : 183 et 166 Mio.

Parmi les prévisions écrites avant cette exécution, deux ont été manquées, et
toutes deux nous apprennent quelque chose. Forward-forward (78%) et Mono-Forward (61%) ont
demandé plus de 60% de la mémoire supplémentaire de la rétropropagation, à cause des
tampons d'Adam. Le codage prédictif a demandé environ deux fois la mémoire de la
rétropropagation, et non à peu près autant. Les lignes SGD simple ont été ajoutées
après coup, pour séparer l'optimiseur de la règle
([notes de labo](#notes-de-labo)).

## 2 · Six règles sur FashionMNIST

Un seul réseau pour les six, celui du module 02 en plus grand : 784 → 256 → 256 →
256 → 10, ReLU, initialisation de He. Les 60 000 images d'entraînement, des lots de
64, 20 époques, une évaluation sur les 10 000 images de test après chaque époque ; 3
graines. Les réglages ont été fixés après de courts essais pilotes évalués sur les
10 000 dernières images d'entraînement, jamais sur le jeu de test (tous dans
`results/expectations.json`) :

| Règle | Optimiseur | Autres réglages |
|---|---|---|
| rétropropagation, checkpointing | Adam, taux 10⁻³ | checkpointing en 3 segments |
| MeZO | SGD simple, taux 2 × 10⁻⁴ | ε = 10⁻³ ; une direction par pas |
| forward-forward | Adam, 3 × 10⁻³ | seuil θ = 2 ; classe en essayant les 10 étiquettes et en additionnant la goodness |
| Mono-Forward | Adam, 10⁻³ | classe avec la tête de la dernière couche |
| codage prédictif | Adam, 10⁻³ | T = 20 pas d'inférence de taille γ = 0.1 ; classe par la simple passe avant |

![Exactitude de test par époque ; exactitude selon les secondes par époque](figures/race.png)

| Règle | Exactitude de test après 20 époques, moyenne | par graine | meilleure époque, moyenne | secondes par époque | × rétropropagation |
|---|---|---|---|---|---|
| rétropropagation | 88.9% | 89.3, 88.6, 88.8 | 89.4% | 1.13 | 1.00 |
| checkpointing | 88.9% | 89.3, 88.6, 88.8 | 89.4% | 1.56 | 1.38 |
| MeZO | 10.0% | 10.0, 10.0, 10.0 | 69.8% | 8.69 | 7.69 |
| forward-forward | 84.6% | 85.0, 83.7, 85.2 | 85.1% | 1.08 | 0.96 |
| Mono-Forward | 88.2% | 88.3, 87.4, 88.9 | 89.4% | 0.77 | 0.68 |
| codage prédictif | 84.3% | 85.1, 82.8, 84.9 | 86.2% | 4.33 | 3.83 |

Ce que montrent les exécutions :

- **Le checkpointing donne le même réseau que la rétropropagation**, au
  chiffre près pour chaque graine, en 1.38 fois le temps : il calcule le même gradient, en
  faisant deux fois la passe avant de chaque segment.
- **Mono-Forward arrive à 0.7 point au plus de la rétropropagation**, et c'est la
  plus rapide : chaque couche fait un petit produit matriciel de plus pour sa tête,
  et rien de la passe arrière à travers l'empilement.
- **Forward-forward et le codage prédictif sont environ 4.5 points en dessous.**
  Forward-forward paie aussi au moment du test : dix passes avant par image, une par
  étiquette. L'entraînement du codage prédictif est cahoteux : son énergie fait des
  bonds et son exactitude chute, jusqu'à 13 points en une seule époque ; sa dernière
  époque est donc 1.9 point sous sa meilleure.
- **MeZO a divergé à chaque graine.** Elle est montée à environ 70% vers l'époque 10
  (69.8% au mieux en moyenne, aux époques 11, 10 et 8), puis sa perte a grimpé et a
  tourné en NaN (not a number, « pas un nombre ») aux époques 16, 16 et 17 ; le réseau
  répond alors une seule classe pour toutes les images, 10%.

**Pourquoi MeZO dérive.** Chaque pas déplace les poids de lr · g · z, et z contient un
nombre aléatoire d'une taille d'environ 1 pour chacun des 335 114 poids. L'essentiel
de ce pas est du bruit, puisque g ne mesure la pente que le long d'une direction ; au
fil des pas, le bruit s'accumule et les poids grandissent. Une exécution de suivi à la
moitié du taux, 10⁻⁴, a duré 40 époques sur 3 graines. Aucune graine n'a divergé. Elles ont
fini entre 74.3% et 74.8%, toujours 14 points sous la rétropropagation, et la
longueur des poids a grandi à chaque époque, d'environ un tiers en tout : la dérive
est toujours là, seulement plus lente ([notes de labo](#notes-de-labo) : cette exécution de
suivi est venue après la divergence).

Parmi les prévisions écrites avant ces exécutions, celles qui ont été manquées en disent
le plus.
Le codage prédictif est arrivé 4.6 points sous la rétropropagation, et non à moins
de 1.5. MeZO a divergé au lieu d'atteindre 65–80%. Le codage prédictif,
Mono-Forward et forward-forward ont tous tourné plus vite que prévu. Le bilan complet est dans les
[notes de labo](#notes-de-labo).

**Ce que cela montre, et ce que cela ne montre pas.** Un petit réseau, un jeu de
données, un réglage par règle, choisi par de courts essais pilotes ; chaque règle
ferait peut-être mieux avec plus de réglage, et la rétropropagation en a reçu le
moins. Les temps viennent d'un CPU partagé. Cela montre qu'à cette taille deux règles
locales arrivent à quelques points de la rétropropagation, et que la règle d'ordre
zéro demande un soin que la rétropropagation ne demande pas.

## 3 · Comment voyage l'erreur du codage prédictif

Le codage prédictif remplace la passe arrière par un processus de stabilisation.
Pars de la passe avant, où la valeur de chaque couche égale sa prédiction et où
chaque erreur est nulle. Fixe l'étiquette tout en haut : maintenant, seule la couche
du haut a une erreur. À chaque pas d'inférence, chaque valeur bouge pour faire
baisser l'énergie

  F = Σ ½‖x_l − μ_l‖² + entropie croisée en haut,

ce qui déplace un peu la couche juste sous l'erreur, ce qui y crée une erreur, et
ainsi de suite vers le bas. [`src/credit.py`](python/src/credit.py) prend deux réseaux
à leurs poids initiaux et 256 images de test, fait 200 pas d'inférence, et après
chacun compare la mise à jour que recevrait chaque matrice de poids au gradient de la
rétropropagation, en direction (le cosinus : 1 quand les deux pointent dans le même
sens, 0 quand ils n'ont aucun rapport) et en taille.

![Cosinus et taille de la mise à jour de chaque couche face à celle de la rétropropagation, sur 200 pas d'inférence](figures/credit.png)

| 8 couches cachées, après T pas | matrice de poids la plus basse | 4e | 8e | sortie |
|---|---|---|---|---|
| T = 1 | — | — | cos 1.00, taille 0.1 | cos 1.00, taille 1 |
| T = 5 | — | cos 1.00, taille 1e-05 | cos 0.96, taille 0.3 | cos 0.97, taille 0.9 |
| T = 10 | cos 0.78, taille 1e-07 | cos 0.96, taille 0.0006 | cos 0.92, taille 0.5 | cos 0.93, taille 0.9 |
| T = 20 | cos 0.91, taille 4e-05 | cos 0.87, taille 0.005 | cos 0.85, taille 0.7 | cos 0.86, taille 0.9 |
| T = 50 | cos 0.80, taille 0.002 | cos 0.78, taille 0.03 | cos 0.72, taille 0.8 | cos 0.74, taille 0.9 |
| T = 200 | cos 0.78, taille 0.05 | cos 0.68, taille 0.2 | cos 0.50, taille 0.9 | cos 0.57, taille 1 |

Ce que montrent les exécutions :

- **L'erreur descend d'une couche par pas**, exactement : dans le réseau à 8 couches
  cachées, la matrice de poids la plus basse reçoit sa première mise à jour non nulle
  au pas 8, la suivante au pas 7, et ainsi de suite (un test le vérifie pour les deux
  réseaux).
- **Elle arrive en pointant dans le bon sens, et dix fois plus petite à chaque couche
  descendue.** À l'arrivée, la mise à jour d'une couche a un cosinus de 1.00 avec le
  gradient de la rétropropagation pour les six matrices du haut, et une taille de
  γ^k = 0.1^k fois ce gradient, k couches sous le sommet, à 1% près pour les
  sept du haut.
- **Tout en bas, le float32 la noie.** Les deux plus basses devraient arriver à 10⁻⁷
  et 10⁻⁸ de la taille de la rétropropagation ; un changement aussi petit dans une
  valeur proche de 1 est à la résolution du float32 (environ 10⁻⁷) ou en dessous, donc
  ce qui arrive est de l'arrondi : tailles 6 × 10⁻⁸ et 1 × 10⁻⁹, cosinus 0.73 et 0.02.
  La plus basse ne pointe dans le bon sens (au-dessus de 0.95) qu'à partir du pas 12.
- **Puis elle dérive.** À mesure que les valeurs se stabilisent, le réseau qu'elles
  décrivent s'éloigne de celui dont la rétropropagation calcule les gradients, et
  les cosinus baissent : 0.50–0.78 au pas 200 dans le réseau à 8 couches cachées.

C'est le problème de profondeur du codage prédictif, celui auquel s'attaquent les
articles récents : l'erreur décroît géométriquement en descendant (ePC, Goemaere et
al., 2025, parle de décroissance exponentielle du signal en simulation numérique),
μPC (Innocenti et al., 2025) remet le réseau à l'échelle pour que 128 couches
s'entraînent, et PC-ALM (Seely, 2026) ajoute un multiplicateur par couche pour que le
crédit se répartisse uniformément. Avec Adam, qui met le pas de chaque poids à l'échelle
de son propre historique, les minuscules mises à jour font quand même bouger les
couches basses ; c'est pour cela que les trois couches cachées de la section 2
parviennent à s'entraîner.

Parmi les prévisions écrites avant cette exécution, une partie a été manquée. À
l'arrivée, le cosinus dépassait 0.95 pour sept des neuf matrices de poids, mais pas
pour les deux plus basses : le cas du float32 ci-dessus
([notes de labo](#notes-de-labo)).

## 4 · À la manière des bibliothèques : MeZO contre LoRA sur un modèle de langage

MeZO a été conçue pour ce cas : affiner un grand modèle de langage dans la mémoire de
l'inférence. [`src/library.py`](python/src/library.py) prend SmolLM2-360M-Instruct en
float32 sur MPS et en fait un classifieur de sentiment avec le prompt de MeZO pour
SST-2 (des phrases de critiques de films, chacune étiquetée positive ou négative) :
« *phrase* It was », puis on compare les scores que le modèle donne à " great" et à
" terrible". Entraînement : 1 000 phrases d'entraînement (500 par étiquette), des lots de 16, l'entropie croisée à deux
classes. Évaluation : les 872 phrases de validation.

- **LoRA, rétropropagation** (module 06) : les poids du modèle restent gelés et seules
  s'entraînent de petites matrices de rang faible ajoutées à certains d'entre eux ;
  ici, des adaptateurs de rang 8 sur les projections requête et valeur de l'attention
  (819 200 poids entraînables), AdamW à 3 × 10⁻⁴, 300 pas, chaque lot traité en deux
  moitiés de 8 pour diviser par deux les activations gardées.
- **MeZO, tous les poids** : les 362 millions de poids, taux 10⁻⁵, ε = 10⁻³,
  2 000 pas. Toute son exécution tient en 2 000 paires (graine, g), 166 Ko dans
  [`results/library/mezo_steps.jsonl`](results/library/mezo_steps.jsonl) : les
  rejouer à partir du modèle téléchargé reconstruit les poids entraînés, une
  perturbation par pas et aucune passe avant. Les morceaux s'en servent pour
  reprendre.

![Exactitude de validation selon les pas ; pic de mémoire sur le GPU](figures/library.png)

| | Pas | Exactitude de validation | Secondes par pas | Tenseurs vivants, pic | Pilote Metal, pic |
|---|---|---|---|---|---|
| non entraîné | 0 | 52.3% | | | 2.48 Go |
| LoRA, rétropropagation | 300 | 91.5% | 0.71 | 2.61 Go | 3.02 Go |
| MeZO, tous les poids | 2,000 | 75.7% | 0.99 | 1.36 Go | 2.52 Go |

Ce que montrent les exécutions :

- **LoRA apprend en quelques dizaines de pas** : 88.3% après 50, 91.5% après 300, en
  partant de 52.3% sans entraînement (avant l'entraînement, le modèle préfère à peine
  le bon mot).
- **MeZO apprend, lentement et régulièrement** : 68.1% après 250 pas, 75.7% après
  2 000, et ça monte encore. Elle n'a jamais atteint l'exactitude finale de LoRA ; à
  son rythme des 1 000 derniers pas, environ 4 points pour 1 000 pas, il lui en faudrait
  environ 4 000 de plus, si le rythme tenait.
- **Sa mémoire est celle de l'inférence** : le pilote Metal (ce que le pilote du GPU
  d'Apple occupe pour le processus ; ici, 1 Go vaut 2³⁰ octets) occupait 2.52 Go au pic de MeZO, contre 2.48 Go
  pour l'évaluation du modèle non entraîné, avec des lots de 32, et 3.02 Go pour LoRA,
  même avec le lot de LoRA coupé en deux moitiés. C'est 83% de LoRA. La colonne des
  tenseurs vivants n'est pas une comparaison équitable ici : elle est lue entre les
  opérations, une fois que la passe avant sans gradient de MeZO a libéré ses
  activations, mais pendant que celles de LoRA sont encore gardées.
- **Chaque pas de MeZO coûte environ 1.4 fois un pas de LoRA** (0.99 s contre 0.71 s,
  évaluations comprises dans les deux cas) : deux passes avant et quatre passages de
  nombres aléatoires sur 362 millions de poids, contre deux moitiés de 8, chacune avec
  une passe avant et une passe arrière ; la passe arrière traverse toutes les couches
  mais ne produit de gradients que pour les poids des adaptateurs.

Ici, l'écart de mémoire est faible, parce que LoRA gèle déjà les poids : elle n'a ni
gradients ni tampons d'Adam pour les 362 millions, seulement pour ses adaptateurs.
L'argument de MeZO sur la mémoire vaut face au fine-tuning complet, que ce module n'a
pas lancé.

La prévision écrite avant cette exécution a été manquée sur la mémoire. MeZO a occupé
83% du pic de LoRA relevé au pilote, et non 70% ou moins. Les parties de la prévision
qui portaient sur l'exactitude ont été tenues ([notes de labo](#notes-de-labo)).

## Ce qu'affirment les articles

| Article | Affirmation | Vu ici |
|---|---|---|
| Malladi et al., 2023 (MeZO) | affine avec la mémoire de l'inférence, jusqu'à 12 fois moins que la rétropropagation ; exactitude comparable | mémoire : oui, 0 Mio au-dessus de l'inférence ; exactitude : bien plus lente par pas, et instable en partant de zéro |
| Katti et al., 2025 (ordre zéro sur l'appareil) | MeZO fait tenir de plus grands modèles sous la limite de mémoire d'un appareil, à condition d'accepter un temps écoulé assez long | le même compromis : MeZO a occupé 83% de la mémoire GPU de LoRA et atteint 75.7% contre 91.5%, en plus de pas |
| Inoue et al., 2026 (perturbation des poids) | environ 97% sur MNIST avec de grands lots, mais 90.2% contre 97.4% pour la rétropropagation en moins de 10 époques | non lancé ; avec des lots de 64, MeZO a culminé ici près de 70% sur FashionMNIST |
| Hinton, 2022 (forward-forward) | deux passes avant remplacent la passe avant et la passe arrière | 4.3 points sous la rétropropagation ; dix passes pour classer |
| Gong et al., 2025 (Mono-Forward) | bat forward-forward ; 31% de la mémoire de la rétropropagation sur des MLP-Mixers | bat forward-forward, proche de la rétropropagation ; le gain de mémoire dépend de l'optimiseur |
| Li et al., 2025 (NoProp) | chaque bloc apprend seul à débruiter une étiquette bruitée, sans passe avant ni arrière à travers tout le réseau ; testé sur MNIST et CIFAR | non lancé |
| Millidge et al., 2020 ; Whittington et Bogacz, 2017 | le codage prédictif approche les gradients de la rétropropagation avec seulement des règles locales | oui à l'arrivée ; puis la dérive et la décroissance de la section 3 |
| Pinchetti et al., 2024 (PCX) | un benchmark du codage prédictif, dont le principal problème ouvert est selon lui le passage à des réseaux plus grands et plus profonds | une cause du problème de profondeur, mesurée |
| Innocenti et al., 2025 (μPC) ; Goemaere et al., 2025 (ePC) ; Seely, 2026 (PC-ALM) | trois remèdes au problème de profondeur : une remise à l'échelle, une nouvelle variable, un multiplicateur par couche | non lancé |

## Lancer

```bash
cd modules/30-learning-without-a-backward-pass/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| `zalando-datasets/fashion_mnist`, révision `531be5e2` | 34 Mo | cache de Hugging Face, à la première exécution (la version fixée au module 02) |
| `HuggingFaceTB/SmolLM2-360M-Instruct`, révision `a10cc151` | 724 Mo | cache de Hugging Face, section 4 seulement (la version fixée au module 29) |
| `stanfordnlp/sst2`, révision `8d51e7e4` | 3 Mo | cache de Hugging Face, section 4 seulement (la version fixée au module 11) |

Les sections 1 à 3 tournent sur le CPU, avec 4 threads. La section 4 tourne sur le GPU
des puces Apple, par MPS.

Les longues exécutions vont par morceaux d'environ 4.5 minutes (un morceau termine
l'époque ou le pas en cours quand son budget est épuisé), chacun reprenant là où le
précédent s'est arrêté. Chaque script note son temps et son pic de mémoire :

| Script | Minutes | Pic RSS | Pic pilote Metal |
|---|---|---|---|
| `src/memory.py`, 36 processus neufs | 2.31 | 0.95 Go (le plus gros processus enfant) | 0 (CPU) |
| `src/train.py`, 11 morceaux | 48 en tout, morceau le plus long 4.63 | 0.66 Go | 0 (CPU) |
| `src/credit.py` | 0.03 | 1.19 Go | 0 (CPU) |
| `src/library.py`, LoRA et MeZO, 16 morceaux | 64 en tout, morceau le plus long 4.01 | 2.4 Go | 3.02 Go |

Mesuré sur un Apple M5 avec 16 Go, Python 3.12, torch 2.14.1, pendant que d'autres
tâches partageaient la machine : considère ces temps comme approximatifs.

Redessine les figures et reconstruis les données de l'explorable à partir des JSON
versionnés, sans entraînement :

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

La section 1 (environ 2.5 minutes) et la section 3 (quelques secondes) :

```bash
uv run python src/memory.py --figures
```

```bash
uv run python src/credit.py --figures
```

La section 2, par morceaux d'environ 4.5 minutes (environ 48 minutes en tout) ;
relance-la jusqu'à ce qu'elle affiche `"remaining": 0`, puis fais le résumé. Supprime
`results/runs/` pour repartir de zéro.

```bash
uv run python src/train.py
```

```bash
uv run python src/train.py --figures
```

La section 4, sur une puce Apple : le modèle non entraîné une fois, puis chaque
bras jusqu'à ce qu'il affiche `"remaining": 0`, puis le résumé. Supprime
`results/library/` pour repartir de zéro.

```bash
uv run python src/library.py base
```

```bash
uv run python src/library.py lora
```

```bash
uv run python src/library.py mezo
```

```bash
uv run python src/library.py summary
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de
prédire avant de lancer, et tourne en quelques secondes sur le CPU.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_mezo.py`** : écris la perturbation de MeZO et son estimation à deux
  points, avec z tiré d'une graine et jamais stocké. Fais-en la moyenne sur 1 à
  10 000 directions, sur une quadratique à 20 poids, et regarde monter le cosinus avec
  le vrai gradient (0.18 avec une direction). Le test la compare à `src/rules.py`.
- **(b) `exercise_b_mono_forward.py`** : écris à la main la perte et les gradients
  d'une couche Mono-Forward, puis entraîne le réseau pendant 2 époques. Prédis d'abord
  quelle couche cachée a la tête qui obtient le meilleur score sur le jeu de test.
- **(c) `exercise_c_pc.py`** : écris le gradient de l'énergie du codage prédictif pour
  chaque valeur cachée. Prédis d'abord après combien de pas la première de cinq
  couches cachées se met à bouger. Le test le compare à `src/rules.py`, que
  `tests/test_rules.py` compare à autograd.

## Tests

```bash
uv run pytest
```

24 tests, quelques secondes, sans entraînement ni modèle. Ils comparent chaque
gradient écrit à la main à autograd, le checkpointing à la rétropropagation au bit
près, l'estimation de MeZO à la pente exacte le long de sa direction, le codage
prédictif à la rétropropagation à l'arrivée, la jauge de tenseurs vivants à des
tenseurs connus, nos solutions à `src/`, les résultats versionnés au budget du portable
et entre eux, et l'explorable aux résultats.

## Pour aller plus loin

- Donne à MeZO une planification : fais décroître son taux, ou ajoute du weight decay
  (décroissance des poids) pour contenir la longueur des poids. Passe-t-elle 75% sans
  diverger ?
- Fais la moyenne de l'estimation de MeZO sur plusieurs directions par pas (n = 4,
  16) : chaque pas coûte n fois plus de passes avant ; atteint-elle une exactitude
  donnée en moins de temps ?
- Lance le codage prédictif en float64 et vois si la mise à jour de la couche la plus
  basse arrive en pointant dans le bon sens au pas 8.
- Entraîne le réseau à 8 couches cachées avec le codage prédictif et avec la
  rétropropagation pendant quelques époques : combien la décroissance de la section 3
  coûte-t-elle en exactitude ?
- Mets Mono-Forward sur une tête à la taille d'un téléphone, au-dessus d'un encodeur
  gelé : le cas où la mémoire est fixe et petite.

## Bilan : tu sais maintenant…

- dire ce que la rétropropagation garde pour sa passe arrière, et comment le checkpointing l'échange contre du calcul ;
- écrire le pas de MeZO et dire pourquoi il n'a besoin d'aucune mémoire au-delà de l'inférence ;
- dire pourquoi Adam peut cacher la mémoire qu'une règle locale économise ;
- dire comment l'erreur du codage prédictif atteint une couche située k niveaux sous le sommet, et quelle taille elle a en y arrivant ;
- nommer le coût que chaque règle paie à la place : temps, exactitude, stabilité ou mémoire ;
- lire un chiffre de mémoire et demander quelle jauge l'a produit.

## Suite

**Le parcours 5 en un coup d'œil.** *Que fait l'entraînement à un réseau, et que
coûte-t-il ?* Le module 14 a montré qu'avec du weight decay un modèle généralisait
environ 45 fois plus tard qu'il ne mémorisait, et que sans lui il ne généralisait pas
du tout en 20 000 pas. Le module 15 a montré que l'entraînement abaisse la dimension
intrinsèque à chaque couche du MLP du module 02 : 8.5 à 10.2 à la couche cachée, contre
13 à 16 pour les pixels et pour le même réseau non entraîné. Il a aussi montré qu'une
CKA élevée entre deux réseaux ne veut dire quelque chose qu'à côté d'une paire non
entraînée. Le module 16 a montré qu'un JEPA sans stop-grad s'effondre en moins de six
secondes. Le module 29 a montré que la KL sur le nouveau texte ne prédit pas l'oubli
d'une méthode à l'autre ; la KL sur l'ancien texte, si. Ce module a montré que
l'optimiseur est la moitié de la facture de mémoire de la rétropropagation, et que
chaque autre règle paie un coût à elle : temps, exactitude, stabilité ou mémoire.

Mis bout à bout : l'entraînement est un chemin que choisissent l'optimiseur et le
weight decay (14). Il remodèle ce que contient chaque couche (15). Ce qu'il garde
dépend de ce que demande la perte (16). Apprendre du nouveau éloigne le modèle de ce
qu'il savait, et vite (29). Et la passe arrière qui conduit tout cela occupe une mémoire
qui grandit avec la profondeur (30).

Le [module 17](../17-learning-from-preferences/README.md) ouvre le parcours 6. Il
reprend du module 29 la KL par rapport à un modèle de départ, cette fois comme pénalité : DPO apprend de
choix entre deux réponses pendant qu'un terme de KL le retient près du modèle dont il
est parti.

## Liens

- Chen et al., [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) (2016), le checkpointing
- Malladi et al., [Fine-Tuning Language Models with Just Forward Passes](https://arxiv.org/abs/2305.17333) (2023), MeZO
- Katti et al., [On-Device Fine-Tuning via Backprop-Free Zeroth-Order Optimization](https://arxiv.org/abs/2511.11362) (2025)
- Inoue et al., [Approaching Backpropagation Accuracy with Weight Perturbation on MNIST](https://arxiv.org/abs/2610.21665) (2026)
- Hinton, [The Forward-Forward Algorithm: Some Preliminary Investigations](https://arxiv.org/abs/2212.13345) (2022)
- Gong et al., [Mono-Forward: Revisiting Forward-Forward through Objective-Locality Decomposition](https://arxiv.org/abs/2501.09238) (2025)
- Li et al., [NoProp: Training Neural Networks without Full Back-propagation or Full Forward-propagation](https://arxiv.org/abs/2503.24322) (2025)
- Whittington et Bogacz, An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity, *Neural Computation* 29 (2017)
- Millidge et al., [Predictive Coding Approximates Backprop along Arbitrary Computation Graphs](https://arxiv.org/abs/2006.04182) (2020)
- Pinchetti et al., [Benchmarking Predictive Coding Networks -- Made Simple](https://arxiv.org/abs/2407.01163) (2024), PCX
- Innocenti et al., [μPC: Scaling Predictive Coding to 100+ Layer Networks](https://arxiv.org/abs/2505.13124) (2025)
- Goemaere et al., [ePC: Fast and Deep Predictive Coding in Digital Simulation](https://arxiv.org/abs/2505.20137) (2025)
- Seely, [Augmented Lagrangian Predictive Coding](https://arxiv.org/abs/2605.31022) (2026), PC-ALM
- [zalando-datasets/fashion_mnist](https://huggingface.co/datasets/zalando-datasets/fashion_mnist) · [stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2) · [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) · [PEFT](https://github.com/huggingface/peft)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce fichier fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5`, comme dans chaque module, et limite torch à
4 threads. Les temps et le pic de mémoire sont en haut de [Lancer](#lancer).

**L'énergie n'a pas été mesurée.** Le plan était de donner les joules par exécution avec
`powermetrics`, qui demande des droits d'administrateur ; les exécutions d'ici s'en
sont passées. Le temps écoulé en tient lieu.

### Section 1 : ce que nous attendions

Les deux lignes SGD simple ont été ajoutées après la première mesure, pour séparer
l'optimiseur de la règle ; elles n'étaient pas dans les prévisions.

**Écrit avant l'exécution** : à 16 couches, MeZO, forward-forward et Mono-Forward
demandent chacune au plus 60% de la mémoire supplémentaire de la rétropropagation, MeZO
le moins (E7) ; le checkpointing reste plus de 10% au-dessus de Mono-Forward (E8) ; le
codage prédictif égale la rétropropagation à 30% près à chaque profondeur (E9).
MeZO le moins : tenue (0%). Forward-forward 78% et Mono-Forward 61% : toutes deux ont
manqué les 60%, à cause des tampons d'Adam. E8 tenue : le checkpointing est 32%
au-dessus de Mono-Forward. E9 manquée : le codage prédictif demande environ deux fois
la rétropropagation, et non à peu près autant.

### Section 2 : l'exécution de suivi de MeZO

**Exécution de suivi, ajoutée après la divergence** (hors de la comparaison fixée d'avance ; sa
prévision a été écrite d'abord) : la même règle à la moitié du taux, 10⁻⁴, 40 époques,
3 graines, en notant la longueur du vecteur des poids. Aucune graine n'a divergé. Elles
ont atteint 71.3% à 73.5% à l'époque 20 et 74.3% à 74.8% à l'époque 40 (moyenne 74.6% ;
meilleures époques 74.9% à 75.9%), toujours 14 points sous la rétropropagation et en
hausse lente. La longueur des poids a grandi à chaque époque pour chaque graine, de
39.7 à une valeur entre 51.9 et 53.2, environ un tiers de plus : la dérive est toujours là,
seulement plus lente. La prévision (pas de divergence ; 68% à 76% à la fin ; une
longueur qui grandit à chaque époque) a été tenue. L'exécution de 100 époques fixée
d'avance, graine 0 au taux fixé d'avance, a répété au chiffre près celle de 20 époques de
la graine 0 (mêmes graines) et elle est restée à NaN de l'époque 16 à la fin.

### Section 2 : ce que nous attendions

**Écrit avant les exécutions** (E1–E6) : rétropropagation 88–90%, tenue (88.9%) ;
checkpointing identique, tenue, en 1.0–1.5 fois le temps, 1.38, tenue ; Mono-Forward à
moins de 2 points, tenue ; codage prédictif à moins de 1.5, manquée (4.6 points) ;
forward-forward 3–8 points sous la rétropropagation et sous Mono-Forward, tenue ; MeZO
65–80% après 20 époques et sous 85% après 100, manquée (elle a divergé ; sous 85%
seulement au sens trivial) ; codage prédictif 4–10 fois le temps de la
rétropropagation, manquée car plus rapide (3.83) ; MeZO 3–10 fois, tenue (7.7) ;
Mono-Forward et forward-forward 1–3 fois, manquées toutes les deux
car plus rapides (0.68 et 0.96).

### Section 3 : ce que nous attendions

**Écrit avant l'exécution** (E12) : la mise à jour de la couche située k niveaux sous le sommet
est nulle pendant les k premiers pas, tenue ; à l'arrivée, son cosinus avec celle de la
rétropropagation dépasse 0.95, tenue pour sept matrices sur neuf et manquée pour les
deux plus basses (0.02 et 0.73) ; la taille de la plus basse sous 1% de celle de la
rétropropagation à 20 pas, tenue (3.9e-05).

### Section 4 : les essais pilotes et ce que nous attendions

Les essais pilotes qui ont fixé le taux de MeZO étaient notés sur 300 phrases
d'entraînement hors des 1 000 (tous dans `results/expectations.json`) ; le premier, à
10⁻⁶, a bougé de 1 point en 100 pas.

**Écrit avant l'exécution** (E11) : le pic de mémoire de MeZO au plus à 70% de celui de
LoRA ; LoRA à 88% au moins en 300 pas ; MeZO au moins 3 points au-dessus du modèle non
entraîné en 2 000 pas, mais sous LoRA. LoRA à 88% ou plus, tenue (88.3% au pas 50) ;
MeZO plus de 3 points au-dessus, tenue (+23.4), et sous LoRA, tenue ; la mémoire de MeZO
au plus à 70% de celle de LoRA, manquée : 83% d'après le pic du pilote.
