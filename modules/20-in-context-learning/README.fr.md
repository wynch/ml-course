<!-- i18n: source=README.md sha256=4cc965305fad -->
# Module 20 : Apprentissage en contexte

Un modèle de langage peut saisir une tâche à partir de quelques exemples dans son
prompt, sans aucun changement de ses poids. C'est l'**apprentissage en contexte**
(in-context learning). Ce module en construit à la main le cas le plus net : un petit
transformer qui apprend à ajuster une droite (en cinq dimensions) aux paires (x, y) de
son prompt. Il demande ensuite à quel point ce réseau s'approche de la réponse des
manuels, à quoi ressemble son intérieur, et ce que donne la même idée sur un vrai modèle
de langage. Quatre sections, chacune avec une figure et ses chiffres à côté :

1. **Un transformer qui fait de la régression en contexte** : 2 blocs, entraînés sur des prompts de 20 paires au plus, x en 5 dimensions.
2. **Son erreur face à quatre règles classiques** : moindres carrés, ridge, 3 plus proches voisins, un pas de gradient ; avec un témoin.
3. **Une couche ressemble-t-elle à un pas de gradient ?** Deux lectures de l'intérieur du réseau : une démonstration, pas une mesure.
4. **À la manière des bibliothèques** : analyse de sentiment en few-shot (avec quelques exemples), SmolLM2-360M-Instruct sur SST-2, à 0, 1, 4 et 8 exemples.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

C'est le deuxième module du parcours 7, **Échelle et contexte**. Le module suivant
conseillé est le [module 22](../22-reasoning-at-test-time/README.md), sur le raisonnement
au moment du test, puis le module 34, puis le module 21.

**🕹 Interactif :** [Apprentissage en contexte](../../explorables/20-in-context-learning.html) :
place des points et regarde la prédiction d'un réseau entraîné et la droite des moindres
carrés bouger ensemble (le réseau tourne dans la page) ; parcours les courbes d'erreur, la
démonstration du pas de gradient et les prompts few-shot.

**✅ Quiz :** [10 questions](../../quizzes/20.html) : teste-toi une fois les scripts exécutés.

## Objectifs

À la fin, tu sauras :

- mettre en place une régression en contexte : la disposition du prompt, le masque causal, une perte à chaque position ;
- calculer les moindres carrés, la ridge, les k plus proches voisins et un pas de gradient pour un prompt, et dire laquelle de ces règles est la meilleure, et quand ;
- concevoir un témoin qui ne peut échouer qu'à cause d'un bug, et le lire ;
- lire les « poids implicites » d'un réseau entraîné et sonder ses couches, et dire ce que cela peut montrer ou non ;
- noter un prompt few-shot sur un modèle de langage causal à partir de deux logits du token suivant, avec un intervalle.

## 1 · Un transformer qui fait de la régression en contexte

Chaque prompt est une tâche. Tire w selon N(0, I₅), puis 21 points x selon N(0, I₅),
et pose y = w · x, sans bruit. Donne les points sous forme de séquence :

```
x₁, y₁, x₂, y₂, …, x₂₁, y₂₁                 # 42 tokens
x token = (x, 0)      y token = (0, 0, 0, 0, 0, y)
```

À chaque token x, le réseau prédit le y qui suit. Avec un masque causal, la
prédiction de y₍ₙ₊₁₎ ne voit que les n paires qui précèdent et le nouveau x : un seul
prompt sert donc à entraîner et à noter tous les n de 0 à 20. Comme chaque prompt
a un nouveau w, le réseau ne peut mémoriser aucune tâche : il doit à chaque fois lire la
règle dans les paires.

`src/icl.py` contient le réseau : une application linéaire de 6 nombres vers 128, un
embedding de position appris, deux blocs de transformer pre-LayerNorm
(`torch.nn.TransformerEncoderLayer`, 4 têtes, MLP 512), une LayerNorm finale et une
sortie linéaire, 403 201 poids en tout. `src/train_icl.py` l'entraîne pendant
20 000 pas de 64 prompts neufs : AdamW à 3 × 10⁻⁴ après 500 pas de warmup, descente en
cosinus jusqu'à 3 × 10⁻⁵, gradients écrêtés à 1.0, et pour perte la moyenne de
(prédiction − y)² / d sur les 21 positions.

L'erreur est la **MSE / d** (MSE : erreur quadratique moyenne). Puisque
Var(y) = E|w|² = d, prédire 0 donne 1 et une prédiction parfaite donne 0.

![Perte d'entraînement, et erreur selon le nombre de paires pour le réseau et quatre règles](figures/icl.png)

La perte d'entraînement (un lot tous les 100 pas, tous les n mélangés) tombe vite pendant
3 000 pas, puis lentement ; les dernières valeurs descendent encore un peu. La section
suivante lit les courbes de droite.

## 2 · Son erreur face à quatre règles classiques

Quatre règles voient les mêmes n paires (X, n × 5, et y) et prédisent y pour le nouveau x :

| Règle | Son vecteur de poids | Remarques |
|---|---|---|
| moindres carrés | le w de norme minimale dont Xw est le plus proche de y | exacte à partir de n = 5, puisque la tâche n'a pas de bruit : son w est alors le vrai w |
| ridge, λ 0.1 | (XᵀX + 0.1 I)⁻¹ Xᵀ y | rétrécit un peu w |
| 3 plus proches voisins | aucun : le y moyen des 3 x les plus proches | ignore que la règle est linéaire ; avec moins de 3 paires, la moyenne de toutes |
| un pas de gradient | Xᵀy / (n + d + 1) | un pas depuis w = 0 sur ½ Σ (w · xᵢ − yᵢ)², de la taille qui est la meilleure en moyenne pour des x gaussiens |

**Trois seuils, écrits avant l'exécution.** La MSE/d du réseau à 10 paires (2d) :
0.05 au plus ; à 5 paires (d) : 1.5 × celle de la ridge au plus ; à 20 paires : 0.02 au
plus. Deux vérifications étaient aussi fixées d'avance :

- **Une réponse connue.** Les moindres carrés, sur les 1 000 prompts mis de côté, doivent
  rester sous 10⁻⁶ à chaque n ≥ 5. Ils font 5.7 × 10⁻²⁸ au pire : la notation et la
  règle sont justes.
- **Un témoin qui ne peut échouer qu'à cause d'un bug.** Un second réseau, même code et
  même recette mais 10 000 pas, s'entraîne sur des prompts dont les y viennent d'un autre
  prompt. Rien dans un prompt ne prédit alors son y, et le mieux qu'un réseau puisse
  faire est de prédire 0, ce qui donne 1. Sa MSE/d moyenne sur n = 0…20 doit se trouver
  entre 0.8 et 1.2 ; en dessous, le réseau verrait par une fuite le y qu'il doit prédire.
  Il fait 0.997.

MSE/d sur 1 000 prompts mis de côté :

| n | réseau | moindres carrés | ridge λ 0.1 | 3 plus proches voisins | un pas de gradient | réseau témoin, y mélangés |
|---|---|---|---|---|---|---|
| 0 | 1.037 | 1.033 | 1.033 | 1.033 | 1.033 | 1.066 |
| 1 | 0.732 | 0.724 | 0.725 | 1.936 | 0.791 | 1.022 |
| 2 | 0.577 | 0.562 | 0.562 | 1.585 | 0.719 | 0.984 |
| 3 | 0.488 | 0.417 | 0.431 | 1.538 | 0.732 | 1.035 |
| 4 | 0.347 | 0.209 | 0.237 | 1.030 | 0.612 | 0.930 |
| **5** | **0.262** | 0.000 | **0.090** | 0.880 | 0.575 | 1.038 |
| 8 | 0.117 | 0.000 | 0.0056 | 0.678 | 0.444 | 1.017 |
| **10** | **0.075** | 0.000 | 0.0014 | 0.577 | 0.372 | 0.872 |
| 15 | 0.038 | 0.000 | 0.0002 | 0.446 | 0.280 | 1.048 |
| **20** | **0.034** | 0.000 | 0.0001 | 0.389 | 0.220 | 1.005 |

Tous les n sont dans `results/icl.json`.

**C'est une mesure, avec trois seuils manqués.** La réponse connue et le témoin passent.
Les trois seuils sont manqués : 0.075 à 10 paires (seuil 0.05), 2.9 × la ridge à
5 paires (seuil 1.5 ×), 0.034 à 20 paires (seuil 0.02). Les deux résultats notés d'avance
comme « de quoi nous faire changer d'avis », une erreur qui ne baisse pas de 5 à
10 paires ou une erreur au-dessus de 0.2 à 10, ne se sont pas produits.

**Ce que l'exécution montre.** Le réseau apprend une règle dans son prompt : son erreur
baisse dès qu'on ajoute quelques paires, de 1.04 sans aucune à 0.075 avec 10. Il bat un pas de
gradient (0.372 à 10) d'un facteur cinq environ, et les 3 plus proches voisins de plus
encore. Sous 5 paires, où aucune règle ne peut déterminer w, il reste proche des moindres
carrés à 1 et 2 paires (0.732 contre 0.724 à n = 1) et a pris du retard à n = 4 (0.347 contre
0.209). À partir de n = 5, les moindres carrés sont exacts et le réseau ne l'est pas : il
se stabilise près de 0.03 à partir de n = 15. **Ce qu'elle ne montre pas**, c'est
pourquoi. La perte d'entraînement baissait encore à 20 000 pas : plus de pas
combleraient peut-être une partie de l'écart ; plus de couches aussi, peut-être. Une
seule exécution d'une seule taille ne peut pas distinguer une limite des 2 blocs d'un
entraînement court. Garg et al. (2022), les premiers à faire ce test, ont entraîné un
GPT-2 à 12 couches de 9.5 millions de poids pendant 500 000 pas, avec un curriculum qui
augmentait d et n peu à peu, sur d = 20 ; ils n'ont pas fait varier la profondeur seule.

**Deux vérifications de plus, non fixées d'avance.** Le réseau entraîné, sur les prompts
mélangés, fait 1.83 en moyenne sur n = 1…20, pire que prédire 0 : il ajuste une règle à
des paires qui n'en contiennent aucune. Et changer l'ordre des 20 paires de chaque prompt
fait passer son erreur à n = 20 de 0.034 à 0.037, mais déplace chaque prédiction d'à peu
près autant que son erreur (changement quadratique moyen / d : 0.033) : les moindres
carrés ignorent l'ordre ; le réseau, pas tout à fait. `tests/test_permutation.py` vérifie
le réseau témoin, les prompts mélangés, l'ordre des paires et le masque causal sur les
réseaux versionnés.

## 3 · Une couche ressemble-t-elle à un pas de gradient ? (une démonstration)

Le [module 27](../27-memory-as-a-matrix/README.md) a montré une couche qui apprend à
mesure qu'elle lit : la règle delta est un pas de gradient sur la perte ½‖S k − v‖², donc
l'état apprend, un token à la fois, à associer des clés à des valeurs.

Von Oswald et al. (2023) ont montré qu'une couche d'attention *linéaire* peut effectuer
exactement un pas de gradient sur les paires du prompt, et ont trouvé des réseaux
linéaires entraînés qui le font. Akyürek et al. (2023) ont sondé des réseaux entraînés à
la recherche des poids de règles connues. Notre réseau utilise une attention softmax et un
MLP, donc aucun des deux résultats ne s'y applique tel quel. `src/gd_demo.py` lui pose
deux questions simples, sur le CPU :

1. **Poids implicites.** Perturbe un peu la requête x et regarde bouger la prédiction : le
   gradient de la prédiction par rapport à x est un vecteur de poids, et le réseau agit
   comme s'il avait ajusté ce vecteur-là. Pour 500 prompts à chaque n, compare-le
   par cosinus au w des moindres carrés et au w d'un pas de gradient.
2. **Sondes.** À n = 10, ajuste une application ridge de l'état interne du réseau au token
   de requête (après l'embedding, après le bloc 1, après le bloc 2) vers le w des moindres
   carrés et vers celui d'un pas de gradient ; entraîne-la sur 4 000 prompts, mesure le R²
   sur 1 000 autres. Le réseau non entraîné sert de témoin.

![Cosinus des poids implicites du réseau avec les moindres carrés et un pas de gradient ; R² des sondes par couche](figures/gd_demo.png)

| n | cos(réseau, moindres carrés) | cos(réseau, un pas) | cos(un pas, moindres carrés) |
|---|---|---|---|
| 2 | 0.923 | 0.866 | 0.902 |
| 5 | 0.813 | 0.793 | 0.725 |
| 10 | 0.891 | 0.800 | 0.834 |
| 20 | 0.926 | 0.858 | 0.911 |

| R² des sondes, n = 10 | embedding | bloc 1 | bloc 2 |
|---|---|---|---|
| entraîné, w des moindres carrés | −0.003 | −0.026 | 0.491 |
| entraîné, w d'un pas | −0.003 | −0.030 | 0.563 |
| non entraîné, w des moindres carrés | −0.003 | −0.010 | 0.012 |
| non entraîné, w d'un pas | −0.003 | −0.014 | 0.021 |

Ce que nous y lisons, avec prudence :

- À partir de n = 5, le w des moindres carrés est le vrai w : le premier cosinus y mesure
  donc à quel point le réseau a retrouvé la tâche.
- À partir de n = 2, les poids implicites du réseau pointent plus près du w des moindres
  carrés que de celui d'un pas. À n = 2 et 3, puis de nouveau à partir de n = 9, ils sont
  plus loin du w d'un pas que ne l'est le w des moindres carrés lui-même (0.800 contre
  0.834 à n = 10). Selon cette mesure, le réseau n'agit pas comme un pas de gradient ; il
  agit plutôt comme des moindres carrés approximatifs. Fu et al. (2023) trouvent que les
  transformers entraînés agissent comme quelques pas de la méthode de Newton vers les
  moindres carrés, chaque couche du milieu en valant environ trois, et non comme une
  descente de gradient ; nos cosinus permettent cette lecture, mais ne peuvent pas la
  démontrer.
- Après le bloc 1, aucune sonde linéaire ne lit l'un ou l'autre vecteur de poids à la
  requête (R² proche de 0). Après le bloc 2, les deux se lisent à moitié environ (0.49 et
  0.56). À n = 10, les deux vecteurs pointent à peu près dans la même direction (cosinus
  0.834), donc les sondes les distinguent mal ; un R² un peu plus haut pour le w d'un pas
  n'est pas le signe que le bloc 2 le calcule.
- Le réseau non entraîné donne un R² proche de 0 partout : une sonde sur des
  caractéristiques aléatoires de cette taille ne trouve pas w à elle seule.

**C'est une démonstration, pas une mesure.** Un seul réseau, une seule graine, un seul n
pour les sondes, aucun seuil écrit d'avance, et un cosinus moyenné sur les prompts. Une
sonde linéaire qui échoue ne prouve pas que le vecteur est absent ; il est peut-être
stocké sous une forme qu'une application linéaire ne peut pas lire. Pour bien tester la
lecture « pas de gradient », il te faudrait les réseaux à attention linéaire de von Oswald
et al., où l'affirmation est exacte, plusieurs graines et profondeurs, et une prévision
fixée avant l'exécution.

## 4 · À la manière des bibliothèques : SST-2 en few-shot

La même idée sur un vrai modèle. `src/fewshot.py` donne à SmolLM2-360M-Instruct, le modèle
du module 05, des prompts en texte brut (sans template de chat) comme celui-ci, avec k
exemples résolus :

```
Classify the sentiment of each movie review as positive or negative.

Review: retains an extraordinary faith in the ability of images to communicate the truth of the world around him
Sentiment: positive

Review: it 's a charming and often affecting journey .
Sentiment:
```

Le modèle n'écrit rien. Nous lisons les logits du token suivant pour " positive" et
" negative" (un token chacun, avec l'espace devant) et nous prenons le plus grand. Le
format du prompt et cette notation ont été fixés dans le script avant sa première
exécution, mais versionnés en même temps que les résultats.

- Jeu de test : les 872 phrases de validation étiquetées de SST-2 (444 positives, 428
  négatives ; toujours répondre « positive » donne 50.9%).
- Exemples : tirés des phrases d'entraînement de 6 à 40 mots. Pour chaque phrase de test,
  la graine numpy 0 en tire 4 positives et 4 négatives dans un ordre aléatoire ; le prompt
  à k exemples prend les k premières, donc les prompts à 1, 4 et 8 exemples en partagent.
- Témoin : les mêmes 8 exemples, chacun avec une étiquette tirée à pile ou face (graine
  numpy 1).

![Exactitude few-shot avec intervalles à 95%](figures/fewshot.png)

| Prompt | Exactitude | Intervalle à 95% | Répond « positive » | Tokens par prompt |
|---|---|---|---|---|
| 0 exemple | 79.4% | 76.5–81.9% | 33% | 44 |
| 1 exemple | 88.6% | 86.4–90.6% | 56% | 70 |
| 4 exemples | 87.7% | 85.4–89.7% | 52% | 146 |
| 8 exemples | 88.9% | 86.6–90.8% | 51% | 250 |
| 8 exemples, étiquettes à pile ou face | 84.2% | 81.6–86.4% | 50% | 250 |

Les intervalles sont des intervalles de Wilson sur 872 phrases ; ils ignorent que les cinq
lignes partagent les mêmes phrases. En comptant les phrases qu'un prompt réussit et que
l'autre rate : 8 exemples contre 0, 137 contre 54 ; 8 exemples contre 4, 48 contre 38 ;
8 exemples contre les étiquettes à pile ou face, 82 contre 41.

Ce que montrent les chiffres :

- Un exemple fait gagner 9.3 points d'exactitude (81 phrases de plus sur 872), de 79.4% à
  88.6% ; quatre et huit n'ajoutent rien que nous puissions distinguer d'un seul (88.6%,
  87.7%, 88.9%, intervalles qui se chevauchent ; 48 contre 38 pour 8 face à 4).
- Sans exemple, le modèle répond « negative » deux fois sur trois, sur un jeu à moitié
  positif. Avec des exemples, ses réponses se partagent à peu près également. Une partie
  de ce qu'apporte un exemple est peut-être là : le format et les mots des étiquettes, pas
  la tâche.
- Des étiquettes à pile ou face sur les mêmes 8 exemples coûtent 4.7 points (84.2% contre
  88.9%), mais font encore 4.8 points de mieux que sans exemple : environ la moitié du
  gain des 8 exemples survit à des étiquettes fausses. Min et al. (2022), sur 12 modèles
  plus grands, jusqu'à GPT-3, ont trouvé que des étiquettes aléatoires ne nuisent presque
  pas ; ici, elles coûtent plus. Wei et al. (2023) ont trouvé que les petits modèles
  s'appuient sur ce qu'ils savent déjà et ignorent en grande partie les étiquettes qui le
  contredisent, alors que les grands suivent ces étiquettes ; l'entraînement à suivre des
  instructions renforce cette tendance. Un modèle instruct de 360 millions de paramètres
  est du côté des petits : que les étiquettes comptent un tant soit peu, voilà la
  surprise. Une partie de la moitié qui survit vient peut-être de la fin du penchant pour
  « negative » vu à 0 exemple, et non du sentiment. Notre exécution couvre un seul modèle,
  un seul format de prompt et un seul tirage d'exemples.

**Le lien avec la section 1.** Dans la section 1, le réseau devait lire la règle dans les
paires, puisque chaque prompt contenait un nouveau w ; le réseau témoin, qui recevait des
paires sans règle, a appris à prédire 0. Une lecture de la section 4, que les chiffres
permettent sans la prouver : SmolLM2 sait déjà ce qu'est le sentiment, donc les exemples
lui indiquent le format et les mots des étiquettes autant que la tâche, et des étiquettes
fausses nuisent moins que s'il apprenait la règle à partir d'elles. Le few-shot sur un
grand modèle se situerait alors quelque part entre ces deux cas.

## Mise en place

```bash
cd modules/20-in-context-learning/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| SmolLM2-360M-Instruct | ~700 Mo | cache de Hugging Face ; le module 05 l'a déjà téléchargé |
| SST-2 (`stanfordnlp/sst2`), fichiers Parquet d'entraînement et de validation | 3.1 Mo | cache de Hugging Face, à la première exécution de `fewshot.py` ; le module 11 l'a déjà téléchargé |

Les sections 1 à 3 ne téléchargent rien : la tâche est fabriquée à la volée. Les réseaux
entraînés sont versionnés dans [`artifacts/`](artifacts/) (1.6 Mo chacun pour le réseau en
5 dimensions et son témoin, 0.1 Mo pour le réseau de droites de l'explorable).

Chaque script note sa durée et son pic de mémoire (le RSS du processus d'après `getrusage`, et
`torch.mps.driver_allocated_memory()`, relevé à la fin de chaque phase) dans son
fichier de résultats :

| Script | Minutes | Pic RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/train_icl.py` | 3.23 | 0.54 Go | 0.12 Go |
| `src/gd_demo.py` | 0.03 | 2.10 Go | 0 (tourne sur le CPU) |
| `src/fewshot.py` | 3.23 | 2.49 Go | 3.19 Go |
| `src/line_net.py` | 0.95 | 0.34 Go | 0 (tourne sur le CPU) |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1. `fewshot.py` libère le modèle sur MPS
avant de charger la copie CPU qui sert à comparer MPS au CPU. Cette comparaison et
la construction du garde-fou de mémoire sont dans les [notes de labo](#notes-de-labo).

## Lancer

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec
`--figures`, redessine sa figure.

```bash
uv run python src/train_icl.py --figures
```

```bash
uv run python src/gd_demo.py --figures
```

```bash
uv run python src/fewshot.py --figures
```

```bash
uv run python src/line_net.py --figures
```

`gd_demo.py` lit le réseau que `train_icl.py` a enregistré. `line_net.py` entraîne sur des
droites le petit réseau que l'explorable fait tourner : x = (u, 1), y = a·u + b, largeur 32,
4 têtes, 2 blocs, 26 977 poids, 10 000 pas sur le CPU. Sa MSE/d sur 1 000 droites mises de
côté est de 0.085 à 2 points, 0.0098 à 5 et 0.0042 à 20, alors que les moindres carrés sont
exacts dès 2 points
([figure](figures/line.png)).

Redessine toutes les figures à partir des JSON versionnés, sans charger de modèle :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable (et les poids du réseau de droites qu'il contient) :

```bash
uv run python src/export_explorable.py
```

`train_icl.py` a donné les mêmes chiffres jusqu'au dernier chiffre lors de deux
exécutions sur ce Mac ; une autre puce ou une autre version de torch ne le fera peut-être pas.

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chaque exercice te demande de prédire
avant de lancer.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_rules.py`** : écris les moindres carrés, la ridge et un pas de gradient
  pour un prompt, puis leur erreur à n = 3, 5, 10, 20. S'exécute en une seconde.
- **(b) `exercise_b_shuffled.py`** : mélange les y par rapport aux x et note les deux
  réseaux versionnés : le réseau principal et le témoin. S'exécute sur le CPU en quelques secondes.
- **(c) `exercise_c_label_words.py`** : construis le prompt few-shot et lis la réponse dans
  deux logits de SmolLM2-360M-Instruct. Le test compare ton prompt et ton score à
  `src/fewshot.py`.

## Tests

```bash
uv run pytest
```

Dix-neuf tests, environ 7 secondes une fois SmolLM2 en cache. Ils comparent nos solutions
aux scripts, les résultats versionnés au budget du portable, l'explorable aux
résultats, et la passe avant en JavaScript de l'explorable à PyTorch (dans Node ; test
sauté s'il est absent). `tests/test_permutation.py` est le test de permutation du prompt :
sur de nouveaux prompts mélangés, le réseau témoin fait entre 0.8 et 1.2 et le réseau
principal ne fait pas mieux que prédire 0 ; changer l'ordre des paires modifie à peine
l'erreur du réseau principal ; changer le y à prédire ne change pas la prédiction.

## Pour aller plus loin

- Lis Garg et al. pour le même test sur des réseaux plus grands, et sur des tâches
  parcimonieuses, d'arbres de décision et de réseaux à deux couches.
- Raventós et al. (2023) font varier le nombre de tâches distinctes à l'entraînement : avec
  peu de tâches, le réseau les mémorise ; passé un seuil, il apprend la régression ridge.
  Exercice : entraîne le réseau du module avec w tiré d'une réserve fixe de 16 tâches.
- L'apprentissage en contexte peut s'effacer au fil de l'entraînement. Singh et al. (2023)
  l'ont vu apparaître, puis céder la place à des réponses mémorisées alors que la perte
  continuait de baisser ; Wurgaft et al. (2025) proposent une explication bayésienne du
  moment où un réseau passe de la mémorisation à la généralisation ou inversement. Les deux
  concernent l'exercice de la réserve fixe ci-dessus.
- Les têtes d'induction (Olsson et al., 2022) sont le mécanisme qu'on cite d'habitude pour
  la copie en contexte dans les modèles de langage ; les outils du module 11 peuvent les chercher.

## Bilan : tu sais maintenant…

- mettre en forme un prompt de régression en contexte, et dire pourquoi un nouveau w à chaque prompt compte ;
- calculer les moindres carrés, la ridge, les 3 plus proches voisins et un pas de gradient, et dire qui gagne en dessous et au-dessus de n = d ;
- dire ce que teste le témoin aux y mélangés, et pourquoi il ne peut échouer qu'à cause d'un bug ;
- dire ce que les poids implicites et une sonde de couche peuvent montrer ou non ;
- noter un prompt few-shot à partir de deux logits, et lire un gain à l'aune de son intervalle.

## Suite

**Le parcours 7 en un coup d'œil.** *Que gagne un modèle avec plus de taille et de données,
et avec des exemples dans son prompt ?* Le module 19 a trouvé que, sur six petits
char-GPT, un modèle plus large avait une perte plus basse à chaque nombre de tokens, et
qu'à ces budgets, plus de tokens valaient mieux que plus de paramètres. Sa grille jouet ne
pouvait pas situer une taille optimale à calcul donné, et son exposant, proche de celui de
Kaplan, ne dit rien à lui seul. Un mélange d'experts a scindé en deux la notion de taille, totale et active. À
taille active égale, il a battu un modèle dense, surtout grâce à la porte du routeur à un taux d'apprentissage de 10⁻³. Ce
module-ci a trouvé qu'un petit transformer apprend une règle dans son prompt, environ cinq
fois mieux qu'un pas de gradient à 10 paires, mais sans atteindre les moindres carrés ; sur
SmolLM2, un exemple a fait gagner 9.3 points d'exactitude sur le sentiment, et plus
d'exemples n'ont rien ajouté que nous puissions distinguer.

Le [module 22](../22-reasoning-at-test-time/README.md) ouvre le parcours 8. La taille, les
données et les exemples sont ce qu'un modèle gagne avant que tu poses ta question ; le
parcours 8 demande comment tirer plus d'un modèle entraîné, et comment le rendre moins
coûteux à faire tourner.

## Liens

- Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020)
- Garg et al., [What Can Transformers Learn In-Context? A Case Study of Simple Function Classes](https://arxiv.org/abs/2208.01066) (2022)
- Akyürek et al., [What learning algorithm is in-context learning? Investigations with linear models](https://arxiv.org/abs/2211.15661) (2023)
- von Oswald et al., [Transformers learn in-context by gradient descent](https://arxiv.org/abs/2212.07677) (2023)
- Raventós et al., [Pretraining task diversity and the emergence of non-Bayesian in-context learning for regression](https://arxiv.org/abs/2306.15063) (2023)
- Wei et al., [Larger language models do in-context learning differently](https://arxiv.org/abs/2303.03846) (2023)
- Fu et al., [Transformers Learn to Achieve Second-Order Convergence Rates for In-Context Linear Regression](https://arxiv.org/abs/2310.17086) (2023)
- Singh et al., [The Transient Nature of Emergent In-Context Learning in Transformers](https://arxiv.org/abs/2311.08360) (2023)
- Wurgaft et al., [In-Context Learning Strategies Emerge Rationally](https://arxiv.org/abs/2506.17859) (2025)
- Min et al., [Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?](https://arxiv.org/abs/2202.12837) (2022)
- Olsson et al., [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022)
- Socher et al., [SST](https://nlp.stanford.edu/sentiment/) (2013); [`stanfordnlp/sst2`](https://huggingface.co/datasets/stanfordnlp/sst2)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce fichier fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` :
le GPU Apple peut prendre au plus 5.92 Go sur ce Mac de 16 Go, et une exécution qui
dépasse ce plafond s'arrête sur une erreur au lieu de pousser le Mac dans le swap.

### MPS contre CPU

Le réseau en 5 dimensions de la section 1 sur 250 prompts mis de côté,
sur MPS puis sur le CPU : écart absolu maximal entre les prédictions 8.6 × 10⁻⁶
(prédictions de −8.6 à 9.2). SmolLM2 sur le premier prompt à 8 exemples : écart absolu
maximal entre les logits de la dernière position 2.6 × 10⁻⁵ (logits de −10.8 à 24.6), même
réponse. Dans `results/icl.json` et `results/fewshot.json`, `mps_vs_cpu`.
