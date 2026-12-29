<!-- i18n: source=README.md sha256=0bd87eaac459 -->
# Module 02 — Réseaux de neurones et boucle d'entraînement

*De l'autograd scalaire aux vraies données.* Dans le module 01, tu as construit un
moteur d'autograd scalaire. Ici, on passe à l'échelle : une petite bibliothèque de
réseaux de neurones en **NumPy pur**, avec une **passe arrière manuelle, établie
à la main**, une vraie **boucle d'entraînement SGD par mini-lots**, et deux
choses sur lesquelles l'entraîner : des jeux de données jouets en 2D que tu peux
*regarder* apprendre, et **FashionMNIST**, chargé depuis le Hub de Hugging Face.
Pas de PyTorch : tout l'intérêt est d'établir toi-même la rétropropagation et de
la voir marcher sur de vraies images.
Pour la question du parcours 1, c'est la moitié « apprendre à partir
d'exemples » en grandeur réelle : un réseau apprend sur 18 000 images et il est
noté sur 10 000 qu'il n'a jamais vues.

**🕹 Interactif :** [Bac à sable des réseaux de neurones](../../explorables/02-nn-playground.html) —
le réseau écrit de zéro de ce module, porté en JavaScript, qui s'entraîne en
direct sur deux lunes pendant que tu regardes la frontière de décision se courber.

**✅ Quiz :** [10 questions](../../quizzes/02.html) — teste-toi une fois que la boucle d'entraînement tourne.

## Objectifs

À la fin, tu sauras :

- Implémenter `Linear`, `ReLU` et une perte **softmax + entropie croisée**
  fusionnée, avec passes avant *et* arrière établies à la main, et les valider
  par une vérification numérique des gradients.
- Écrire la boucle d'entraînement de zéro : séparation entraînement/validation,
  mini-lots, passe avant, passe arrière, pas de l'optimiseur, métriques par
  époque.
- Entraîner un MLP jusqu'à **≥85% d'exactitude de test sur FashionMNIST**,
  mesurée honnêtement sur le jeu de test complet de 10k images.
- Produire l'intuition graphique : une frontière de décision **animée** pendant
  l'entraînement, des courbes de perte et d'exactitude, les poids appris par la
  première couche et une matrice de confusion.
- Comprendre pourquoi les frameworks s'appuient sur des kernels de produit
  matriciel optimisés (l'encadré Zig).
- Découvrir l'écosystème `datasets` de Hugging Face.

## Ce que tu verras

L'image phare : un MLP qui courbe sa frontière de décision autour de
`make_moons` au fil de l'entraînement (une image toutes les quatre époques ; une
**époque** est un passage complet sur le jeu d'entraînement). L'exécution
utilise `SGD(lr=0.1, momentum=0.9)`, comme l'explorable, et finit à 97.5% sur
les 600 points (`results/toy.json`).
Le **momentum** (inertie) garde une vitesse accumulée sur les pas passés et y
ajoute chaque nouveau pas de gradient : les poids continuent d'avancer dans les
directions où les gradients sont d'accord ; `momentum=0.9` fixe la part de la
vitesse qui est conservée. **Adam**, l'autre optimiseur de `optim.py`, divise
en plus le pas de chaque poids par la taille de ses gradients récents ; tu
l'écris dans l'exercice (c).

![animation de la frontière de décision](./figures/decision_boundary_moons.gif)

La même architecture sur des cercles concentriques, frontière finale :

![frontière sur les cercles](./figures/toy_circles.png)

FashionMNIST, un échantillon des données brutes avec leurs étiquettes :

![échantillons FashionMNIST](./figures/fashion_samples.png)

**Devine d'abord.** Le réseau fait 25 passages sur ses images d'entraînement, et sa
perte sur ces images ne cesse de baisser. Sa perte sur les images mises de côté pour
la validation baisse-t-elle aussi longtemps ? Si tu penses qu'elle s'arrête de
baisser, note l'époque.

Courbes d'entraînement et de validation du MLP `784 → 256 → 10` :

![courbes d'entraînement](./figures/fashion_curves.png)

La perte de validation baisse en dents de scie, touche son plus bas à l'époque 17 et
n'y redescend plus ; [Il surapprend](#il-surapprend) dit pourquoi.

Ce que la première couche a *appris* : chaque vignette montre les 784 poids
entrants d'une unité cachée, remis en forme 28×28. Rouge et bleu sont les poids
positifs et négatifs ; on voit apparaître des gabarits qui détectent des bords
et des traits :

![poids de la première couche](./figures/fashion_weights.png)

Où le modèle confond les classes (normalisé par ligne). Le bloc clair hors
diagonale Shirt ↔ T-shirt/Coat/Pullover est l'échec classique de FashionMNIST :

![matrice de confusion](./figures/fashion_confusion.png)

## Théorie : passes avant et arrière, une règle de la chaîne couche par couche

Un réseau de neurones est une **composition de fonctions**. Les données
traversent les couches *vers l'avant* jusqu'à une perte ; les gradients
reviennent *vers l'arrière* par la règle de la chaîne. C'est toute l'idée ; le
reste, c'est de la comptabilité.

Pour notre MLP, la passe avant est :

```
x → [Linear W1,b1] → h1 → [ReLU] → a1 → [Linear W2,b2] → logits → [softmax+CE] → loss
```

Les **logits** sont les scores bruts que la dernière couche donne à chacune des
10 classes ; softmax les transforme en probabilités dont la somme vaut 1.

Chaque couche garde en cache ce dont elle a besoin, puis la rétropropagation
parcourt la même chaîne à l'envers, en donnant à chaque couche `dL/d(its output)`
et en lui demandant `dL/d(its input)` ainsi que les gradients de ses paramètres :

- **Linear** `y = xW + b` → `dL/dW = xᵀg`, `dL/db = Σ g`, `dL/dx = g Wᵀ`
- **ReLU** `y = max(0,x)` → `dL/dx = g · [x > 0]`
- **Softmax + entropie croisée** (fusionnées) → `dL/d(logits) = (softmax − onehot)/N`,
  où `onehot` est l'étiquette sous forme de vecteur : 1 à la vraie classe, 0
  ailleurs, et `N` la taille du lot (batch)

Ce dernier gradient est réputé pour sa simplicité, *justement* parce qu'on
fusionne softmax et perte ; tu l'établis toi-même dans l'exercice (a), qui le
compare à des différences finies. `python/gradcheck.py` fait la même
vérification sur les trois couches à la fois, dans un petit MLP `5→7→6→3`
(erreur relative max 5e-10).

### La boucle d'entraînement

```mermaid
flowchart TD
    A[Init: He-init weights, pick optimizer] --> B{For each epoch}
    B --> C[Shuffle training set]
    C --> D{For each mini-batch}
    D --> E[Forward: x → logits]
    E --> F[Loss: softmax + cross-entropy]
    F --> G[Backward: dL/dlogits → all param grads]
    G --> H[Optimizer step: SGD / Adam updates params]
    H --> D
    D -->|epoch done| I[Eval: train/val loss & accuracy]
    I --> J[Callback: snapshot boundary for GIF]
    J --> B
    B -->|all epochs done| K[Test on full held-out set]
```

Le code suit ce schéma étape par étape : lis `python/src/train.py` en parallèle.
L'**initialisation de He** tire chaque poids d'une gaussienne de variance
`2/fan_in`, où le fan-in est le nombre d'entrées de la couche ; la taille du
signal reste ainsi stable d'une couche ReLU à la suivante.

## Pratique

Tout tourne avec `uv`. Travaille depuis le dossier `python/` :

```bash
cd modules/02-neural-networks/python
```

Synchronise l'environnement (numpy, matplotlib, datasets, pillow, scikit-learn) :

```bash
uv sync
```

Contrôle la passe arrière manuelle par une vérification numérique des gradients :

```bash
uv run python gradcheck.py   # GRADCHECK: PASS
```

Lance l'entraînement sur les données jouets 2D et génère le GIF de la frontière
de décision :

```bash
uv run python train_toy.py
```

Entraîne le MLP sur FashionMNIST jusqu'à ≥85% d'exactitude de test et produis
les quatre figures :

```bash
uv run python train_fashion.py
```

Pour que l'exécution reste courte, le script s'entraîne sur une partie des images
d'entraînement de FashionMNIST et en garde une part de côté pour la validation :
18 000 images servent donc à l'entraînement ; le jeu de test est complet, avec
ses 10 000 images.

L'exécution FashionMNIST télécharge ~30 Mo la première fois (mis en cache dans
`~/.cache/huggingface` ; rien n'est versionné dans le dépôt). Sortie typique,
avec l'exactitude sur le test complet affichée à la fin :

```
epoch  25/25 | train loss 0.216 acc 0.921 | val loss 0.411 acc 0.865
FINAL TEST ACCURACY (full 10k set): 0.8646
```

Le script écrit aussi les chiffres de chaque époque dans `results/fashion.json`.
La perte d'entraînement est la moyenne sur les lots de l'époque, prise pendant
que les poids bougeaient encore ; les trois autres chiffres sont mesurés après
le dernier pas de l'époque.

### Il surapprend

Relis cette dernière ligne : perte d'entraînement 0.216, perte de validation
0.411. Le réseau colle bien mieux aux 18 000 images d'entraînement qu'aux
images qu'il n'a pas vues. La perte de validation a été la plus basse à
l'époque 17 (0.360, exactitude 0.877), puis a oscillé entre 0.36 et 0.45 sur les
époques 21–25 pendant que la perte d'entraînement continuait de baisser. C'est
le **surapprentissage** : les époques en trop apprennent au réseau des détails
des images d'entraînement qui ne se généralisent pas. Le remède le plus simple
est l'**arrêt précoce** (early stopping) : garder les poids de l'époque qui a la
meilleure perte de validation, et s'arrêter là. Ce module ne le fait pas ;
l'exactitude de test (0.8646) vient des poids de l'époque 25.

## La bibliothèque en un coup d'œil (`python/src/`)

| fichier     | contenu                                                         |
| ----------- | --------------------------------------------------------------- |
| `nn.py`     | `Linear`, `ReLU`, `softmax`, `SoftmaxCrossEntropy` fusionnée, `MLP` |
| `optim.py`  | `SGD` (avec momentum) et `Adam`, tous deux écrits de zéro       |
| `train.py`  | séparation entraînement/validation, itérateur de mini-lots, la boucle d'entraînement |
| `../gradcheck.py` | vérification par différences finies de Linear, ReLU et de la perte |
| `data.py`   | jeux de données jouets + FashionMNIST via `datasets` de Hugging Face |
| `plots.py`  | toutes les fonctions de figures (courbes, vignettes, confusion, frontière) |

## L'écosystème Hugging Face : premier contact

C'est la première fois que le cours utilise le Hub de Hugging Face, et tu le
retrouveras souvent. Il y a deux façons de récupérer un jeu de données, et ça
vaut la peine de connaître les deux.

**Dans le code**, `datasets` télécharge, met en cache et te donne des
découpages prêts à l'emploi :

```python
from datasets import load_dataset
ds = load_dataset("zalando-datasets/fashion_mnist")
ds["train"][0]  # {'image': <PIL 28x28>, 'label': 9}
```

(Le FashionMNIST de référence se trouve désormais dans l'espace de noms
`zalando-datasets` ; l'alias `fashion_mnist` sans préfixe est un reliquat.)

**En ligne de commande**, `hf download` récupère un instantané brut des fichiers
du dépôt, pratique pour voir exactement ce que contient un jeu de données, ou
pour le précharger dans un Dockerfile :

```bash
hf download zalando-datasets/fashion_mnist --repo-type dataset
```

`load_dataset(...)` est ce qu'il te faut pour l'entraînement (il te donne des
tables Arrow typées et mappées en mémoire) ; `hf download` est ce qu'il te faut
pour la plomberie et l'inspection. Pour tout le reste (streaming, `map`,
filtrage, découpages), vois le cours LLM de Hugging Face, chapitre Datasets :
<https://huggingface.co/learn/llm-course/chapter5>.

## Encadré performance : pourquoi les frameworks utilisent des kernels optimisés (`zig/`)

La passe avant est dominée par un seul produit matriciel,
`X(256,784) @ W(784,256)`. Le programme Zig l'implémente de trois façons
(naïve, réordonnée pour le cache, et par blocs) et les chronomètre, puis on
compare avec le BLAS de numpy.

```bash
cd ../zig && zig build run
```

**Devine d'abord.** Trois boucles Zig écrites à la main et compilées pour la vitesse,
contre un seul `@` de numpy, sur les deux mêmes matrices. Combien de fois numpy est-il
plus rapide que la boucle la plus simple : 2, 20 ou 500 ? Choisis une réponse.

Résultats typiques sur un Apple M5 (Zig 0.16, `ReleaseFast`, un seul thread) :

| variante                       | temps (ms) | GFLOP/s | accélération |
| ------------------------------ | --------: | ------: | ------: |
| naïve (ijk)                    |    31.06  |    3.31 |  1.00x  |
| réordonnée (ikj)               |    13.79  |    7.45 |  2.25x  |
| par blocs (tuilée)             |    12.88  |    7.98 |  2.41x  |
| **numpy `@` (Accelerate BLAS)**|   **0.058** | **1773** | **~535x** |

Réordonner les boucles suffit à gagner 2.25x : mêmes FLOPs, même résultat,
juste des accès qui respectent le cache. Et numpy va encore ~220x plus loin que
notre meilleure boucle écrite à la main, parce qu'il appelle `sgemm`, le produit
matriciel en simple précision d'un **BLAS** optimisé à la main (Basic Linear
Algebra Subprograms, la bibliothèque standard des kernels matriciels). Cet écart
est toute la raison pour laquelle les frameworks d'apprentissage profond sont
une fine couche au-dessus de kernels compilés. Le compte rendu complet et la
mesure numpy : [`zig/PERFORMANCE.md`](./zig/PERFORMANCE.md).

Un décalage à connaître : le benchmark chronomètre du float32, mais notre
entraînement tourne en float64, parce que `Linear` tire ses poids en float64 et
que NumPy promeut les images float32 pour suivre. La leçon sur les kernels
tient dans les deux cas.

## Exercices

Des squelettes dans [`python/exercises/`](./python/exercises) avec des marqueurs
`# TODO(you):` ; des réponses vérifiées dans [`python/solutions/`](./python/solutions).
Chaque exercice tourne seul, depuis `python/`. (a) et (c) vérifient ton code ; (b)
affiche les deux exactitudes de test, à toi de les comparer.

**(a) Établis et implémente la passe arrière de softmax + entropie croisée.** La
passe avant est fournie ; tu écris le gradient en deux lignes et tu passes la
vérification numérique des gradients.

```bash
uv run python exercises/ex_a_softmax_backward.py   # GRADCHECK: FAIL until you fill it in
```

**(b) Ajoute une deuxième couche cachée et compare les courbes.** Construis un
réseau `784→256→128→10` à côté du `784→256→10` et vois si la profondeur aide ici
(spoiler : la capacité n'est pas le goulot d'étranglement dans ce petit
montage). Produit `figures/ex_b_depth_comparison.png`.

```bash
uv run python exercises/ex_b_deeper_net.py
```

**(c) Implémente Adam et compare-le à SGD.** Complète la mise à jour d'Adam et
fais-le courir contre SGD+momentum. Produit `figures/ex_c_adam_vs_sgd.png`.

```bash
uv run python exercises/ex_c_adam.py
```

Compare ton travail aux solutions :

```bash
uv run python solutions/ex_c_adam.py
```

**Après Adam.** Adam date de 2014. Deux optimiseurs plus récents méritent d'être
connus de nom. **AdamW** applique le weight decay (décroissance des poids : on
réduit un peu chaque poids à chaque pas) séparément de la mise à l'échelle
adaptative, au lieu de l'intégrer au gradient ; c'est l'optimiseur par défaut
pour entraîner les transformers. **Muon** remplace la mise à jour de chaque
matrice de poids par la matrice orthogonale la plus proche ; Liu et al.
rapportent environ deux fois l'efficacité de calcul d'AdamW pour entraîner des
modèles de langage ([arXiv 2502.16982](https://arxiv.org/abs/2502.16982)). Les
deux tiennent en quelques lignes de `optim.py`.

## Bilan : tu sais maintenant…

- [ ] Établir la passe arrière de Linear, ReLU et softmax+entropie croisée, et
      confirmer chacune par une vérification numérique des gradients.
- [ ] Expliquer la rétropropagation comme la règle de la chaîne appliquée couche
      par couche : cache à l'aller, puis parcours à l'envers.
- [ ] Écrire une boucle d'entraînement par mini-lots avec une séparation
      entraînement/validation et des métriques par époque, sans framework.
- [ ] Entraîner un MLP jusqu'à ≥85% d'exactitude de test sur FashionMNIST et lire
      ses courbes, ses poids appris et sa matrice de confusion.
- [ ] Implémenter et comparer SGD(+momentum) et Adam.
- [ ] Charger un jeu de données avec `datasets.load_dataset` et récupérer un
      instantané avec `hf download`.
- [ ] Expliquer pourquoi `x @ W` dans numpy est ~200–500x plus rapide qu'une
      boucle propre écrite à la main, et pourquoi les frameworks dépendent de
      kernels du niveau de BLAS.
- [ ] Repérer le surapprentissage sur une courbe entraînement/validation et dire
      ce que l'arrêt précoce garderait.

## Suite

[Module 03](../03-tokenization/README.md) : ce réseau lisait des pixels, qui
sont déjà des nombres. Pour entraîner sur du texte, il faut d'abord le
transformer en identifiants entiers, et le module 03 construit le tokeniseur qui
s'en charge.

## Liens

- Documentation de `datasets` de Hugging Face : <https://huggingface.co/docs/datasets>
- Cours LLM de Hugging Face, chapitre Datasets :
  <https://huggingface.co/learn/llm-course/chapter5>
- Encadré performance Zig : [`zig/PERFORMANCE.md`](./zig/PERFORMANCE.md)
