<!-- i18n: source=README.md sha256=afb1d8da2d61 -->
# Module 01 — Autograd de zéro

> L'idée unique derrière chaque réseau de neurones : construire un graphe de toutes
> petites opérations, puis laisser les gradients le parcourir **à rebours**.
> Comprends ça, et le reste de l'apprentissage profond n'est que de la comptabilité.

Dans ce module, tu construis un **moteur de différentiation automatique
scalaire** : un type `Value` qui enregistre chaque `+`, `*`, `tanh`, `exp`, `pow`,
`relu` que tu lui appliques, puis dérive toute l'expression en un seul appel à
`backward()`. Par-dessus, tu construis un petit MLP (un perceptron multicouche :
des couches de neurones, chacun une somme pondérée passée dans une non-linéarité
comme tanh) et tu l'entraînes à classer le jeu de données two-moons (deux
demi-cercles de points 2D imbriqués l'un dans l'autre), jusqu'à 100% d'exactitude sur ses 100 points
d'entraînement (il n'y a pas de jeu mis de côté ici ; le module 02 en ajoute un).
Puis tu refais tout **en Zig**, pour voir le même algorithme avec toute sa
gestion de la mémoire et de la possession (ownership) rendue explicite.

**Parcours 1 · Fondations** pose la question : *Comment une machine apprend-elle à partir d'exemples, et comment un texte devient-il des nombres dont elle peut apprendre ?*
Ce module construit le gradient par lequel apprend chaque modèle du cours ;
le [module 02](../02-neural-networks/README.md) s'en sert pour entraîner tout un
réseau sur de vraies images, évalué sur des données qu'il n'a jamais vues ;
le [module 03](../03-tokenization/README.md) transforme le texte en identifiants
entiers dont un modèle peut apprendre.

Ce module reconstruit de zéro
[micrograd](https://github.com/karpathy/micrograd) de Karpathy, avec en plus une
seconde voie dans un autre langage et une approche qui passe d'abord par l'image.

**🕹 Interactif :** [Descente de gradient et rétropropagation](../../explorables/01-gradient-descent.html) —
fais rouler une bille sur une surface de perte au taux d'apprentissage que tu
choisis, puis déroule pas à pas la passe avant puis la passe arrière du graphe
de calcul de ce module, dans ton navigateur.

**✅ Quiz :** [10 questions](../../quizzes/01.html) — teste-toi une fois que `backward()` marche.

## Objectifs

À la fin, tu sauras :

- expliquer la différentiation automatique en mode inverse comme un **passage de messages sur un graphe** ;
- écrire la passe arrière de `+`, `*`, `pow`, `exp`, `tanh`, `relu` ;
- faire un **tri topologique** et comprendre pourquoi l'ordre inverse est nécessaire ;
- **vérifier numériquement les gradients** d'un moteur et repérer une dérivée fausse ;
- entraîner jusqu'à convergence un MLP écrit de zéro et lire sa **frontière de décision** ;
- faire correspondre chaque ligne du moteur Python à son équivalent Zig.

## Ce que tu verras

Chaque notion de ce cours produit une figure à regarder. Ce module en fournit quatre.

**Devine d'abord.** Prends un neurone, `o = tanh(x1*w1 + x2*w2 + b)`, avec `x2 = 0` et
`w2 = 1`. Décale un peu `x2` ; remets-le en place ; puis décale `w2`. Lequel des deux
décalages laisse `o` exactement où il était ? Choisis-en un.

**Un graphe de calcul, avec les valeurs de la passe avant (en bleu) et les gradients (en rouge).**
Un neurone tanh, `o = tanh(x1*w1 + x2*w2 + b)`, après `backward()`. Lis-le de
droite à gauche pour voir le gradient remonter de la sortie jusqu'à chaque entrée.

![Graphe de calcul avec valeurs et gradients](figures/computation_graph.png)

Le gradient d'un nœud dit de combien `o` bouge quand tu décales un peu ce nœud. Celui
de `w2` vaut 0 : ce poids n'atteint `o` que multiplié par `x2`, et `x2` vaut 0.

**La perte d'entraînement**, qui baisse à mesure que le MLP apprend make_moons :

![Courbe de la perte d'entraînement](figures/loss_curve.png)

**La frontière de décision** que trace le réseau entraîné, avec les deux lunes
imbriquées nettement séparées :

![Frontière de décision sur make_moons](figures/decision_boundary.png)

**Une vérification des gradients** : les gradients analytiques (venus de
`backward()`) face aux estimations numériques par différences finies. Ils
concordent à ~1e-10 près, et c'est ainsi que tu *sais* que le moteur est juste :

![Vérification des gradients, analytiques contre numériques](figures/grad_check.png)

## La théorie en une minute : la règle de la chaîne comme passage de messages

Une expression est un graphe orienté acyclique. Chaque nœud porte une valeur (la
passe **avant**) et, une fois la passe **arrière** lancée, un gradient
`∂(output)/∂(node)`.

La rétropropagation, c'est une seule règle appliquée partout : un nœud prend le
gradient qui arrive de sa sortie, le multiplie par sa propre **dérivée locale**,
et ajoute le résultat à chacune de ses entrées. Fais-le dans l'ordre topologique
inverse, chaque consommateur avant son producteur, et le gradient de chaque nœud
est complet au moment où il transmet ses messages.

Deux termes. Un **graphe orienté acyclique (DAG)** est un graphe dont les flèches
ne reviennent jamais à leur point de départ. Un **tri topologique** range ses
nœuds de sorte que chaque nœud vienne après tous les nœuds qu'il lit ; parcourir
cette liste à l'envers visite chaque consommateur avant son producteur.

Le graphe ci-dessous est le neurone de la figure, avec les entrées `x1 = 2`, `w1 = −3`,
`x2 = 0`, `w2 = 1`, `b = 6.8814`. On a alors `n = 0.8814`, `o = tanh(n) = 0.7071`, et
la dérivée locale de tanh vaut `1 − o² = 0.5`.

```mermaid
flowchart RL
    O["o = tanh(n)<br/>grad = 1.0"] -->|"× (1 − o²)"| N["n<br/>grad = 0.5"]
    N -->|"× 1"| S["x1·w1 + x2·w2<br/>grad = 0.5"]
    N -->|"× 1"| B["b<br/>grad = 0.5"]
    S -->|"× 1"| P1["x1·w1<br/>grad = 0.5"]
    S -->|"× 1"| P2["x2·w2<br/>grad = 0.5"]
    P1 -->|"× w1"| X1["x1<br/>grad = −1.5"]
    P1 -->|"× x1"| W1["w1<br/>grad = 1.0"]
    P2 -->|"× w2"| X2["x2<br/>grad = 0.5"]
    P2 -->|"× x2"| W2["w2<br/>grad = 0.0"]
```

Chaque flèche veut dire « multiplie le gradient entrant par cette dérivée locale ».
C'est tout l'algorithme. Le déroulé complet, côte à côte en Python **et** en
Zig, se trouve dans [ALGORITHM.md](ALGORITHM.md).

### À quoi sert le gradient

Le réseau que tu entraînes plus bas range des points dans deux classes,
étiquetées −1 et +1, et la perte est la **perte charnière** (hinge, à marge
maximale) : chaque point coûte
`max(0, 1 − y·score)`, donc il ne coûte plus rien dès qu'il est du bon côté avec
une marge de 1. L'exactitude affichée à chaque pas est mesurée sur les points
d'entraînement, avant la mise à jour de ce pas.

Ce que fait un pas d'entraînement : la perte note les prédictions actuelles,
`backward()` donne à chaque poids son gradient, et chaque poids fait un petit pas
vers le bas de la pente, `w ← w − lr · grad`. Le **taux d'apprentissage** `lr` fixe
la taille de ce pas ; dans `train_moons.py`, il diminue au fil de l'entraînement.
(Le [module 00a](../00a-perceptron/README.md), dans le parcours facultatif
Origines, après le module 03, traite plus longuement la descente de gradient.)

## Pas-à-pas pratique (voie Python)

Tout se trouve dans `python/`, un projet `uv`. Commence par t'y placer :

```bash
cd modules/01-autograd/python
```

Dessine le graphe de calcul ci-dessus (valeurs **et** gradients annotés). Si le
binaire `dot` de graphviz est installé, on s'en sert ; sinon le graphe est mis en page
avec matplotlib seul, sans aucun paquet système :

```bash
uv run scripts/computation_graph.py
```

Entraîne le MLP sur make_moons et produis les figures de la courbe de perte et de
la frontière de décision.

```bash
uv run scripts/train_moons.py
```

Convaincs-toi que les gradients sont justes en les comparant à des **différences
finies** : décale une entrée d'un tout petit `ε` dans chaque sens et mesure de
combien la sortie bouge, `(f(x+ε) − f(x−ε)) / 2ε`. Ça ne demande aucun calcul
différentiel, c'est donc une vérification indépendante :

```bash
uv run scripts/grad_check.py
```

Le moteur lui-même est petit et mérite d'être lu de bout en bout :

- `python/src/micrograd/engine.py` — la classe `Value` et `backward()`
- `python/src/micrograd/nn.py` — `Neuron`, `Layer`, `MLP` construits sur `Value`
- `python/src/micrograd/draw.py` — le moteur de rendu du graphe (graphviz ou matplotlib)

## La voie Zig

Le même moteur scalaire, réécrit en Zig 0.16. Là où Python attache une *fermeture*
(closure) à chaque nœud, Zig stocke l'opération dans une énumération `Op` et les
enfants sous forme d'indices de tableau, et la passe arrière tient en un seul
`switch`. Les nœuds vivent dans une seule `ArrayList` adossée à une arène,
réutilisée d'un pas d'entraînement à l'autre. Lis
[ALGORITHM.md](ALGORITHM.md) pour la comparaison ligne à ligne.

Les deux voies puisent dans le même générateur (`make_moons`, bruit 0.1, graine 1337),
mais la voie Zig prend un échantillon et un réseau plus petits : 40 points et un
MLP 2→8→1, contre 100 points et 2→16→16→1 en Python. `python/scripts/gen_zig_data.py`
écrit les 40 points dans `zig/moons_data.zig` sous forme de tableau Zig.

Régénère le jeu de données partagé (facultatif : une copie est déjà versionnée) :

```bash
uv run scripts/gen_zig_data.py
```

Puis entraîne le MLP Zig et affiche son tableau des pertes (à lancer depuis le dossier `zig/`) :

```bash
cd ../zig && zig run main.zig
```

Ou avec le script de build :

```bash
zig build run
```

Tu verras l'exactitude monter de ~43% à ~95% sur l'échantillon de 40 points :

- `zig/engine.zig` — `Engine`, `Node`, les opérations, et `backward()` topologique
- `zig/nn.zig` — le MLP aux paramètres persistants
- `zig/main.zig` — la boucle d'entraînement et le tableau des pertes
- `zig/build.zig` — un build minimal avec une étape `run`

## Exercices

Les squelettes sont dans `exercises/` (cherche `# TODO(you):`), les réponses
complètes dans `solutions/`. Lance-les depuis le dossier `python/`, par exemple
`uv run ../exercises/ex1_exp_pow.py`.

1. **`ex1_exp_pow.py`** — le moteur a les passes avant de `exp` et `pow` mais pas
   de passe arrière. Écris les deux fermetures `_backward` ; une vérification des
   gradients intégrée te dit quand elles sont justes.
2. **`ex2_relu.py`** — écris une opération `relu` (avant + arrière), passe la
   non-linéarité du réseau à ReLU, et réentraîne-le sur make_moons.
3. **`ex3_gradcheck.py`** — une opération de `exercises/buggy_engine.py` a une
   passe arrière fausse. Écris un vérificateur numérique de gradients et laisse-le
   désigner l'opération coupable. (Sans tricher : laisse les maths la trouver.)

## Bilan : tu sais maintenant…

- [ ] dessiner un graphe de calcul et annoter chaque nœud de sa valeur et de son gradient ;
- [ ] écrire `backward()` pour une nouvelle opération en écrivant sa dérivée locale ;
- [ ] expliquer pourquoi la passe arrière parcourt le graphe dans l'**ordre topologique inverse** ;
- [ ] vérifier les gradients d'un moteur et interpréter un écart ;
- [ ] entraîner un MLP en autograd scalaire pour qu'il sépare make_moons, et tracer sa frontière ;
- [ ] lire le moteur Zig et montrer la ligne qui correspond à n'importe quelle ligne Python.

## Suite

Tu viens de construire la mécanique que PyTorch et JAX font passer à l'échelle de
milliards de paramètres. Le [module 02](../02-neural-networks/README.md) passe des
scalaires aux matrices : la même passe arrière, écrite à la main pour des couches
entières, entraînée sur de vraies images avec un jeu mis de côté. Pour une vue plus
large de la suite, le **Hugging Face LLM Course, Chapter 1** est un bon compagnon :
<https://huggingface.co/learn/llm-course/chapter1>.

Référence de ce module : le
[micrograd](https://github.com/karpathy/micrograd) original de Karpathy.
