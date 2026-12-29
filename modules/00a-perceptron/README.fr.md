<!-- i18n: source=README.md sha256=8745b55e54a9 -->
# Module 00a — Le perceptron et les moindres carrés

> Deux vieilles idées qui ne nous ont jamais quittés. L'une demande *de
> quel côté de la droite ?* et apprend en reconnaissant ses erreurs. L'autre
> demande *à quelle distance ?* et apprend en minimisant une distance. Les
> modules suivants minimisent une distance, comme les moindres carrés, en
> empilant en couches beaucoup d'unités proches de l'unité à seuil du
> perceptron.

Ce module ouvre le **Parcours 0 · Origines**. Il est petit exprès : 200 points,
trois poids, des calculs que tu peux faire sur papier. S'il mérite ton
temps, c'est que ses deux algorithmes ont une chose que l'apprentissage profond moderne n'a presque jamais : une **preuve**. Tu vas
entraîner un perceptron, compter ses erreurs, calculer la borne qui dit qu'il ne
peut pas en faire plus, et voir les deux nombres sur la même image. Puis tu te
heurteras au XOR, la limite qui, comme on ne savait pas encore entraîner des
couches cachées, a contribué à bloquer le domaine jusqu'à la rétropropagation en 1986, et
tu la franchiras avec neuf paramètres.

**🕹 Interactif :** [Le perceptron, une erreur à la fois](../../explorables/00a-perceptron.html) —
fais glisser la marge, regarde la droite basculer, rejoue l'exécution réelle de ce
module, et active XOR pour voir la convergence se changer en cycle.

**✅ Quiz :** [10 questions](../../quizzes/00a.html) — teste-toi une fois que les deux voies tournent.

## Objectifs

À la fin, tu sauras :

- expliquer une unité de **McCulloch–Pitts** et câbler des portes logiques à la main ;
- écrire la **règle de Rosenblatt**, `w ← w + y·x`, et dire pourquoi elle s'arrête ;
- calculer le **rayon R** et la **marge γ** d'un jeu de données, évaluer la borne
  d'erreurs de Novikoff `(R/γ)²`, puis mesurer à quel point elle est large ;
- résoudre les **moindres carrés** de deux façons, par les équations normales et
  par la descente de gradient, et prédire le taux d'apprentissage à partir duquel
  la seconde explose ;
- lire les moindres carrés comme une **projection** : le résidu est
  perpendiculaire à l'espace des colonnes, et toute la démonstration est là ;
- dire exactement pourquoi le perceptron **ne peut pas** apprendre XOR, et y
  remédier avec une couche cachée ;
- montrer n'importe quelle ligne du perceptron Zig et nommer son équivalent Python.

## Ce que tu verras

Ici, chaque notion produit une figure. Ce module en fournit sept.

**De la logique sans apprentissage.** Une unité de McCulloch–Pitts s'active quand
`w·x ≥ θ`. Choisis `w` et `θ` à la main et tu obtiens une porte logique ; le
demi-plan coloré est l'ensemble des entrées qui l'activent. Pas de données, pas
d'entraînement : toute l'intelligence est dans ton choix de nombres.

![Quatre portes de McCulloch-Pitts et leurs droites de seuil](figures/mcculloch_pitts.png)

**Le perceptron trouve une droite qu'on ne lui a jamais donnée.** Même
architecture, mais les poids viennent maintenant des données : chaque point mal
classé est ajouté à `w` (ou en est soustrait), et la droite pivote. Douze mises à
jour sur 200 points, puis il ne fait plus jamais d'erreur.

![La droite de décision du perceptron après 0, 1, 2, 4, 8 et 12 erreurs](figures/perceptron_evolution.png)

**La garantie, dessinée à l'échelle.** L'escalier bleu-vert est ce qui s'est
vraiment passé ; la ligne rouge est le maximum que permet le théorème de
Novikoff. L'exécution a utilisé **8.6%** de la borne.

![Erreurs cumulées face à la borne de Novikoff](figures/mistakes_vs_bound.png)

**Devine d'abord.** Divise par deux la marge, l'écart entre la droite et le point le
plus proche : la borne de Novikoff est multipliée par quatre. Et les erreurs vraiment
commises : multipliées par quatre aussi, à peu près doublées, ou inchangées ? Choisis
une réponse.

**Comment la borne se comporte quand tu resserres la marge.** Neuf réglages de
marge × cinq graines, avec un entraînement repris de zéro à chaque fois. La borne
croît comme `1/γ²` : la pente log-log ajustée est de −2.11. Les erreurs vraiment
commises croissent à peu près comme `1/γ`, pente −1.00. C'est un ajustement
grossier : pour un des réglages, les cinq graines diffèrent d'un facteur allant
jusqu'à 8× (de 6 à 47 erreurs à la marge 0.07). Un théorème sur le pire cas parle
du pire cas ; il ne prédit pas ce que feront tes données.

![Erreurs observées et borne en fonction de la marge](figures/margin_sweep.png)

**Les moindres carrés sont un angle droit.** Avec trois points de données, `y` est
un vecteur de ℝ³ et l'ajustement `ŷ = Xw*` est le point le plus proche dans le plan
engendré par les colonnes de `X`. Le résidu est ce qui reste, et il est
perpendiculaire à ce plan : ce *sont* les équations normales, écrites autrement.

![La géométrie de projection des moindres carrés](figures/lstsq_projection.png)

**La même réponse, atteinte pas à pas au lieu d'être calculée d'un coup.** À gauche : la
descente de gradient avance lentement dans la cuvette de la perte, vers le point
que les équations normales désignent en une seule étape. À droite : l'excès de
perte en échelle logarithmique, une courbe par taux d'apprentissage. Au-dessus de
`2/λ_max = 0.344`, le même code, à l'identique, diverge.

![La descente de gradient sur les lignes de niveau de la perte des moindres carrés](figures/lstsq_gd_contour.png)

**Le mur.** Quatre points, et aucune droite au monde n'en classe plus de trois
correctement. Le perceptron réagit en tournant en rond sans fin : ses poids
reviennent exactement à leur point de départ toutes les quatre mises à jour. Une
seule couche cachée de deux unités tanh, neuf paramètres en tout, courbe le plan
et le problème disparaît.

![XOR : aucune droite ne marche, le perceptron tourne en rond, un tout petit MLP le résout](figures/xor_wall.png)

## La théorie en une minute : pourquoi le perceptron s'arrête

Ajoute une constante 1 à la fin de chaque point : le biais devient un poids comme
les autres, `x = [x₁, x₂, 1]`. Suppose qu'un vecteur unitaire `u` (de longueur 1)
sépare les données avec une marge `γ` : la marge est la plus petite distance entre
un point et la frontière `u·x = 0`, donc `yᵢ·(u·xᵢ) ≥ γ` pour chaque point. Pose
`R = max‖xᵢ‖`. Pars de `w = 0` et ne mets à jour qu'en cas d'erreur.

Chaque mise à jour fait deux choses à la fois :

- **elle aligne `w` sur `u`.** À chaque erreur, `u·w` augmente de
  `y·(u·x) ≥ γ`. Après `m` erreurs, `u·w ≥ mγ`.
- **elle allonge à peine `w`.** `‖w + yx‖² = ‖w‖² + 2y(w·x) + ‖x‖² ≤ ‖w‖² + R²`,
  car `y(w·x) ≤ 0` est exactement ce qui en a fait une erreur. Après `m` erreurs,
  `‖w‖ ≤ R√m`.

Or `u·w ≤ ‖w‖` pour un `u` unitaire, donc `mγ ≤ R√m`, donc **`m ≤ (R/γ)²`**. Le
nombre d'erreurs ne peut pas croître sans fin : elles doivent donc s'arrêter.
C'est la preuve de Novikoff (1962) en cinq lignes, et tout ce qu'elle demande,
c'est qu'un séparateur existe.

```mermaid
flowchart LR
    A["a mistake on xᵢ"] --> B["w ← w + yᵢxᵢ"]
    B --> C["u·w grows by ≥ γ<br/>(progress toward the answer)"]
    B --> D["‖w‖² grows by ≤ R²<br/>(bounded, because it was a mistake)"]
    C --> E["mγ ≤ ‖w‖ ≤ R√m"]
    D --> E
    E --> F["m ≤ (R/γ)²<br/>the mistakes must run out"]
```

Deux mises en garde honnêtes, auxquelles ce module te confronte :

1. **γ n'est pas donné.** La plus grande marge qu'un séparateur puisse atteindre est
   la distance entre l'origine et l'enveloppe convexe des points `yᵢ·xᵢ`
   (l'enveloppe est l'ensemble de toutes leurs moyennes pondérées) : un vrai
   problème d'optimisation. `src/perceptron/rosenblatt.py` le résout avec
   Frank–Wolfe en vingt lignes : chaque pas avance vers le sommet de l'enveloppe
   dont la direction, vue du point courant, descend le plus fort. Il donne un *encadrement*, deux nombres qui enserrent le vrai γ\* : la
   marge atteinte par sa droite actuelle, sous γ\*, et la distance à l'enveloppe,
   au-dessus. Pour le jeu de données principal, l'encadrement est large de
   2.5·10⁻⁴.
2. **La borne ne dit rien quand aucun séparateur n'existe.** Alors γ = 0, donc la
   borne `(R/γ)²` est infinie : elle ne dit rien, et c'est précisément le cas de
   XOR.

## Les chiffres de ce module

Tout ce qui suit a été produit par les scripts de `python/scripts/` ; chacun écrit
aussi un fichier JSON à côté du code, pour que la voie Zig, les tests et
l'explorable puissent y comparer leurs résultats.

| grandeur | valeur | où |
|---|---|---|
| jeu de données | 200 points, marge géométrique ≥ 0.35, graine 1958 | `src/perceptron/data.py` |
| poids finaux | `[4.611830, 6.361736, −2.0]` | `run_perceptron.json` |
| erreurs | **12** en 3 époques (11 · 1 · 0) | `run_perceptron.json` |
| exactitude | 100% | — |
| rayon R | 4.169359 | augmenté, `max‖[x,1]‖` |
| marge γ | 0.352921 (borne de l'enveloppe 0.353170) | Frank–Wolfe |
| borne de Novikoff | **139.57** ; l'exécution en a utilisé 8.60% | `(R/γ)²` |
| moindres carrés | ordonnée à l'origine −0.639556, pente +1.714142 | `run_least_squares.json` |
| équations normales et descente de gradient | concordent à `1.8e−15` près (400 pas, taux 0.05) | — |
| orthogonalité `max\|Xᵀr\|` | `1.5e−13` | zéro machine |
| limite de stabilité de la descente de gradient | 0.343976 | `2/λ_max` |
| XOR : meilleure droite possible | **75%** des 4 points | recherche exhaustive |
| XOR : tout petit MLP | 9 paramètres, 4/4 corrects, perte `2.5e−32` | `run_xor.json` |

## Pas-à-pas pratique (voie Python)

Tout se trouve dans `python/`, un projet `uv`. Commence par t'y placer :

```bash
cd modules/00a-perceptron/python
```

Câble à la main le neurone de 1943 et confirme que deux couches de ce neurone font XOR :

```bash
uv run scripts/mcculloch_pitts.py
```

Entraîne le perceptron, compte les erreurs et calcule la borne qu'il ne peut pas
dépasser :

```bash
uv run scripts/train_perceptron.py
```

Resserre la marge de neuf façons et regarde les deux courbes bouger :

```bash
uv run scripts/margin_sweep.py
```

Ajuste la même droite en résolvant puis en descendant, et dessine la projection :

```bash
uv run scripts/least_squares.py
```

Heurte-toi au mur, puis franchis-le :

```bash
uv run scripts/xor_wall.py
```

Vérifie chaque affirmation par rapport à une implémentation indépendante (les
solveurs de numpy, le `Perceptron` de scikit-learn, des gradients par différences
finies) :

```bash
uv run pytest -q
```

La bibliothèque elle-même est petite et mérite d'être lue de haut en bas :

- `python/src/perceptron/mp_neuron.py` — la logique à seuil, sans apprentissage
- `python/src/perceptron/rosenblatt.py` — la règle, la trace des erreurs, R, γ, la borne
- `python/src/perceptron/lstsq.py` — les équations normales, la descente de gradient, la géométrie de la projection
- `python/src/perceptron/mlp.py` — tanh 2→2→1, passes avant et arrière en neuf lignes
- `python/src/perceptron/data.py` — tous les jeux de données du module, avec leur graine

## La voie Zig

Le même perceptron en Zig 0.16 : 157 lignes d'algorithme, plus 112 de programme
principal et de tests, entraîné sur les *mêmes* 200 points, à l'identique. Comme
l'algorithme n'a ni taux d'apprentissage ni mélange des données et part de
`w = 0`, les deux voies ne devraient pas être seulement proches : elles devraient
concorder bit pour bit. C'est le cas : `max |Δw| = 0.000e0`, les mêmes 12 erreurs, les
mêmes 3 époques.

`python/scripts/gen_zig_data.py` écrit `zig/data.zig`, qui contient à la fois les
points et les réponses de la voie Python, pour que `main.zig` puisse vérifier la
parité à l'exécution.

```bash
uv run scripts/gen_zig_data.py    # optional — a copy is committed
cd ../zig && zig run main.zig
```

Ou avec le script de build, qui a aussi une étape de test :

```bash
zig build run
zig build test
```

Trois choses que Zig rend explicites et que Python cache :

- **le point augmenté est une valeur, pas une vue.** `augment` renvoie un `[3]f64`
  par valeur ; il n'y a ni tableau à allouer, ni ligne partagée par référence.
- **l'historique des instantanés est la seule allocation du programme.** Il suit la
  forme de `ArrayList` en 0.16 : `.empty` pour le créer, et chaque méthode qui
  l'agrandit prend l'allocateur en premier argument ; la liste ne garde donc
  elle-même aucun allocateur.
- **le solveur de marge n'alloue rien du tout.** Le point courant de Frank–Wolfe,
  ce sont trois flottants sur la pile ; l'« enveloppe convexe » n'existe jamais
  comme structure de données.

Fichiers :

- `zig/perceptron.zig` — la règle, le rayon, la marge par Frank–Wolfe, la borne
- `zig/main.zig` — l'entraînement, le rapport, les assertions de parité, trois tests
- `zig/data.zig` — généré : les points et les réponses de Python
- `zig/build.zig` — les étapes `run` et `test`

La sortie chronomètre aussi les deux phases avec `std.Io.Timestamp`. Dans un build
de débogage, l'entraînement sur 200 points pendant 3 époques finit en bien moins
d'une milliseconde, alors que le calcul de la marge, en 20 000 itérations, prend
des dizaines de millisecondes : deux ordres de grandeur de plus. Prouver la
garantie coûte bien plus cher que la mériter.

## Exercices

Les squelettes sont dans `exercises/` (cherche `# TODO(you):`), les réponses
vérifiées dans `solutions/`. Lance-les depuis le dossier `python/`, par exemple
`uv run ../exercises/ex1_pocket.py`.

1. **`ex1_pocket.py`** — inverse 6% des étiquettes et la garantie disparaît : le
   perceptron fait 1959 mises à jour en 60 époques et ne se stabilise jamais. Écris
   l'**algorithme pocket** (« de la poche » : garder les meilleurs poids vus
   jusque-là) et retrouve 94.0% d'exactitude, le mieux qu'une droite puisse
   atteindre sur ces étiquettes (le script le vérifie par recherche exhaustive :
   tous les ordres des points le long d'une direction, et toutes les coupures).
2. **`ex2_ridge.py`** — ajoute une caractéristique (feature) presque en double
   (κ(XᵀX) ≈ 9.3·10⁶) et regarde les équations normales produire des coefficients de
   `+21.5` et `−19.9` qui s'annulent. Écris la régression **ridge**,
   `(XᵀX + λI)w = Xᵀy`, et regarde-les retomber à environ `+0.83` chacun, tandis que
   la MSE (erreur quadratique moyenne) d'entraînement passe de `0.31956` à
   `0.32029` : un changement à la quatrième décimale pour une norme `‖w‖` divisée
   par vingt (de 29.3 à 1.41, ordonnée à l'origine comprise).
3. **`ex3_margin_bound.py`** — écris toi-même `radius` et le `max_margin` de
   Frank–Wolfe, puis vérifie que la borne tient sur huit jeux de données et
   indique quelle fraction de la garantie chaque exécution a utilisée (elle va de
   0.8% à 14.5%).

## Bilan : tu sais maintenant…

- [ ] câbler une porte de McCulloch–Pitts en choisissant des poids et un seuil ;
- [ ] écrire de mémoire la règle de mise à jour du perceptron et expliquer pourquoi
      le biais n'est qu'une caractéristique qui vaut toujours 1 ;
- [ ] esquisser la preuve de Novikoff : une quantité croît au moins linéairement,
      l'autre au plus comme une racine carrée ;
- [ ] calculer R et γ pour un jeu de données et évaluer `(R/γ)²` ;
- [ ] dire pourquoi la borne valait 139.57 alors que l'exécution a fait 12 erreurs,
      sans déclarer faux aucun des deux nombres ;
- [ ] établir les équations normales à partir de « le résidu est orthogonal à
      l'espace des colonnes » ;
- [ ] prédire le taux d'apprentissage à partir duquel la descente de gradient
      diverge sur une quadratique ;
- [ ] expliquer l'obstacle du XOR en une phrase et nommer le remède.

## Où cela revient plus tard

L'unité à seuil du perceptron est le **neurone** du réseau que tu as entraîné au
[module 02](../02-neural-networks/README.md) : le même `w·x + b`, où la marche
abrupte est remplacée par une fonction différentiable pour que les gradients puissent
circuler. Le remède au XOR vu ici, une couche cachée de deux unités tanh, est
littéralement le réseau du module 02 en moins large. Les moindres carrés
apportent l'autre moitié : une **perte différentiable**, du genre dont le
[module 01](../01-autograd/README.md) calcule le gradient automatiquement, et dont
l'explorable du module 01 te laisse descendre la pente en y faisant rouler une
bille. Le module 01, lui, s'entraîne sur la perte charnière (hinge),
`max(0, 1 − y·score)`. Sur une quadratique, la limite de stabilité `2/λ_max` que tu
as mesurée ici est un mur infranchissable, et c'est une des raisons pour lesquelles
le taux d'apprentissage demande du soin, au module 02 et dans chaque fine-tuning
(affinage) du [module 06](../06-fine-tuning/README.md). Les réseaux de neurones ne
sont pas des quadratiques : leur courbure change pendant l'entraînement, et la
descente de gradient sur le jeu d'entraînement entier à chaque pas se stabilise là
où la courbure la plus forte se trouve juste à `2/lr`, l'« edge of stability » (le
bord de la stabilité ; Cohen et al., 2021), au lieu d'exploser. Cohen et al. (2025)
modélisent la trajectoire moyenne de ces exécutions. Le
[module 14](../14-how-training-finds-a-solution/README.md) reprend ce sujet. Et la
marge, la quantité qui a fait marcher toute la garantie, revient comme l'objet à
maximiser dans le [module 00c](../00c-kernels-hopfield/README.md), où les machines à
vecteurs de support cessent de se contenter de n'importe quel séparateur.

## Suite

Continue le parcours 0 avec le [module 00b](../00b-bayes-knn-pca/README.md) :
probabilités, voisins, vecteurs propres et clusters. Ou reviens au fil principal, au
[module 04](../04-attention-transformer/README.md).

## Sources

- F. Rosenblatt, *The Perceptron: A Probabilistic Model for Information Storage
  and Organization in the Brain* (1958), Psychological Review 65(6) —
  <https://doi.org/10.1037/h0042519>
- W. McCulloch et W. Pitts, *A Logical Calculus of the Ideas Immanent in
  Nervous Activity* (1943), Bulletin of Mathematical Biophysics 5 —
  <https://doi.org/10.1007/BF02478259>
- A. Novikoff, *On Convergence Proofs for Perceptrons* (1962) — la borne d'erreurs
  que ce module mesure.
- M. Minsky et S. Papert, *Perceptrons* (1969) — l'obstacle du XOR, énoncé dans
  toute sa généralité.
- S. Gallant, *Perceptron-Based Learning Algorithms* (1990), IEEE Transactions on
  Neural Networks 1(2) — l'algorithme pocket de l'exercice 1.
- M. Frank et P. Wolfe, *An Algorithm for Quadratic Programming* (1956) — la
  méthode utilisée ici pour calculer γ honnêtement.
- J. Cohen, S. Kaur, Y. Li, J. Z. Kolter et A. Talwalkar, *Gradient Descent on
  Neural Networks Typically Occurs at the Edge of Stability* (ICLR 2021),
  arXiv:2103.00065 — <https://arxiv.org/abs/2103.00065>
- J. Cohen, A. Damian, A. Talwalkar, J. Z. Kolter et J. D. Lee, *Understanding
  Optimization in Deep Learning with Central Flows* (ICLR 2025),
  arXiv:2410.24206 — <https://arxiv.org/abs/2410.24206>
- Lecture recommandée : Anil Ananthaswamy, *Why Machines Learn: The Elegant Math
  Behind Modern AI* (Dutton, 2024) — les chapitres sur le perceptron et sa règle
  d'apprentissage, et sur les moindres carrés et les équations normales, racontent,
  sous forme de récit, l'histoire qui se trouve derrière ce module.
