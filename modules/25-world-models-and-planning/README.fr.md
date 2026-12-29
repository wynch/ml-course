<!-- i18n: source=README.md sha256=8a24f375a4b9 -->
# Module 25 : Modèles du monde et planification

Les apprenants du module 24 trouvaient les bonnes actions en les essayant dans le
monde. Ce module donne à l'agent un **modèle du monde** : quelque chose qui prédit ce
qu'une action va faire, pour que l'agent puisse essayer des actions dans sa tête avant
d'en exécuter une. Il construit un petit monde, le modélise de deux façons, et planifie
dans chacune. Il a quatre sections, chacune avec une figure et les chiffres à côté :

1. **Un monde en grille de 8 × 8** : des murs, un but, quatre actions, écrit ici en environ 40 lignes.
2. **Deux modèles de ce monde** : un modèle one-hot qui prédit la prochaine case de l'agent ; un JEPA qui prédit le prochain latent (l'objectif du module 16).
3. **Planifier par tirs aléatoires (random shooting)** dans chaque modèle, face à des actions aléatoires, à un agent qui suit le plus court chemin et à un JEPA à poids aléatoires.
4. **L'argument JEPA pour les modèles du monde**, et ce que cette grille peut montrer ou non.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

C'est le deuxième module du parcours 9, **Agir et planifier**. Il vient après le
[module 24](../24-reinforcement-learning/README.md), et utilise l'objectif JEPA et les
jauges d'effondrement du [module 16](../16-self-supervised-and-jepa/README.md).
Ensuite, le [module 26](../26-rl-with-a-checker/README.md) applique le gradient de
politique du module 24 à un modèle de langage ; puis le
[module 31](../31-world-model-from-pixels/README.md) revient sur l'échec de ce
module-ci.

**🕹 Interactif :** [Modèles du monde et planification](../../explorables/25-world-models-and-planning.html) :
dessine des murs, pose l'agent et le but, et regarde les deux planificateurs choisir
leurs déplacements, avec le chemin que chacun imagine.

**✅ Quiz :** [10 questions](../../quizzes/25.html) : teste-toi une fois les trois scripts lancés.

## Objectifs

À la fin, tu sauras :

- écrire un monde en grille, ses règles et un parcours en largeur (breadth-first search, BFS) qui donne ses distances ;
- entraîner un modèle qui prédit le prochain état, et un autre qui prédit le prochain latent ;
- planifier par tirs aléatoires : imaginer beaucoup de séquences d'actions, les noter, agir, replanifier ;
- lire le résultat d'un planificateur face à un plancher, à un plafond et à un témoin à poids aléatoires ;
- dire pourquoi une perte JEPA basse ne veut pas dire que le latent est utile, et comment le vérifier ;
- dire ce qu'affirme l'argument JEPA pour les modèles du monde, et ce qu'un jouet peut en tester.

## Mise en place

```bash
cd modules/25-world-models-and-planning/python
```

```bash
uv sync
```

Rien à télécharger : le monde, les données et les deux modèles sont fabriqués ici.

**Le garde-fou du portable.** Chaque script importe `src/common.py` avant torch. Ce
fichier fixe `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, comme dans tous les modules, même si rien ici
n'utilise le GPU : les modèles sont petits, et le CPU est rapide et reproductible pour
eux. `common.py` fixe aussi torch à 4 threads. Chaque script note sa durée et son pic
de mémoire dans son fichier de résultats :

| Script | Minutes | Pic RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/world.py` | 0.03 | 0.58 Go | 0 (CPU) |
| `src/train.py` | 0.13 | 0.73 Go | 0 (CPU) |
| `src/plan.py` | 0.07 | 0.22 Go | 0 (CPU) |

Mesuré sur un Apple M5 avec 16 Go, Python 3.12, torch 2.14.1. Comme aucun modèle ne
tourne sur MPS, il n'y a pas de vérification MPS contre CPU. Relancé dans un autre
environnement (Python 3.14, torch 2.14.0), le même code a donné les mêmes taux de
réussite dans la section 3, jusqu'au dernier chiffre.

## 1 · Un monde en grille de 8 × 8

[`src/grid.py`](python/src/grid.py) contient le monde entier. Les cinq premières
fonctions font environ 40 lignes :

```python
def make_arena(rng):           # each cell a wall with chance 0.2; agent and goal on two free cells
def step(walls, pos, action):  # up, down, left, right; into a wall or off the grid: stay put
def bfs(walls, goal):          # steps from every cell to the goal, by breadth-first search; -1 if cut off
def observe(walls, agent, goal):  # three 8 × 8 one-hot planes (walls, agent, goal): 192 numbers
def bfs_action(walls, pos, dist): # a move that lowers the BFS distance by one
```

L'agent voit toute la grille. Le but ne termine un épisode que lorsque l'agent se
trouve dessus.

![Trois arènes de test avec la distance BFS de chaque case au but ; la distribution sur 10 000 arènes](figures/world.png)

[`src/world.py`](python/src/world.py) tire 10 000 arènes pour montrer ce que fabrique
le générateur :

| | Valeur |
|---|---|
| Part de murs | 20.0% |
| Cases libres par arène, moyenne | 51.2 |
| But accessible depuis le départ | 95.4% |
| Distance BFS quand le but est accessible : moyenne, max | 5.87, 21 |
| Arènes dont la distance va de 5 à 20 | 60.1% |

**Les arènes de test.** La planification est notée sur 300 arènes qui ont leur propre
graine, gardées seulement si la distance BFS du départ au but est de 5 à 20 pas : assez
loin pour que des déplacements aléatoires tombent rarement dessus, assez près pour que
20 pas suffisent toujours. Il a fallu 494 tirages pour en obtenir 300. Leur distance
moyenne est de 7.75 (médiane 7, max 17).

**Les données d'entraînement.** 4 000 autres arènes, 25 actions aléatoires uniformes
dans chacune : 100 000 transitions. 30.1% de ces déplacements butent sur un mur ou sur
le bord et laissent l'agent où il était. L'agent se trouve sur le but dans 1.65% d'entre
elles.

## 2 · Deux modèles de ce monde

Les deux modèles voient l'observation et l'action. Les deux s'entraînent pendant 6 000
pas d'Adam de 256 transitions, avec un taux d'apprentissage de 10⁻³, sur le CPU, en
quelques secondes ([`src/models.py`](python/src/models.py), [`src/train.py`](python/src/train.py)).

- **Le modèle one-hot** (49 984 paramètres) : un MLP qui va des 192 nombres, plus une
  action one-hot, à un score pour chacune des 64 cases ; entropie croisée avec la vraie
  prochaine case de l'agent. Les murs et le but ne bougent jamais : la prochaine
  observation prédite est donc l'ancienne, avec l'agent déplacé sur la case au score le
  plus haut. On peut redonner au modèle sa propre sortie pour imaginer plusieurs pas.
- **Le JEPA** (encodeur 28 832 paramètres, prédicteur 8 864) : un encodeur transforme
  les 192 nombres en un latent z de 32 nombres ; un prédicteur transforme (z, action) en
  z + un changement appris. La cible pour le prochain latent vient d'un second encodeur,
  une moyenne glissante lente (EMA) du premier, avec un momentum (inertie) de 0.996 montant à 1.0
  selon une rampe cosinus, sans gradient : l'objectif I-JEPA-lite du module 16, appliqué
  au temps et non à des patchs cachés. La perte est l'erreur quadratique entre latents.
  Rien ne demande au modèle de reconstruire une case.

Un planificateur doit lire une distance au but dans ce qu'un modèle imagine. Pour le
modèle one-hot, c'est direct : il imagine une case. Pour le JEPA, une **sonde** s'en
charge : une régression ridge qui va du latent au décalage vers le but, mesuré depuis l'agent
(ligne du but − ligne de l'agent, colonne du but − colonne de l'agent), ajustée sur
20 000 observations d'entraînement. La sonde lit les latents de l'encodeur cible,
l'espace dans lequel écrit le prédicteur.

Tous les chiffres ci-dessous portent sur des données mises de côté : 500 nouvelles
arènes, 12 500 transitions.

![Perte d'entraînement ; case imaginée contre vraie case sur 8 pas ; ce que lit une sonde linéaire](figures/models.png)

**Le modèle one-hot** choisit la bonne prochaine case 93.8% du temps. Quand l'agent a
vraiment bougé, il a raison 97.9% du temps : la plupart de ses erreurs sont donc des
déplacements qu'un mur bloque. Quand on lui redonne ses propres sorties pendant 8 actions
aléatoires, à partir de 2 000 nouveaux états, il imagine la bonne case 92.5% du temps
après un pas et 73.9% après huit. Répondre « l'agent n'a pas bougé » obtient 31.2% et
12.8%.

**Le JEPA** atteint une perte de 3 × 10⁻⁶ sur les données mises de côté ; sa perte
d'entraînement était déjà de 1.2 × 10⁻⁴ au pas 200 d'Adam. Pourtant, sa case imaginée
correspond à la vraie 1.4% du temps après un pas et 1.5% après huit, soit environ 1 sur
64 : le niveau du hasard. La sonde dit pourquoi :

| R² de la sonde ridge, données mises de côté | case de l'agent | case du but | décalage vers le but | nombre de murs |
|---|---|---|---|---|
| latent du JEPA, entraîné | −0.015 | −0.002 | −0.006 | 0.494 |
| latent du JEPA, poids aléatoires | 0.009 | 0.003 | 0.009 | 0.425 |
| observation brute (192 nombres) | 1.000 | 1.000 | 1.000 | 1.000 |

Le latent entraîné ne contient aucune trace linéaire de l'endroit où se trouvent l'agent
ou le but. Il contient une partie des murs, à peu près autant qu'un encodeur aléatoire.
Un pas réel déplace le latent entraîné de 0.0066 en moyenne, alors que les latents
de deux arènes différentes sont à 0.454 l'un de l'autre ; pour l'encodeur à poids
aléatoires, les chiffres sont 0.131 et 0.390. Lecture : l'encodeur a appris à décrire
l'arène et à laisser tomber l'agent, la seule chose qu'une action change. Le prochain
latent est alors égal au latent courant, et le travail du prédicteur devient trivial. La
perte est proche de zéro parce que le latent ne dit rien de ce qui bouge.

**Les jauges d'effondrement ne le voient pas.** Les deux jauges du module 16, sur 2 048
latents mis de côté : écart type normalisé 0.566, rang effectif 16.5 sur 32 ; pour
l'encodeur à poids aléatoires, 0.569 et 21.2. Aucune ne signale de problème : les latents
sont bien dispersés, mais selon ce qui ne bouge pas. Les jauges du module 16 repèrent un
latent qui se réduit à un point ou à une droite ; ici, c'est un troisième échec : un
latent bien dispersé, mais sur les mauvaises choses. Seule une sonde pour la bonne
étiquette le montre.

**Ce que cela montre, et ce que cela ne montre pas.** Une graine, une taille, un réglage,
sur une entrée one-hot où l'agent est 1 nombre sur 192. Cela montre que l'objectif JEPA,
avec une cible EMA et rien d'autre, *peut* aboutir à un latent qui ignore l'agent. Cela ne
montre pas que tout JEPA le fait : un latent plus grand, un terme de variance et de
covariance ou le SIGReg du module 16, une entrée centrée sur l'agent, des cibles plus
lointaines, ou un prédicteur qui ne part pas de « aucun changement » pourraient changer
l'issue ; rien de tout cela n'a été essayé ici. (Ce prédicteur sort z plus un changement
appris : « rien ne bouge » est donc sa réponse facile par défaut.) Par contraste, la
section 4 du [module 13](../13-inside-vision-and-jepa/README.md) sondait un JEPA entraîné
sur un monde fait de cases, plus grand, à travers une fenêtre centrée sur l'agent, où
chaque pas change presque toute l'entrée ; son latent contenait la position de l'agent
(R² 0.983), même si des encodeurs aléatoires s'en approchaient (0.944 à 0.960). C'est un
autre monde, un autre modèle et un autre entraînement : un indice, donc, pas un test.

## 3 · Planifier par tirs aléatoires

[`src/plan.py`](python/src/plan.py) planifie de la même façon dans les deux modèles, et
replanifie à chaque pas :

1. tirer 64 séquences de 8 actions aléatoires ;
2. imaginer chaque séquence dans le modèle, à partir de l'observation courante ;
3. noter chacune par la somme, sur ses 8 pas imaginés, de la distance au but : la
   distance de Manhattan de la case imaginée pour le modèle one-hot, la longueur du
   décalage lu par la sonde pour le JEPA ;
4. exécuter dans le vrai monde la première action de la séquence au score le plus bas, et recommencer.

Ce sont des **tirs aléatoires** (random shooting) avec commande prédictive (MPC) :
le plan est jeté après un pas. Aucun entraînement n'est nécessaire en dehors de celui du
modèle. Le score ignore les murs exprès : c'est donc au modèle de les gérer.

En plus des deux planificateurs, quatre agents servent de repères :

- **BFS** suit un plus court chemin : le plafond.
- **Actions aléatoires** : le plancher.
- **JEPA, poids aléatoires** : le même JEPA à ses poids initiaux, avec sa propre sonde et
  le même planificateur. S'il atteignait souvent le but, c'est la sonde ou le
  planificateur qui ferait le travail, pas le modèle appris.
- **Le vrai monde comme modèle** : des tirs aléatoires avec un modèle parfait. Ce que ce
  score et cette recherche peuvent faire de mieux.

Chacun dispose de 20 pas réels par arène. L'arène i fixe de la même façon la graine
des nombres aléatoires de tous les agents.

![Réussite de chaque agent sur 300 arènes de test ; une arène, le chemin réel et le premier plan imaginé par chaque planificateur](figures/plan.png)

| Agent | But atteint | sur 300 | Nombre moyen de pas quand il est atteint | BFS 5–6 (109) | 7–8 (91) | 9–10 (64) | 11–20 (36) |
|---|---|---|---|---|---|---|---|
| BFS (plafond) | 100% | 300 | 7.75 | 100% | 100% | 100% | 100% |
| vrai monde comme modèle | 89.0% | 267 | 8.73 | 95% | 96% | 83% | 64% |
| **modèle one-hot** | **75.7%** | **227** | 8.94 | 88% | 84% | 56% | 53% |
| **latent du JEPA** | **3.7%** | **11** | 13.64 | 6% | 3% | 2% | 0% |
| JEPA, poids aléatoires | 5.7% | 17 | 10.47 | 6% | 9% | 3% | 0% |
| actions aléatoires (plancher) | 3.7% | 11 | 14.00 | 10% | 0% | 0% | 0% |

Ce que montrent les exécutions :

- **Le planificateur one-hot atteint 75.7% des buts**, 13.3 points sous le même
  planificateur avec un modèle parfait (89.0%). En gros, donc, sur les 24.3 points qui lui
  manquent face à BFS, 11.0 reviennent au planificateur et à son score aveugle aux murs,
  et 13.3 aux erreurs du modèle. Avec l'un ou l'autre modèle, le planificateur perd le plus sur les buts lointains.
- **Le planificateur JEPA ne fait pas mieux que des actions aléatoires** (11 arènes
  chacun). La sonde de la section 2 l'explique : le latent ne contient aucun décalage à
  lire, donc le planificateur classe ses 64 séquences selon du bruit.
- **Le JEPA à poids aléatoires tombe lui aussi au niveau du hasard** (5.7%) : la sonde et
  le planificateur n'apportent donc rien à eux seuls. Le témoin se comporte comme il doit.

**Écrit avant la première exécution**, avec ces réglages : BFS 100%, one-hot au moins
60%, JEPA de 20% à 50%, actions aléatoires de 5% à 15%, JEPA à poids aléatoires à moins de
5 points des actions aléatoires. Pour BFS, one-hot et le témoin, la prévision est tenue.
Pour le JEPA, elle est manquée, loin sous l'intervalle ; pour les actions aléatoires
aussi, à 3.7% : la distance minimale de 5 pas rend les réussites dues au hasard plus
rares que prévu. Rien n'a été changé après l'exécution.

## 4 · L'argument JEPA, et ce que cette grille peut montrer

**L'argument.** L'article de position de Yann LeCun, [A Path Towards Autonomous
Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022), propose qu'un
agent planifie avec un modèle du monde qui prédit dans un espace latent appris, pas dans
les pixels. Ce modèle, c'est un JEPA. L'affirmation : un latent peut laisser tomber les
détails que personne ne peut prédire et garder ce qui compte pour agir, si bien que la
prédiction devient plus facile et la planification moins coûteuse. Planifier, c'est alors
chercher les actions dont le résultat imaginé a le meilleur score, ce que fait la
section 3.

**Ce que la grille montre.** Elle teste une étape de l'argument, à l'échelle d'un jouet :
un JEPA entraîné sur sa propre perte de prédiction garde-t-il ce dont un planificateur a
besoin ? Ici, non. Le latent a laissé tomber l'agent, la seule chose qui compte pour
atteindre le but, et la perte l'en a récompensé. « Laisser tomber ce qui est difficile à
prédire » est devenu « laisser tomber ce qui change ». Le modèle one-hot, qui doit nommer
la prochaine case, ne pouvait pas prendre cette échappatoire.

**Ce que la grille ne peut pas montrer.** Tout ce qui touche à l'échelle. Un modèle
one-hot gagne ici parce que l'état tient en 64 cases ; pour des images de caméra, il
n'existe pas de liste de cases à prédire, et c'est ce cas-là que vise l'argument. Rien ici
ne dit qu'un modèle en pixels ou one-hot gagnerait sur de la vidéo. La grille n'a rien
d'imprévisible à laisser tomber : le principal gain promis par le JEPA n'entre donc jamais
en jeu. Et une graine d'un seul petit réglage est une démonstration, pas une loi. Du côté
des pixels, les [Navigation World Models](https://arxiv.org/abs/2412.03572) (Bar et al.,
2024) prédisent la prochaine image de la caméra avec un modèle de diffusion d'un milliard
de paramètres et planifient en imaginant des trajets.

**Comment les systèmes plus grands gardent un latent utile.** Chaque système publié qui
planifie dans un latent appris ajoute quelque chose qui empêche l'encodeur de laisser
tomber ce qui compte :

| Système | Ce sur quoi le modèle latent est entraîné | Comment il planifie |
|---|---|---|
| [World Models](https://arxiv.org/abs/1803.10122) (Ha et Schmidhuber, 2018) | un VAE qui reconstruit les images, puis un modèle récurrent de ses latents | un petit contrôleur, entraîné dans le vrai jeu ou à l'intérieur du modèle |
| [PlaNet](https://arxiv.org/abs/1811.04551) (Hafner et al., 2019) | la reconstruction des images, plus la récompense | CEM, une version affinée des tirs aléatoires |
| [MuZero](https://arxiv.org/abs/1911.08265) (Schrittwieser et al., 2020) | la prédiction de la récompense, de la valeur et de la politique ; pas d'images | recherche arborescente |
| [TD-MPC2](https://arxiv.org/abs/2310.16828) (Hansen et al., 2024) | la prédiction du latent, plus la récompense et la valeur | MPPI, un autre planificateur par échantillonnage |
| [DreamerV3](https://arxiv.org/abs/2301.04104) (Hafner et al., 2023 ; Nature 2025) | la reconstruction des images, plus la récompense et la continuation | un acteur-critique entraîné à l'intérieur du modèle |
| [PLDM](https://arxiv.org/abs/2502.14819) (Sobal et al., 2025) | la prédiction du latent, plus des termes de variance, de covariance, de régularité temporelle et de dynamique inverse | MPPI vers un but |
| [DINO-WM](https://arxiv.org/abs/2411.04983) (Zhou et al., 2024) | un encodeur DINOv2 pré-entraîné et gelé ; seul le prédicteur s'entraîne | CEM vers une image but |
| [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) (Assran et al., 2025) | un encodeur vidéo V-JEPA 2 gelé ; un prédicteur conditionné par l'action, entraîné sur des vidéos de robots | CEM vers une image but |

Les deux derniers sont l'argument JEPA mis en pratique, et tous deux gèlent un encodeur
d'abord entraîné sur une autre tâche : la perte de planification ne peut donc pas le
rétrécir. La section 2 illustre en petit pourquoi un encodeur gelé, ou ancré d'une autre
manière, aide ; elle ne mesure pas à quel point. Le terme de dynamique inverse de PLDM,
qui demande au latent de dire quelle action a été prise, est une réponse directe à l'échec
de la section 2. Le [module 31](../31-world-model-from-pixels/README.md) essaie ce terme
sur cette grille.

## Lancer

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec `--figures`,
redessine sa figure. `train.py` enregistre les deux modèles dans `artifacts/models.pt`
(0.7 Mo), que `plan.py` charge.

```bash
uv run python src/world.py --figures
```

```bash
uv run python src/train.py --figures
```

```bash
uv run python src/plan.py --figures
```

Redessine toutes les figures à partir des JSON versionnés, sans charger de modèle :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable (résultats et poids) à partir des JSON et de
`artifacts/models.pt` :

```bash
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chaque exercice te
demande de prédire avant de lancer, et tourne en quelques secondes sur le CPU.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_grid.py`** : écris `step` et le parcours en largeur ; compte les
  arènes dont le but est inaccessible. Le test compare les deux fonctions à `src/grid.py`
  sur 200 arènes.
- **(b) `exercise_b_shooting.py`** : écris, pour les tirs aléatoires, le calcul du score
  et le choix, avec le vrai monde comme modèle ; lance-les sur 100 arènes de test. Le test compare tes
  choix à `src/plan.py`.
- **(c) `exercise_c_jepa.py`** : écris la perte JEPA et la mise à jour EMA ; entraîne un
  petit JEPA pendant 1 500 pas et sonde son latent pour l'agent et le but. Le test compare
  les deux fonctions à `src/models.py`.

## Tests

```bash
uv run pytest
```

Seize tests, quelques secondes, aucun entraînement. Ils comparent nos solutions aux
scripts, vérifient les règles du monde, comparent les résultats versionnés au budget du
portable et entre eux, et l'explorable aux résultats.

## Pour aller plus loin

- Remplace les tirs aléatoires par CEM : garde les 8 meilleures séquences sur 64, réajuste
  sur elles une distribution d'actions, échantillonne de nouveau. Le planificateur one-hot
  comble-t-il l'écart avec le modèle parfait ? MPPI, qu'utilisent TD-MPC2 et PLDM, fait la
  moyenne des séquences avec des poids qui croissent exponentiellement quand leur score s'améliore, au
  lieu de garder les 8 meilleures à égalité.
- Donne au JEPA quelque chose qui force l'agent à entrer dans son latent, par exemple une
  entrée centrée sur l'agent, ou un terme qui prédit l'action à partir de deux latents
  successifs, et sonde de nouveau. Écris d'abord ce que tu prévois.
- Calcule le score avec la distance BFS au lieu de la distance de Manhattan, et regarde quelle part de
  ce qui manque au planificateur one-hot venait du score.

## Bilan : tu sais maintenant…

- écrire un monde en grille et ses distances BFS ;
- entraîner un modèle du prochain état et un JEPA sur les mêmes transitions ;
- planifier par tirs aléatoires et dire ce que fait chaque partie ;
- lire un planificateur face à BFS, à des actions aléatoires, à un modèle parfait et à un témoin à poids aléatoires ;
- dire pourquoi une perte JEPA proche de zéro peut cacher un latent inutile, et quelle vérification le révèle ;
- dire ce qu'affirme l'argument JEPA, et pourquoi une grille jouet n'en teste qu'une étape.

## Suite

[Module 26](../26-rl-with-a-checker/README.md). Le fil des modèles du monde s'interrompt
ici, avec un planificateur JEPA qui ne fait pas mieux que des déplacements aléatoires, et
reprend dans le [module 31](../31-world-model-from-pixels/README.md), qui demande ce qui
corrige cet échec. Le module 26 reprend l'autre fil : le gradient de politique du
module 24 sur un modèle de langage, avec pour récompense un programme qui vérifie chaque
réponse.

## Liens

- LeCun, [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022)
- Ha et Schmidhuber, [World Models](https://arxiv.org/abs/1803.10122) (2018)
- Nagabandi et al., [Neural Network Dynamics for Model-Based Deep RL](https://arxiv.org/abs/1708.02596) (2018), la planification par tirs aléatoires avec un modèle appris
- Hafner et al., [PlaNet](https://arxiv.org/abs/1811.04551) (2019)
- Schrittwieser et al., [MuZero](https://arxiv.org/abs/1911.08265) (2020)
- Hansen et al., [TD-MPC2](https://arxiv.org/abs/2310.16828) (2024)
- Hafner et al., [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104) (2023) : DreamerV3
- Sobal et al., [Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models](https://arxiv.org/abs/2502.14819) (2025) : PLDM
- Bar et al., [Navigation World Models](https://arxiv.org/abs/2412.03572) (2024)
- Zhou et al., [DINO-WM](https://arxiv.org/abs/2411.04983) (2024)
- Assran et al., [V-JEPA 2](https://arxiv.org/abs/2506.09985) (2025)
- Grill et al., [BYOL](https://arxiv.org/abs/2006.07733) (2020), la cible EMA et le prédicteur que ce JEPA emprunte
