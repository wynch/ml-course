<!-- i18n: source=README.md sha256=d33f015aaf3c -->
# Module 35 : Évolution avec un LLM comme mutateur

Un petit modèle de langage, qui tourne sur un ordinateur portable, peut-il améliorer un
algorithme de manuel si un programme vérifie chacune de ses propositions ?

La boucle est celle de FunSearch, à l'échelle d'un jouet (Romera-Paredes et al., 2024). Le
problème est le **rangement en boîtes (bin packing) en ligne** : des objets arrivent un par
un, et chacun doit aller, tout de suite et pour de bon, dans une boîte où il reste de la
place. Une heuristique est une courte fonction Python, `priority(item, bins)`, qui donne un
score à chaque boîte ouverte ; l'objet va dans celle qui a le score le plus haut. Un LLM
écrit de nouvelles versions de cette fonction ; un bac à sable exécute chacune sur des
instances fixes et compte les boîtes. Seul ce compte décide de ce qui survit. Le module a
cinq sections :

1. **Le problème et le vérificateur** : les instances, la borne inférieure L1, first fit et best fit, le bac à sable.
2. **La boucle** : une base de programmes répartie en îles, des parents tirés selon leur score, un prompt, le LLM, le dédoublonnage.
3. **À budget égal, sans la boucle** : le LLM sans sélection, et la recherche aléatoire sans LLM.
4. **Sans le vérificateur** : chaque enfant accepté sans être testé.
5. **À la manière des bibliothèques** : le même problème avec OpenEvolve, une copie ouverte de la boucle d'AlphaEvolve.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/), écrit par
le script qui l'a mesuré, ou d'un journal d'exécution de
[`results/runs/`](results/runs/), une ligne par candidat. Nos prévisions ont été écrites
dans [`results/expectations.json`](results/expectations.json) avant les exécutions ; les
[notes de labo](#notes-de-labo) font le bilan de chacune.

Ce module fait partie du parcours 9, **Agir et planifier**. Dans l'ordre de lecture, il
vient après le [module 26](../26-rl-with-a-checker/README.md) : le module 26 changeait les
poids d'un modèle face à un programme qui vérifie ses réponses ; ici, les poids ne changent
jamais, et le même genre de vérificateur guide une recherche parmi des programmes. Il
utilise l'échantillonnage par lots sur MLX du
[module 22](../22-reasoning-at-test-time/README.md). Ensuite, le
[module 36](../36-proofs-a-machine-can-check/README.md) met un modèle de langage face à un
noyau de preuve, seul et en essaim.

**🕹 Interactif :** [Évolution avec un LLM comme mutateur](../../explorables/35-evolution-with-an-llm-mutator.html) :
un pas-à-pas en cinq diapositives, une prédiction, une exécution rejouée prompt par
prompt, et les 150 premiers objets d'une instance mise de côté rangés par quatre règles.

**✅ Quiz :** [10 questions](../../quizzes/35.html) : teste-toi une fois les cinq sections lues.

## Objectifs

À la fin, tu sauras :

- écrire un programme de rangement en ligne, sa borne inférieure L1 et un score vérifié : le plancher L1 et le contrôle du rangement démasquent une règle qui perd des objets ou remplit trop les boîtes, et le bac à sable empêche le code de toucher au vérificateur ;
- exécuter le code non fiable d'un modèle dans un sous-processus, avec un filtre, une limite de temps et des vérifications de la sortie ;
- construire une base de programmes avec des îles, des clusters et des parents tirés selon leur score ;
- dire ce qu'est la pression de sélection, et mesurer ce que la boucle gagne sur l'échantillonnage seul et sur la recherche aléatoire, à budget égal ;
- dire pourquoi c'est le vérificateur qui fait marcher la boucle, et montrer ce qu'elle fait sans lui ;
- comparer un gain sur le jeu d'évolution à un gain sur le jeu mis de côté, et dire pourquoi ils diffèrent.

## Mise en place

Il te faut l'environnement Python et, pour lancer la boucle, Qwen3-4B-Instruct-2507 sur
MLX. MLX n'a pas de plafond de mémoire, donc les scripts se contentent de la mesurer :
chaque morceau a pris de 0.26 à 4.74 minutes de calcul et au plus 3.17 Go de mémoire Metal,
là où elle a été mesurée. Tu peux lire la leçon sans rien lancer : tous les chiffres se
recalculent à partir des journaux versionnés, sans modèle. Ce qu'il faut installer est au
début de [Lancer](#lancer) ; le compte rendu des exécutions est dans les
[notes de labo](#notes-de-labo).

## 1 · Le problème et le vérificateur

[`src/task.py`](python/src/task.py) fabrique trois jeux d'instances à partir de graines
fixes :

| Jeu | Objets | Tailles | Boîte | Instances | Vu par la boucle |
|---|---|---|---|---|---|
| évolution (evolve) | 1 000 chacune | Weibull, forme 3, échelle 45, arrondies, écrêtées à 1..100 | 100 | 4 (graines 0-3) | oui |
| mis de côté (held-out) | 1 000 chacune | idem | 100 | 10 (graines 100-109) | jamais |
| décalé (shift) | 500 chacune | entiers uniformes 20..100 | 150 | 5 (graines 200-204) | jamais |

FunSearch donne ses résultats sur des instances de Weibull et sur les instances uniformes
de l'OR-Library (Romera-Paredes et al., 2024, « Online bin packing ») ; les nôtres sont nos
propres tirages des deux mêmes sortes, en plus petit.

**Le score** est l'excédent par rapport à la borne inférieure L1, en pourcentage, en
moyenne sur les instances d'un jeu : 100 × (boîtes utilisées − L1) / L1, avec
L1 = ⌈taille totale / capacité⌉. Aucun rangement ne bat L1 : 0% est donc un plancher qu'une
règle ne peut pas franchir, et toute astuce qui « gagne » en perdant des objets ou en
remplissant trop les boîtes est démasquée : le programme de rangement vérifie qu'aucune
boîte ne dépasse la capacité et que chaque objet a été placé (`task.check_packing`). Une
boîte sur une instance d'évolution vaut environ 0.24 point.

| Règle | évolution | mis de côté | décalé |
|---|---|---|---|
| first fit : la première boîte où il reste de la place | 5.340% | 4.854% | 5.409% |
| best fit : la boîte où il restera le moins de place | **4.781%** | **4.382%** | **5.012%** |

**Le bac à sable** ([`src/sandbox.py`](python/src/sandbox.py)). Le candidat ne touche
jamais au programme de rangement ni au vérificateur : le processus parent range et vérifie
chaque instance, et ne demande au candidat que `priority(item, bins)`, un appel à la fois,
à travers un pipe. Tout ce qui n'est pas une réponse bien formée compte comme un plantage :
un candidat ne peut donc ni modifier `np.argmax` ni afficher un faux résultat. Autour de
cela :

- un **filtre** analyse le code : il doit définir `priority`, ne peut importer que
  `numpy` et `math`, jamais avec `import *`, et ne peut utiliser aucun nom ou attribut qui
  commence par `_`, ni `open`, `eval`, `exec` et consorts, ni les portes de numpy vers les
  fichiers, le réseau et les fonctions externes (`lib`, `ctypeslib`,
  `save`, `load`, `loadtxt`, `fromfile`, `memmap`, `DataSource`, ...) ;
- l'**enfant** est un `python -I -B` tout neuf avec une courte liste de fonctions
  intégrées, une limite de 6 secondes de CPU, une demande de limite de données à 1 Go (que
  macOS peut ignorer), un dossier temporaire vide comme répertoire de travail et aucun
  environnement ; il tourne sous le `sandbox-exec` de macOS avec un profil qui interdit le
  réseau, les nouveaux processus, les écritures hors de ce dossier, et les lectures hors de
  l'installation de Python, du venv, de ce dossier et de `sandbox.py` lui-même (les noms et
  les tailles des fichiers restent visibles, pas leur contenu) ;
- le **parent** impose un délai maximal de 10 secondes et un plafond de 1 Go de mémoire
  résidente, et tue l'enfant en cas de dépassement (macOS ignore la plupart des limites de
  mémoire) ;
- le **vérificateur** refuse un score qui vaut NaN ou n'a pas la bonne forme, et vérifie
  chaque rangement.

`tests/test_sandbox.py` essaie des évasions connues, à travers le filtre et en le
contournant : une commande shell par `np.lib._datasource.os`, `np.savetxt` hors du
dossier, `DataSource().open(url)` vers un serveur local, la modification de `np.argmax` et
de `np.isclose`, une fausse ligne de résultat suivie de `os._exit`, une allocation de
16 Go, `from numpy import *` puis `loadtxt` d'un fichier de ton dossier personnel, et
`np.fromfile('~/.zshrc')`. Toutes échouent. C'est une défense en profondeur pour du code
écrit par un modèle local, pas une garantie contre un attaquant déterminé ; pour du code
venu d'ailleurs, utilise une machine virtuelle.

Chaque candidat des journaux qui avait atteint l'évaluateur a été exécuté à nouveau dans
ce bac à sable et a gardé son statut et ses nombres de boîtes ; les
[notes de labo](#notes-de-labo) disent pourquoi.

## 2 · La boucle

[`src/evolve.py`](python/src/evolve.py), [`src/database.py`](python/src/database.py),
[`src/prompt.py`](python/src/prompt.py). Un tour :

1. **Choisir une île** au hasard parmi 4, puis **deux parents** dans cette île. Dans une
   île, les programmes qui utilisent le même nombre de boîtes sur chaque instance
   d'évolution forment un cluster. Un cluster est tiré avec une probabilité proportionnelle
   à exp(−excédent / T), avec T = 0.25 point ; puis un programme dans ce cluster, les plus
   courts ayant plus de chances. La base de FunSearch marche ainsi (Romera-Paredes et al.,
   2024, Methods) ; sa planification de la température et ses tailles diffèrent.
2. **Le prompt** : les deux parents, le moins bon d'abord, renommés `priority_v0` et
   `priority_v1`, et la demande d'une `priority_v2` « that you expect to use fewer bins than
   every version above » (dont tu attends qu'elle utilise moins de boîtes que toutes les
   versions ci-dessus). Le « best-shot prompting » de FunSearch a cette forme.
3. **Échantillonner** 4 réponses en un lot, température 1.0, top-p 0.95, au plus
   512 tokens chacune.
4. **Dédoublonner** : retirer les commentaires et les docstrings, analyser, comparer à tous
   les programmes déjà vus dans l'exécution ; une répétition exacte est sautée et ne coûte
   aucun appel à l'évaluateur.
5. **Vérifier** les autres dans le bac à sable ; un enfant valide rejoint l'île.
6. Tous les 25 prompts (100 candidats), **vider les deux moins bonnes îles** et faire
   repartir chacune du meilleur programme d'une île survivante.

Chaque île démarre avec first fit et best fit. Chaque exécution a droit à **400 candidats
échantillonnés** (100 prompts) ; 3 graines.

| Évolution, par graine | 0 | 1 | 2 | moyenne ± écart type |
|---|---|---|---|---|
| Programme gardé, jeu d'évolution | 4.159% | 4.781% | 4.469% | 4.470 ± 0.311 |
| Gain sur best fit, jeu d'évolution (points) | 0.622 | 0.000 | 0.312 | 0.311 ± 0.311 |
| Gain sur best fit, jeu mis de côté | 0.520 | 0.000 | 0.517 | 0.346 ± 0.300 |
| Gain sur best fit, jeu décalé | 1.111 | 0.000 | 0.312 | 0.474 ± 0.573 |
| Enfants valides | 74% | 67% | 79% | 73% |
| Répétitions exactes, sautées | 25% | 30% | 19% | 25% |
| Appels à l'évaluateur | 299 | 279 | 323 | |
| Comportements distincts parmi les enfants valides | 17 | 26 | 35 | |
| Minutes de calcul, tous morceaux compris | 4.98 | 4.13 | 6.33 | |

Deux graines sur trois battent best fit ; la graine 1 ne l'a jamais battu, et a gardé un
enfant qui range exactement comme lui. Les gains sont petits : 0.62 point sur le jeu
d'évolution, c'est environ 10 boîtes sur 1 700. La plupart des enfants sont best fit
réécrit : avec la graine 0, 296 enfants ont tourné et il n'en est sorti que 17 comptes de
boîtes distincts. Le modèle connaît la règle du manuel et y revient.

![Meilleur programme jusque-là selon le nombre de candidats échantillonnés, chaque bras et chaque graine](figures/curves.png)

## 3 · À budget égal, sans la boucle

Deux témoins reçoivent les mêmes 400 candidats et le même vérificateur :

- **LLM, sans sélection** (`noselect`) : chaque prompt montre les deux programmes de
  départ. Le LLM échantillonne autour de best fit ; aucun enfant ne devient jamais parent.
  Le meilleur enfant valide est gardé.
- **Recherche aléatoire, sans LLM** ([`src/random_search.py`](python/src/random_search.py)) :
  des arbres d'expressions aléatoires, de profondeur 3 au plus, sur `item`, `bins`,
  `bins - item` et quelques constantes, avec `+ − × ÷`, le carré, la racine carrée,
  log, exp et 1/(1+|x|). Une enveloppe fait qu'ils renvoient toujours un score par boîte.
  Même bac à sable, même dédoublonnage.

| Bras (400 candidats chacun) | Graines | Jeu d'évolution | Mis de côté | Décalé |
|---|---|---|---|---|
| best fit, sans recherche | | 4.781% | 4.382% | 5.012% |
| LLM, sans sélection | 2 | 4.781 ± 0.000 | 4.382 ± 0.000 | 5.012 ± 0.000 |
| recherche aléatoire, sans LLM | 3 | 4.613 ± 0.158 | 4.268 ± 0.111 | 7.108 ± 3.136 |
| évolution, parents selon le score | 3 | **4.470 ± 0.311** | **4.037 ± 0.300** | **4.537 ± 0.573** |
| évolution, parents uniformes | 1 | 4.035 | 3.764 | 4.002 |

Moyenne ± écart type du programme gardé par chaque exécution, choisi sur le seul jeu
d'évolution. Nous avions prévu 3 graines pour le témoin sans sélection ; la mise en veille
du Mac (voir les [notes de labo](#notes-de-labo)) n'a laissé le temps que pour 2.

**Sans sélection, rien de trouvé.** Les deux exécutions ont gardé un enfant égal à best
fit : quand on ne lui montre que first fit et best fit, le modèle continue d'écrire best
fit, et 37.5% de ses candidats étaient des répétitions exactes. L'évolution l'a battu de
0.31 point sur le jeu d'évolution. Cet écart, c'est ce que vaut le fait de laisser les
enfants devenir parents.

**La recherche aléatoire a fait mieux que le LLM sans sélection, et moins bien que
l'évolution en moyenne** : 0.17 point de mieux que best fit sur le jeu d'évolution, contre
0.31. Deux de ses trois graines battent best fit, avec des formules d'une ligne que
personne n'écrirait à la main. Avec 3 graines et un écart type aussi grand que la moyenne,
nous ne pouvons pas dire que l'évolution bat la recherche aléatoire ; nous pouvons dire
qu'ici elle n'a pas perdu contre elle.

![Le programme gardé par chaque exécution, sur le jeu d'évolution et sur deux jeux qu'il n'a jamais vus](figures/heldout.png)

**Sur les instances mises de côté.** Les gains se sont maintenus. Les programmes gardés
par l'évolution ont gagné 0.35 ± 0.30 point sur les 10 instances mises de côté, contre
0.31 ± 0.31 sur les 4 qui ont servi à les choisir : l'écart, gain sur le jeu d'évolution
moins gain sur le jeu mis de côté, est de −0.03 ± 0.16. Avec 1 000 objets par instance et
une règle d'une ou deux lignes, il n'y a pas grand-chose à surapprendre. Le jeu décalé
raconte une autre histoire pour la recherche aléatoire : la règle de sa graine 0 a fait
10.71% sur des tailles uniformes dans des boîtes de 150, contre 5.01% pour best fit. Elle
s'était ajustée aux tailles de Weibull, pas au rangement. Les programmes de l'évolution ont
gagné sur le jeu décalé aussi (0.47 ± 0.57) : plus que sur le jeu mis de côté avec la
graine 0, moins avec la graine 2, et rien sur aucun des deux avec la graine 1. Nous
nous attendions à ce que le gain se réduise avec au moins deux graines (E5) ; il s'est
réduit avec une seule. La recherche de harnais d'agent (le code autour du modèle) montre le
même piège à grande échelle : des gains sur le jeu d'évolution qui ne survivent pas
à une autre suite de tests (Xia et al., 2026, §1, §4.2).

![Remplissage de chaque boîte, best fit contre la meilleure règle évoluée, instance mise de côté 0](figures/fill.png)

**Ce que font les règles.** Les meilleurs programmes de l'évolution et de la recherche
aléatoire partagent une idée, bien visible dans leur code. Les tailles sont des nombres
entiers : après un ajustement exact, la place restante est donc 0, et un terme comme
`1 / (room left + 1e-8)` (« room left » : la place restante) donne à cette boîte un score
proche de 10⁸ ; toute autre boîte en reçoit au plus 1. Des termes ajoutés,
`0.1 * sqrt(bins)` ou `log(bins + 1)`, favorisent ensuite les boîtes où il reste plus de
place. Donc : un ajustement exact s'il y en a un, sinon une boîte plus spacieuse que celle
que best fit choisirait. La règle de la graine 0 de l'évolution :

```python
def priority(item, bins):
    remaining = bins - item
    return 1.0 / (remaining + 1e-8) + 0.1 * np.log(1 + remaining)
```

Nous avons mesuré qu'elle aide sur ces instances ; nous n'avons pas testé pourquoi.

**La pression de sélection.** La température T règle à quel point la base penche vers les
meilleurs clusters : pour un tirage à T = 0.25 point, le cluster de best fit (4.781%)
l'emporte sur celui de first fit (5.340%) 9 fois sur 10. Mais chaque prompt prend deux
parents dans deux clusters différents
([`database.py`](python/src/database.py), `sample_parents`) : tant qu'une île ne contient
que deux clusters, les deux sont toujours tirés et T ne fait rien. La pression commence à
trois clusters. D'après les journaux rejoués, l'île tirée en contenait trois ou plus dans
66%, 66% et 74% des prompts des exécutions à parents selon le score (médiane de 4 à
5 clusters ; `clusters_at_prompt` dans l'analyse), à partir d'un prompt situé entre le
troisième et le cinquième. La sélection a donc agi dans environ deux prompts sur trois, et les comparaisons
qui suivent tiennent, avec cette dilution. Une exécution de plus a tiré les clusters
uniformément (`evolve_flat`, graine 0). C'est elle qui a fait le mieux : 4.035% sur le jeu
d'évolution, 3.764% sur le jeu mis de côté, et 52 comportements distincts contre 17 à 35
pour les exécutions à parents selon le score. Nous nous attendions à l'inverse (E9). Une graine ne
prouve pas grand-chose, mais cela colle avec l'histoire de la graine 1 : une forte pression
a fait tourner cette exécution autour de best fit pendant 400 candidats. FunSearch équilibre
les deux avec des îles et une température de cluster qui change avec le nombre de programmes
d'une île (Romera-Paredes et al., 2024, Methods) ; avec 400 candidats, nos îles avaient peu
de place pour agir.

![Ce qu'est devenu chaque candidat échantillonné, par bras](figures/status.png)

**Bilan des prévisions**, d'après [`results/scored.json`](results/scored.json) :
3 tenues, 6 manquées. Les [notes de labo](#notes-de-labo) donnent les neuf. Garde trois
prévisions manquées en tête : la graine 1 n'a jamais battu best fit (E1), le gain ne s'est réduit
sur le jeu décalé qu'avec une seule graine (E5), et les parents uniformes ont fait le mieux (E9).

## 4 · Sans le vérificateur

`noverifier` : le bac à sable exécute toujours chaque enfant, mais seulement pour que ce
README puisse montrer les scores ; la boucle ne les lit jamais, et ne dédoublonne pas.
Chaque enfant est accepté tel quel et devient le parent suivant.

| Sans vérificateur, par graine | 0 | 1 |
|---|---|---|
| Enfants échantillonnés | 356 | 288 |
| Enfants qui échouent à l'exécution | 84% | 13.5% |
| Meilleur enfant, noté après l'exécution | 4.781% | **4.345%** |
| Où finit la boucle | scores NaN, échec | scores NaN, échec |
| Tous les enfants échouent à partir de l'enfant | 310 | 281 |

La graine 0 montre l'échec habituel. Le prompt demande une version meilleure que la
précédente ; comme rien ne dit jamais « c'est pire », le modèle fait monter ses propres
nombres : une puissance 12, puis 400 (enfant 80), puis 10 000 (enfant 160), des constantes
de 10¹⁸ puis de 10⁷⁰⁰. Les scores débordent, et à partir de l'enfant 57 environ, presque
tous les enfants renvoient NaN. La graine 1 est une plus mauvaise nouvelle, mais plus
discrète : à l'enfant 83, elle a écrit une règle à 4.345%, meilleure que best fit et que deux
des trois graines de l'évolution, et rien ne l'a gardée. L'enfant suivant l'a remplacée, et
l'exécution a fini dans le même débordement. Ce n'est pas le modèle qui améliore la règle ;
lui, il propose. Le vérificateur garde ce qui marche et jette ce qui ne marche pas, et
c'est ce couple qui grimpe.

Nous avons arrêté les deux exécutions avant 400 enfants : ici chaque enfant est long
(environ 250 tokens, contre environ 70 pour ceux de l'évolution), le Mac a dormi presque
toute la nuit, et l'issue ne faisait plus de doute. Le dernier enfant valide de la graine 0
est le 309, celui de la graine 1 le 280.

![Sans vérificateur : chaque enfant accepté ; ses scores, cachés à la boucle, montrés ici](figures/noverifier.png)

## 5 · À la manière des bibliothèques : OpenEvolve

Il n'y a pas de bibliothèque Hugging Face pour cela. [OpenEvolve](https://github.com/codelion/openevolve)
0.4.0, une réimplémentation ouverte d'AlphaEvolve, joue ce rôle
([`src/library.py`](python/src/library.py)). Il sait parler à toute interface HTTP du même
type que celle d'OpenAI ; le script démarre donc `mlx_lm.server` avec le même modèle sur
4 bits et y branche OpenEvolve. L'évaluateur est le nôtre
([`src/oe_evaluator.py`](python/src/oe_evaluator.py)) : le même bac à sable et le même jeu
d'évolution, avec pour score l'excédent changé de signe. Réglages : 100 itérations, des
réécritures complètes (pas des diffs, qu'un modèle de 4 milliards de paramètres écrit mal),
4 îles, température 1.0, 2 programmes parmi les meilleurs et 1 choisi pour sa diversité
dans chaque prompt.

| OpenEvolve, 100 itérations | |
|---|---|
| Programmes qu'il a enregistrés | 103 |
| Valides | 68 |
| Scores distincts parmi les valides | 1 : tous aux 4.781% de best fit |
| Meilleur programme | le best fit de départ, inchangé |

D'après [`results/library.json`](results/library.json). En 100 itérations, OpenEvolve n'a
pas fait mieux que notre témoin sans sélection : chaque programme valide qu'il a gardé
range exactement comme best fit. Son journal montre aussi des réécritures refusées parce
que « identical to the parent » (identiques au parent). C'est une seule exécution courte, à
un quart de notre budget, pas un verdict sur l'outil ; les résultats d'AlphaEvolve viennent
de modèles et de budgets bien plus grands (Novikov et al., 2025, §2).

## Ce que cela montre, et ce que cela ne montre pas

Sur un ordinateur portable, un modèle de 4 milliards de paramètres muni d'un vérificateur a
un peu amélioré une règle de manuel : de 0.35 ± 0.30 point sur les instances mises de côté,
avec 2 graines sur 3, en 400 candidats. La recherche aléatoire parmi des formules d'une
ligne, avec le même vérificateur, s'en est approchée. Sans le vérificateur, le même modèle a
dérivé jusqu'au débordement, et une meilleure règle qu'il avait écrite en cours de route a été perdue.
C'est le vérificateur qui porte le résultat ; le LLM rend les propositions meilleures que le
hasard, mais de peu à cette taille.

Cela ne montre pas que l'évolution bat la recherche aléatoire en général (3 graines, un
écart type aussi grand que l'écart), ni qu'une forte sélection aide (une exécution à parents
uniformes a fait mieux), ni quoi que ce soit sur les grands modèles et les gros budgets, avec
lesquels FunSearch et AlphaEvolve ont trouvé des résultats nouveaux (Romera-Paredes et al.,
2024 ; Novikov et al., 2025). Nos instances sont nos propres tirages ; la meilleure exécution
à parents selon le score gagne environ 10 boîtes sur 1 700.

## Lancer

```bash
cd modules/35-evolution-with-an-llm-mutator/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| `mlx-community/Qwen3-4B-Instruct-2507-4bit`, révision `50d42775` | 2.1 Go | cache de Hugging Face, à la première exécution de `evolve.py` |
| Les instances | | fabriquées par `src/task.py` à partir de graines fixes |
| Les journaux d'exécution | 2.6 Mo | versionnés : `results/runs/` |

Le mutateur est Qwen3-4B-Instruct-2507 (Apache-2.0) avec des poids sur 4 bits, exécuté sur
MLX avec `mlx-lm`. Ce modèle instruct n'a pas de mode de réflexion. Aucune clé d'API n'a
servi : chaque appel au modèle tourne sur le Mac. Un modèle plus grand ferait très
probablement mieux ; FunSearch utilisait Codey, un modèle affiné pour le code, et tirait bien
plus d'échantillons par exécution que nous (Romera-Paredes et al., 2024, Methods). Nos
exécutions en tirent 400 chacune.

**Les murs du système n'existent que sur macOS.** `sandbox-exec` n'existe que sur macOS.
Sur tout autre système, les scripts refusent d'exécuter les candidats. Ajouter
`--unsafe-no-os-sandbox` à la ligne de commande d'un script les exécute quand même, avec un
avertissement : le filtre, les limites et le vérificateur côté parent tiennent toujours,
mais l'enfant peut alors lire tes fichiers et atteindre le réseau s'il passe le filtre. Sous
Linux, l'endroit pour cela est un conteneur ou une machine virtuelle. Les tests qui ont
besoin des murs sont sautés hors de macOS.

**Le garde-fou du portable.** MLX n'a pas de plafond de mémoire comparable au seuil MPS de
torch ; les scripts se contentent donc de mesurer : le temps, le pic de RSS du processus et
le pic de mémoire Metal de MLX. `evolve.py` s'arrête après 4.5 minutes et reprend depuis son
journal quand on le relance ; chaque choix aléatoire a pour graine (graine, numéro du
prompt), si bien qu'une exécution reprise reconstruit la même base.

| Script | Morceaux | Minutes par morceau | Pic RSS | Pic Metal |
|---|---|---|---|---|
| `src/evolve.py evolve`, 3 exécutions | 5 | 0.43 à 4.55 | 2.46 Go | 3.11 Go |
| `src/evolve.py evolve_flat`, 1 exécution | 2 | 0.42 à 4.53 | 2.46 Go | 3.02 Go |
| `src/evolve.py noselect`, 2 exécutions | 3 | 0.82 à 4.50 | 2.46 Go | 2.93 Go |
| `src/evolve.py noverifier`, 2 exécutions | 3 enregistrés | 4.54 à 4.74 | 2.46 Go | 3.17 Go |
| `src/random_search.py`, 3 exécutions | 3 | 0.26 à 0.34 | 0.03 Go | 0 |
| `src/library.py`, 5 morceaux de 20 itérations | 5 | 1.20 à 2.23 | 0.08 Go | non mesuré |

D'après `results/runs/*.guards.jsonl` et `results/library.json`. Deux morceaux sans
vérificateur n'ont pas de ligne : nous les avons arrêtés à la main (section 4). Le garde-fou
de la bibliothèque ne mesure que le client ; le modèle tourne dans un processus
`mlx_lm.server` séparé, qui charge le même modèle sur 4 bits que notre boucle et que nous
n'avons pas mesuré.

Recalcule tous les chiffres, le bilan des prévisions, les figures et les données de
l'explorable à partir des journaux versionnés, sans modèle :

```bash
uv run python src/analyse.py
```

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

Relance la boucle (chaque appel tourne au plus 4.5 minutes ; répète jusqu'à ce qu'il
affiche 400/400). Pour reprendre une exécution de zéro, supprime d'abord ses fichiers
`.jsonl`, `.guards.jsonl` et `.resets.jsonl` :

```bash
uv run python src/evolve.py evolve --seed 0
```

```bash
uv run python src/evolve.py noselect --seed 0
```

```bash
uv run python src/evolve.py noverifier --seed 0
```

```bash
uv run python src/evolve.py evolve_flat --seed 0
```

```bash
uv run python src/random_search.py --seed 0
```

OpenEvolve, par morceaux de 20 itérations, puis son score :

```bash
uv run python src/library.py
```

```bash
uv run python src/library.py --score
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer, et aucun n'a besoin du modèle.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_pack.py`** : écris le programme de rangement en ligne et la borne L1.
  Le test range les instances d'évolution et les instances décalées avec first fit et
  best fit, et compare avec `src/task.py`.
- **(b) `exercise_b_sample.py`** : écris les probabilités des clusters. Prédis d'abord la
  part des tirages qui va au cluster de best fit plutôt qu'à celui de first fit à T = 0.25,
  et à T = 2.5.
- **(c) `exercise_c_dedupe.py`** : écris le normaliseur et compte les répétitions exactes
  dans le journal de la graine 0 de l'évolution. Prédis d'abord leur part.

## Tests

```bash
uv run pytest
```

65 tests, quelques secondes, aucun modèle. Ils vérifient que le bac à sable arrête les
évasions énumérées à la section 1, nos solutions face à `src/`, les références, que chaque
exécution est complète et tient dans le budget du portable, que les décomptes de statuts et
les courbes du meilleur score jusque-là se recalculent à partir des journaux, que la boucle
sans vérificateur n'a jamais lu un score, que chaque doublon sauté répète un programme
antérieur, que les programmes gardés obtiennent le même score quand on les exécute à
nouveau, le bilan des prévisions, les données de l'explorable et le fichier du quiz.

## Pour aller plus loin

- Augmente le budget, bien en dessous de celui de FunSearch mais nettement au-dessus de 400.
  Regarde si les courbes du jeu d'évolution et du jeu mis de côté se séparent.
- Remplace le mutateur par un modèle de code, ou par un plus grand, et garde le reste.
- Note sur plus d'instances à chaque évaluation, ou sur de nouvelles à chaque fois, et
  regarde si l'écart avec le jeu mis de côté se réduit.
- Ajoute un second objectif, comme la longueur du code, et garde un front de Pareto.

## Bilan : tu sais maintenant…

- dire ce qu'arrête le plancher L1, ce que vérifie le programme de rangement, et pourquoi le vérificateur doit tourner hors du processus du candidat ;
- dire ce qu'attrape chaque couche du bac à sable ;
- expliquer les îles, les clusters et la température, et à quoi sert de vider des îles ;
- comparer une boucle à ses témoins à budget égal, et dire ce que chaque témoin écarte ;
- dire ce que fait la boucle sans vérificateur, et pourquoi ;
- lire côte à côte un gain sur le jeu d'évolution et un gain sur le jeu mis de côté.

## Suite

Le [module 36](../36-proofs-a-machine-can-check/README.md) garde le fil du vérificateur et
prend le plus strict qui soit : un noyau de preuve, Lean 4, juge les preuves qu'écrit un
petit modèle, seul et en essaim.

## Liens

- Romera-Paredes et al., [Mathematical discoveries from program search with large language models](https://doi.org/10.1038/s41586-023-06924-6), Nature 625 (2024) : FunSearch, les cap sets et le rangement en boîtes en ligne
- Novikov et al., [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131) (2025)
- Du et al., [MLEvolve](https://arxiv.org/abs/2606.06473) (2026) : la même lignée, avec une mémoire et une recherche sur graphe
- Xia et al., [Regularized Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2609.24972) (2026) : le surapprentissage du jeu d'évolution, et des suites mises de côté pour le vérifier
- [OpenEvolve](https://github.com/codelion/openevolve) 0.4.0 (auteur « codelion » sur PyPI), une réimplémentation ouverte d'AlphaEvolve (Apache-2.0)
- Coffman, Garey et Johnson, « Approximation algorithms for bin packing: a survey » (1996), first fit et best fit
- MIT MAS.S62, [How to AI an AI for (Almost) Anything](https://mit-mi.github.io/how2ai-course/fall2026/), automne 2026 : un cours qui traite de ce sujet ; rien ici n'en est tiré
- [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notes de labo

### La machine, et la mise en veille du Mac

Mesuré sur un Apple M5 avec 16 Go, MLX 0.32.4, mlx-lm 0.32.2, pendant que les exécutions de
modèles du module 34 occupaient aussi la machine. Le Mac a aussi dormi pendant presque toute
la nuit qu'ont duré les exécutions, en se réveillant environ une minute sur quinze ; le
garde-fou compte le temps avec `time.perf_counter`, qui s'arrête pendant la veille, donc les
minutes de [Lancer](#lancer) sont du temps de calcul. Le champ `wall` de chaque ligne de
journal montre les trous.

### L'ancien bac à sable

Les exécutions de ce README ont utilisé un bac à sable antérieur, qui faisait tourner le
programme de rangement et le vérificateur dans l'enfant et n'avait que le filtre et les
limites. Chaque candidat des journaux qui avait atteint l'évaluateur, 3 207 en tout, a été
exécuté à nouveau dans le nouveau : chacun a reçu le même statut et, s'il était valide, les
mêmes nombres de boîtes, donc aucun chiffre de ce README n'a changé. Ils ont été exécutés à
nouveau après chacune des deux séries de corrections issues de la relecture, avec le même
résultat.

### Bilan des prévisions

D'après [`results/scored.json`](results/scored.json) :
3 tenues, 6 manquées.

| | Prévision | Résultat |
|---|---|---|
| E1 | l'évolution bat best fit avec chaque graine, moyenne ≤ 4.30% | manquée : la graine 1 a gardé best fit ; moyenne 4.470% |
| E2 | l'évolution bat l'absence de sélection de ≥ 0.2 point | tenue : 0.31 (2 graines sans sélection) |
| E3 | l'évolution bat la recherche aléatoire de ≥ 0.2 point | manquée : 0.14 |
| E4 | chaque graine garde la moitié de son gain sur le jeu mis de côté | tenue avec 2 graines ; la graine 1 n'avait aucun gain à garder |
| E5 | le gain se réduit ou s'inverse sur le jeu décalé, par rapport au jeu mis de côté, avec ≥ 2 graines | manquée : il s'est réduit avec 1 graine (il a augmenté avec la graine 0 ; aucun gain avec la graine 1) |
| E6 | sans vérificateur : le programme final est pire ou cassé avec ≥ 2 graines, ≥ 20% des enfants échouent | manquée : les deux ont fini cassées, mais la graine 1 n'a eu que 13.5% d'échecs |
| E7 | ≥ 60% des enfants de l'évolution sont valides | tenue : 73% |
| E8 | répétitions exactes sous 10% | manquée : 25% |
| E9 | les parents uniformes finissent moins bien que la moyenne des parents selon le score | manquée : 4.035% contre 4.470% |
