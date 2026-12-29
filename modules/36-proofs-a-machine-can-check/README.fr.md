<!-- i18n: source=README.md sha256=daff67f0b296 -->
# Module 36 : Des preuves qu'une machine peut vérifier

Un petit modèle de langage, qui tourne sur un ordinateur portable, peut-il démontrer
des théorèmes si un programme vérifie chaque pas qu'il écrit ? Et qu'est-ce qui change
quand de nombreuses copies de ce modèle travaillent en même temps sur une même liste
de lemmes ?

Le vérificateur est **Lean 4**, un assistant de preuve : un langage dans lequel tu
énonces un théorème et écris sa preuve, et un petit programme, le noyau, accepte la
preuve ou la refuse. Le module construit un vérificateur en Python à partir de rien,
apprend Lean à la main, puis lui oppose un modèle de 4 milliards de paramètres. Il a
cinq sections en deux parties, une séance chacune. Les sections 1 à 3 sont sur cette
page, les sections 4 et 5 dans la [partie 2](PART-2.md) :

1. **Ce qu'est une preuve formelle** : un vérificateur de preuves en 150 lignes de Python environ, et pourquoi vérifier coûte peu et trouver coûte cher.
2. **Lean à la main** : six petits fichiers, l'état du but, douze tactiques, et trois façons pour une « preuve » de ne rien valoir.
3. **Un petit modèle face au vérificateur** : 72 énoncés tirés de deux listes publiques ; un modèle avec un essai, six essais, et six essais avec l'erreur de Lean ; contre une liste de onze preuves d'une ligne, sans modèle.
4. **Un essaim sur un blueprint** : 1, 2, 4 et 8 agents sur 29 lemmes qui dépendent les uns des autres ; Lean, ou le modèle lui-même, décide de ce qui entre dans la bibliothèque ; un modèle à stocks et flux de l'essaim, confronté aux exécutions.
5. **La frontière, et ce que les essaims changent** : ce que de grands systèmes font avec la même boucle, et ce qui fixe le rythme d'un essaim d'agents.

Chaque chiffre que nous avons mesuré vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré, ou d'un journal d'exécution de
[`results/runs/`](results/runs/), une ligne par tentative. Nos prévisions ont été
écrites dans [`results/expectations.json`](results/expectations.json) et versionnées
avant les exécutions ; les [notes de labo](#notes-de-labo), à la fin de chaque partie,
font le bilan des siennes.

Ce module fait partie du parcours 9, **Agir et planifier**. Dans l'ordre de lecture, il
vient après le [module 35](../35-evolution-with-an-llm-mutator/README.md). Le
[module 26](../26-rl-with-a-checker/README.md) changeait les poids d'un modèle face à un
programme qui vérifie ses réponses ; le module 35 gardait les poids et cherchait parmi
des programmes face à un vérificateur. Ici, le vérificateur est un noyau de preuve, le
plus strict qui soit, et la recherche porte sur des preuves. Le module utilise
l'échantillonnage par lots sur MLX du
[module 22](../22-reasoning-at-test-time/README.md). Après la partie 2,
le [module 31](../31-world-model-from-pixels/README.md) apprend un modèle du monde à partir
de pixels.

**🕹 Interactif :** [Des preuves qu'une machine peut
vérifier](../../explorables/36-proofs-a-machine-can-check.html) : parcours une preuve en Lean
tactique par tactique, puis prédis ce que démontrent le modèle et les preuves d'une ligne.
Les diapositives 1 à 5 vont avec cette page, les autres avec la partie 2.

**✅ Quiz :** [10 questions](../../quizzes/36.html) sur les deux parties : teste-toi une fois
les cinq sections lues.

## Objectifs

À la fin, tu sauras :

- dire ce qu'est une preuve formelle, et écrire un vérificateur pour une petite logique ;
- dire pourquoi « les propositions sont des types, les preuves sont des programmes » permet à un seul vérificateur de types de vérifier n'importe quelle preuve ;
- nommer ce à quoi tu fais encore confiance quand le noyau dit oui : le noyau, les axiomes et l'énoncé ;
- lire un état du but en Lean, et utiliser douze tactiques de base en sachant ce que chacune ne peut pas faire ;
- exécuter sans danger le Lean qu'écrit un modèle, et décider d'après la sortie de Lean si une preuve compte ;
- mesurer un modèle à un plancher bon marché sur les mêmes énoncés, et lire le résultat avec sa bande.

## Mise en place

La section 2 a besoin de Lean 4. Les sections 3 et 4 ont fait tourner
Qwen3-4B-Instruct-2507 sur MLX, un petit modèle généraliste, le même que celui du
module 35. MLX n'a pas de plafond de mémoire : les scripts se contentent donc de la
mesurer. Tu peux lire toute la leçon sans rien lancer : chaque chiffre des sections 3 et 4
se reconstruit à partir des journaux versionnés, sans modèle et sans Lean. Ce qu'il faut
installer est au début de [Lancer](#lancer).

## 1 · Ce qu'est une preuve formelle

Une preuve de manuel est un texte pour un lecteur qui comble les trous. Une **preuve
formelle** n'a pas de trous. C'est un arbre : chaque feuille est une hypothèse ou un
axiome (un énoncé admis sans preuve), chaque embranchement applique une règle d'une
courte liste fixe, et chaque pas est assez petit pour qu'un programme le vérifie. Rien
n'est « évident » et rien n'est laissé au lecteur.

[`python/src/kernel.py`](python/src/kernel.py) est un tel programme, pour une petite
logique. Une proposition se construit à partir d'atomes (`A`, `B`, ...) avec *implique*
(→), *et* (∧), *ou* (∨) et *faux* (⊥). Une preuve est un terme, avec une classe par
règle. Le vérificateur parcourt le terme une fois et renvoie la proposition qu'il
démontre, ou lève une erreur au premier pas faux. La moitié de ses règles :

```python
def check(context: dict, term) -> object:
    """The proposition that ``term`` proves under the hypotheses in ``context``."""
    if isinstance(term, Var):                 # use a hypothesis
        return context[term.name]
    if isinstance(term, Lam):                 # assume `prop`, prove the body: proves prop → body
        return Imp(term.prop, check({**context, term.name: term.prop}, term.body))
    if isinstance(term, App):                 # from A → B and A, get B
        fn, arg = check(context, term.fn), check(context, term.arg)
        if not isinstance(fn, Imp):
            raise ProofError(f"{fn} is not an implication, so it cannot be applied")
        if fn.left != arg:
            raise ProofError(f"expected a proof of {fn.left}, got a proof of {arg}")
        return fn.right
    if isinstance(term, Pair):                # from A and B, get A ∧ B
        return And(check(context, term.left), check(context, term.right))
    ...
```

(La vraie fonction refuse aussi un nom inconnu ; les règles pour les deux moitiés d'une
paire, pour *ou* et pour *faux* suivent le même schéma. `check` admet une chose sur
parole : que le terme est construit avec les classes de ce fichier. Un objet fabriqué
pour être égal à toute proposition lui fait accepter `A → B`. `well_formed`, dans le même
fichier, teste cela d'abord quand le terme vient d'un inconnu. Le noyau de Lean ne laisse
pas ce trou : ses termes forment un seul type de données fermé, et il vérifie que ce qui
tient la place d'un type est bien un type.) Trois preuves, et un pas faux, avec
`uv run python src/kernel.py` :

```
identity: (A → A)   (2 steps)
and_swap: ((A ∧ B) → (B ∧ A))   (6 steps)
chain: ((A → B) → ((B → C) → (A → C)))   (8 steps)
bad proof refused: expected a proof of A, got a proof of B
```

**Les propositions comme types.** Lis les trois preuves comme des programmes :

| Proposition | Sa preuve, sous forme de terme | La même chose, sous forme de programme |
|---|---|---|
| A → A | `Lam("h", A, Var("h"))` | la fonction identité |
| A ∧ B → B ∧ A | `Lam("h", And(A, B), Pair(Snd(Var("h")), Fst(Var("h"))))` | prendre une paire, la renvoyer inversée |
| (A → B) → (B → C) → (A → C) | `Lam f, Lam g, Lam a, App(g, App(f, a))` | composer deux fonctions |

Une preuve de A → B *est* une fonction des preuves de A vers les preuves de B. Une preuve
de A ∧ B est une paire. Une preuve de A ∨ B est une valeur marquée « gauche » ou
« droite ». Faux n'a pas de preuve. Une proposition est donc un type, une preuve est un
programme de ce type, et `check` est un vérificateur de types : sa règle pour `App` est
celle que tout langage typé applique à un appel de fonction. Howard a mis cette lecture
par écrit en 1969 (publiée en 1980). C'est grâce à elle qu'un seul petit vérificateur
peut servir pour toutes les mathématiques : « pour tout », « il existe », l'égalité et les
nombres sont des types plus riches, et vérifier une preuve reste une seule et même tâche,
vérifier qu'un terme a le type que nomme son énoncé. Le noyau de Lean fait ce travail pour
un langage de types bien plus riche que le nôtre.

**Ce à quoi tu fais encore confiance.** Une preuve vérifiée déplace la confiance ; elle ne
la supprime pas. Il reste trois choses :

- le **noyau** : le seul programme dont les bugs pourraient laisser passer une preuve fausse. Tout le reste (les tactiques de la section 2, le modèle de la section 3) ne fait que proposer des termes, et peut se tromper autant qu'il veut ;
- les **axiomes** sur lesquels repose la preuve ;
- que l'**énoncé** dise bien ce que tu voulais dire. Le noyau vérifie la preuve face à l'énoncé, pas l'énoncé face à ton intention. La section 2 montre un théorème vrai, vérifié et inutile.

**Vérifier coûte peu, trouver coûte cher.**
[`python/src/search.py`](python/src/search.py) cherche une preuve sans la moindre
astuce : il construit tous les termes de preuve de 1 pas, puis de 2, puis de 3, et lance
`check` sur chacun jusqu'à ce que l'un démontre le but. Il chronomètre ensuite une
vérification de la preuve trouvée.

| But | Pas dans la preuve la plus courte | Termes essayés | Recherche | Une vérification | Recherche / vérification |
|---|---|---|---|---|---|
| A → A | 2 | 2 | 18 µs | 0.27 µs | 68 |
| A → B → A | 3 | 28 | 44 µs | 0.71 µs | 62 |
| A ∧ B → A | 3 | 14 | 41 µs | 0.50 µs | 83 |
| A → (A → B) → B | 5 | 490 | 3.0 ms | 1.09 µs | 2,720 |
| A ∧ B → B ∧ A | 6 | 745 | 1.1 ms | 1.37 µs | 834 |
| A ∨ B → B ∨ A | 7 | 37,380 | 139.4 ms | 1.58 µs | 88,110 |
| (A → B) → (B → C) → A → C | 8 | 1,427,524 | 6.1 s | 2.58 µs | 2,366,855 |
| (A → B → C) → A ∧ B → C | plus de 8 | 12,726,272 | aucune en 60 s | | |
| (A → B) → (B → C) → (C → D) → A → D | plus de 7 | 15,478,784 | aucune en 69 s | | |

![Secondes pour trouver une preuve et pour la vérifier, selon la taille de la preuve](figures/check_vs_search.png)

De 2 pas à 8, une vérification passe de 0.27 µs à 2.58 µs : elle croît avec la taille de
la preuve. La recherche passe de 18 µs à 6.1 s, à travers 1 427 524 termes : elle croît
avec le nombre de termes de cette taille, qui se multiplie à chaque pas. Deux buts aux
preuves plus longues n'ont pas été atteints dans les 60 s accordées, après 12.7 et
15.5 millions de termes (le second a tourné jusqu'à 69 s : on ne lit l'horloge qu'entre
deux tailles). (Tout vient de [`results/kernel.json`](results/kernel.json) ; chaque temps
de vérification est une moyenne sur 20 000 vérifications ; le script entier a tourné
2.32 minutes, avec un pic à 3.92 Go. La recherche est naïve par choix. Une bonne recherche
élague, et affronte quand même la même croissance.)

C'est cet écart qui rend possible tout le reste du module. Celui qui trouve la preuve (une
personne, une recherche, un modèle de langage qui se trompe la plupart du temps) n'a pas
besoin d'être digne de confiance, car une erreur coûte une vérification bon marché et ne
peut pas passer. *Un modèle devine, un noyau vérifie.*

**Trois dates.** En 1968, N. G. de Bruijn présente Automath, un langage construit pour
qu'une machine puisse vérifier des mathématiques écrites sous forme de termes typés (de
Bruijn, 1970). En 2008, Georges Gonthier rapporte une preuve du théorème des quatre
couleurs vérifiée en entier par l'assistant de preuve Coq, y compris l'analyse de cas faite
par programme (Gonthier, 2008). En 2017, Thomas Hales et 21 coauteurs publient une preuve
formelle de la conjecture de Kepler, sur l'empilement de sphères le plus dense, vérifiée
dans les assistants de preuve HOL Light et Isabelle (Hales et al., 2017). Lean 4, le
système utilisé ici, a été décrit en 2021 (de Moura et Ullrich, 2021).

## 2 · Lean à la main

Lean 4 est à la fois un langage de programmation fonctionnel et un vérificateur de
preuves. Six fichiers de [`lean/`](lean/) montent du premier au second. Chacun se vérifie
avec un simple `lean file.lean` : ni Mathlib (la grande bibliothèque de mathématiques de la
communauté), ni fichier de projet. Ce que Lean répond est enregistré dans
[`results/lean_ladder.json`](results/lean_ladder.json) par `src/lean_ladder.py`, et les
tests recompilent chaque fichier.

**Un langage de programmation** ([`01_functions.lean`](lean/01_functions.lean)). Une
définition, un type fait à la main, une fonction récursive sur ce type :

```lean
def double (n : Nat) : Nat := n + n

#eval double 21                       -- 42

inductive Tree where
  | leaf : Tree
  | node : Tree → Nat → Tree → Tree

def Tree.sum : Tree → Nat
  | .leaf => 0
  | .node left x right => left.sum + x + right.sum

def small : Tree := .node (.node .leaf 1 .leaf) 2 (.node .leaf 3 .leaf)

#eval small.sum                       -- 6
#check double 21 = 42                 -- double 21 = 42 : Prop
```

`#eval` exécute un programme. `#check` donne un type. La dernière ligne est la
charnière : `double 21 = 42` est elle-même une chose qui a un type, `Prop`, le type des
propositions.

**Un vérificateur de preuves, dans le même langage**
([`02_proofs.lean`](lean/02_proofs.lean)). Les trois preuves de la section 1, sous forme
de termes :

```lean
theorem identity (A : Prop) : A → A :=
  fun h => h

theorem and_swap (A B : Prop) : A ∧ B → B ∧ A :=
  fun h => ⟨h.2, h.1⟩

theorem chain (A B C : Prop) : (A → B) → (B → C) → (A → C) :=
  fun f g a => g (f a)
```

Un `theorem` est une définition dont le type est une proposition. Personne n'écrit de
longues preuves ainsi. Une **tactique** est une commande qui construit un morceau du terme
à ta place ; `by` ouvre un bloc de tactiques :

```lean
theorem chain' (A B C : Prop) : (A → B) → (B → C) → (A → C) := by
  intro f g a
  apply g
  apply f
  exact a

#print chain'
```

Lean répond par le terme que les tactiques ont construit, le même que celui que nous avons
écrit à la main :

```
theorem chain' : ∀ (A B C : Prop), (A → B) → (B → C) → A → C :=
fun A B C f g a => g (f a)
```

Le noyau vérifie ce terme, pas le script de tactiques. Une tactique peut être aussi maligne
ou aussi boguée qu'elle veut ; elle reste en dehors de ce à quoi tu fais confiance.

**Lire l'état du but** ([`03_goal_states.lean`](lean/03_goal_states.lean)). Pendant que tu
écris une preuve par tactiques, Lean montre ce que tu as (avant le `⊢`) et ce qu'il reste à
démontrer (après). Voici 0 + n = n par récurrence, avec l'état que Lean a affiché après
chaque tactique ([`results/goal_states.json`](results/goal_states.json)) :

| Tactique | État du but après elle |
|---|---|
| (début) | `n : Nat` `⊢ 0 + n = n` |
| `induction n with` | deux cas, pris l'un après l'autre |
| `\| zero =>` | `⊢ 0 + 0 = 0` |
| `rfl` | plus aucun but |
| `\| succ k ih =>` | `k : Nat` `ih : 0 + k = k` `⊢ 0 + (k + 1) = k + 1` |
| `rw [← Nat.add_assoc]` | `k : Nat` `ih : 0 + k = k` `⊢ 0 + k + 1 = k + 1` |
| `rw [ih]` | plus aucun but |

`ih` est l'hypothèse de récurrence : l'affirmation pour `k`, dont tu disposes pendant que tu
la démontres pour `k + 1`. Le dernier `rw` transforme le but en `k + 1 = k + 1` et le ferme,
puisque les deux membres sont maintenant identiques.

**Douze tactiques** ([`04_tactics.lean`](lean/04_tactics.lean) a une petite preuve pour
chacune ; chaque exemple de [`05_limits.lean`](lean/05_limits.lean) échoue, et la colonne
de droite cite Lean).

| Tactique | Ce qu'elle fait | Ce qu'elle ne peut pas faire |
|---|---|---|
| `rfl` | ferme `a = b` quand le calcul des deux membres donne la même chose | raisonner : sur `0 + n = n`, Lean dit « The left-hand side `0 + n` is not definitionally equal to the right-hand side `n` » (le membre de gauche n'est pas égal par définition à celui de droite : `+` calcule sur son second argument, et `n` est inconnu) |
| `intro` | pour démontrer `A → B` ou « pour tout x », suppose `A` ou prend un `x`, et lui donne un nom | quoi que ce soit quand le but n'a pas cette forme |
| `exact` | fournit la preuve entière | s'adapter : une preuve de `p ∧ q` pour le but `q ∧ p` est un « Type mismatch » (types incompatibles) |
| `apply` | le but est la conclusion d'un fait connu : démontrer à la place les hypothèses de ce fait | trouver le fait pour toi |
| `constructor` | sépare un but fait de plusieurs parties (∧, ↔, ∃) en ces parties | choisir le côté d'un ∨ (elle prend le premier) |
| `cases` | décompose une hypothèse, avec un but par façon dont elle a pu être obtenue | te donner une hypothèse de récurrence |
| `induction` | un but pour zéro, un pour `n + 1` avec l'affirmation pour `n` à disposition | choisir la variable, ou renforcer l'affirmation, à ta place |
| `rw` | réécrit le but avec une équation, de gauche à droite | réécrire ce qui n'y est pas : « Did not find an occurrence of the pattern » (aucune occurrence du motif) |
| `simp` | réécrit avec un grand ensemble de faits de simplification jusqu'à ce que plus rien ne change | continuer quand aucun fait ne s'applique : « `simp` made no progress » (n'a pas avancé) |
| `omega` | décide l'arithmétique linéaire sur les entiers et les entiers naturels | multiplier deux inconnues : sur `a * b = b * a`, « omega could not prove the goal » (n'a pas pu démontrer le but) |
| `decide` | évalue une affirmation sans variables | s'exécuter quand une variable gêne : « Expected type must not contain free variables » (pas de variables libres permises) |
| `grind` | combine disjonctions de cas, égalités et faits connus, à la manière d'un solveur SMT | se lancer dans une récurrence : elle échoue sur 2 · (0 + 1 + ... + n) = n (n + 1) |

`grind` est la plus forte des douze. La section 3 mesure à quel point.

**Sur quoi repose une preuve vérifiée** ([`06_trust.lean`](lean/06_trust.lean)).
`#print axioms` liste tous les axiomes sous un théorème, aussi profonds soient-ils :

```lean
#print axioms and_swap          -- 'and_swap' does not depend on any axioms
#print axioms excluded_middle   -- 'excluded_middle' depends on axioms: [propext, Classical.choice, Quot.sound]
```

Ces trois-là sont les axiomes standard de Lean : deux propositions qui s'impliquent l'une
l'autre sont égales (`propext`), une règle sur les types quotients (`Quot.sound`), et le
choix (`Classical.choice`), qui donne « p ou non p » pour tout p. Une preuve peut reposer
sur eux, et sur rien d'autre. Trois façons pour une « preuve » de ne rien valoir, avec ce
que dit Lean :

1. **`sorry`** ferme n'importe quel but. Lean avertit, et la liste des axiomes le montre.

   ```lean
   theorem fermat (a b c n : Nat) (ha : 0 < a) (hb : 0 < b) (hn : 2 < n) :
       a ^ n + b ^ n ≠ c ^ n := by
     sorry
   ```
   ```
   warning: declaration uses `sorry`
   'fermat' depends on axioms: [sorryAx]
   ```

2. **Un axiome ajouté.** Celui-ci rend tout démontrable.

   ```lean
   axiom anything (p : Prop) : p

   theorem one_eq_two : (1 : Nat) = 2 :=
     anything _
   ```
   ```
   'one_eq_two' depends on axioms: [anything]
   ```

3. **Un mauvais énoncé.** Aucune ruse, aucun axiome, et le noyau a raison de l'accepter.
   `Nat` n'a pas de nombres négatifs, donc sa soustraction s'arrête à zéro :
   `#eval (2 : Nat) - 5` affiche `0`.

   ```lean
   -- "However much you spend, your balance is never negative."
   theorem never_in_debt (income spending : Nat) : income - spending ≥ 0 :=
     Nat.zero_le _
   ```
   ```
   'never_in_debt' does not depend on any axioms
   ```

   Le théorème est vrai et ne dit rien des dettes. Seul un lecteur peut repérer celui-ci.

Les deux premières, un programme peut les repérer, et le vérificateur de la section 3 le
fait.

## 3 · Un petit modèle face au vérificateur

**Les énoncés ne sont pas de nous.** Un jeu de test choisi par celui qui fait passer le test
est suspect, et plus encore quand c'est un modèle de langage qui l'a choisi. Les 72 énoncés
viennent donc de deux listes publiques que nous n'avons pas écrites, chacune prise en entier
([`data/SOURCES.md`](data/SOURCES.md) donne les dépôts, les commits et les licences) :

- **Liste P, 43 énoncés** : tous les exercices qui demandent une preuve dans les chapitres « Propositions and Proofs » (25) et « Quantifiers and Equality » (18) du livre *Theorem Proving in Lean 4*. De la logique avec et, ou, non, pour tout, il existe : `p ∧ q ↔ q ∧ p`, `¬(p ↔ ¬p)`, `(∃ x, p x → r) ↔ (∀ x, p x) → r`.
- **Liste N, 29 lemmes** : tous les niveaux de quatre mondes du Natural Number Game (le jeu des entiers naturels) : Addition (5), Multiplication (9), Power (puissance, 9 sur 10) et Advanced Addition (addition avancée, 6). Ils portent sur `MyNat`, des entiers naturels faits à la main, si bien que rien de ce que Lean sait de ses propres nombres ne s'applique : `a + b = b + a`, `(a + b) ^ 2 = a ^ 2 + b ^ 2 + 2 * a * b`.

Deux éléments ont été écartés. Un exercice du livre demande huit définitions, pas des
preuves : un vérificateur n'y a donc rien à accepter. Le dernier niveau de Power est le
dernier théorème de Fermat, que le jeu ferme avec une tactique qui démontre n'importe
quoi ; nous n'en avons pas de preuve en Lean de base.

Ce qu'il nous restait à choisir : la façon d'écrire chaque énoncé en Lean de base (les lignes
`variable` du livre sont devenues des paramètres liés ; le `MyNat` du jeu garde l'addition, la
multiplication et la puissance opaques derrière six axiomes, le nôtre les définit
récursivement et démontre les six, donc aucun axiome n'est ajouté) ; les faits que chaque
prompt fournit ; le prompt ; les bras ; et la liste du plancher. Chaque énoncé a une preuve
de référence, écrite par nous, qui passe le vérificateur décrit plus bas
([`data/reference_proofs.json`](data/reference_proofs.json)), ce qui montre que les 72 peuvent
être démontrés avec ce qu'offre le prompt. Aucun prompt ne les lit. Les deux listes, avec
leurs solutions, sont partout sur le web. Le modèle les a peut-être vues ; une réussite ici
peut être un souvenir.

**Le vérificateur.** Un fichier Lean peut exécuter n'importe quel programme pendant sa
compilation, et la preuve vient d'un modèle : c'est du code non fiable.
[`python/src/lean_check.py`](python/src/lean_check.py) vérifie un candidat par couches :

1. Le modèle écrit un bloc de tactiques et rien d'autre. Notre script écrit toutes les autres lignes du fichier.
2. Un filtre retire les commentaires, puis refuse le bloc s'il contient un mot qui commence une nouvelle commande ou exécute du code (`theorem`, `axiom`, `end`, `open`, `macro`, `set_option`, `sorry`, `native_decide`, `IO`, ...), une commande en `#`, une chaîne de caractères, une tactique de recherche comme `exact?`, ou un caractère hors d'une courte liste.
3. Lean s'exécute : le binaire de la toolchain (la chaîne d'outils) elle-même, pas le lanceur `elan` (qui peut télécharger), sous le `sandbox-exec` de macOS, sans réseau, sans nouveau processus, sans aucune écriture de fichier, et avec des lectures limitées à la toolchain et au dossier propre à la vérification (ailleurs, les noms et les tailles des fichiers restent visibles ; leur contenu, non). Le processus parent le tue au bout de 20 s, au-delà de 1.5 Go de mémoire ou au-delà de 4 Mo de sortie.
4. Le verdict n'est `proved` que si tout est réuni : code de sortie 0 ; aucune erreur ; aucun avertissement `sorry` ; et un rapport d'axiomes, à la ligne où notre script a écrit `#print axioms`, sur le nom que notre script a choisi, qui ne liste rien hors des trois axiomes standard.

Toute autre issue a son propre statut : `error` (avec le premier message de Lean),
`screened`, `timeout`, `sorry`, `axioms`.
[`tests/test_checker.py`](python/tests/test_checker.py) attaque chaque couche. Il envoie des
blocs que le filtre doit refuser, du texte passé directement à Lean en contournant le filtre,
et des évasions par les fichiers, les processus et le réseau qui contournent les deux.
Chaque évasion est aussi lancée une fois sans profil de bac à sable, et là elle réussit : les
tests mordent donc vraiment. Les [notes de labo](#notes-de-labo) en donnent la liste complète.

Les couches ne se valent pas. Le bac à sable a tenu sans filtre devant lui. Le verdict, non :
une fois le filtre enlevé, deux blocs font déclarer `0 = 1` démontré. Les deux utilisent un
`sorry` dont l'avertissement est désactivé. L'un définit ensuite une macro qui réécrit la
ligne `#print axioms` de notre script ; l'autre lance un second thread qui écrit un faux
rapport et arrête Lean avant le vrai. Ils agissent à l'intérieur de l'unique processus Lean
qui écrit le rapport, donc le rapport ne peut pas les exclure. Le filtre refuse chacun d'eux
sur plusieurs mots (`set_option`, `sorry`, `macro_rules`, l'accent grave, `#`, la chaîne de
caractères), et les tests gardent les deux comme une limite connue. Toutes les exécutions sont
passées par le filtre. C'est une défense en profondeur face au texte d'un modèle local, pas un
mur contre quelqu'un de décidé à sortir.

**Les bras.** Les mêmes 72 énoncés pour tous :

- **plancher** : pas de modèle. Onze preuves d'une ligne essayées dans l'ordre : `rfl`, `decide`, `simp`, `omega`, `grind`, `simp_all`, `intros; simp_all`, et pour la liste N quatre de plus qui passent les faits connus à `simp` et à `grind`, seules et après `induction` sur la dernière variable. La liste a été fixée avant toute exécution du modèle.
- **un tirage** : la première réponse du modèle.
- **six tirages** : six réponses indépendantes au même prompt ; l'énoncé est démontré si Lean en accepte une.
- **six essais avec retour** : jusqu'à six réponses à la suite ; chaque prompt après le premier contient le dernier essai et la première erreur de Lean. Le bras s'arrête à la première preuve.

Les deux derniers dépensent le même budget d'appels au modèle ; le premier des six tirages est
le bras à un tirage. Pour un lemme de la liste N, le prompt énumère tous les lemmes
précédents du jeu comme des faits que la preuve peut citer, tels qu'un joueur les aurait.
[`python/src/prompt.py`](python/src/prompt.py) contient tous les prompts : les règles de la
réponse, les tactiques de base par leur nom, les tactiques de Mathlib qui n'existent pas ici,
une ligne sur la syntaxe de Lean 4 face à celle de Lean 3, et trois exemples résolus qui ne
sont pas des énoncés du test.

**Ce que Lean a accepté.** Deux graines ; la bande est un bootstrap à 95% sur les 72 énoncés ;
la dernière colonne donne chaque graine
([`results/analysis.json`](results/analysis.json), `experiment_1`). Les numéros E plus bas
désignent des prévisions que nous avions versionnées avant les exécutions ; les
[notes de labo](#notes-de-labo) donnent les six de cette partie et leur bilan.

| Bras | Liste P, sur 43 | Liste N, sur 29 | Total, sur 72 | Bande à 95% | Par graine |
|---|---|---|---|---|---|
| plancher : onze preuves d'une ligne, sans modèle | 38 | 24 | **62** | | |
| modèle, un tirage | 1.5 | 1 | **2.5** | 0 à 5.51 | 2, 3 |
| modèle, six tirages | 2.5 | 1 | **3.5** | 0.5 à 7.5 | 3, 4 |
| modèle, six essais avec l'erreur de Lean | 2 | 3 | **5** | 1 à 10 | 5, 5 |

![Énoncés démontrés par chaque bras, avec les bandes et les graines](figures/arms.png)

**Le plancher gagne, et de loin.** Onze preuves d'une ligne, sans modèle, démontrent 62 énoncés
sur 72 : 38 sur 43 dans la liste P et 24 sur 29 dans la liste N. `grind` à elle seule, sans
qu'on lui passe aucun fait, en ferme 37. Le meilleur bras du modèle en démontre 5 sur 72. Selon la graine,
les six tirages finissent 59 et 58 énoncés sous le plancher (E4). Le plancher manque dix
énoncés ; sur les deux graines et les deux bras, le modèle n'a démontré aucun de ces dix (E5).
Chaque énoncé que le modèle a démontré, le plancher le démontre aussi.

Pour des énoncés qu'un débutant rencontre, ce qu'il faut battre, c'est donc l'automatisation
propre à Lean de base, et ce modèle en est très loin. Un modèle qui démontre ces énoncés ne
prouve rien par ce seul fait : la plupart cèdent à un seul mot.

**Pourquoi le modèle échoue.** Sur les 864 réponses du bras à six tirages, Lean en a accepté 30.
Le filtre en a refusé 3 et 6 ont été arrêtées à 20 secondes, ces dernières toutes avec la graine 1 (E6 ; la
machine était occupée et aucune n'était une preuve lente : voir les
[notes de labo](#notes-de-labo)) ; 14% ont tourné en boucle jusqu'au plafond de 192 tokens. Ce
que Lean a dit des autres :

![Ce que Lean a dit de chaque réponse du bras à six tirages](figures/errors.png)

Deux habitudes en expliquent une grande partie.

- **`intro` sur un « si et seulement si ».** 25 des énoncés ont la forme `A ↔ B`. Pour en démontrer un, on commence par le couper en deux (`constructor`). Le modèle commence par `intro h`, comme si c'était `A → B`, et Lean répond « There are no additional binders » (il n'y a plus rien à introduire). Cette seule erreur met fin à 155 de ses 300 réponses sur ces énoncés, et le bras à six tirages a démontré 1 des 25. `grind` en ferme 22.
- **Lean 3.** 202 des 864 réponses portent une marque de Lean 3, la version précédente et incompatible du langage : une virgule en fin de ligne, `assume`, `split`, `λ`. Le prompt a une ligne contre chacune. Un modèle généraliste a lu bien plus de Lean 3 que de Lean 4.

Le message le plus fréquent, « Did not find an occurrence of the pattern », est d'une troisième
espèce : une réécriture avec un fait qui ne convient pas au but, comme `rw [add_zero]` (qui
réécrit `a + 0`) sur le but `0 + n = n`.

Les six tirages d'un énoncé diffèrent par leur texte (4.94 blocs distincts sur six, en
moyenne) et presque pas par leur issue : sur 144 paires énoncé-graine, 137 n'ont aucun tirage
accepté et 4 en ont trois ou plus. Ou bien le modèle sait démontrer un énoncé, ou bien il ne sait
pas ; tirer encore n'y change pas grand-chose. La section 4 y revient.

**L'erreur de Lean aide-t-elle ?** Sur les mêmes énoncés, six essais avec retour contre six
tirages : la différence est de +1.5 énoncé (bande de -1 à +5 ; par graine +2, +1). C'est en
deçà des +4 que nous accordions à la chance (E3), et la bande atteint zéro : avec des nombres
aussi petits, le gain ne se distingue pas de la chance. Il n'est pourtant pas sans structure. Avec les
deux graines, le bras avec retour a démontré les cinq mêmes énoncés, et deux d'entre eux,
toujours les mêmes, `0 + n = n` et `1 * m = m`, n'ont jamais été démontrés par six tirages, avec
aucune des deux graines. Ses 10 preuves sont venues à l'essai 1 (6), 2 (1), 3 (3). Un cas, avec
la graine 0, montre ce que le message peut faire. Pour `0 + n = n`, le modèle a d'abord écrit
`rw [add_zero]` ; Lean a répondu que le motif `?a + 0` n'est pas dans `0 + n = n` ; le deuxième
essai était une récurrence derrière une ligne de Lean 3, `intro n,` ; le troisième a retiré cette
ligne et a été accepté. Et voici ce que le message fait le plus souvent : sur les 677 essais qui ont suivi un
refus, 214 répètent le bloc refusé caractère pour caractère.

**Non mesuré :** un modèle plus grand, ou entraîné sur Lean ; d'autres prompts ; plus de six
tirages ; et si une preuve que le modèle a bien trouvée venait d'un raisonnement ou du souvenir
d'une page qu'il a lue.

**Ce qui a changé par rapport au plan.** Les durées de l'essai pilote ont ramené le plan à six
tirages, six essais et deux graines avant que les prévisions soient écrites. Pendant que la graine 1
tournait, d'autres tâches ont occupé la machine. Ses exécutions se sont faites dans un autre ordre, et
44 vérifications de Lean ont été arrêtées à 20 secondes. Avec 180 secondes accordées après coup,
toutes se sont révélées de simples erreurs, et aucune n'était une preuve. 24 sixièmes essais de son bras avec retour
ont été faits sans le message de Lean. Les [notes de labo](#notes-de-labo) donnent le détail.

**La réponse de la partie 1.** Les sections 1 à 3 répondent à la première question du
module. Avec un vérificateur, un modèle de 4 milliards de paramètres sur un ordinateur portable
a démontré 5 énoncés sur 72, et onze preuves d'une ligne sans modèle en ont démontré 62. Le
modèle en a démontré moins que prévu (E1, E2). La [partie 2](PART-2.md) aborde la seconde
question : ce qui change quand de nombreuses copies travaillent en même temps. Lis-la maintenant
ou lors d'une autre séance.

## Ce que cela montre, et ce que cela ne montre pas

Sur 72 énoncés qu'un débutant rencontre, un modèle généraliste de 4 milliards de paramètres, sur un
ordinateur portable, en a démontré 3.5 avec six tirages et 5 avec six essais et l'erreur de Lean. Onze
preuves d'une ligne sans modèle en ont démontré 62.

C'est le vérificateur qui a tout porté. Une vérification coûte environ une seconde, et comme rien ne passe
sans elle, toutes les autres pièces pouvaient se tromper autant qu'elles voulaient : ici, un modèle refusé
97% du temps.

Cela ne montre pas :

- **quoi que ce soit sur les grands modèles, ou les modèles entraînés à démontrer.** C'est un seul petit modèle généraliste (4 milliards de poids sur 4 bits), Lean de base sans Mathlib, et des énoncés qu'un débutant rencontre. Rien ici ne mesure un système de frontière.
- **une seconde graine dans les conditions de la première.** La graine 1 a partagé la machine avec d'autres tâches. Ses tirages sont ce qu'ils auraient été, puisque les graines aléatoires de chaque exécution sont fixées par son nom, et chaque vérification arrêtée par le délai a été refaite ; mais aucune durée de la graine 1 ne se compare à celles de la graine 0, ses exécutions se sont faites dans un autre ordre, et 24 sixièmes essais de son bras avec retour ont été faits sans le message de Lean.
- **du raisonnement plutôt que du rappel.** Les deux listes d'énoncés sont publiques, avec leurs solutions, et un modèle peut les avoir mémorisées. Avec si peu de preuves, le souci est mince ici ; il ne le serait pas pour un modèle qui réussit.
- **beaucoup de précision.** Deux graines ; les bandes sont larges ; le prompt était le nôtre, et un autre prompt pourrait faire bouger le nombre du modèle. Celui du plancher ne bougerait pas.

## Lancer

```bash
cd modules/36-proofs-a-machine-can-check/python
```

```bash
uv sync
```

Lean s'installe avec `elan`, son gestionnaire de versions. La toolchain est épinglée dans
[`lean/lean-toolchain`](lean/lean-toolchain) ; `elan` la télécharge la première fois que `lean` tourne dans
ce dossier.

```bash
brew install elan-init
```

```bash
elan toolchain install leanprover/lean4:v4.36.0
```

| Besoin | Taille | Où |
|---|---|---|
| Lean 4.36.0 (de base seulement : ni Mathlib, ni projet Lake) | 638 Mo à télécharger, 3.0 Go sur le disque | `~/.elan/toolchains/` |
| `mlx-community/Qwen3-4B-Instruct-2507-4bit`, révision `50d42775` | 2.1 Go | cache de Hugging Face ; sections 3 et 4 seulement |
| L'environnement Python | 0.4 Go | `python/.venv` |
| Les énoncés | | versionnés : [`data/`](data/), avec sources et licences dans [`data/SOURCES.md`](data/SOURCES.md) |
| Les journaux d'exécution | 3.7 Mo | versionnés : `results/runs/` |

Les sections 1 et 2 n'ont besoin d'aucun modèle. Sans Lean, les tests qui compilent des fichiers Lean sont
sautés et disent pourquoi ; rien n'est jamais déclaré démontré sur une machine qui ne peut pas le vérifier.

Le modèle est Qwen3-4B-Instruct-2507 (Apache-2.0) avec des poids sur 4 bits, qui tourne sur MLX avec
`mlx-lm` : le même que celui du module 35. C'est un petit modèle généraliste, pas un modèle entraîné à
démontrer. Aucune clé d'API n'a servi, nulle part : chaque appel au modèle et chaque vérification de Lean
tourne sur le Mac.

**Le garde-fou du portable.** MLX n'a pas de plafond de mémoire : les scripts se contentent donc de mesurer.
Chaque exécution du modèle passe par `src/run_all.py`, sous une seule horloge avec un arrêt forcé à
118 minutes et un seul fichier verrou, pour que deux tâches de modèle ne partagent jamais le GPU de ce Mac.
Les exécutions ont pris 118.44 des 120 minutes permises. La graine 0 avait la machine pour elle seule ; la
graine 1 l'a partagée avec d'autres tâches. Les [notes de
labo](#notes-de-labo) donnent les durées et disent ce que la charge a fait.

Les sections 1 et 2, sans modèle :

```bash
uv run python src/kernel.py
```

```bash
uv run python src/search.py
```

```bash
uv run python src/lean_ladder.py
```

Reconstruis tous les chiffres des sections 3 et 4, le bilan des prévisions et les figures à partir des
journaux versionnés, sans modèle et sans Lean :

```bash
uv run python src/analyse.py
```

```bash
uv run python src/figures.py
```

Le plancher à nouveau (une minute, Lean seulement) :

```bash
uv run python src/prove.py floor
```

Les vérifications que les exécutions ont arrêtées à 20 secondes, redonnées à Lean (Lean seulement) :

```bash
uv run python src/recheck.py
```

Les exécutions du modèle à nouveau, toutes sous une seule horloge. Chacune reprend à partir de son journal :
supprime donc `results/runs/clock.json` et les journaux des exécutions que tu veux recommencer :

```bash
caffeinate -i uv run python src/run_all.py
```

```bash
uv run python src/progress.py
```

## Exercices

Des squelettes avec `# TODO(you):` ou `sorry` se trouvent dans [`exercises/`](exercises/) ; les solutions de
référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire avant de lancer, et aucun n'a
besoin du modèle.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_kernel.py`** : écris les trois règles pour *ou* dans le vérificateur en Python. Puis une preuve de « A ou B, et non A, donnent B » que le noyau refuse : prédis quel pas est faux, et répare-la.
- **(b) `exercise_b_proofs.lean`** : cinq `sorry` à remplir. Prédis d'abord lesquels des cinq la tactique `grind` ferme à elle seule.

L'exercice (c), sur le front prêt et le tableau d'attribution, est dans la
[partie 2](PART-2.md#exercises).

## Tests

```bash
uv run pytest
```

203 tests, sans modèle. Ils vérifient : les règles du noyau et qu'il refuse les preuves fausses ; que chaque
fichier Lean compile et dit ce que la leçon cite ; les attaques contre le vérificateur listées dans les notes
de labo ; les énoncés (les nombres face aux sources, le graphe, que les 72 preuves de référence passent et
qu'aucun prompt n'en contient une) ; les trois solutions ; et les résultats : que chaque journal est entier et
se rejoue (les choix du tableau, la bibliothèque que chaque prompt a vue, le prompt de chaque nouvel essai), que
les nombres et les courbes du modèle se recalculent, que chaque preuve que les journaux disent démontrée passe
Lean à nouveau, que chaque vérification arrêtée à 20 secondes a été redonnée à Lean, que les exécutions sont
restées dans le budget de temps et de mémoire, que le fichier des prévisions est tel que le premier commit l'a
laissé, et que les chiffres des deux parties correspondent au JSON ; et l'explorable et le quiz : que les chiffres de
la page sont ceux des résultats, et que son simulateur donne les courbes du modèle Python. Sans Lean, les tests
qui en ont besoin sont sautés et le disent.

## Pour aller plus loin

- La section 3 nomme les deux erreurs les plus courantes du modèle. Ajoute au prompt une ligne pour chacune, écris de nouvelles prévisions et recompte.
- Mets à la place un modèle entraîné sur des preuves Lean, et garde le vérificateur, les énoncés et les bras.
- Montre au bras avec retour l'état du but à l'endroit de l'erreur, pas le message d'erreur seul.
- Limite Lean par le temps de processeur, pas par le temps écoulé, pour qu'une machine occupée ne puisse pas transformer une réponse en délai dépassé.
- Ajoute Mathlib. `ring`, `linarith` et `aesop` relèvent encore le plancher ; trouve les énoncés qui y survivent.

## Bilan : tu sais maintenant…

- dire ce qu'est une preuve formelle et ce que fait un noyau, et écrire la règle d'un connecteur ;
- expliquer « les propositions comme types » sur trois exemples ;
- nommer les trois choses auxquelles tu fais encore confiance quand Lean dit oui, et montrer un théorème vérifié qui ne vaut rien ;
- lire un état du but, et dire ce que chacune des douze tactiques ne peut pas faire ;
- énumérer ce qui doit être vrai pour que la preuve d'un modèle compte, et comment chaque couche du vérificateur peut être attaquée ;
- dire pourquoi il faut affronter un plancher bon marché, et lire le nombre d'un bras avec sa bande.

## Suite

[Partie 2](PART-2.md). Une seule copie du modèle a démontré peu de choses. La partie 2 en met une à huit sur
29 lemmes qui s'appuient les uns sur les autres, et demande ce qu'on gagne avec plus d'agents.

## Liens

- Avigad, de Moura, Kong, Ullrich et contributeurs, [Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/) ([source](https://github.com/leanprover/theorem_proving_in_lean4), Apache-2.0) : le livre d'où vient la liste P, et l'endroit où apprendre Lean
- [The Natural Number Game](https://adam.math.hhu.de/#/g/leanprover-community/nng4) ([source](https://github.com/leanprover-community/NNG4), Apache-2.0) : la liste N ; joues-y avant de lire ses preuves
- [Lean](https://lean-lang.org/) · [elan](https://github.com/leanprover/elan), son gestionnaire de versions
- de Moura et Ullrich, [The Lean 4 Theorem Prover and Programming Language](https://doi.org/10.1007/978-3-030-79876-5_37), CADE 28 (2021)
- de Bruijn, [The mathematical language AUTOMATH, its usage, and some of its extensions](https://doi.org/10.1007/BFb0060623), Symposium on Automatic Demonstration (Versailles, décembre 1968), Lecture Notes in Mathematics 125 (1970)
- Howard, « The formulae-as-types notion of construction », dans *To H. B. Curry: Essays on Combinatory Logic, Lambda Calculus and Formalism* (1980) ; écrit en 1969
- Gonthier, [Formal Proof: The Four-Color Theorem](https://www.ams.org/notices/200811/tx081101382p.pdf), Notices of the AMS 55(11) (2008)
- Hales et al., [A formal proof of the Kepler conjecture](https://doi.org/10.1017/fmp.2017.1), Forum of Mathematics, Pi 5 (2017)
- [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notes de labo

### Le garde-fou du portable et les durées

**Le garde-fou du portable.** MLX n'a pas de plafond de mémoire : les scripts se contentent donc de mesurer.
Chaque exécution du modèle passe par `src/run_all.py` : une seule horloge, gardée dans
[`results/runs/clock.json`](results/runs/clock.json), avec un arrêt forcé à 118 minutes ; et un seul fichier
verrou, pour que deux tâches de modèle ne partagent jamais le GPU de ce Mac. Chaque exécution complète son journal
au fur et à mesure et reprend à partir de lui. Les exécutions ont pris 118.44 des 120 minutes permises, en deux
lancements. Le second lancement, de la minute 60 à la fin, a eu un pic de 1.74 Go de mémoire du processus et de
4.86 Go de mémoire Metal. Le premier a été arrêté par un signal (voir « Ce qui a changé par rapport au plan ») et
n'a donc écrit aucun relevé : son pic n'a pas été mesuré. Il a fait tourner les mêmes lots de six que le second ; le
test de durée fait avant les exécutions, avec des lots de huit, avait eu des pics de 2.01 et 4.81 Go. L'essai
pilote, sur dix énoncés, a donné son premier relevé 36 secondes après le premier appel au modèle
([`results/pilot.json`](results/pilot.json)).

| Étape | Minutes, graine 0 | Minutes, graine 1 | Graine 1 sur graine 0 |
|---|---|---|---|
| six tirages, 72 énoncés | 9.09 | 17.18 | 1.89 |
| six essais avec retour | 10.95 | 22.08 | 2.02 |
| swarm-1 | 7.11 | 6.31 | 0.89 |
| swarm-4 | 4.22 | 5.4 | 1.28 |
| le juge sur le journal de swarm-4 | 1 | 1.15 | 1.15 |
| judge-4 et l'audit de Lean | 4.4 | 6.11 | 1.39 |
| swarm-2 | 4.64 | 6.6 | 1.42 |
| swarm-8 | 4.1 | 4 | 0.98 |
| noclaim-4 | 4.1 (coupé) | pas lancé |  |

Les essaims et le juge sont les exécutions de la partie 2. Les étapes de la graine 1 sont listées dans l'ordre de la graine 0 ; elles ont tourné dans un autre, et son bras à
six tirages contient un arrêt et un redémarrage du script (voir « Ce qui a changé par rapport au plan »).

La graine 0 avait la machine pour elle seule. La graine 1, non : à partir de la minute 46 environ, d'autres tâches
occupaient tous les processeurs, avec une charge moyenne de 14 à 48 sur 10 cœurs
([`results/runs/machine_load.log`](results/runs/machine_load.log), relevée à partir de la minute 56). Avec la
graine 0, une réponse prenait 1.2 s dans un lot de six et une vérification de Lean 0.8 s en médiane, 5.2 s au plus.
Avec la graine 1, une réponse prenait 2.1 s et une vérification 1.7 s en médiane, avec 100 vérifications au-delà de
10 s. « Ce qui a changé par rapport au plan », plus bas, dit ce que cela a fait aux exécutions. Mesuré sur un
Apple M5 avec 16 Go, MLX 0.32.4, mlx-lm 0.32.2, Lean 4.36.0.

### Les attaques contre le vérificateur

[`tests/test_checker.py`](python/tests/test_checker.py) attaque chaque couche. À travers le filtre : 58 blocs qu'il
doit refuser et 14 preuves ordinaires qu'il doit laisser passer, et chaque mot qui commence une commande dans la
table de Lean 4.36 lui-même doit être sur la liste du filtre. En contournant le filtre, par du texte passé
directement au lanceur : `sorry`, y compris avec son avertissement désactivé ; `native_decide`, qui laisse un
axiome à lui ; un axiome ajouté après la preuve ; un second théorème du même nom dans un espace de noms resté
ouvert ; un axiome nommé `Evil.propext` ; un faux rapport d'axiomes affiché avant `#exit` ; une preuve qui ne finit
jamais ; un tableau de 2.4 Go. En contournant les deux : écrire un fichier dans le dossier personnel, en lire un, en
lister ou en supprimer un, lire le dossier d'une autre vérification, démarrer un processus ou Lean lui-même, ouvrir
un socket, envoyer un datagramme, résoudre un nom. Chacune de ces évasions est aussi lancée une fois sans profil de
bac à sable, et là elle réussit : les tests mordent.

La relecture qui a trouvé la limite connue de la section 3 a aussi trouvé des mots que le filtre avait laissés
passer : `∎`, qui ferme un but comme le fait `sorry` (l'avertissement et la liste des axiomes le repéraient quand
même), et quelques commandes rares comme `recall`. Le filtre refuse maintenant chaque mot qui commence une commande,
et il donne à chaque bloc des journaux la réponse qu'il avait donnée pendant les exécutions : aucun verdict
enregistré ne change donc.

### Le bilan des prévisions

Écrites et versionnées avant les exécutions
([`results/expectations.json`](results/expectations.json)) ; évaluées par `src/analyse.py` dans
[`results/scored.json`](results/scored.json) sur les graines 0 et 1 : 7 tenues, 5 manquées. Les six de cette
partie sont ci-dessous : 4 tenues, 2 manquées. Les
[notes de labo de la partie 2](PART-2.md#the-expectations-scored) contiennent les six autres.

| | Prévu, écrit avant les exécutions | Mesuré | |
|---|---|---|---|
| E1 | Un seul coup : les énoncés démontrés par le premier tirage, moyenne des deux graines, entre 3 et 12 sur 72. | 2.5 sur 72 (par graine 2, 3 ; bande de 0 à 5.51) | **manquée** |
| E2 | Six tirages : les énoncés démontrés par au moins un des six, moyenne des graines, entre 8 et 22 sur 72, et au moins 1.5 fois le nombre obtenu en un seul coup. | 3.5 sur 72 (par graine 3, 4 ; bande de 0.5 à 7.5) ; 1.4 fois le nombre obtenu en un seul coup | **manquée** |
| E3 | Retour contre tirages à budget égal : retour moins tirages, moyenne des graines, d'au plus +4 énoncés. Le message d'erreur de Lean n'apporte à un petit modèle aucun gain que nous puissions distinguer du bruit. | retour moins tirages : +1.5 énoncé (bande de -1 à +5) | **tenue** |
| E4 | Le plancher gagne : avec chaque graine, les six tirages démontrent au moins 35 énoncés de moins que les 62 du plancher. | les 62 du plancher moins les six tirages, par graine : [59, 58] | **tenue** |
| E5 | Au-delà du plancher : sur les deux graines et les deux bras du modèle, le modèle démontre au plus 3 des 10 énoncés que le plancher manque. | 0 sur les 10 : [] | **tenue** |
| E6 | Au plus 5% des réponses du bras à six tirages sont refusées par le filtre et au plus 2% finissent en délai dépassé. | filtrées 0.4%, délais dépassés 0.7% sur 864 réponses | **tenue** |

### Ce qui a changé par rapport au plan

Avant que les prévisions soient écrites : les durées de l'essai pilote
mettaient le premier plan (huit tirages, huit essais, trois graines) au-delà du temps permis ; les deux bras sont donc
passés à six et les graines à deux ; le plafond des réponses est passé de 400 tokens à 192, car une réponse qui atteint
le plafond est une boucle et fixe la durée de tout son lot ; et un lot est passé de 8 prompts à 6 à cause de la
mémoire. Le fichier des prévisions note chacun de ces changements.

Après, trois choses, avec une seule cause : pendant que la graine 1 tournait, d'autres tâches ont occupé la machine
(voir « Le garde-fou du portable et les durées » plus haut). Deux sont ici. La troisième, une exécution
supplémentaire coupée avant la fin, est dans les [notes de labo de la partie 2](PART-2.md#noclaim-4).

- **L'ordre de la graine 1.** Son bras à six tirages prenait deux fois plus de temps que celui de la graine 0 (17.2 minutes au final, contre 9.1), et à ce rythme l'ordre prévu ne pouvait pas finir sous le plafond. À la minute 60, pendant ce bras et avant qu'aucun autre résultat de la graine 1 n'existe, nous avons arrêté le script et l'avons relancé sur la même horloge avec le reste de la graine 1 dans un nouvel ordre : swarm-4, les deux exécutions du juge, swarm-8, swarm-1, swarm-2, et en dernier le bras avec retour. Ce bras est le plus coûteux et était le moins susceptible de changer un verdict : E3 n'échoue que si, avec la graine 1, le retour démontre au moins sept énoncés de plus que six tirages, et avec la graine 0 il en a démontré deux de plus. L'ordre ne change les tirages d'aucune exécution : les graines aléatoires de chacune sont fixées par son nom. Finalement, la charge a coûté moins que ce qu'elle laissait craindre : toutes les exécutions prévues des deux graines se sont terminées en entier, le bras avec retour en dernier, à la minute 114 sur les 118.
- **Délais dépassés.** Le vérificateur arrête Lean après 20 secondes de temps écoulé. Aucune vérification de la graine 0 n'a pris plus de 5.2 s. Avec la graine 1, tous les processeurs étant pris, 44 vérifications ont été arrêtées à 20 s. Nous avons laissé le plafond et les journaux tels quels, et, les exécutions finies, avons redonné chacun de ces blocs à Lean avec 180 secondes ([`python/src/recheck.py`](python/src/recheck.py), [`results/timeouts.json`](results/timeouts.json)) : chacun est une erreur ordinaire, que Lean signale en une seconde ou deux, et aucun n'était une preuve. Six sont tombés dans le bras à six tirages de la graine 1, où rien ne lit la réponse de Lean à part le décompte. Les 38 autres sont tombés dans le bras avec retour de la graine 1, à ses deux derniers essais (24 cinquièmes essais sur 67 et 14 sixièmes sur 67), quand la machine manquait de mémoire. Un cinquième essai arrêté a coûté son message au sixième : on a montré au modèle « over 20 s » (plus de 20 s) à la place de ce que Lean aurait dit, et aucun de ces 24 sixièmes essais n'a été accepté. Pour 34 énoncés, le bras avec retour de la graine 1 a donc eu moins de six essais informés. Aucun essai arrêté n'était lui-même une preuve. L'un de ces sixièmes essais aurait-il été accepté avec le message de Lean sous les yeux ? Nous ne pouvons pas le savoir ; avec les deux graines, toutes les preuves de ce bras étaient là au troisième essai.
