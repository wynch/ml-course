<!-- i18n: source=README.md sha256=93a56bb0954e -->
# Module 34 : Les prompts comme paramètres

Si les poids d'un modèle restent gelés, peut-on entraîner à leur place les mots
qu'on met devant lui, et cet entraînement se comporte-t-il comme un entraînement ?

Ce module traite l'instruction d'un prompt comme le paramètre d'un modèle gelé.
Un petit Qwen3 étiquette des questions selon le genre de chose qu'elles
demandent ; un programme fixe note ses réponses ; quatre optimiseurs réécrivent
l'instruction pour faire monter ce score sur 60 questions d'entraînement, tous avec
le même budget. Puis les instructions choisies affrontent 800 questions qu'elles
n'ont jamais vues. Il y a six sections :

1. **La tâche, les jeux de questions et l'évaluateur** : les types de questions de TREC, un modèle gelé, un score où la chance n'a aucune part.
2. **APE et OPRO à la main** : écrire des instructions à partir d'exemples ; laisser l'optimiseur lire l'historique de ses propres scores.
3. **Un « gradient » en texte** : une critique et une révision style TextGrad, avec un pas annulé quand il nuit.
4. **Une boucle style GEPA** : réfléchir sur quelques réponses, ne garder un enfant que s'il y fait mieux, tirer les parents d'un front de Pareto.
5. **Ce que montrent les exécutions** : les gains sur les questions mises de côté avec 3 graines, l'écart de surapprentissage et le bilan des prévisions.
6. **À la manière des bibliothèques** : la même tâche dans DSPy, réglée par son optimiseur GEPA.

Puis une section sur les maths : ce qui ressemble ici à la descente de gradient, et ce qui n'y ressemble pas.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré, ou d'un journal d'exécution de
[`results/runs/`](results/runs/), une ligne par événement. Nos prévisions ont été
écrites dans [`results/expectations.json`](results/expectations.json) avant les
exécutions ; les [notes de labo](#notes-de-labo) font le bilan de chacune.

Ce module fait partie du parcours 8, **Bien utiliser les modèles**. Lis-le après le
[module 22](../22-reasoning-at-test-time/README.md), qui dépensait plus de tokens
sur chaque question en gardant le prompt fixe ; ici, c'est le prompt qui bouge.
Il réutilise le modèle et l'installation MLX du module 22, et la lecture des
scores du token suivant vue au [module 05](../05-transformers-library/README.md).
Ensuite, le [module 21](../21-retrieval-and-memory/README.md) va chercher un passage
à faire lire au modèle.

**🕹 Interactif :** [Les prompts comme paramètres](../../explorables/34-prompts-as-parameters.html) :
cinq diapositives, une prédiction, n'importe laquelle des douze exécutions rejouée
événement par événement, et chaque instruction choisie avec son score de test par étiquette.

**✅ Quiz :** [10 questions](../../quizzes/34.html) : teste-toi une fois les sections lues.

## Objectifs

À la fin, tu sauras :

- traiter un prompt comme un paramètre : un modèle gelé, un évaluateur fixe, un jeu d'entraînement et un jeu mis de côté, un budget ;
- écrire APE, OPRO, un pas style TextGrad et une boucle style GEPA, chacun en moins de cent lignes ;
- comparer des optimiseurs à budget égal, sur plusieurs graines, avec des questions que la recherche n'a jamais vues ;
- mesurer de combien un score d'entraînement est trop optimiste, et dire pourquoi une recherche de prompt surapprend ;
- dire ce qu'un « gradient en texte » partage avec un gradient et ce qui lui manque ;
- lancer la même recherche avec DSPy.

## Mise en place

L'exécution d'un optimiseur prend environ 4 à 12 minutes, découpées en morceaux de
moins de cinq minutes ; l'analyse lit les journaux versionnés et n'a besoin d'aucun
modèle. Ce qu'il faut installer, les durées et la mémoire sont au début de
[Lancer](#lancer) ; deux problèmes corrigés avant les exécutions finales sont dans les
[notes de labo](#notes-de-labo).

## 1 · La tâche, les jeux de questions et l'évaluateur

**Deux modèles, deux rôles.** Le modèle de tâche, dont on règle le prompt, est
Qwen3-1.7B avec des poids sur 4 bits et la réflexion désactivée (le modèle du
module 22). L'optimiseur, qui écrit et révise les instructions, est
Qwen3-4B-Instruct-2507 avec des poids sur 4 bits ; il n'a pas de mode de réflexion.
Tous deux sont sous licence Apache-2.0 et tournent sur MLX avec `mlx-lm`. **Aucune
clé d'API n'a servi** : chaque appel tourne ici sur le Mac, donc les propositions sont
celles d'un modèle de 4 milliards de paramètres. Les articles cités plus bas rapportent
des résultats avec des modèles plus grands (par exemple, les chiffres phares de TextGrad
viennent de prompts réglés pour GPT-4o ; Yuksekgonul et al., 2024, résumé) ; nos chiffres
disent ce que ces méthodes font avec un optimiseur de 4 milliards de paramètres, pas ce
qu'elles font à cette échelle-là.

**Les données.** TREC (Li et Roth, 2002) demande pour chaque question quel genre de
réponse elle attend, avec six étiquettes générales : abbreviation, entity, description,
human, location, number (abréviation, entité, description, humain, lieu, nombre).
« Who wrote Hamlet? » (qui a écrit Hamlet ?) attend un humain ; « What is a fjord? »
(qu'est-ce qu'un fjord ?), une description ; « How tall is Everest? » (quelle est la
hauteur de l'Everest ?), un nombre. Les étiquettes suivent les règles propres au jeu de
données, qu'un lecteur ne peut pas deviner à partir de leurs seuls noms : une définition
est une description, mais une question qui demande une couleur ou un animal attend une
entité. C'est ce manque qu'une instruction peut combler. La fiche du jeu de données
n'indique aucune licence ; on le télécharge depuis le Hub et on ne versionne que les
questions citées par les journaux et les instructions.

[`src/task.py`](python/src/task.py). Le prompt a un cadre fixe et une seule partie
libre, l'instruction :

```
user:      <instruction>

           Question: <the question>
           Reply with one word: abbreviation, entity, description, human, location or number.
assistant: <think>

           </think>

           ▸ the scorer reads the next token here
```

**L'évaluateur n'échantillonne jamais.** Il lit les scores que le modèle de tâche donne
au token suivant, prend le premier token de chaque étiquette (avec ou sans majuscule) et
répond par l'étiquette dont le token a le score le plus haut. La même instruction
obtient toujours le même score : si le score change, c'est l'instruction qui a changé,
pas la chance. Les activations sont calculées en float32 : en bfloat16, les scores des
étiquettes d'une question (des log-probabilités, en nats, l'unité du logarithme naturel)
variaient de 2.25 au plus selon le lot (batch) où elle se trouvait (aucune réponse n'a
changé) ; en float32, de 0.15 au plus.

**Trois jeux de questions**, tous tirés une seule fois avec la graine 0 :

| Jeu | Questions | Source | Répartition des étiquettes | Qui le voit |
|---|---|---|---|---|
| entraînement | 60 | fichier d'entraînement de TREC | 10 par étiquette | les optimiseurs, sous forme de scores et d'erreurs |
| mis de côté | 300 | fichier d'entraînement de TREC, d'autres questions | 50 par étiquette | personne, jusqu'à la fin |
| test | 500 | fichier de test de TREC | celle du fichier | personne, jusqu'à la fin |

L'exactitude d'entraînement moins celle sur le jeu mis de côté, c'est le
**surapprentissage** : même source, même répartition, seules les questions diffèrent.
Le test ajoute un changement de répartition (celui de TREC a 138 descriptions et
9 abréviations) et de source.

**Le budget.** Chaque exécution peut noter **2 400 questions d'entraînement** :
40 passages complets sur les 60, ou plus de passages sur des lots plus petits. Une
instruction répétée est retrouvée en mémoire, pas notée à nouveau. Une fois le budget
dépensé, l'exécution garde l'instruction qui a la meilleure exactitude d'entraînement,
et c'est seulement alors qu'elle la note sur le jeu mis de côté et sur le test.

Deux instructions fixes donnent l'échelle ([`src/baseline.py`](python/src/baseline.py),
[`results/baseline.json`](results/baseline.json)) :

| Instruction | Mots | entraînement | mis de côté | test |
|---|---|---|---|---|
| référence (baseline) : « Classify the question by the type of its answer. » (classe la question selon le type de sa réponse) | 9 | 60.0% | 55.3% | 49.0% |
| écrite à la main d'après les définitions des étiquettes de TREC, avant toute exécution | 106 | 68.3% | 58.3% | 56.0% |

Chaque exécution part de la référence. Celle-ci montre déjà un écart de 4.7 points
entre l'entraînement et le jeu mis de côté : 60 questions, c'est peu, et les deux jeux
diffèrent par hasard. L'écart d'une exécution ne compte qu'au-delà de celui-là. Sur le
test, la référence a raison sur 97% des questions de nombre et sur 3% des questions de
description : elle ne répond presque jamais « description ». Face à elle, l'instruction
écrite à la main gagne 77 questions de test et en perd 42. Le test des signes exact
demande quelle serait la probabilité d'un partage aussi inégal des désaccords si chacun
se jouait à pile ou face : p = 0.0017.

## 2 · APE et OPRO à la main

[`src/optimise.py`](python/src/optimise.py). Les deux font écrire les instructions par
le modèle optimiseur et les font juger par l'évaluateur ; ils diffèrent par ce qu'on
montre à l'optimiseur.

**APE** (Zhou et al., 2022) part des exemples et remonte à l'instruction. On montre à
l'optimiseur six questions d'entraînement étiquetées et on lui demande quelle instruction
une personne avait reçue pour les étiqueter ainsi. Cela donne 32 instructions, chacune
tirée de ses six exemples à elle ; toutes sont notées. Vient ensuite la seconde étape
d'APE : demander des reformulations des quatre meilleures, jusqu'à épuisement du budget.
Rien dans APE ne lit les erreurs.

**OPRO** (Yang et al., 2023) montre à l'optimiseur son propre historique : les 20
meilleures instructions jusque-là, chacune avec son exactitude d'entraînement, de la
moins bonne à la meilleure, plus trois questions étiquetées, et demande une nouvelle
instruction qui devrait les battre toutes. Quatre propositions par pas. L'historique des
scores joue le rôle d'une courbe de perte que l'optimiseur peut lire.

| Graine | APE : entraînement | mis de côté | test | OPRO : entraînement | mis de côté | test |
|---|---|---|---|---|---|---|
| 0 | 73.3% | 62.3% | 58.0% | 78.3% | 64.0% | 61.4% |
| 1 | 73.3% | 66.0% | 60.2% | 70.0% | 61.3% | 57.8% |
| 2 | 76.7% | 65.3% | 59.8% | 71.7% | 64.3% | 66.8% |
| moyenne ± écart type | 74.4 ± 1.9 | 64.6 ± 2.0 | 59.3 ± 1.2 | 73.3 ± 4.4 | 63.2 ± 1.6 | 62.0 ± 4.5 |

D'après [`results/analysis.json`](results/analysis.json) ; l'écart type porte sur les
3 graines. Les deux méthodes battent les 55.3% de la référence sur le jeu mis de côté et
ses 49.0% sur le test avec chaque graine, et les deux battent notre instruction écrite à
la main sur le jeu mis de côté.

**Où est passé le budget.** La meilleure instruction d'APE est apparue après 420, 2 100
et 2 340 de ses 2 400 questions : avec deux graines, la gagnante était une reformulation,
issue de la seconde étape. Celle d'OPRO est apparue après 240, 360 et 360, et au moins
les derniers 85% de son budget n'ont rien trouvé de mieux (figure ci-dessous, `found_at_calls`
dans l'analyse). L'optimiseur continuait de proposer, mais l'historique qu'il lisait
était déjà proche du plafond de ce qu'il savait écrire.

![Meilleure exactitude d'entraînement jusque-là selon le budget dépensé, 12 exécutions](figures/curves.png)

## 3 · Un « gradient » en texte

TextGrad (Yuksekgonul et al., 2024) construit une analogie avec la rétropropagation :
la critique d'une sortie par un LLM joue le rôle d'un gradient, et la révision qu'un LLM
fait en suivant cette critique joue le rôle d'un pas. Pryzant et al. (2023) avaient
appliqué la même idée aux prompts plus tôt, avec une recherche en faisceau (beam search)
sur les révisions. Notre pas, dans le même esprit et écrit de zéro :

1. Tire 12 questions d'entraînement ; garde celles où l'instruction actuelle se trompe.
2. **« Gradient »** : montre à l'optimiseur l'instruction et ces erreurs
   (question, réponse du modèle, bonne réponse) ; demande-lui ce qui les a causées dans
   l'instruction et comment elle devrait changer, sans la réécrire.
3. **« Pas »** : montre-lui l'instruction et la critique ; demande une réécriture.
4. Note la réécriture sur les 60 questions. **Ne la garde que si l'exactitude
   d'entraînement ne baisse pas** ; sinon, annule le pas.

L'étape 4 est de nous. Sans elle, une exécution est une marche aléatoire avec une dérive
de signe inconnu ; avec elle, la méthode est une montée de colline (hill climbing) sur des
propositions qu'une critique a orientées.

| Graine | entraînement | mis de côté | test | mots |
|---|---|---|---|---|
| 0 | 76.7% | 66.0% | **71.2%** | 152 |
| 1 | 75.0% | 69.0% | 66.4% | 190 |
| 2 | 78.3% | 69.7% | 51.6% | 154 |
| moyenne ± écart type | 76.7 ± 1.7 | 68.2 ± 2.0 | 63.1 ± 10.2 | 165 |

**La plupart des pas sont allés dans le mauvais sens.** Sur les 3 graines, la boucle a
fait 117 pas de révision. Par rapport à l'instruction dont chaque révision partait, 12 ont
fait monter l'exactitude d'entraînement, 4 l'ont laissée égale (gardées, comme la règle le
permet) et 101 l'ont fait baisser et ont été annulées (panneau de gauche ci-dessous ;
`raised`, `tied` et `worse` dans l'analyse). La comparaison n'est pas tout à fait juste
pour la critique : elle a vu les erreurs parmi environ 12 questions, et la révision a été
jugée sur les 60. Reste qu'un pas de gradient assez petit fait baisser la perte sur le lot
dont il vient ; la plupart de ces révisions n'ont même pas aidé sur le jeu entier.

**La boucle a copié des questions d'entraînement dans la règle.** Les gagnantes font de 152 à
190 mots et citent des questions d'entraînement en exemple : 1 à 2 de ces exemples par exécution
ont une suite de cinq mots en commun avec une question d'entraînement, et aucun avec une question
mise de côté ou de test (`quotes` dans l'analyse). L'instruction de la graine 0 cite
« What is a Cartesian Diver? » (qu'est-ce qu'un ludion ?) en entier. Elle dit aussi au modèle que « Who was the Prophet of Medina? » (qui était le prophète de Médine ?) attend
un humain ; le jeu d'entraînement contient « Who is the Prophet of Medina ? », à un mot près. C'est
apprendre les exemples, pas la règle, et c'est une des sources de l'écart vu plus bas.

![À gauche : chaque révision style TextGrad, gardée ou annulée. À droite : chaque enfant style GEPA sur ses 6 questions](figures/steps.png)

## 4 · Une boucle style GEPA

GEPA (Agrawal et al., 2025) ajoute deux idées. **La mutation réflexive** : l'optimiseur
lit quelques cas complets, chacun avec un retour, et propose une instruction enfant.
**La sélection de Pareto** : les parents ne sont pas seulement les meilleurs en moyenne,
mais tout candidat qui est le meilleur sur au moins une question d'entraînement ; des
instructions bonnes à des choses différentes restent ainsi toutes en jeu.

Notre boucle, à chaque pas :

1. Trouve le **front de Pareto** : chaque candidat qui atteint le meilleur score sur au
   moins une question d'entraînement et qu'aucun autre candidat ne domine (aussi bon
   partout, meilleur quelque part). Tire un parent avec un poids égal au nombre de
   questions où il est le meilleur, ce qui, avec des scores juste ou faux, est son nombre
   de bonnes réponses.
2. Tire 6 questions d'entraînement. Montre à l'optimiseur le parent et, pour chaque
   question, sa réponse et « Right. » (juste) ou « Wrong. The correct label is X. »
   (faux, la bonne étiquette est X).
3. L'optimiseur écrit un enfant. Note-le sur les 6 mêmes questions (budget : 6).
4. S'il en réussit plus que le parent sur les 6, note-le sur les 60 (budget : 60)
   et ajoute-le à la réserve. Sinon, écarte-le.

Ce test bon marché sur un mini-lot permet à la boucle d'essayer bien plus d'enfants
qu'avec un passage complet pour chacun. Le vrai GEPA note les candidats sur un jeu de
Pareto séparé et ajoute une étape de fusion qui combine deux parents ; nous utilisons les
60 questions d'entraînement pour les deux rôles et laissons la fusion de côté.

| Graine | entraînement | mis de côté | test | mots |
|---|---|---|---|---|
| 0 | 78.3% | 70.3% | 64.4% | 186 |
| 1 | 78.3% | 68.0% | 69.4% | 101 |
| 2 | 80.0% | 69.7% | 53.0% | 153 |
| moyenne ± écart type | 78.9 ± 1.0 | **69.3 ± 1.2** | 62.3 ± 8.4 | 147 |

La boucle a écrit 222 enfants sur 3 graines ; 96 (43%) ont gagné sur leurs 6 questions et
ont eu droit à un passage complet, si bien que la réserve de chaque exécution contenait 31
à 33 instructions. En moyenne, 14.3 d'entre elles étaient sur le front de Pareto, environ
45% de la réserve. Avec des scores juste ou faux, « le meilleur sur une question » veut
simplement dire « juste sur cette question » : le poids d'un parent est donc son nombre de bonnes
réponses. La recherche style GEPA a les meilleures moyennes des quatre sur l'entraînement
et sur le jeu mis de côté, avec la plus petite dispersion sur ce dernier.

## 5 · Ce que montrent les exécutions

![L'instruction choisie par chaque exécution, sur les trois jeux de questions](figures/splits.png)

| | entraînement | mis de côté | test | gain sur la référence, test |
|---|---|---|---|---|
| référence | 60.0% | 55.3% | 49.0% | |
| écrite à la main | 68.3% | 58.3% | 56.0% | +7.0 |
| APE | 74.4 ± 1.9 | 64.6 ± 2.0 | 59.3 ± 1.2 | +10.3 ± 1.2 |
| OPRO | 73.3 ± 4.4 | 63.2 ± 1.6 | 62.0 ± 4.5 | +13.0 ± 4.5 |
| style TextGrad | 76.7 ± 1.7 | 68.2 ± 2.0 | 63.1 ± 10.2 | +14.1 ± 10.2 |
| style GEPA | 78.9 ± 1.0 | 69.3 ± 1.2 | 62.3 ± 8.4 | +13.3 ± 8.4 |

**Le jeu mis de côté et le test racontent deux histoires différentes.** Sur le jeu mis de
côté, de même source et de même équilibre que l'entraînement, la dispersion entre graines
est de 1 à 2 points, et avec chaque graine les deux méthodes qui lisent les erreurs (style
TextGrad, style GEPA) battent les deux qui ne les lisent pas (APE, OPRO) ; les moyennes
diffèrent de 3.6 à 6.1 points. Sur le test, la dispersion du style TextGrad et du style GEPA
atteint 8 à 10 points, et l'ordre se défait. La cause est la répartition des étiquettes. Le test compte
28% de questions de description et 23% de questions de nombre ; l'entraînement et le jeu
mis de côté, 17% de chaque. La graine 2 du style TextGrad et la graine 2 du style GEPA font
69.7% sur le jeu mis de côté, presque en tête, mais sur le test elles ont 9% et 25% des
descriptions justes, et 34% et 48% des nombres (la référence : 3% et 97%). Leurs gains de
test sur la référence ne sont pas significatifs (test des signes, p = 0.36 et 0.17) ; ceux
des dix autres exécutions le sont, avec p sous 0.002. Ce sont douze tests séparés, sans
correction pour les tests multiples ; avec p sous 0.002, les dix survivraient à une
correction de Bonferroni pour douze (0.05 / 12 ≈ 0.004). Un score sur 60 questions
équilibrées ne peut pas voir ce qui compte le plus avec une autre répartition.

**L'écart de surapprentissage.** En moyenne par méthode, les instructions choisies font 8.4
à 10.1 points de plus sur l'entraînement que sur le jeu mis de côté, contre 4.7 pour la
référence : 3.8 à 5.4 points au-delà de l'écart propre à la référence (avant arrondi), 4.8 sur l'ensemble
des 12 exécutions. Nous y lisons surtout le prix à payer pour avoir choisi le meilleur de
30 à 40 candidats sur 60 questions. Une exactitude d'entraînement proche de 75% sur 60
questions a une erreur type d'environ 5.6 points ; parmi 40 candidats de même valeur
réelle, celui qui a le meilleur score d'entraînement aura donc en général eu quelques
points de chance : c'est la malédiction du vainqueur. Copier des questions d'entraînement
dans l'instruction s'y ajoute.

![Exactitude sur le jeu mis de côté selon l'exactitude d'entraînement, pour chaque instruction choisie](figures/overfit.png)

Avant les exécutions, nous avions écrit huit prévisions : six ont été tenues et deux
manquées. Nous pensions qu'aucune exécution n'atteindrait 70% sur le test ; or la graine 0
du style TextGrad a fait 71.2%. L'autre prévision manquée et le bilan complet sont dans les
[notes de labo](#notes-de-labo).

## 6 · À la manière des bibliothèques : DSPy

[`src/library.py`](python/src/library.py). DSPy (Khattab et al., 2023) décrit un appel au
modèle comme une signature typée, ici `question -> label`, où l'étiquette est l'un des six
noms, et optimise le texte de l'appel selon une métrique. Son optimiseur `dspy.GEPA`
implémente l'article GEPA. DSPy joint les modèles par une interface HTTP style OpenAI ; le script démarre donc deux processus `mlx_lm.server` locaux, avec les
deux mêmes modèles que plus haut, et y branche DSPy. La métrique renvoie le score et le
même retour que notre boucle : « Right. » ou « Wrong. The correct label is X. » Réglages :
600 appels de la métrique, un quart du budget de nos exécutions, pour que cela tienne en
une séance ; les 60 questions d'entraînement comme jeu d'entraînement et comme jeu de
Pareto à la fois, comme dans notre boucle ; graine 0 ; une seule exécution.

DSPy n'utilise pas notre évaluateur. Il enveloppe l'instruction dans son propre prompt,
demande au modèle de générer et extrait l'étiquette du texte. Nous rapportons donc deux
chiffres pour ce qu'il a trouvé : son exactitude à lui, et celle de l'instruction trouvée
une fois mise dans notre template et notre évaluateur.

| | Format propre à DSPy, mis de côté | Notre évaluateur : entraînement | mis de côté | test |
|---|---|---|---|---|
| instruction de référence | 45.7% | 60.0% | 55.3% | 49.0% |
| instruction trouvée par le GEPA de DSPy | **59.7%** | 46.7% | 47.0% | 52.4% |

D'après [`results/library_evaluate.json`](results/library_evaluate.json) et
[`results/library_score.json`](results/library_score.json). Le GEPA de DSPy a produit
9 candidats en 603 appels de la métrique et a gardé le premier enfant de la référence,
trouvé après 69 appels ; sur les 60 questions d'entraînement, dans son propre format, il a
fait 61.7% contre 40.0% pour la référence
([`results/library_compile.json`](results/library_compile.json)).

**Dans son propre cadre, ça a marché** : +14.0 points sur le jeu mis de côté. **Dans le
nôtre, non** : l'instruction perd 8.3 points sur le jeu mis de côté et en gagne 3.4 sur le
test, soit 164 questions gagnées contre 147 perdues (p = 0.36). Lis l'instruction qu'il a
trouvée et la raison saute aux yeux. Elle énumère huit types de réponse : quatre vraies
étiquettes, quatre inventées (« place », « date », « quantity », « concept » : lieu, date,
quantité, concept), et ni location ni number. Elle dit aussi qu'une personne est une
entité, avant de se corriger. Dans DSPy, la signature nomme les six vraies étiquettes et
son analyseur rejette toute autre réponse ; là, l'instruction a quand même aidé, de
14 points. Dans notre template, où l'instruction est la seule explication du sens des étiquettes
donnée au modèle, elle l'a induit en erreur. Une instruction est réglée pour le cadre où elle
a été notée. C'est une raison de plus de voir un prompt comme le paramètre d'un programme
entier, et non comme un bout de texte transportable, et c'est pourquoi la comparaison du
module passe par un seul évaluateur fixe.

## Ce qui ressemble à la descente de gradient, et ce qui n'y ressemble pas

Écris le modèle f(θ, p, x) : poids θ, prompt p, question x. Entraîner un réseau fixe p et
fait bouger θ. Ici θ est fixe et p bouge :

```
p* = argmax over strings p of  (1/60) · Σ  1[ f(θ, p, xᵢ) = yᵢ ]
```

**Ce qui se transpose.** Il y a une perte sur des données d'entraînement, un jeu mis de
côté qui mesure de combien elle flatte le résultat, un budget, des graines, et une courbe
du meilleur score selon le budget dépensé. Le surapprentissage se comporte comme avec des
poids : choisir parmi beaucoup de candidats sur les 60 mêmes questions a creusé l'écart
entre l'entraînement et le jeu mis de côté (section 5). La recherche style GEPA note les
enfants sur 6 questions à la fois, une estimation bruitée et bon marché, à la place d'un
mini-lot. Lee (2026) soutient que cette couche de texte mérite d'être traitée comme une
chose à entraîner à part entière, et qu'un court texte est un correctif compact sur ce
qu'un modèle pré-entraîné sait déjà, ce qui le rend économe en exemples quand les données
sont rares ; ici, 60 questions ont fait gagner 7.9 à 14.0 points d'exactitude sur le jeu
mis de côté, selon la méthode, sans changer un seul poids.

**Ce qui ne se transpose pas.** Quatre choses, toutes visibles dans les exécutions :

1. **Il n'y a pas de dérivée.** L'exactitude est une fonction en escalier d'une chaîne de
   caractères ; les chaînes n'ont pas de voisinage où « un peu plus de ce mot » veuille
   dire quelque chose. Un gradient demande une perte qui varie en douceur avec le
   paramètre ; ici, le paramètre est discret et la perte saute.
2. **Un « gradient en texte » n'a ni taille ni signe garanti.** Un pas de gradient avec un
   taux d'apprentissage assez petit fait baisser la perte sur son lot, toujours. Nos
   critiques, appliquées sous forme de révisions, ont fait baisser l'exactitude
   d'entraînement dans 101 pas sur 117. Il n'y a pas de taux d'apprentissage à réduire, et
   on ne peut ni additionner deux critiques ni les mettre à l'échelle.
3. **L'optimiseur est un échantillonneur.** Chaque « pas » tire une nouvelle chaîne du
   modèle de 4 milliards de paramètres, à partir de l'ancienne et d'un retour. Ce qui fait
   monter ces méthodes, c'est la règle qui garde ou écarte le tirage : le meilleur d'une
   réserve (APE, OPRO), annuler si c'est pire (style TextGrad), gagner sur le mini-lot puis
   rejoindre la réserve de Pareto (style GEPA). C'est une recherche stochastique, plus
   proche de l'évolution, que construit le module 35 du parcours 9, que des optimiseurs du
   module 14.
4. **Le paramètre peut stocker les données.** Les poids aussi peuvent mémoriser, mais un
   prompt peut citer une question d'entraînement telle quelle, et les exécutions style
   TextGrad l'ont fait (section 3).

L'« optimisation de prompt » est donc une recherche dans un espace où un modèle de langage
rend les propositions faciles. L'analogie avec les gradients nomme les pièces ; elle
n'apporte pas les garanties.

## Lancer

```bash
cd modules/34-prompts-as-parameters/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| `mlx-community/Qwen3-1.7B-4bit`, révision `3b1b1768` | 923 Mo | cache de Hugging Face ; le module 22 l'a déjà téléchargé |
| `mlx-community/Qwen3-4B-Instruct-2507-4bit`, révision `50d42775` | 2.1 Go | cache de Hugging Face, à la première exécution d'un optimiseur |
| `CogComp/trec`, ses fichiers Parquet (révision `65752bf5`, `refs/convert/parquet`) | 0.4 Mo | cache de Hugging Face, à la première exécution |
| Les journaux d'exécution | versionnés | `results/runs/` |

**Le garde-fou du portable.** MLX n'a pas de plafond de mémoire comparable au seuil MPS de
torch ; les scripts se contentent donc de mesurer : le temps, le pic de RSS du processus et
le pic de mémoire Metal de MLX. Une exécution s'arrête après 3.5 minutes et reprend depuis
son fichier d'état ; un pas peut prendre une minute, donc un morceau reste sous les cinq.

| Script | Morceaux | Minutes par morceau | Minutes par exécution | Pic RSS | Pic Metal |
|---|---|---|---|---|---|
| `src/baseline.py` | 1 | 1.70 | | 1.29 Go | 2.41 Go |
| `src/optimise.py ape`, 3 exécutions | 3 | 3.68 à 3.89 | 3.7 à 3.9 | 3.53 Go | 4.54 Go |
| `src/optimise.py opro`, 3 exécutions | 6 | 1.14 à 4.07 | 5.2 à 5.5 | 3.53 Go | 7.07 Go |
| `src/optimise.py textgrad`, 3 exécutions | 12 | 0.35 à 3.74 | 11.2 à 12.1 | 3.53 Go | 4.67 Go |
| `src/optimise.py gepa`, 3 exécutions | 9 | 3.08 à 3.59 | 10.2 à 10.4 | 3.53 Go | 4.67 Go |
| `src/library.py compile`, `evaluate`, `score` | 3 | 5.03, 3.99, 1.30 | | 0.15 Go, 0.15 Go, 1.26 Go | non mesuré, non mesuré, 2.31 Go |

D'après le champ `chunks` de chaque `results/runs/*.json` et le champ `guard` des autres
fichiers de résultats. Le dernier morceau d'une exécution note aussi la gagnante sur le jeu
mis de côté et le test, environ une demi-minute que le tableau ne compte pas. Le pic d'OPRO
vient de son long prompt : vingt instructions avec leurs scores. L'étape `compile` de DSPy a
tourné 5.03 minutes, juste au-delà de notre règle des cinq minutes : le budget de GEPA se
dépense dans un seul appel à DSPy, que nous ne pouvons pas découper en morceaux. Ses deux
serveurs de modèles sont des processus séparés, donc le garde-fou ne mesure pas leur
mémoire.

Mesuré sur un Apple M5 avec 16 Go, MLX 0.32.4, mlx-lm 0.32.2.

Recalcule tous les chiffres, le bilan des prévisions et les figures à partir des journaux
versionnés, sans modèle (le script lit TREC dans le cache de Hugging Face pour compter les
questions citées et noter chaque étiquette) :

```bash
uv run python src/analyse.py --figures
```

Réécris le bloc de données de l'explorable :

```bash
uv run python src/export_explorable.py
```

La référence et l'instruction écrite à la main :

```bash
uv run python src/baseline.py
```

Les douze exécutions, morceau par morceau (chaque méthode et chaque graine jusqu'à ce que
le script affiche `"remaining": 0`) ; une seule à la fois avec
`src/optimise.py <method> <seed>` :

```bash
caffeinate -ims ./run_all.sh
```

La voie DSPy, en trois étapes :

```bash
uv run python src/library.py compile
```

```bash
uv run python src/library.py evaluate
```

```bash
uv run python src/library.py score
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer, et aucun n'a besoin d'un modèle.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_pareto.py`** : écris le front de Pareto d'où la recherche style GEPA
  tire ses parents. Le test le compare à `src/optimise.py` sur 200 réserves aléatoires.
- **(b) `exercise_b_sign_test.py`** : écris le test des signes exact qui dit si le gain de
  test d'une instruction dépasse ce que donnerait la chance. Le test le compare à
  `results/analysis.json` pour chaque exécution.
- **(c) `exercise_c_curve.py`** : reconstruis la courbe du meilleur score jusque-là de
  chaque exécution à partir de son journal, et trouve quelle part du budget il a fallu pour
  trouver la gagnante.

## Tests

```bash
uv run pytest
```

54 tests, environ une seconde. Ils comparent nos solutions à `src/` et vérifient que chaque
exécution a utilisé son budget et gardé la première de ses meilleures instructions, le
garde-fou du portable, que `results/analysis.json` se recalcule à partir des fichiers
versionnés, les jeux de questions, les données de l'explorable et le fichier du quiz. Aucun
modèle.

## Pour aller plus loin

- Donne à la recherche style GEPA son propre jeu de Pareto, séparé des questions
  d'entraînement, comme le fait l'article, et regarde si l'écart de surapprentissage se
  réduit.
- Note chaque candidat sur de nouvelles questions à chaque pas (un mini-lot, comme le fait
  SGD) au lieu des 60 mêmes, et compare le gain sur le jeu mis de côté.
- Remplace l'optimiseur par le modèle de tâche lui-même : un modèle de 1.7 milliard de
  paramètres peut-il améliorer sa propre instruction ?
- Ajoute des exemples few-shot (quelques exemples résolus dans le prompt) au paramètre,
  comme le fait MIPROv2 de DSPy (Opsahl-Ong et al., 2024), et regarde s'ils battent une
  instruction plus longue.

## Bilan : tu sais maintenant…

- dire quel est le paramètre, ce qui est gelé, et pourquoi la chance ne doit avoir aucune part dans l'évaluateur ;
- expliquer APE, OPRO, un pas style TextGrad et une boucle style GEPA en deux lignes chacun ;
- lire une courbe du meilleur score jusque-là selon le budget, et dire pourquoi elle ne peut que monter ;
- dire de combien le score d'entraînement était trop optimiste, et pourquoi choisir le meilleur parmi beaucoup fait surapprendre ;
- dire ce qu'un gradient a et qui manque à un gradient en texte ;
- lancer le GEPA de DSPy sur un modèle local.

## Suite

[Module 21](../21-retrieval-and-memory/README.md). Le module 22 dépensait plus de tokens et
ce module-ci a réécrit l'instruction, mais les deux n'ont travaillé qu'avec ce que le modèle
savait déjà ; le module 21 ajoute des faits qu'il n'a jamais eus, en collant dans le prompt
un passage récupéré.

## Liens

- Zhou et al., [Large Language Models Are Human-Level Prompt Engineers](https://arxiv.org/abs/2211.01910) (2022), APE
- Yang et al., [Large Language Models as Optimizers](https://arxiv.org/abs/2309.03409) (2023), OPRO
- Pryzant et al., [Automatic Prompt Optimization with "Gradient Descent" and Beam Search](https://arxiv.org/abs/2305.03495) (2023)
- Yuksekgonul et al., [TextGrad: Automatic "Differentiation" via Text](https://arxiv.org/abs/2406.07496) (2024)
- Agrawal et al., [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) (2025)
- Khattab et al., [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714) (2023)
- Opsahl-Ong et al., [Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs](https://arxiv.org/abs/2406.11695) (2024), MIPROv2
- Lee, [We Should Take Text Optimization More Seriously](https://yoonholee.com/blog/2026/we-should-take-text-optimization-more-seriously/) (2026) : le texte autour d'un modèle comme une chose à entraîner
- Xia et al., [Regularized Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2609.24972) (2026) : la recherche sur la couche de texte surapprend le jeu sur lequel elle évolue
- Li et Roth, [Learning Question Classifiers](https://aclanthology.org/C02-1150/) (COLING 2002), les types de questions de TREC
- MIT MAS.S62, [How to AI an AI for (Almost) Anything](https://mit-mi.github.io/how2ai-course/fall2026/), automne 2026 : un cours qui traite de l'optimisation de prompt ; rien ici n'en est tiré
- [CogComp/trec](https://huggingface.co/datasets/CogComp/trec) · [mlx-community/Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) · [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [DSPy](https://dspy.ai/) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notes de labo

### Deux problèmes corrigés avant les exécutions

Deux problèmes rencontrés, tous deux corrigés avant les exécutions présentées ici. Sans
plafond sur le cache de tampons de MLX, la première exécution d'APE a atteint 12 Go de
mémoire résidente en 20 minutes, car MLX gardait dans son cache les tampons libérés pour les
réutiliser, et le Mac s'est mis à swapper (déborder sur le disque) ; `common.limit_cache()`
le plafonne à 512 Mo. Et, écran éteint, le Mac est entré dans une veille légère qui a bloqué
une évaluation pendant 17 minutes ; les exécutions présentées ici l'ont tenu éveillé avec
`caffeinate`. Nous avons supprimé ces deux premières exécutions et recommencé.

### Bilan des prévisions

D'après [`results/expectations.json`](results/expectations.json)
(écrit avant les exécutions) et `expectations` dans l'analyse : 6 tenues, 2 manquées.

| | Prévision | Résultat |
|---|---|---|
| E1 | chaque exécution bat la référence sur le test | tenue, à la lettre : les 12 la battent, mais 2 avec une marge qui peut venir du hasard (p = 0.36, 0.17) |
| E2 | la meilleure méthode gagne au moins 5 points sur le test | tenue : +14.1 (style TextGrad) |
| E3 | l'écart au-delà de celui de la référence est de 3 à 10 points en moyenne | tenue : 4.8 |
| E4 | le style GEPA bat APE sur le test d'au moins 2 points | tenue : 3.0 |
| E5 | moins de la moitié des pas style TextGrad font monter l'exactitude d'entraînement | tenue : 12 sur 117 |
| E6 | au moins deux méthodes varient de 2 points ou plus entre graines sur le test | tenue : OPRO, style TextGrad et style GEPA |
| E7 | le GEPA de DSPy arrive à moins de 5 points de notre style GEPA sur le test | manquée : 52.4% contre 62.3% (section 6) |
| E8 | aucune exécution n'atteint 70% sur le test | manquée : la graine 0 du style TextGrad fait 71.2% |
