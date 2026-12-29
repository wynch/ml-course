<!-- i18n: source=README.md sha256=9280f782997f -->
# Module 21 : Récupération et mémoire

Un modèle de langage sait ce que ses poids contiennent et ce que son prompt lui montre.
La **récupération** (retrieval) ajoute au prompt : cherche dans une base de textes les
passages qui correspondent le mieux à la question, colle-les dans le prompt, puis laisse
le modèle répondre. Ce module construit chaque pièce à la main et la mesure sur SQuAD, un
jeu de questions dont les réponses se trouvent dans des paragraphes connus de Wikipédia.
Il a quatre sections :

1. **Les embeddings** (plongements) : un vecteur par texte, avec un petit modèle entraîné pour cela (MiniLM) et avec un autre qui ne l'a pas été (SmolLM2, par la moyenne de ses états).
2. **BM25 et un index inversé, à la main** : combien de fois chaque retriever (le programme qui cherche les passages) trouve le paragraphe d'une question.
3. **Une boucle RAG** : SmolLM2-360M-Instruct répond à 200 questions sans passage, avec le premier passage récupéré ou avec le bon.
4. **La mémoire des agents** : où un agent peut garder ce qu'il a appris, en un tableau.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/), écrit par
le script qui l'a mesuré. Dans chaque tableau, la ligne du **paragraphe de référence**
(« gold paragraph », celui sur lequel la question a été écrite) est le plafond : ce qu'un
retriever pourrait donner de mieux à ce lecteur.

Ce module appartient au parcours 8, **Bien utiliser les modèles**. Lis-le après le
[module 34](../34-prompts-as-parameters/README.md) ; ensuite, le
[module 23](../23-compression/README.md) rend un modèle plus petit.

Les modules 22 et 34 tiraient plus de ce que le modèle savait déjà, en dépensant des
tokens et en réécrivant l'instruction ; la récupération ajoute des faits qu'il n'a jamais
eus. Le modèle change aussi : on quitte le Qwen3-1.7B en 4 bits du module 22 pour revenir au
SmolLM2-360M-Instruct du module 05.

**🕹 Interactif :** [Récupération et mémoire](../../explorables/21-retrieval-and-memory.html) :
tape une question et regarde BM25 et le cosinus classer 200 paragraphes côte à côte, lis
ce que chaque mot ajoute au score BM25, et vois ce que SmolLM2 a répondu.

**✅ Quiz :** [10 questions](../../quizzes/21.html) : teste-toi une fois que tu as lancé les scripts.

## Objectifs

À la fin, tu sauras :

- transformer un texte en vecteur unitaire avec un modèle de type BERT et le mean pooling (la moyenne des états des tokens), et chercher par cosinus ;
- dire pourquoi la moyenne des états d'un modèle de langage fait un mauvais vecteur de recherche ;
- construire un index inversé et calculer le score BM25 dessus, et dire ce que font l'idf, la saturation du tf et la longueur ;
- mesurer un retriever par son rappel@k (recall@k) face à une bonne réponse connue ;
- brancher la récupération sur la génération, et noter les réponses avec la correspondance exacte et le F1 de SQuAD ;
- dire quelle part de l'erreur d'un système RAG vient du retriever et quelle part vient du lecteur ;
- nommer les endroits où un agent peut garder une mémoire, et ce que chacun coûte.

## Mise en place

Chaque script tourne sur un Mac de 16 Go en moins de trois minutes et limite sa propre
mémoire sur le GPU Apple ; tu peux lire la leçon sans rien lancer. Ce qu'il faut
installer, les licences, les durées et la mémoire sont au début de la section
[Lancer](#lancer) ; la façon dont MiniLM est chargé et une vérification que MPS et le CPU
concordent sont dans les [notes de labo](#notes-de-labo).

## Les données

Le jeu de validation de SQuAD contient 10 570 questions. Des annotateurs recrutés en ligne
les ont écrites en lisant un paragraphe de Wikipédia, et ont marqué la réponse comme un
extrait de ce paragraphe ; la plupart des questions portent deux ou trois extraits de ce
genre, marqués par des annotateurs différents. Plusieurs questions partagent un même
paragraphe : le corpus où cherchent les retrievers est donc l'ensemble des 2 067
paragraphes distincts, tirés de 48 articles, d'une longueur médiane de 111 mots. Le
**paragraphe de référence** d'une question est celui que son auteur a lu.

## 1 · Les embeddings

Un modèle d'**embedding** associe un vecteur à un texte, de sorte que des textes de sens
proche reçoivent des vecteurs proches. Chercher veut alors dire : calculer l'embedding de
la question, calculer une fois celui de chaque paragraphe, et classer les paragraphes par
**cosinus**, le produit scalaire des deux vecteurs unitaires.

```python
h = model(input_ids, attention_mask).last_hidden_state     # (batch, tokens, d)
m = attention_mask[..., None]
v = (h * m).sum(1) / m.sum(1)                               # mean over real tokens, not padding
v = v / v.norm(dim=-1, keepdim=True)                        # unit length: cosine = dot product
```

`src/embed.py` applique cette recette avec deux modèles aux 2 067 paragraphes et aux
10 570 questions :

| | MiniLM | SmolLM2 mean-pool |
|---|---|---|
| Modèle | all-MiniLM-L6-v2, BERT à 6 couches | SmolLM2-360M-Instruct, décodeur à 32 couches |
| Paramètres | 22.7M | 362M |
| Taille du vecteur | 384 | 960 |
| Entraîné pour les embeddings ? | oui : sur environ un milliard de paires de textes liés, dont des questions et leurs réponses, pour rapprocher les deux textes de chaque paire (la model card) | non : à prédire le token suivant, puis à discuter |
| Entrée coupée à | 256 tokens (sa propre limite) : 168 paragraphes coupés | 512 tokens : 9 paragraphes coupés |
| Cosinus médian, question et son paragraphe de référence | 0.58 | 0.86 |
| Cosinus médian, question et un paragraphe au hasard | 0.01 | 0.69 |
| Le paragraphe de référence bat celui tiré au hasard | 99.8% des questions | 91.0% |
| Le paragraphe le plus proche d'un paragraphe vient du même article | 95.9% | 89.2% |

Au hasard, le plus proche voisin d'un paragraphe viendrait du même article 2.4% du temps
(48 articles de tailles inégales).

![Cosinus entre une question et son propre paragraphe, face à un paragraphe au hasard](figures/embed.png)

Les deux modèles placent la plupart du temps une question plus près de son propre
paragraphe que d'un paragraphe au hasard, et tous deux mettent côte à côte les paragraphes
d'un même article. La différence est dans la dispersion. Les cosinus de MiniLM pour des
paires sans lien sont proches de zéro, et les paires de référence s'en détachent nettement.
Ceux de SmolLM2 se serrent entre 0.4 et 0.95 : toutes les paires ont l'air assez
semblables, et les paires de référence ne sont qu'un peu plus haut. La section 2 montre ce
que cela coûte quand le bon paragraphe doit en battre 2 066 autres, et non un seul tiré au
hasard.

Pour cinq paragraphes choisis par un mélange à graine fixée, les paragraphes les plus
proches sont dans `results/embed.json`, `neighbours`. À l'œil, les trois premiers de MiniLM
viennent du même article dans les cinq cas ; ceux de SmolLM2, dans quatre, et pour un
paragraphe sur la guerre de Sept Ans en Amérique (French and Indian War), son deuxième
voisin est un paragraphe sur les huguenots.

## 2 · BM25 et un index inversé, à la main

**BM25** note un paragraphe d'après les mots qu'il partage avec la requête, avec trois
corrections. Un mot présent dans la plupart des paragraphes, comme "the", ne compte
presque pas ; un mot rare compte beaucoup (**idf**). La dixième répétition d'un mot ajoute
moins que la première (**saturation du tf**, réglée par k1). Et un long paragraphe a besoin
de plus de mots partagés pour le même score (**normalisation par la longueur**, réglée par b) :

```
idf(t)  = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))           # df: paragraphs holding t
score   = Σ over t in query  idf(t) · tf·(k1 + 1) / (tf + k1·(1 − b + b·len/avglen))
```

avec k1 = 1.5 et b = 0.75, les valeurs par défaut habituelles, non réglées ici. Le
tokeniseur est simple : enlever les accents, passer en minuscules, garder les suites de
lettres et de chiffres. Pas de racinisation (stemming), donc "cat" et "cats" sont des mots
différents, et pas de liste de mots vides (stop words).

Un **index inversé** stocke, pour chaque mot, la liste des paragraphes qui le contiennent
et combien de fois. Une requête ne lit que les listes de ses propres mots, au lieu de tous
les paragraphes. `src/bm25.py` en construit un en 0.11 s :

| | Valeur |
|---|---|
| Mots distincts | 22,918 |
| Entrées (mot, paragraphe) | 167,454 |
| Longueur moyenne d'un paragraphe | 125.7 tokens |
| idf les plus bas | "the" 0.010, "of" 0.047, "and" 0.051 |
| Entrées lues par requête, en moyenne | 5,404 |
| Temps par requête, avec l'index | 0.63 ms |
| Temps par requête, en parcourant tous les paragraphes | 2.6 ms (500 questions) |
| Plus grande différence de score, index contre parcours complet | 3.1 × 10⁻⁶ |

Sur 2 067 paragraphes, l'index n'est que quatre fois plus rapide, car des mots comme "the"
et "of" ont des listes presque aussi longues que le corpus ; avec des millions de
documents, l'écart peut grandir, et les moteurs de recherche peuvent aussi sauter les
listes des mots les plus courants. Les scores ne changent pas.

**Devine d'abord.** BM25 ne fait que compter les mots partagés ; MiniLM a été entraîné sur
environ un milliard de paires de textes liés. Lequel met le plus souvent le paragraphe
d'une question en premier, sur 2 067 ?

Le **rappel@k** est la part des questions dont le paragraphe de référence figure parmi
les k premiers résultats. Un paragraphe à égalité de score avec celui de référence compte comme classé
au-dessus. Il y a égalité pour 29 questions avec BM25 et 4 avec SmolLM2, jamais dans les 20
premiers : aucun rappel ci-dessous n'en est changé. `src/retrieval.py` le mesure sur les 10 570 questions :

![Rappel@k pour BM25 et les deux cosinus](figures/retrieval.png)

| Retriever | @1 | @5 | @20 | Rang réciproque moyen |
|---|---|---|---|---|
| BM25 | 75.5% | 91.0% | 96.1% | 0.824 |
| Cosinus MiniLM | 62.5% | 86.4% | 95.2% | 0.731 |
| Cosinus SmolLM2 mean-pool | 10.6% | 23.2% | 41.0% | 0.175 |
| Paragraphe de référence (plafond) | 100% | 100% | 100% | 1 |

Le rang réciproque moyen est la moyenne de 1 / (rang du paragraphe de référence) ; 1 veut
dire toujours premier.

Au rang 1, les deux meilleurs sont souvent en désaccord : BM25 est seul à avoir raison sur
2 351 questions, MiniLM seul sur 981 ; les deux sur 5 626, aucun sur 1 612.

**Comment le lire, avec prudence.** Ici BM25 bat MiniLM, ce qui va contre l'idée
courante que les vecteurs denses battent le comptage de mots. Trois faits peuvent
l'expliquer en partie ; cette exécution n'en teste aucun. Les auteurs de SQuAD ont lu le
paragraphe avant d'écrire la question, donc leurs questions partagent peut-être plus de
mots avec lui que celles d'un inconnu ; Karpukhin et al. (2020) ont eux aussi trouvé BM25
devant leur retriever dense sur SQuAD et en ont donné cette raison. MiniLM coupe 168
paragraphes à 256 tokens et n'en voit jamais la suite. Et la question « quel paragraphe »
est plus étroite que « quel texte répond à ceci », la tâche pour laquelle MiniLM a été
entraîné. Le rappel face au paragraphe de référence donne aussi un chiffre trop bas : un deuxième
paragraphe peut contenir la réponse, et la section 3 trouve quelques cas de ce genre.
D'autres ont vu la même chose : sur les 18 jeux de données de BEIR (Thakur et al., 2021),
BM25 était difficile à battre, et les modèles denses passaient souvent en dessous hors des
données de leur entraînement. Weller et al. (2025) montrent une limite de la méthode
elle-même : un seul vecteur par texte ne peut pas renvoyer toutes les combinaisons de
documents pertinents, et la taille du vecteur borne le nombre de celles qu'il peut
renvoyer.

Les vecteurs de SmolLM2 sont une mauvaise clé de recherche. La section 1 a montré qu'avec eux
le paragraphe de référence bat un paragraphe au hasard 91% du temps ; ici, pourtant, il
n'arrive premier parmi 2 067 que 10.6% du temps. Les états cachés d'un modèle de langage
sont faits pour prédire le token suivant, pas pour mesurer le sens par un angle. Ils se
serrent dans un cône étroit, si bien que toutes les paires se ressemblent (Ethayarajh,
2019 ; ici, une question et un paragraphe au hasard ont un cosinus médian de 0.69). Et dans
un décodeur, chaque token ne voit que les mots qui le précèdent : la moyenne réunit donc
beaucoup d'états qui n'ont jamais vu la fin du texte. Un modèle d'embedding est un modèle
de langage dont on a poursuivi l'entraînement, sur des paires, pour ce travail ; LLM2Vec (BehnamGhader et
al., 2024) transforme un décodeur en modèle d'embedding en laissant chaque token voir tout
le texte, puis en l'entraînant sur des paires.

## 3 · Une boucle RAG

Le **RAG** (retrieval-augmented generation, génération augmentée par récupération) met le
passage récupéré dans le prompt. `src/rag.py` pose 200 questions à SmolLM2-360M-Instruct,
chacune sur un paragraphe différent (un mélange des paragraphes à graine fixée, puis une
question pour chacun), de quatre façons :

- **sans passage** : la question seule ;
- **BM25 top-1** : la question et le premier paragraphe de BM25 parmi les 2 067 ;
- **MiniLM top-1** : la même chose avec le premier paragraphe de MiniLM ;
- **paragraphe de référence** : la question et le paragraphe sur lequel elle a été écrite.

Le prompt demande "a short phrase copied from the passage" (une courte expression copiée du
passage), et un exemple résolu, sur une ville inventée, vient d'abord, comme un tour
précédent de la conversation. Sans lui, le modèle répondait par des phrases entières. Nous
avons choisi l'exemple sur six questions hors des 200 et ne l'avons plus changé ensuite.
Décodage glouton (greedy), au plus 32 nouveaux tokens ; la réponse est la première ligne de
ce qu'écrit le modèle. Chaque réponse est d'abord écrite dans
`results/rag_generations.json` ; le score ne lit que ce fichier, et `tests/` le recalcule à
partir de là.

La **correspondance exacte** (exact match, EM) et le **F1** sont les scores de SQuAD :
passer en minuscules, enlever la ponctuation et les mots a, an, the, puis comparer. L'EM
exige que toute la chaîne concorde ; le F1 compte les mots partagés, donc "Time and space"
face à "time or space" obtient 0.67. Chaque réponse est comparée à toutes les réponses de
référence, et on garde le meilleur score.

**Devine d'abord.** Si on lui donne le bon paragraphe à chaque fois, sur quelle part des
200 questions SmolLM2-360M donnera-t-il exactement la bonne réponse ?

![Correspondance exacte et F1 pour les quatre conditions](figures/rag.png)

| Passage donné | EM | F1 | Paragraphe de référence donné | EM quand il l'était | EM quand il ne l'était pas | Chaîne de la réponse dans le passage |
|---|---|---|---|---|---|---|
| aucun | 4.5% | 11.4% | | | | |
| BM25 top-1 | 29.0% | 40.6% | 149 sur 200 | 36.9% | 5.9% | 156 sur 200 |
| MiniLM top-1 | 26.0% | 37.3% | 129 sur 200 | 38.0% | 4.2% | 138 sur 200 |
| **paragraphe de référence (plafond)** | **37.0%** | **50.9%** | 200 sur 200 | 37.0% | | 200 sur 200 |

« Chaîne de la réponse dans le passage » est une recherche de sous-chaîne après la
normalisation de SQuAD : une réponse courte comme "1" peut donc compter par accident à
l'intérieur de "1956". Une erreur type sur 200 questions vaut environ 3.3 points d'EM. BM25
contre MiniLM, c'est 29.0% contre 26.0% : ils diffèrent sur 20 questions, 13 pour BM25 et 7
pour MiniLM, trop peu pour les classer. Sur ces 200 questions, le premier paragraphe de
BM25 était celui de référence 149 fois (74.5%), proche de ses 75.5% sur les 10 570.

Ce que montre le tableau :

- **Le lecteur plafonne le système.** Avec le bon paragraphe à chaque fois,
  SmolLM2-360M obtient 37% de correspondance exacte. Un retriever parfait ajouterait 8 points à BM25 (de 29% à 37%) ; les 63 autres points sont perdus par le lecteur.
- **Un mauvais passage vaut à peu près aussi peu que pas de passage.** Quand le premier
  paragraphe n'était pas celui de référence, l'EM tombait à 4–6%, près des 4.5% sans
  passage. Sept des 51 échecs de BM25 contenaient quand même la chaîne d'une réponse.
- **Sans passage, le modèle devine.** À "Where is the Apache Point Observatory located?",
  il a répondu "New Mexico" sans passage (F1 de 0.8 face à "Sunspot, New Mexico") et
  "Woods Hole, Mass" avec le paragraphe de référence. Un passage aide en moyenne, pas à
  chaque question.
- L'EM est stricte : 32 des 200 réponses avec le paragraphe de référence dépassent huit
  mots, et perdent l'EM même quand elles contiennent la réponse. Le F1 leur accorde une
  partie des points.

Six réponses prises dans les quatre conditions, choisies par un mélange à graine fixée, sont
dans `results/rag.json`, `examples` ; les 800 sont dans l'explorable.

## 4 · La mémoire des agents

Un agent qui tourne pendant beaucoup d'étapes, ou beaucoup de jours, doit garder ce qu'il a
appris. Il a quatre endroits où le mettre, et ce module n'en a mesuré qu'un : une base
externe où l'on cherche avec la question, c'est-à-dire le RAG. Le prompt lui-même est la
mémoire la plus éphémère ; le [module 18](../18-beyond-attention/README.md) compte ce que
coûte sa conservation (le cache KV). Un résumé tenu à jour, écrit par le modèle et remis dans
son entrée, échange du détail contre de la place ; l'exercice (c) du module 10 en construit
un. Écrire dans les poids, par fine-tuning (module 06), est ce qui garde le plus, mais
c'est lent, il est difficile de défaire un seul fait à la fois, et les poids ne peuvent pas
citer de source. Les
systèmes qui extraient des faits de la conversation, les fusionnent et les mettent à jour,
comme Mem0 (Chhikara et al., 2025), se placent entre un résumé tenu à jour et une base de
récupération.

| Mémoire | Où elle vit | Écrite par | Lue par | Durée | Échec principal |
|---|---|---|---|---|---|
| Fenêtre de contexte | le prompt, gardé sous forme de cache KV | la conversation | l'attention, à chaque token | une session, jusqu'à la longueur de contexte | la place vient à manquer ; le coût croît avec la longueur ; les faits au milieu d'un long prompt sont moins utilisés (Liu et al., 2023) |
| Résumé tenu à jour | du texte dans le prompt | le modèle, à quelques tours d'intervalle | l'attention | tant qu'on le transporte | du détail perdu à chaque réécriture |
| Base de récupération | une base de données de passages, avec leurs vecteurs ou leur index | l'agent ou un pipeline | un retriever, à chaque requête (ce module) | jusqu'à sa suppression | le mauvais passage, et le lecteur s'y fie |
| Poids | les paramètres du modèle | le fine-tuning | chaque passe avant | jusqu'au prochain entraînement | lent, pas de source à citer, difficile de retirer un seul fait |

## Lancer

```bash
cd modules/21-retrieval-and-memory/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| Validation de SQuAD v1.1 (`rajpurkar/squad`, révision `7b6d24c`) | 1.8 Mo | cache Hugging Face, au premier lancement de n'importe quel script |
| all-MiniLM-L6-v2 (`sentence-transformers/all-MiniLM-L6-v2`, révision `1110a24`) | 91 Mo (six fichiers du dépôt) | cache Hugging Face, au premier lancement de `embed.py` |
| SmolLM2-360M-Instruct | ~700 Mo | cache Hugging Face ; le module 05 l'a déjà téléchargé |
| Vecteurs des paragraphes et des questions | 40 Mo | `~/.cache/huggingface/mlcourse/squad-7b6d24c/`, écrits par `embed.py` |

**Licences.** SQuAD (Rajpurkar et al., [SQuAD: 100,000+ Questions for
Machine Comprehension of Text](https://arxiv.org/abs/1606.05250), 2016) est sous licence
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) ; ses paragraphes viennent
de Wikipédia. `results/` et l'explorable citent des questions, des réponses et des
paragraphes de SQuAD (l'explorable contient 200 paragraphes inchangés) ; ces citations
restent sous CC BY-SA 4.0. MiniLM et SmolLM2 sont sous Apache-2.0.

**Le garde-fou du portable.** Chaque script importe `src/common.py` avant torch. Ce fichier
règle `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` : une exécution qui grossit trop sur le GPU Apple
s'arrête donc sur une erreur au lieu de pousser le Mac dans le swap. Chaque script note sa
durée et son pic de mémoire dans son fichier de résultats :

| Script | Minutes | Pic RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/embed.py` | 2.76 | 2.65 Go | 2.99 Go |
| `src/retrieval.py` | 0.14 | 1.20 Go | 0 (tourne sur le CPU) |
| `src/rag.py` | 1.82 | 2.46 Go | 3.79 Go |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1. `embed.py` charge MiniLM, le libère, puis
charge SmolLM2.

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec `--figures`,
redessine sa figure. Lance-les dans l'ordre : `retrieval.py` et `rag.py` lisent les
vecteurs que `embed.py` met en cache.

```bash
uv run python src/embed.py --figures
```

```bash
uv run python src/retrieval.py --figures
```

```bash
uv run python src/rag.py --figures
```

`rag.py` réutilise `results/rag_generations.json` quand il existe et ne fait que recalculer
les scores ; ajoute `--regenerate` pour relancer le modèle.

Redessine toutes les figures à partir des JSON versionnés, sans charger de modèle :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable à partir des JSON :

```bash
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_bm25.py`** : construis l'index inversé et BM25 sur quatre documents
  jouets. Le test compare tes scores à `src/bm25.py` et à un parcours complet, sans index.
- **(b) `exercise_b_squad_f1.py`** : écris la normalisation, la correspondance exacte et le
  F1 de SQuAD. Le test les vérifie sur dix cas calculés à la main.
- **(c) `exercise_c_embed_search.py`** : le mean pooling, les vecteurs unitaires et une
  recherche par cosinus avec MiniLM, en `transformers` seul. Le test compare tes
  vecteurs à ceux que `embed.py` a stockés.

## Tests

```bash
uv run pytest
```

Vingt-cinq tests, moins de 10 secondes une fois MiniLM et SQuAD en cache. Ils comparent nos
solutions aux scripts et à des valeurs calculées à la main, les réponses en cache au tableau
du RAG, les résultats versionnés au budget du portable, et l'explorable aux résultats.

## Pour aller plus loin

- Reclasser (rerank) : laisse un cross-encoder lire ensemble la question et chacun des 20
  premiers paragraphes, puis les remettre en ordre ; un rappel@20 au-dessus de 95% laisse de la marge.
- Recherche hybride : additionne les scores de BM25 et du cosinus, chacun ramené à [0, 1] ;
  les deux ont raison sur des questions différentes (2 351 et 981 plus haut).
- Un test plus équitable de la récupération dense utilise des questions écrites sans avoir le
  paragraphe sous les yeux, comme Natural Questions ; voir Karpukhin et al. ci-dessous.

## Bilan : tu sais maintenant…

- calculer l'embedding d'un texte par mean pooling et chercher par cosinus ;
- dire pourquoi la moyenne des états d'un modèle de langage cherche mal ;
- construire un index inversé, calculer le score BM25, et dire ce que font l'idf, k1 et b ;
- lire un rappel@k, et dire pourquoi le rappel face à un seul paragraphe de référence donne un chiffre trop bas ;
- répartir l'erreur d'un système RAG entre retriever et lecteur grâce à une ligne avec le passage de référence ;
- nommer quatre endroits où un agent garde une mémoire et comment chacun échoue.

## Suite

[Module 23](../23-compression/README.md). Ce module ferme la première moitié du parcours 8,
tirer plus d'un modèle. Le module 23 ouvre la seconde : rendre un modèle moins coûteux à
faire tourner, et mesurer ce que coûte chaque réduction.

## Liens

- Rajpurkar et al., [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250) (2016)
- Robertson et Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019) (2009)
- Reimers et Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019)
- Wang et al., [MiniLM](https://arxiv.org/abs/2002.10957) (2020) ; [model card de all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020)
- Karpukhin et al., [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) (2020)
- Ethayarajh, [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512) (2019)
- BehnamGhader et al., [LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders](https://arxiv.org/abs/2404.05961) (2024)
- Thakur et al., [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663) (2021)
- Weller et al., [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038) (2025)
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (2023)
- Chhikara et al., [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413) (2025)

## Notes de labo

### Comment MiniLM est chargé

Nous chargeons MiniLM avec `transformers` seul (`AutoModel`), pas avec le paquet
sentence-transformers, et nous écrivons nous-mêmes son pooling : le fichier `modules.json`
du dépôt indique un mean pooling puis une normalisation L2, et `snapshot_download` ne
télécharge que les six fichiers que lisent `AutoModel` et `AutoTokenizer`, pas les copies
ONNX, OpenVINO et TensorFlow du dépôt.

### MPS face au CPU

MiniLM sur huit paragraphes, sur MPS puis sur le CPU : différence
absolue maximale de 1.6 × 10⁻⁷ entre les vecteurs unitaires (dans `results/embed.json`,
`mps_vs_cpu`). SmolLM2 sur un prompt RAG de 326 tokens : différence absolue maximale de
1.3 × 10⁻⁴ entre les logits (qui vont de −29.8 à 34.5), même token top-1 à chaque position
(dans `results/rag.json`, `mps_vs_cpu`).
