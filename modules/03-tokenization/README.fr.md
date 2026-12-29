<!-- i18n: source=README.md sha256=215f7c798ef1 -->
# Module 03 — Tokenisation : des octets aux tokens

Le réseau du module 02 lisait des pixels, qui sont déjà des nombres. Le texte, non.
Avant qu'un modèle de langage voie le moindre nombre, quelque chose doit
découper le texte en morceaux. Ce quelque chose, c'est le **tokeniseur**, et
ses choix se répercutent partout : longueur de contexte, coût, langues qui
coûtent peu, et même l'arithmétique dont un modèle est capable. Dans ce module,
tu construis *de zéro* un tokeniseur **BPE** (Byte-Pair Encoding) au niveau des
octets, deux fois (une en Python, une en Zig), puis tu passes à la manière de
Hugging Face et tu compares ton jouet au tokeniseur de production de SmolLM3,
avec ses 128k tokens.

**🕹 Interactif :** [BPE, une fusion à la fois](../../explorables/03-bpe-stepper.html) —
avance pas à pas dans les 60 premières fusions que ton entraîneur apprend
vraiment sur tiny-shakespeare, puis applique-les au texte que tu tapes.

**✅ Quiz :** [10 questions](../../quizzes/03.html) — teste-toi une fois que ton tokeniseur fait l'aller-retour.

## Objectifs

À la fin, tu sauras :

- expliquer pourquoi les LLM modernes tokenisent au niveau des **sous-mots**,
  entre les octets bruts et les mots entiers ;
- implémenter le BPE au niveau des octets de bout en bout : `train` →
  `encode` → `decode`, avec un aller-retour garanti ;
- lire le *même* algorithme en Python et en Zig, et comprendre pourquoi la
  version compilée est ~20× plus rapide tout en donnant une sortie identique ;
- entraîner un vrai BPE avec la bibliothèque `tokenizers` et charger le
  tokeniseur de SmolLM3 (les fichiers seulement, sans les poids du modèle) ;
- **voir** la tokenisation : courbes de compression, distributions des
  longueurs de tokens, tokens en couleurs, et à quel point les tokeniseurs
  sont injustes d'une langue à l'autre, mesuré par la « fertilité » (tokens
  dépensés par mot).

## Pourquoi des sous-mots ? (la théorie)

Les tokeniseurs se placent sur un spectre. À un bout, les
**octets/caractères** : un vocabulaire minuscule (256 octets) qui peut tout
écrire, mais les séquences sont longues et le modèle doit réapprendre
l'orthographe de zéro. À l'autre bout, les **mots entiers** : des séquences
courtes, mais un vocabulaire géant qui ne couvre toujours pas chaque nom,
chaque faute de frappe ou chaque langue, si bien que tu te noies sous les
tokens « inconnus ». Les **sous-mots** sont le juste milieu : les mots
courants deviennent un seul token, les mots rares se décomposent en quelques
morceaux, et comme on travaille au niveau des **octets**, il n'y a *jamais* de
token inconnu.

```mermaid
flowchart LR
    B["bytes / chars<br/>vocab≈256"] --> S["subwords (BPE)<br/>vocab 30k–130k"] --> W["whole words<br/>vocab 500k+"]
    B -. "sequences too long,<br/>no word structure" .-> S
    W -. "huge vocab,<br/>&lt;unk&gt; for rare words" .-> S
    S --> G["the sweet spot:<br/>common words = 1 token,<br/>rare words = a few pieces,<br/>never &lt;unk&gt;"]
```

Le BPE y arrive avec une idée d'une simplicité absurde : **fusionner encore et
encore la paire de tokens adjacents la plus fréquente**. On part des octets ;
la paire `('t','h')` est partout en anglais, donc on la fusionne en un nouveau
token `th` ; maintenant `('th','e')` est courante, on fusionne en `the` ; et
ainsi de suite. La liste ordonnée des fusions *est* le modèle.

Chaque token finit en identifiant entier, et cet identifiant est tout ce que
voit un modèle de langage : il le cherche dans une **table d'embeddings**
(plongements ; le module 04 en construit une), et sa sortie est un softmax sur
tout le vocabulaire. C'est le même geste que la couche de sortie du module 02,
un softmax sur ses dix classes.

Les tokeniseurs de production ajoutent une étape avant le BPE : la
**prétokenisation**. Une regex découpe d'abord le texte en mots, nombres et
ponctuation, en gardant l'espace devant chaque mot, et les fusions ne
sortent jamais de ces morceaux. C'est pourquoi GPT-2 et SmolLM3 apprennent
`" the"` mais jamais `"e "`. Notre entraîneur saute cette étape, donc ses
fusions traversent les frontières des mots ; tu en verras l'effet plus bas.

Les sous-mots sont la norme d'aujourd'hui, pas le dernier mot. SuperBPE laisse
exprès les fusions franchir les espaces, dans une seconde phase
d'entraînement ; avec un vocabulaire de 200k, il utilise jusqu'à 33% de
tokens en moins pour le même texte
([arXiv 2503.13423](https://arxiv.org/abs/2503.13423)). Le Byte Latent
Transformer abandonne le vocabulaire fixe et regroupe les octets en patchs
selon la difficulté à prédire l'octet suivant
([arXiv 2412.09871](https://arxiv.org/abs/2412.09871)). H-Net apprend son
propre découpage à partir des octets bruts, de bout en bout
([arXiv 2507.07955](https://arxiv.org/abs/2507.07955)).

## Ce que tu verras

**Des rendements décroissants.** Chaque fusion réduit le corpus, mais le gain
s'amenuise : les 100 premières fusions apportent bien plus de compression que
les 400 suivantes.

![courbe de compression](figures/compression_curve.png)

**Les tokens s'allongent au fil des fusions.** À 100 fusions, la plupart des
tokens font encore 1–2 octets ; à 500 fusions apparaît une traîne de tokens de
4–7 octets. Comme notre entraîneur ne découpe jamais le texte en mots d'abord,
beaucoup d'entre eux enjambent espaces et ponctuation : `'to the '`,
`',\nAnd '`, et même `'LOUCESTER:\n'`.

![histogramme des longueurs de tokens](figures/token_length_hist.png)

**Devine d'abord.** Le vocabulaire de SmolLM3 contient environ 128 000 tokens. Comment
coupe-t-il les nombres `4096` et `2026` : un token chacun, un par chiffre, ou
autrement ? Note tes découpes.

**Même texte, trois tokeniseurs.** Chaque case colorée est un token. Regarde
le vocabulaire de 128k de SmolLM3 avaler des mots entiers pendant que notre
jouet à 500 fusions grignote octet par octet, et regarde chaque tokeniseur
peiner davantage sur les accents français et sur le code.

![tokenisation en couleurs](figures/colored_tokens.png)

Regarde la ligne « numbers » (les nombres). SmolLM3 coupe `4096` en `409` +
`6` et `2026` en `202` + `6` : il groupe les chiffres par trois en partant de
la gauche, donc le même rang de chiffre tombe dans des tokens différents selon
le nombre. Voilà comment un tokeniseur façonne l'arithmétique. Écrire les
nombres avec des virgules de milliers, à l'anglaise, force des groupes de trois
en partant de la droite ;
Singh et Strouse ont constaté que cela améliorait nettement GPT-3.5 et GPT-4 en
arithmétique ([arXiv 2402.14903](https://arxiv.org/abs/2402.14903)).

**Les tokeniseurs sont injustes d'une langue à l'autre.** « Fertilité » =
tokens dépensés par mot. L'anglais coûte peu ; le français et le code coûtent
plus. SmolLM3 (entraîné sur bien plus de données) est uniformément plus
efficace que notre jouet, mais l'*écart entre langues* persiste. Le nombre de
tokens par mot est une mesure grossière, car les langues n'utilisent pas le même
nombre de mots pour le même contenu. Petrov et al. comparent le total de
tokens d'un même texte traduit et trouvent des écarts allant jusqu'à 15× entre
langues ([arXiv 2305.15425](https://arxiv.org/abs/2305.15425)). On peut
réduire l'écart à l'entraînement : le BPE attentif à la parité choisit chaque
fusion pour aider la langue la moins bien compressée jusque-là, et supprime
jusqu'à 89% de l'inégalité entre langues pour un coût presque nul en
compression globale ([arXiv 2508.04796](https://arxiv.org/abs/2508.04796)).

![comparaison de la fertilité](figures/fertility.png)

## Pas-à-pas pratique

Tout se lance depuis le projet uv `python/`. D'abord, synchronise
l'environnement :

```bash
cd modules/03-tokenization/python
```

```bash
uv sync
```

Entraîne le BPE écrit de zéro et regarde un aller-retour réussir (~33 s pour
500 fusions sur le corpus de ~1.1 Mo) :

```bash
uv run python src/bpe.py ../corpus/input.txt 500
```

Lance la comparaison Hugging Face, qui entraîne un BPE `tokenizers` et
charge SmolLM3, puis affiche comment les trois découpent l'anglais, le
français, le code et les nombres :

```bash
uv run python src/hf_way.py
```

Régénère toutes les figures de ce README (entraîne 500 fusions, ~40 s) :

```bash
uv run python src/figures.py
```

## La voie Zig + vérification croisée

Tout l'intérêt d'écrire l'entraîneur deux fois, c'est de **prouver** que deux
implémentations indépendantes sont d'accord. Les deux utilisent le même
départage déterministe (le compte le plus élevé ; en cas d'égalité, la paire la
plus petite dans l'ordre lexicographique), donc leurs listes de fusions
doivent être identiques à l'octet près. Compile l'entraîneur Zig en mode
release :

```bash
cd ../zig
```

```bash
zig build -Doptimize=ReleaseFast
```

Entraîne 500 fusions (c'est le même algorithme que `bpe.py`, mais compilé) :

```bash
./zig-out/bin/bpe ../corpus/input.txt 500 /tmp/zig_merges.txt
```

Le test entre langages compile le binaire, entraîne des deux côtés et vérifie
que les listes de fusions sont identiques :

```bash
cd ../python && uv run pytest tests/test_cross_language.py -v
```

**Le tableau des scores** (même corpus, mêmes 500 fusions, Apple série M) :

| implémentation | 500 fusions | relatif |
| --- | --- | --- |
| Python `bpe.py` | ~33 s | 1× |
| Zig `main.zig` (ReleaseFast) | ~1.5 s | **~21× plus rapide** |

Sortie identique, ~20× plus vite : l'algorithme est le même, le facteur
constant fait toute la différence. La comparaison section par section, avec
des commentaires sur le choix des clés de table de hachage et la disposition
en mémoire dans chaque langage, se trouve dans
[`ALGORITHM.md`](ALGORITHM.md).

## Le bac à sable Gradio

Tape du texte, regarde-le éclater en tokens colorés, et bascule entre ton
BPE écrit de zéro, le BPE entraîné avec HF et SmolLM3 grâce à une liste
déroulante :

```bash
uv run python app.py
```

Il charge instantanément le tokeniseur écrit de zéro depuis la liste de
fusions versionnée (`artifacts/scratch_merges.txt`), entraîne le BPE HF en une
seconde ou deux, et charge le tokeniseur de SmolLM3 depuis le cache. Un
lancement/arrêt sans interface est testé dans `tests/test_app.py`, donc le
serveur ne reste jamais à tourner.

## Exercices

Des squelettes avec des marqueurs `# TODO(you):` se trouvent dans
[`exercises/`](exercises/) ; des solutions de référence vérifiées sont dans
[`solutions/`](solutions/).
Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier
donne sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos
solutions.

- **(a) `exercise_a_merge.py`** — implémente la fonction qui applique une
  fusion, la primitive de base commune à l'entraînement et à l'encodage.
- **(b) `exercise_b_specials.py`** — ajoute la gestion de `<|endoftext|>` pour
  qu'un token spécial fasse l'aller-retour comme un seul identifiant
  atomique, et non comme ses caractères littéraux.
- **(c) `exercise_c_fertility.py`** — mesure et trace la fertilité de SmolLM3
  sur une langue de ton choix face à l'anglais. La solution de référence
  utilise des pangrammes espagnols et trouve 1.72× le nombre de tokens par
  mot. Les pangrammes accumulent les mots rares, donc elle compte aussi le
  total de tokens sur cinq phrases ordinaires et leurs traductions :
  l'espagnol coûte 1.36× (`results/fertility.json`). Choisis tes phrases avec
  soin.

## Lancer tous les tests

```bash
uv run pytest
```

Ils vérifient le module et nos solutions, pas tes fichiers.

## Bilan : tu sais maintenant…

- décrire le compromis octets ↔ sous-mots ↔ mots et pourquoi le BPE au niveau
  des octets évite les tokens inconnus ;
- entraîner un BPE à la main : compter les paires, choisir la meilleure avec
  un départage déterministe, appliquer les fusions, et faire l'aller-retour
  `encode`/`decode` ;
- expliquer pourquoi un algorithme identique tourne ~20× plus vite en Zig, en
  termes de représentation des clés, de disposition en mémoire et de copies
  cachées ;
- utiliser la bibliothèque `tokenizers` et charger un tokeniseur de
  production (SmolLM3) sans charger de poids de modèle ni torch ;
- lire un graphique de fertilité et expliquer pourquoi les tokeniseurs sont
  « injustes » d'une langue à l'autre, et ce que cela coûte aux utilisateurs
  des langues sous-représentées.

## Suite

**Le parcours 1 en un coup d'œil.** *Comment une machine apprend-elle à partir
d'exemples, et comment un texte devient-il des nombres dont elle peut
apprendre ?* 01 : par la rétropropagation (chaque nœud multiplie le gradient
entrant par sa dérivée locale, en parcourant le graphe à l'envers). 02 : la
même règle, écrite à la main pour des couches entières, mène un MLP au-delà
de 85% sur des images FashionMNIST qu'il n'a jamais vues, et la courbe de
validation montre son surapprentissage. 03 : le BPE au niveau des octets transforme
n'importe quel texte en identifiants à partir d'une liste de fusions, sans
jamais de token inconnu.

Le [module 04](../04-attention-transformer/README.md) entraîne ton premier
modèle de langage, et il lit des caractères, pas ces tokens BPE : un
vocabulaire de 65 symboles garde le modèle petit et ses cartes d'attention
lisibles. Le BPE revient dans le [module 05](../05-transformers-library/README.md),
dans le tokeniseur d'un vrai modèle.
Le module 04 est aussi l'endroit où le cours passe de numpy à PyTorch. Son
autograd, c'est ton moteur du module 01 passé à l'échelle de tableaux entiers
de nombres : tu reconnaîtras ce qu'il fait pour toi.

Si tu veux d'abord les maths classiques, le parcours facultatif Origines
([00a](../00a-perceptron/README.md)–00c) se place ici ; il s'arrête là où
commence le module 04.

## Liens

- [Hugging Face LLM Course — Chapter 6: The Tokenizers library](https://huggingface.co/learn/llm-course/chapter6)
- [Documentation de `tokenizers`](https://huggingface.co/docs/tokenizers)
- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages*, [arXiv 2305.15425](https://arxiv.org/abs/2305.15425)
- Foroutan et al., *Parity-Aware Byte-Pair Encoding*, [arXiv 2508.04796](https://arxiv.org/abs/2508.04796)
- Singh et Strouse, *Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs*, [arXiv 2402.14903](https://arxiv.org/abs/2402.14903)
- Liu et al., *SuperBPE: Space Travel for Language Models*, [arXiv 2503.13423](https://arxiv.org/abs/2503.13423)
- Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than Tokens*, [arXiv 2412.09871](https://arxiv.org/abs/2412.09871)
- Hwang, Wang et Gu, *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (H-Net), [arXiv 2507.07955](https://arxiv.org/abs/2507.07955)
