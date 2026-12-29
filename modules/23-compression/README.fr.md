<!-- i18n: source=README.md sha256=5e1bddd92343 -->
# Module 23 : Compression

Un modèle entraîné est un tas de nombres. Ce module réduit ce tas de trois façons et
mesure ce que chacune coûte.

Les modules 22 et 34 ont fait tourner un modèle avec des poids sur 4 bits sans demander ce
que ces 4 bits coûtent ; ce module mesure ce coût, sur SmolLM2, et ouvre la seconde moitié
du parcours 8 : rendre un modèle moins coûteux à faire tourner.

Il compte quatre sections, chacune avec une figure et ses chiffres à côté :

1. **Distillation** : entraîner une copie deux fois plus petite du char-GPT du module 04, une fois de zéro et une fois à partir des sorties du professeur.
2. **Élagage par magnitude** : mettre à zéro 10, 30 et 50% des poids de SmolLM2-360M-Instruct, les plus petits d'abord.
3. **Quantification à la main** : stocker les poids du même modèle sur 8 et 4 bits.
4. **À la manière des bibliothèques** : la copie 4 bits du modèle faite par MLX, sa perplexité et sa vitesse à côté de la version à la main.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré. Dans les tableaux des sections 2 à 4, la première ligne est le
modèle intact.

C'est le quatrième module du parcours 8, **Bien utiliser les modèles**. Lis-le après le
[module 21](../21-retrieval-and-memory/README.md). Ensuite, le
[module 28](../28-fewer-bits-trained-in/README.md) passe à peu de bits dès
l'entraînement au lieu d'arrondir après, et arrondit le cache KV.

**🕹 Interactif :** [Compression](../../explorables/23-compression.html) :
quantifie un bloc de vrais poids de SmolLM2 avec le nombre de bits et la taille de groupe
de ton choix et regarde l'histogramme des erreurs ; vois quels poids l'élagage supprime ;
rejoue les courbes de la distillation.

**✅ Quiz :** [10 questions](../../quizzes/23.html) : teste-toi une fois les quatre scripts exécutés.

## Objectifs

À la fin, tu sauras :

- écrire la perte de distillation et dire ce que fait la température ;
- élaguer un modèle par magnitude, et dire pourquoi il faut un témoin aléatoire à côté ;
- quantifier une matrice de poids en int8 par ligne et sur 4 bits par groupe, et compter les octets ;
- dire ce que mesure la quantification « simulée » et ce qu'elle ne peut pas mesurer ;
- quantifier un modèle avec `mlx_lm.convert` et vérifier ses poids avec ta propre règle ;
- mesurer la perplexité de la même façon dans deux frameworks.

## Mise en place

`mlx_way.py` fabrique lui-même la copie 4 bits, une seule fois. Sans compter cette
conversion, chaque script tourne en moins de quatre minutes sur un Mac de 16 Go ; tu peux
lire la leçon sans rien exécuter. Ce qu'il faut installer, les durées et la mémoire sont au
début de [Lancer](#lancer) ; les graines, un contrôle de la copie MLX en cache et la
vérification que MPS et le CPU s'accordent sont dans les [notes de labo](#notes-de-labo).

**Une seule mesure pour les sections 2 à 4.** La perplexité est l'exponentielle de la perte
moyenne sur le token suivant. Notre texte : la tranche de wikitext, tokenisée une fois avec
le tokeniseur de Hugging Face et découpée en 32 fenêtres de 1 024 tokens sans
recouvrement. Chaque fenêtre prédit 1 023 tokens : chaque perplexité ci-dessous porte donc
sur les mêmes 32 736 tokens. MLX reçoit les mêmes identifiants de tokens. SmolLM2 a été
entraîné sur du texte du web qui contient peut-être Wikipédia : lis donc ces valeurs comme
des nombres à comparer entre eux, pas comme un test du modèle.

## 1 · Distillation

La sortie d'un grand modèle en dit plus que sa réponse la plus probable. Après `window b`, le
modèle du module 04 donne `e` 0.48, `y` 0.12, `u` 0.11 (l'exercice (a) les affiche). Une
étiquette one-hot dit seulement « `e` ».
La **distillation** (Hinton et al., [Distilling the Knowledge in a Neural
Network](https://arxiv.org/abs/1503.02531), 2015) entraîne un petit élève à reproduire
toute la distribution du professeur :

```
p_T  = softmax(logits / T)                       # T > 1 flattens the distribution
loss = (1 − α) · CE(student, next char)  +  α · T² · KL(teacher_T ‖ student_T)
```

Le T² garde le gradient du terme souple (la KL) à la même échelle que celui du terme CE
(l'entropie croisée). Nous prenons T = 2 et α = 0.5.

Le professeur est le char-GPT du module 04 (3 couches, largeur 128, 619 776
paramètres, perte de validation 1.724). L'élève a la même architecture, en largeur
88 : 299 376 paramètres, 48% du professeur. `src/distil.py` entraîne deux
élèves par graine. Les deux partent des mêmes poids et voient les mêmes 1 000
lots (batches) de 64 × 128 caractères, avec le même AdamW et la même planification cosinus ; seule
la perte diffère. Trois graines. Chaque perte ci-dessous est la simple entropie croisée sur
le caractère suivant, mesurée sur les données de validation du module 04 (111 539
caractères), sur lesquelles ni le professeur ni les élèves n'ont été entraînés.

![Perte de validation des deux élèves pendant l'entraînement, et perte finale appariée par graine](figures/distil.png)

| Modèle | Paramètres | Graine 0 | Graine 1 | Graine 2 | Moyenne |
|---|---|---|---|---|---|
| Professeur (module 04, 5,000 pas) | 619,776 | | | | 1.724 |
| Élève, de zéro | 299,376 | 2.054 | 2.083 | 2.062 | 2.066 |
| Élève, distillé | 299,376 | 2.017 | 2.040 | 2.030 | 2.029 |
| Écart, de zéro − distillé | | 0.037 | 0.043 | 0.032 | 0.037 |

Pour chacune des trois graines, l'élève distillé finit plus bas, de 0.032 à
0.043 nats. La dispersion entre graines pour un même type d'élève est à peu près aussi
grande (0.029 pour l'élève entraîné de zéro) : l'écart n'est donc net que parce que les exécutions sont
appariées, avec le même départ et les mêmes lots. Les deux élèves restent loin au-dessus du
professeur ; 1 000 pas avec un modèle deux fois plus petit ne suffisent pas pour s'en approcher.

**Ce que cela montre, et ce que cela ne montre pas.** Un professeur, une taille d'élève, un
T et un α, 1 000 pas. Nous n'avons réglé ni T ni α, ni essayé un entraînement plus long, où
l'écart peut grandir ou se réduire. C'est une démonstration de la méthode, pas une mesure de
ce que la distillation apporte.

## 2 · Élagage par magnitude

L'**élagage** (pruning) met des poids à zéro. La règle la plus simple : les poids dont le
|w| est le plus petit comptent le moins, donc on les retire d'abord. `src/prune.py`
l'applique à SmolLM2-360M-Instruct, en float32 sur MPS. Dans chacune des 224 matrices
d'attention et de MLP des 32 blocs (q, k, v, o, gate, up, down), il met à zéro la part
voulue des poids, ceux dont le |w| est le plus petit. Chaque matrice perd la même part ;
l'embedding (plongement), qui sert aussi de couche de sortie, et les normalisations restent
intacts. Un témoin met à zéro le même nombre de poids par matrice, à des positions
aléatoires.

**Devine d'abord.** Mets à zéro 10% de chaque matrice, une fois en commençant par les plus
petits |w| et une fois au hasard. De combien chaque méthode déplace-t-elle la perplexité du
modèle intact, 16.07 ?

![Perplexité selon la part de poids mis à zéro, par magnitude et au hasard](figures/prune.png)

| Poids mis à zéro par matrice | Part de tous les paramètres | Perplexité, plus petits \|w\| d'abord | Perplexité, au hasard |
|---|---|---|---|
| 0% (intact) | 0% | 16.07 | 16.07 |
| 10% | 8.7% | 16.41 | 714.8 |
| 30% | 26.1% | 45.40 | 6.0 × 10⁶ |
| 50% | 43.5% | 1,485.5 | 3.9 × 10⁸ |

Chaque réglage a aussi répondu à "Explain in two sentences why the sky is blue."
(« Explique en deux phrases pourquoi le ciel est bleu » ; 40 tokens en décodage glouton,
« greedy ») :

| Réglage | Réponse (coupée) |
|---|---|
| intact | The sky is blue because of a phenomenon known as Rayleigh scattering, which occurs when sunlight enters Earth's atmosphere … |
| 10%, par magnitude | les mêmes 40 tokens que le modèle intact |
| 30%, par magnitude | The sky is blue because of a phenomenon called Rayleigh scattering, which occurs when sunlight passes through Earth's atmosphere. As sunlight travels from the blue and violet parts of the visible spectrum, it is bent |
| 50%, par magnitude | `i` / `of.--------in-in-` / `ing` … |
| 10%, au hasard | Up! Up! Up! Up!Up! Up! Up is the up! … |

À 10%, l'élagage par magnitude coûte 0.34 de perplexité et laisse la réponse
inchangée, mot pour mot ; l'élagage aléatoire à 10% casse le modèle. À 30%, la perplexité a
presque triplé, et pourtant la réponse se lit encore bien, même si, à l'œil, sa deuxième
phrase dérive ("it is bent", « elle est déviée »). À 50%, le modèle écrit du bruit.

Des poids à zéro ne font rien gagner à eux seuls : les matrices gardent leur forme et
leurs octets. Pour y gagner, il faut un format creux (sparse) ou un matériel qui saute les
zéros, comme le motif 2:4 (deux zéros tous les quatre poids) que les GPU NVIDIA récents
exécutent vite. Les méthodes publiées qui élaguent de grands modèles à 50% avec peu de
perte, comme [SparseGPT](https://arxiv.org/abs/2301.00774) (2023) et
[Wanda](https://arxiv.org/abs/2306.11695) (2023), regardent aussi les entrées que voit un
poids, pas seulement sa magnitude ; et la plupart des recettes d'élagage réentraînent après
l'élagage. Cette section ne fait ni l'un ni l'autre.

## 3 · Quantification à la main

La **quantification** stocke chaque poids sur moins de bits. Le module 07 a fait de l'int8
sur le tout petit GPT, en Zig. Ici, trois règles de `src/compress.py`, appliquées à chaque
tenseur de poids 2-D de SmolLM2-360M-Instruct : les 224 matrices des blocs et l'embedding
(361 758 720 poids ; les 62 400 poids des normalisations restent en bf16) :

```
int8, per row      s = max|w| / 127 per row;          q = round(w / s) in −127..127;  w' = q · s
4-bit, affine      per group: s, b from the group's range; q = round((w − b) / s) in 0..15;  w' = q · s + b
```

Un **groupe** est une suite de poids voisins d'une même ligne qui partagent une échelle
s (et, en affine, un biais b). « Par ligne » veut dire un groupe par ligne : 960 ou
2 560 poids. « Groupe de 64 » veut dire une échelle et un biais tous les 64 poids, chacun
stocké sur 16 bits, soit 4 + 32/64 = 4.5 bits par poids. La règle affine est celle de
MLX : elle ancre la grille sur l'extrémité de l'intervalle dont le |w| est le plus grand
et ajuste légèrement s pour que zéro tombe exactement sur un niveau. Deux détails du kernel
de MLX comptent pour une copie exacte : son maximum courant part de 0, et il
arrondit les demis en s'éloignant de zéro (`torch.round` les envoie vers le voisin pair).
Sur SmolLM2, seul l'arrondi change des poids : aucun groupe de 64 n'est entièrement
négatif, donc le premier détail ne joue jamais ici. Placer zéro exactement sur un
niveau coûte un peu : sur la matrice `blocks[1].mlp.fc.weight` du tout petit GPT, dans
l'exercice (c), à 4 bits avec des groupes de 64, l'erreur est de 0.0905 avec un simple
min/max et de 0.0921 avec la règle de MLX.

`src/quant.py` remet les poids reconstruits w' dans le modèle float32 et
le mesure. C'est une **quantification simulée** (fake quantisation) : elle mesure les dégâts
de l'arrondi, pas la vitesse ni la mémoire. Les octets sont ceux qu'il faudrait pour stocker
les entiers, les échelles et les biais.

**Devine d'abord.** Entre l'int8 par ligne, le 4 bits par ligne et le 4 bits par groupes de
64, lequel augmente le plus la perplexité ?

![Perplexité selon les octets, et erreur de chaque poids d'une matrice](figures/quant.png)

| Méthode | Perplexité | Octets | Bits par poids | Erreur relative moyenne par matrice |
|---|---|---|---|---|
| intact (checkpoint bf16, exécuté en float32) | 16.07 | 723.6 Mo | 16 | 0 |
| int8, par ligne | 16.12 | 362.5 Mo | 8.01 | 0.0093 |
| 4 bits, par ligne | 36.15 | 182.3 Mo | 4.03 | 0.1419 |
| 4 bits, groupe de 64 | 19.94 | 203.6 Mo | 4.5 | 0.0948 |

L'erreur relative est ‖w' − w‖ / ‖w‖ pour une matrice, en moyenne sur les 225.

- L'int8 divise les octets par deux et déplace la perplexité de 0.04 (0.044 avant arrondi).
- Le 4 bits par ligne fait plus que doubler la perplexité. Une seule échelle doit couvrir
  toute une ligne ; le panneau de droite montre une matrice (le `down_proj` de la couche 15,
  des lignes de 2 560 poids) dont le plus grand poids vaut 3.98, pour une dispersion (écart
  type) de 0.18. Cela étire les 16 niveaux et en laisse peu aux poids proches de zéro.
- Les groupes de 64 coûtent 21 Mo de plus et ramènent la perplexité à 19.94. C'est
  encore 24% au-dessus des 16.07 du modèle intact. Les petits modèles entraînés sur beaucoup
  de tokens pour leur taille, comme celui-ci, perdent davantage avec peu de bits que les modèles
  grands ou peu entraînés (Ouyang et al.,
  [arXiv:2411.17691](https://arxiv.org/abs/2411.17691), 2024).

Cette section n'arrondit que les poids. On peut aussi arrondir le cache KV et les
activations, et pour de longs contextes sur un ordinateur portable ils comptent autant ; le
module 07 a mesuré ce que coûte le cache.

## 4 · À la manière des bibliothèques : MLX

[MLX](https://github.com/ml-explore/mlx) est le framework d'Apple pour le calcul sur tableaux, et
[mlx-lm](https://github.com/ml-explore/mlx-lm) s'en sert pour faire tourner des modèles de
langage. Une seule commande quantifie un modèle :

```python
from mlx_lm import convert, load
convert("mlx-community/SmolLM2-360M-Instruct", mlx_path=out, quantize=True, q_group_size=64, q_bits=4)
model, tokenizer = load(out)
```

Contrairement à notre version simulée, MLX garde les entiers de 4 bits en mémoire et
multiplie directement avec eux (`mx.quantized_matmul`). `src/mlx_way.py`
mesure la copie MLX en bf16 et celle en 4 bits de la même façon que les sections 2 et 3 :
les mêmes 32 736 tokens et la même perte pour la perplexité ; pour la vitesse, le même
prompt de chat (mêmes identifiants de tokens), 128 tokens en décodage glouton avec le token de fin de texte bloqué, une
exécution de chauffe, puis la médiane de trois exécutions. La section 3 a chronométré le
modèle torch avec le même prompt.

![Perplexité et tokens par seconde, torch à la main contre MLX](figures/mlx_way.png)

| Réglage | Perplexité | Tokens par seconde |
|---|---|---|
| torch, float32, intact | 16.07 | 69.3 |
| torch, 4 bits, groupe de 64, à la main (simulée) | 19.94 | 68.7 |
| MLX, bf16, intact | 16.08 | 148.3 |
| MLX, 4 bits, groupe de 64 (`mlx_lm.convert`) | 19.94 | 398.9 |

**Vérification à réponse connue.** Pour chacune des 225 matrices quantifiées, nous avons
déquantifié les poids stockés par MLX et les avons comparés à notre règle appliquée au
checkpoint de Hugging Face, les deux en bf16 : les 225 sont identiques au bit près. Les deux
perplexités en 4 bits diffèrent de 0.007 (19.936 à la main, 19.943 dans MLX), et celles
des modèles intacts de 0.012 (16.071 contre 16.083). MLX calcule ses activations
en bf16, notre version à la main en float32, ce qui expliquerait des écarts aussi petits. Le
fichier 4 bits fait 203.7 Mo ; notre compte pour les mêmes entiers, échelles, biais et
normalisations est de 203.6 Mo, soit 81 682 octets de moins : les en-têtes et les noms du
fichier.

**Vitesse.** La version à la main ne tourne pas plus vite que le modèle intact, puisqu'elle
remet des poids float32. Le modèle 4 bits de MLX génère 2.7 fois plus vite que
celui en bf16. Produire un token lit chaque poids une fois ; avec un lot d'une seule séquence,
c'est d'habitude la lecture des poids en mémoire qui limite la vitesse, ce qui
expliquerait le gain. Nous n'avons pas chronométré chaque partie séparément.
Les lignes torch tournent en float32 dans un autre framework : le facteur
entre torch et MLX dit donc peu de chose sur la quantification. Toutes les vitesses viennent
d'un seul ordinateur portable partagé avec d'autres tâches ; considère-les comme approximatives.

## Lancer

```bash
cd modules/23-compression/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| Le char-GPT entraîné du module 04 | 2.5 Mo | versionné : `../04-attention-transformer/artifacts/` |
| SmolLM2-360M-Instruct | ~700 Mo | cache de Hugging Face ; le module 05 l'a déjà téléchargé |
| `mlx-community/SmolLM2-360M-Instruct` (bf16, disposition MLX) | 724 Mo | cache de Hugging Face, à la première exécution de `mlx_way.py` |
| wikitext-103, 2 premiers groupes de lignes (row groups) | 0.37 Mo lus dans un fichier de 157 Mo | `~/.cache/huggingface/mlcourse/` ; les modules 11 et 12 l'ont déjà téléchargé |
| La copie 4 bits | 204 Mo | écrite par `mlx_way.py` dans `~/.cache/huggingface/mlcourse/` |

**Le garde-fou du portable.** Chaque script importe `src/common.py` avant torch. Ce fichier fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` :
le GPU Apple peut prendre au plus 5.92 Go sur ce Mac de 16 Go, et une exécution qui
dépasse ce plafond s'arrête sur une erreur au lieu de pousser le Mac dans le swap. Chaque
script note sa durée et son pic de mémoire dans son fichier de résultats :

| Script | Minutes | Pic RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/distil.py` | 3.19 | 0.50 Go | 1.03 Go |
| `src/prune.py` | 1.34 | 2.44 Go | 3.53 Go |
| `src/quant.py` | 1.01 | 2.44 Go | 4.61 Go |
| `src/mlx_way.py` | 0.20 | 2.66 Go | 0 (pic propre à MLX : 2.03 Go) |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1, MLX 0.32.4, mlx-lm 0.32.2,
pendant que d'autres tâches partageaient la machine. La durée de `mlx_way.py` ne compte pas
la conversion, faite lors d'une exécution antérieure.

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec
`--figures`, redessine sa figure. `mlx_way.py` lit `results/quant.json` :
lance donc `quant.py` d'abord.

```bash
uv run python src/distil.py --figures
```

```bash
uv run python src/prune.py --figures
```

```bash
uv run python src/quant.py --figures
```

```bash
uv run python src/mlx_way.py --figures
```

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
solutions de référence sont dans [`solutions/`](solutions/). Chaque exercice te demande de prédire
avant de lancer, et tourne sur le CPU en quelques secondes.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_distil_loss.py`** : écris la distribution adoucie et la
  perte de distillation ; vois ce que T fait à la prédiction du professeur après `window b`.
  Le test compare ta perte à `src/distil.py`.
- **(b) `exercise_b_prune_tiny.py`** : écris le masque par magnitude, puis élague
  le char-GPT du module 04 de 0 à 90%, par magnitude et au hasard. Le test
  compare ton masque à `src/compress.py`.
- **(c) `exercise_c_group_quant.py`** : écris la quantification min/max simple par groupes
  et compte les bits par poids ; compare des tailles de groupe de 16 à 128, à 3 et 4 bits.
  Le test vérifie la borne d'erreur et le nombre de niveaux.

## Tests

```bash
uv run pytest
```

Quatorze tests, en moins de 5 secondes. Ils comparent nos solutions aux
scripts, la règle 4 bits à la main à `mx.quantize` bit pour bit, les résultats
versionnés au budget du portable, et l'explorable aux résultats.

## Pour aller plus loin

- [GPTQ](https://arxiv.org/abs/2210.17323) (2022) et
  [AWQ](https://arxiv.org/abs/2306.00978) (2023) quantifient sur 4 bits avec moins de
  perte que si l'on arrondit chaque poids isolément : GPTQ corrige l'erreur au fur et à
  mesure, colonne par colonne ; AWQ protège les poids qui reçoivent de grandes entrées.
- [LLM.int8()](https://arxiv.org/abs/2208.07339) (2022) garde sur 16 bits quelques
  caractéristiques (features) aux valeurs extrêmes, pour que l'int8 marche sur les grands
  modèles.
- [QLoRA](https://arxiv.org/abs/2305.14314) (2023) affine des adaptateurs par-dessus
  un modèle 4 bits ; le module 06 a entraîné des adaptateurs LoRA.
- [DistilBERT](https://arxiv.org/abs/1910.01108) (2019) a distillé BERT en un
  modèle 40% plus petit ; le modèle de sentiment du module 05 est un DistilBERT affiné.
- [QuaRot](https://arxiv.org/abs/2404.00456) (2024) et
  [SpinQuant](https://arxiv.org/abs/2405.16406) (2024) appliquent une rotation aux poids
  et aux activations avant d'arrondir, pour qu'aucune valeur
  isolée, comme le 3.98 de la section 3 pour une dispersion de 0.18, n'étire les niveaux.
- Les formats « microscaling » ([arXiv:2310.10537](https://arxiv.org/abs/2310.10537),
  2023) donnent à chaque groupe de 32 valeurs une échelle commune, une puissance de deux,
  dans le matériel : les groupes de la section 3, devenus un format de production. gpt-oss stocke les
  poids de son mélange d'experts dans l'un d'eux, MXFP4
  ([model card](https://arxiv.org/abs/2508.10925), 2025).
- [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285) (2025) prend
  l'autre chemin : un modèle de 2 milliards de paramètres entraîné dès le départ avec des
  poids de −1, 0 ou 1, sur 4 mille milliards de tokens, et non arrondi après l'entraînement.
- [Minitron](https://arxiv.org/abs/2407.14679) (2024) élague des pans entiers de largeur et
  des couches entières, puis distille à partir du grand modèle. Contrairement aux zéros de la
  section 2, cela rétrécit les matrices, donc économise des octets ; il réunit les sections 1
  et 2.
- La section 1 utilise la KL directe (forward KL) sur un texte d'entraînement fixe. Dans la
  pratique des LLM, on distille aussi sur les échantillons de l'élève lui-même, souvent avec
  la KL inverse (reverse KL) :
  [GKD](https://arxiv.org/abs/2306.13649) (2023) et
  [MiniLLM](https://arxiv.org/abs/2306.08543) (2023).
- La [documentation de Hugging Face sur la quantification](https://huggingface.co/docs/transformers/quantization)
  liste les formats que transformers sait charger.

## Bilan : tu sais maintenant…

- écrire la perte de distillation et dire pourquoi elle porte un T² ;
- dire pourquoi il faut un témoin d'élagage aléatoire à côté de l'élagage par magnitude ;
- compter les octets de l'int8 par ligne et du 4 bits par groupes de 64 ;
- dire pourquoi les groupes aident le 4 bits, et ce qu'ils coûtent ;
- dire ce que mesure la quantification simulée et ce qu'elle ne peut pas mesurer ;
- vérifier les poids quantifiés d'une bibliothèque avec ta propre règle.

## Suite

[Module 28](../28-fewer-bits-trained-in/README.md). Ce module a arrondi les
poids d'un modèle après son entraînement et l'a payé en perplexité ; le module 28
demande si un entraînement sur très peu de bits dès le départ fait mieux à
taille de fichier égale, et arrondit aussi le cache KV.

## Liens

- Hinton, Vinyals, Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015)
- Han et al., [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626) (2015), élagage par magnitude
- Frantar et Alistarh, [SparseGPT](https://arxiv.org/abs/2301.00774) (2023) · Sun et al., [Wanda](https://arxiv.org/abs/2306.11695) (2023)
- Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323) (2022) · Lin et al., [AWQ](https://arxiv.org/abs/2306.00978) (2023)
- Dettmers et al., [LLM.int8()](https://arxiv.org/abs/2208.07339) (2022) · [QLoRA](https://arxiv.org/abs/2305.14314) (2023)
- Ouyang et al., [Low-Bit Quantization Favors Undertrained LLMs](https://arxiv.org/abs/2411.17691) (2024)
- Ashkboos et al., [QuaRot](https://arxiv.org/abs/2404.00456) (2024) · Liu et al., [SpinQuant](https://arxiv.org/abs/2405.16406) (2024)
- Rouhani et al., [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) (2023) · OpenAI, [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925) (2025)
- Ma et al., [BitNet b1.58 2B4T Technical Report](https://arxiv.org/abs/2504.12285) (2025)
- Muralidharan et al., [Compact Language Models via Pruning and Knowledge Distillation](https://arxiv.org/abs/2407.14679) (2024)
- Agarwal et al., [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649) (2023) · Gu et al., [MiniLLM](https://arxiv.org/abs/2306.08543) (2023)
- [MLX](https://github.com/ml-explore/mlx) · [mlx-lm](https://github.com/ml-explore/mlx-lm) · [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

## Notes de labo

### La copie MLX en cache

La copie MLX en cache n'est **pas** quantifiée : elle contient les mêmes poids bf16 que
le checkpoint de Hugging Face, tenseur pour tenseur (nous avons vérifié les 290), et son
tokeniseur donne les mêmes 144 610 identifiants sur notre texte (`results/mlx_way.json`,
`mlx_copy_vs_hf`). `mlx_way.py` fabrique donc lui-même la
copie 4 bits, avec le `convert` de mlx-lm, une seule fois. Cette étape essaie de copier
la model card du dépôt, que le cache ne contient pas ; le script s'en
passe pour que la conversion tourne hors ligne.

### Graines

Chaque script appelle `seed_all(0)` (Python, NumPy, torch). La section 1
fixe la graine des poids initiaux de chaque élève et de ses lots ; le témoin aléatoire de la
section 2 tire dans `torch.Generator().manual_seed(0)`. La génération est gloutonne
partout.

### MPS contre CPU

Une passe avant de SmolLM2 sur les 256 premiers tokens de la
tranche de wikitext, sur le CPU puis sur MPS : écart absolu maximal de
1.2 × 10⁻⁴ entre les logits (logits de −28.0 à 26.9), même token top-1 à chaque position.
Dans `results/prune.json`, `mps_vs_cpu`.
