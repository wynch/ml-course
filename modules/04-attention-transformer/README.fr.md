<!-- i18n: source=README.md sha256=ab36556027d7 -->
# Module 04 — Attention et transformer : construis un tout petit GPT

> Une seule opération, l'attention, a remplacé le réseau récurrent et ouvert la
> voie à la dernière décennie de modèles de langage. Ce n'est rien de plus qu'une
> **recherche souple dans un dictionnaire** : chaque position pose une question,
> chaque position propose une clé et une valeur, et la réponse, ce sont les
> valeurs, pondérées selon l'accord entre leur clé et la question. Empile ça avec un
> MLP, un flux résiduel (le vecteur courant que chaque bloc lit et auquel il
> ajoute) et LayerNorm, masque le futur, et tu as un GPT.

Dans ce module, tu construis un **transformer à décodeur seul**
(decoder-only) à partir des primitives de `nn.Module` : tu écris toi-même
`MultiHeadAttention`, le bloc `MLP` et le câblage résiduel + LayerNorm, sans
`nn.Transformer`. Puis tu l'entraînes sur **tiny-shakespeare**, au niveau des
caractères, sur le GPU d'une puce Apple (MPS). Tu le regardes passer du bruit à
l'orthographe, puis à des vers à la Shakespeare, tu regardes dans ses têtes
d'attention, et tu exportes ses poids dans un format binaire documenté que le
**module 07** chargera pour réimplémenter en Zig l'inférence de ce modèle précis.

**Parcours 2 · Transformers et LLM** pose la question : *Qu'y a-t-il dans un modèle de langage, et comment le mesurer, l'adapter et le faire tourner ?*
Ce module en construit un à la main ; le
[module 05](../05-transformers-library/README.md) ouvre un vrai modèle de 360M
paramètres et y trouve les mêmes blocs ; l'[atelier 05½](../05a-data-evaluation/README.md)
construit le banc d'évaluation qui dit si un changement a aidé ; le
[module 06](../06-fine-tuning/README.md) adapte un modèle avec LoRA ; et le
[module 07](../07-inference-internals/README.md) fait tourner le modèle de ce
module sans aucun framework, avec le cache KV et la quantification bien visibles.

Pourquoi des caractères et pas le BPE du module 03 : le vocabulaire se réduit aux
65 symboles de tiny-shakespeare, ce qui garde le modèle petit et fait que chaque
case d'une carte d'attention correspond à un caractère que tu peux lire.

Avant tout ça, tu implémentes l'attention par produit scalaire normalisé (scaled
dot-product attention) en **numpy pur**, pour que le calcul central soit lisible
avant que PyTorch ne le cache.

C'est une reconstruction de zéro dans l'esprit de
[nanoGPT](https://github.com/karpathy/nanoGPT) de Karpathy, qui passe d'abord par
l'image.

**🕹 Interactif :** [L'attention, une requête à la fois](../../explorables/04-attention.html) —
une carte de chaleur Q·Kᵀ que tu pilotes, avec le masque causal, la température
et les vraies têtes d'attention du petit GPT que tu vas entraîner.

**✅ Quiz :** [10 questions](../../quizzes/04.html) — teste-toi une fois que le petit GPT est entraîné.

## Objectifs

À la fin, tu sauras :

- établir et implémenter l'**attention par produit scalaire normalisé** et expliquer le `√d_head` ;
- expliquer le **masque causal** et montrer ce qui casse sans lui ;
- construire à la main l'attention **multi-têtes**, un bloc MLP et le bloc de
  transformer **résiduel pre-norm** ;
- entraîner un petit GPT sur MPS jusqu'à une nette baisse de la perte et des
  échantillons lisibles ;
- lire des **cartes de chaleur d'attention** et voir les têtes se spécialiser d'une couche à l'autre ;
- contrôler la génération avec la **température** et l'échantillonnage **top-k** ;
- exporter les poids entraînés dans un format exact à l'octet près, qu'un autre langage peut charger.

## Ce que tu verras

Ici, chaque notion produit une figure.

**L'attention par produit scalaire normalisé, et ce que fait le masque causal**,
sur une séquence jouet de 6 tokens : les scores bruts `QKᵀ/√d`, les mêmes après
masquage du futur, et le softmax de chacun. Seule la figure en bas à droite est
valide du point de vue causal : la matrice est triangulaire inférieure et chaque
ligne a pour somme 1.

![Attention par produit scalaire normalisé et masquage](figures/step1_sdpa_masking.png)

**Devine d'abord.** Avant son premier pas, le modèle ne sait rien de ses 65
caractères. De quelle perte devrait-il partir ? Calcule l'entropie croisée d'une
prédiction uniforme sur les 65, et note-la.

**La perte d'entraînement** qui baisse sur tiny-shakespeare (entropie croisée
d'entraînement et de validation) :

![Courbe de perte entraînement/validation](figures/loss_curve.png)

Une prédiction uniforme coûte ln 65 ≈ 4.17 nats, et le modèle non entraîné part juste
au-dessus, à 4.22.

**Regarde-le apprendre.** Le même prompt `"ROMEO:"`, échantillonné à 0 / 25 / 50 / 100 %
de l'entraînement : des caractères au hasard, puis une orthographe plausible, puis des
mots, puis des répliques à la Shakespeare avec le nom du personnage :

![La génération au fil de l'entraînement](figures/generation_over_training.png)

**L'attention de chaque tête dans le modèle entraîné** : une grille couche × tête
pour un prompt. Des têtes différentes apprennent des tâches différentes :
certaines regardent le token précédent, d'autres le début de la ligne, d'autres
se répartissent sur le contexte récent :

![Grille d'attention par tête](figures/attention_heads.png)

**La matrice d'embeddings de position apprise** (position dans le contexte ×
dimension de l'embedding). Les bandes verticales structurées veulent dire que le
modèle a appris une notion utilisable de l'*endroit* où se trouve un token :

![Carte de chaleur des embeddings de position](figures/positional_embeddings.png)

**L'attention d'une tête qui évolue pendant l'entraînement** (couche 0, tête 0),
en une courte boucle : le motif diffus du début se précise et se structure :

![Motif d'attention qui évolue pendant l'entraînement](figures/attention_head_evolution.gif)

## La théorie en une minute : l'attention, une recherche souple dans un dictionnaire

Une recherche dans un `dict` Python est *stricte* : la clé cherchée correspond à
exactement une clé stockée, et tu obtiens sa valeur. L'attention en est la version
*souple et différentiable*. Chaque position `t` émet une **requête** `qₜ` ; chaque
position `j` émet une **clé** `kⱼ` et une **valeur** `vⱼ`. Le score d'accord est
un produit scalaire, mis à l'échelle puis transformé en poids par softmax, et la
sortie est la moyenne pondérée des valeurs :

```
scores = Q Kᵀ / √d_head           # how well each query matches each key
scores[t, j] = −∞  for j > t        # causal mask: can't read the future
A = softmax(scores)                 # weights, each row sums to 1
out = A V                           # values, averaged by match strength
```

Le `√d_head` empêche les produits scalaires de grandir avec la dimension et de
saturer le softmax. L'attention **multi-têtes** en fait simplement tourner `h` en
parallèle sur des tranches de taille `d_head`, pour que des têtes différentes
puissent regarder des choses différentes, puis concatène et projette les
résultats.

Le **bloc** du transformer entoure l'attention et un MLP appliqué position par
position de connexions *résiduelles pre-norm* (normaliser, transformer,
rajouter) : les gradients circulent ainsi sans obstacle dans le flux résiduel, et
la profondeur coûte peu. **LayerNorm** ramène le vecteur de chaque position à une
moyenne de 0 et une variance de 1, puis applique une échelle et un décalage
appris. *Pre-norm* place cette normalisation au début de chaque sous-couche, hors
de la connexion directe (skip), si bien que le flux résiduel lui-même n'est jamais
normalisé. **GELU** est un ReLU lisse : il multiplie `x` par la probabilité qu'une
variable normale centrée réduite soit inférieure à `x`.

```mermaid
flowchart TB
    x["x  (B, T, d_model)"] --> ln1["LayerNorm"]
    ln1 --> attn["Multi-Head<br/>Causal Attention"]
    attn --> add1((＋))
    x --> add1
    add1 --> ln2["LayerNorm"]
    ln2 --> mlp["MLP<br/>Linear → GELU → Linear"]
    mlp --> add2((＋))
    add1 --> add2
    add2 --> y["out  (B, T, d_model)"]
```

Le modèle complet : embedding de token + embedding de position → `n_layer` de ces
blocs → LayerNorm final → projection vers les **logits** du vocabulaire, les
scores bruts, un par caractère, que le softmax transforme en probabilités. La
projection de sortie est *partagée* (tied) avec l'embedding de token : une seule
matrice sert aux deux. Le score d'un caractère est donc le produit scalaire du
vecteur final avec l'embedding de ce caractère, et le modèle économise
`vocab × d_model` paramètres. Entraîne-le à prédire le caractère suivant ;
échantillonne-le de façon autorégressive pour générer.

### Ce qui a changé depuis GPT-2

Ce bloc est celui de GPT-2, en 2019. C'est le bon à construire en premier, et
chacune de ses pièces sert encore, mais un modèle de 2026 en remplace la plupart.
La disposition (normalisation, attention, addition, normalisation, MLP, addition)
reste.

| Ici (GPT-2) | Dans la plupart des modèles 2025–2026 | Ce qu'on y gagne |
|---|---|---|
| table de positions apprise | positions rotatives, RoPE ([Su et al., 2104.09864](https://arxiv.org/abs/2104.09864)) : faire tourner chaque requête et chaque clé d'un angle fixé par sa position | le score dépend de la distance entre les tokens ; pas de table qui devienne trop petite |
| LayerNorm (γ, β) | RMSNorm ([Zhang & Sennrich, 1910.07467](https://arxiv.org/abs/1910.07467)) : diviser par la moyenne quadratique, sans soustraire la moyenne ni ajouter de décalage | moins d'opérations, même stabilité |
| Linear → GELU → Linear | SwiGLU ([Shazeer, 2002.05202](https://arxiv.org/abs/2002.05202)) : `down(silu(gate(x)) * up(x))` | une meilleure perte à calcul égal |
| une clé et une valeur par tête | attention à requêtes groupées, GQA ([Ainslie et al., 2305.13245](https://arxiv.org/abs/2305.13245)) : plusieurs têtes de requête partagent une tête clé/valeur | un cache KV plus petit à l'inférence (module 07) |
| `q·k` brut | QK-norm ([Henry et al., 2010.04245](https://arxiv.org/abs/2010.04245)) : normaliser requêtes et clés avant le produit scalaire | les scores ne peuvent pas exploser, donc l'entraînement est plus stable |
| des biais partout | aucun biais | moins de paramètres ; la qualité tient |

Deux résultats de 2025 vont plus loin. L'attention à porte (gated attention)
place une porte sigmoïde sur la sortie de chaque tête ; elle stabilise
l'entraînement et supprime les attention sinks (puits d'attention), ces têtes qui
déversent leur poids sur le premier token ([Qiu et al., 2505.06708](https://arxiv.org/abs/2505.06708)).
Dynamic Tanh, `tanh(αx)` avec un `α` appris, peut remplacer complètement les
couches de normalisation ([Zhu et al., 2503.10622](https://arxiv.org/abs/2503.10622)).
Le module 05 ouvre SmolLM2, qui utilise toutes les lignes du tableau sauf QK-norm.

**L'optimiseur.** `train.py` utilise AdamW avec un weight decay (décroissance des
poids) de 0.1 sur tous les tenseurs, gains et biais de LayerNorm compris. nanoGPT
en exempte ces tenseurs 1-D, car tirer un gain vers 0 rétrécit un signal au lieu
de limiter un poids. On garde un seul groupe dans l'optimiseur pour que le code
reste court, et on n'a pas mesuré la différence ; séparer les groupes est un
exercice bonus de dix lignes.
Depuis fin 2024, beaucoup de concours de vitesse d'entraînement (speed runs) sur
petits modèles entraînent les matrices de poids 2-D avec Muon, qui orthogonalise
chaque mise à jour ([Liu et al., 2502.16982](https://arxiv.org/abs/2502.16982),
environ deux fois l'efficacité de calcul d'AdamW dans leurs exécutions). Le mettre
ici à la place d'AdamW est un bon exercice bonus.

## Pratique

Tout tourne depuis le projet uv `python/`. La première mise en place télécharge
les wheels Torch pour MPS :

```bash
cd modules/04-attention-transformer/python && uv sync
```

**Étape 1 : l'attention en numpy.** Pas encore de réseau de neurones ; juste le
calcul central et le masque, en une figure :

```bash
uv run python scripts/step1_numpy_attention.py
```

**Étape 2 : entraîner le petit GPT sur tiny-shakespeare (MPS).** ~620k paramètres,
3 couches, 4 têtes, `d_model=128`, contexte de 128. Les checkpoints et un journal
d'entraînement arrivent dans `../models/` (ignoré par git) :

```bash
uv run python scripts/train.py
```

À prévoir sur un **Apple M5** : environ **4 minutes** pour 5000 itérations (239 s
dans notre exécution). Tu devrais voir la perte d'entraînement passer de 4.22 à
1.54 et celle de validation descendre à 1.73 (`results/train_summary.json`), avec
à la fin un échantillon de ce genre :

```
ROMEO:
With her the hunts destrend this and
From not, and shall of you have will for you?

BANVOLIO:
O he mean.
```

Ce n'est pas de l'anglais, mais il y a des noms de personnages, de la
ponctuation, des retours à la ligne et une cadence shakespearienne, le tout appris
à partir de caractères bruts.

**Étape 3 : les figures** (courbe de perte, grille d'attention, génération au fil
de l'entraînement, embeddings de position et gif d'attention), à partir du
checkpoint entraîné :

```bash
uv run python scripts/figures.py
```

**Étape 4 : exporter les poids** pour le projet final en Zig du module 07. Écrit
`artifacts/tiny_gpt_weights.bin` (f32 bruts little-endian, ordre des tenseurs
fixe), `tiny_gpt_config.json` (dimensions + manifeste tenseur par tenseur) et `tokenizer_chars.json`,
tous documentés dans [`artifacts/EXPORT_FORMAT.md`](artifacts/EXPORT_FORMAT.md) :

```bash
uv run python scripts/export_weights.py
```

## Exercices

Des squelettes dans [`exercises/`](exercises/) avec des marqueurs `# TODO(you):` ;
des réponses vérifiées dans [`solutions/`](solutions/). Lance-les depuis `python/`,
par exemple `uv run python ../exercises/ex_a_single_head_attention.py`.

- **(a) L'attention à une tête en numpy** : implémente la passe avant d'une tête
  causale à partir de `X` et des projections `W_q/W_k/W_v`. L'exercice se vérifie
  seul contre une référence ; il confirme que les lignes ont pour somme 1 et ne
  regardent jamais le futur.
- **(b) Retire le masque causal** : implémente `make_noncausal`, puis une *sonde de
  fuite du futur*, déterministe, en apporte la preuve : changer un token en `t+1`
  déplace la prédiction du modèle causal en `t` d'exactement `0`, mais déplace
  celle du modèle non causal. L'étiquette, le token suivant que le modèle doit
  prédire, est visible à travers l'attention. Le script de mesure entraîne ensuite un petit modèle causal et un petit modèle non causal
  pendant 1 500 pas chacun et les évalue tous deux sur la validation
  (`results/ex_b_causal_mask.json`, environ 75 s sur un M5) :

  | Modèle | Perte de validation |
  |---|---:|
  | causal | 1.910 |
  | non causal, futur visible | 2.329 |
  | non causal, masque remis, comme à la génération | 2.875 |

  Exploiter la fuite demande un circuit de copie, que ce petit modèle n'a pas
  formé en 1 500 pas : voir le futur ne fait donc pas baisser sa perte. Les dégâts
  apparaissent à la génération, où le futur n'existe pas : remets le masque, et le
  modèle non causal est moins bon de presque un nat entier. L'entraînement et la
  génération doivent voir le même masque.
- **(c) Échantillonnage top-k et température** : implémente la température et le
  filtrage top-k des logits, et produis une figure qui compare les échantillons du
  modèle entraîné sous quatre réglages (voir `figures/ex_c_sampling_comparison.png`).
  Regarde la température basse devenir prudente et répétitive, et la température
  haute partir dans tous les sens.

## Bilan : tu sais maintenant…

- écrire de zéro l'attention par produit scalaire normalisé et dire pourquoi on la
  met à l'échelle ;
- expliquer le masque causal et *démontrer* ce qui casse sans lui ;
- assembler l'attention multi-têtes, un MLP et un bloc résiduel pre-norm en un GPT,
  avec les seules primitives de `nn.Module` ;
- entraîner ce GPT sur MPS et lire sa courbe de perte, ses échantillons et ses têtes d'attention ;
- orienter la génération avec la température et le top-k ;
- sérialiser un transformer entraîné dans un format exact à l'octet près, indépendant du langage.

## Suite

[Module 05](../05-transformers-library/README.md) : tu connais chaque ligne d'un
GPT de 620k paramètres. Le module 05 charge un modèle pré-entraîné de 360M
paramètres avec la bibliothèque de Hugging Face et y trouve la même disposition de
blocs, avec des pièces plus récentes.

## Lectures complémentaires

- Cours LLM de Hugging Face, chapitre 1 : [How do Transformers work?](https://huggingface.co/learn/llm-course/chapter1)
- Andrej Karpathy : [nanoGPT](https://github.com/karpathy/nanoGPT) (ce module en est un cousin plus petit, qui passe d'abord par l'image)
- Andrej Karpathy : [nanochat](https://github.com/karpathy/nanochat) (octobre 2025) : toute la chaîne dans un seul petit dépôt, du tokeniseur et du pré-entraînement au fine-tuning pour le chat, à l'évaluation et à une interface web

> **Plus tard :** le module 07 réimplémente l'*inférence* de ce modèle précis en **Zig**,
> en lisant directement dans `artifacts/` les poids que tu as exportés ici, sans
> Python à l'exécution. La disposition des octets dont il dépend est fixée dans `artifacts/EXPORT_FORMAT.md`.
