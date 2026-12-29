<!-- i18n: source=README.md sha256=33f952daa584 -->
# Module 07 — Les rouages de l'inférence : ton GPT, sans framework

> Le module 04 a *entraîné* un tout petit GPT avec un framework qui faisait le
> gros du travail : autograd, `nn.Linear`, `F.softmax`, `model.generate`. Ici, tu
> fais *tourner* exactement ce modèle **sans rien** : quelques centaines de lignes
> de Zig qui lisent les octets bruts des poids et rendent compte de chaque
> flottant. Pas de PyTorch, pas d'autograd, pas de boucle de décodage cachée.
> Juste des embeddings (plongements), LayerNorm, l'attention avec un cache KV, un
> MLP avec GELU et l'échantillonnage : la mécanique dont `llama.cpp` est fait, à
> une taille qui tient dans ta tête.

Le modèle est le GPT au niveau du caractère du module 04, avec ses 619 776
paramètres, exporté dans un blob binaire documenté
(`../04-attention-transformer/artifacts/`). Le moteur Zig de ce module charge ce
blob et reproduit les logits de PyTorch avec une **différence absolue maximale de
~3e-6**. Ce moteur digne de confiance te sert ensuite à *voir* les deux choses
que les frameworks cachent le mieux : le **cache KV** et la **quantification**.

**🕹 Interactif :** [Cache KV et int8](../../explorables/07-kv-cache.html) —
le même décodage de 128 tokens avec et sans cache, chaque case d'attention
comptée, plus la courbe de débit mesurée dans ce module et la quantification int8.

**✅ Quiz :** [10 questions](../../quizzes/07.html) — teste-toi une fois que le moteur Zig donne les mêmes résultats que PyTorch.

## Objectifs

À la fin, tu sauras :

- **charger un transformer à partir d'octets bruts** : lire un manifeste de
  tenseurs, découper un blob f32 à plat, et brancher à la main les embeddings,
  LayerNorm, QKV, l'attention, le MLP et une tête LM aux poids partagés avec
  l'embedding ;
- expliquer et implémenter le **cache KV**, et mesurer la courbe de décodage
  qu'il produit, linéaire au lieu de quadratique ;
- distinguer le **préremplissage (prefill) du décodage (decode)** et voir pourquoi
  le masque causal disparaît dans la boucle de décodage ;
- implémenter de zéro l'échantillonnage par **température, top-k et top-p** ;
- quantifier des poids en **int8**, raisonner sur le compromis taille/qualité, et
  faire le lien avec les formats `Q8_0` / `Q4_K` de GGUF (GGUF est le format de
  fichier de llama.cpp ; voir l'atelier de quantification) ;
- prouver que ton moteur donne les mêmes résultats que PyTorch avec un **test de
  parité**, sur lequel repose la crédibilité de tout ce qui précède.

## Ce que tu verras

Ici, chaque idée produit une figure.

**La parité : tout le module repose dessus.** Même prompt, mêmes poids, deux
passes avant indépendantes (PyTorch et Zig). Les logits tombent sur la droite
`y = x` ; l'histogramme des erreurs est un pic à zéro (max |Δ| ≈ 3e-6, tolérance
1e-3). Si ce test passe, le moteur *est* le modèle.

![Nuage de points de parité et histogramme des erreurs](figures/parity_scatter.png)

**Le cache KV, dessiné.** Chaque pas de décodage ajoute une colonne de clé (et une
de valeur) par tête et par couche ; l'attention lit toutes les colonnes présentes.
La case rouge est le nouveau token ; les cases bleues sont réutilisées telles
quelles, et c'est cette réutilisation qui fait tout l'intérêt du cache.

![Ce que le cache KV stocke](figures/kv_cache_schematic.png)

**Devine d'abord.** Sans le cache, chaque nouveau token oblige à repasser tout le
texte précédent dans le modèle. Pour générer 128 tokens, combien de fois le moteur
est-il plus rapide avec le cache : 2, 10 ou 60 ? Choisis une réponse.

**Décodage linéaire ou quadratique.** Avec le cache, le débit reste plat quand le
contexte s'allonge (~500 tok/s) ; sans lui, chaque pas recalcule toute la séquence
et le débit s'effondre. L'accélération grandit avec le contexte : 8× à 16 tokens,
**63× à 128**. La ligne est plate ici parce que l'attention ne pèse qu'une petite
part du travail à 128 tokens. Sur un grand modèle à long contexte, le décodage
avec cache ralentit aussi, puisque chaque pas lit tout le cache.

![Temps avec et sans cache KV : linéaire ou quadratique](figures/kv_cache_timing.png)

**Quantification int8.** Les poids suivent presque une gaussienne ; l'int8 par
ligne ramène chaque valeur sur une grille de 255 niveaux, avec une échelle par
ligne.

![Distribution des poids et grille int8](figures/quant_weight_hist.png)

**Devine d'abord.** L'int8 stocke chaque poids sur un octet au lieu de quatre. Que
fait-il à la vitesse de décodage de ce moteur : il l'augmente, il la réduit, ou il la
laisse à peu près inchangée ? Choisis une réponse.

**Le gain, et le prix.** Le fichier de poids passe de 2.48 Mo à 0.63 Mo (3.9× plus
petit), alors que les logits bougent à peine (max |Δ| ≈ 0.06) et que la perplexité
sur du texte mis de côté change de 0.0006 (4.6574 → 4.6568 ; l'int8 est un cheveu
plus bas). La vitesse de décodage est pratiquement inchangée ici ; la vraie raison
est expliquée dans l'[atelier de quantification](#latelier-de-quantification).

![Taille du fichier int8](figures/quant_filesize.png)
![Erreur sur les logits, int8 contre f32](figures/quant_parity_hist.png)

## L'histoire

Ce modèle, tu l'as déjà construit ; tu as juste laissé un framework le faire
tourner. L'écart entre « j'ai entraîné un GPT » et « je comprends comment un GPT
tourne », c'est exactement le code de ce module. Charger les poids t'oblige à
connaître la disposition des octets. Écrire l'attention t'oblige à connaître le
découpage QKV et le masque causal. Écrire la *boucle de décodage* t'oblige à
découvrir le cache KV : sans lui, générer le token 100 recalcule pour rien les
clés et les valeurs des tokens 0–99, et tu peux regarder les tokens par seconde
s'écrouler. Quantifier t'oblige à constater que la plupart des octets d'un modèle
tolèrent une faible précision. Rien de tout cela ne se voit depuis
`model.generate(...)` ; tout se voit ici.

## La boucle de décodage en un coup d'œil

```mermaid
flowchart TD
    A["prompt tokens"] --> B["PREFILL: step each prompt token,<br/>filling the KV cache"]
    B --> C["logits at last position"]
    C --> D["sample next token<br/>(temperature - top-k - top-p)"]
    D --> E["DECODE: step the new token<br/>at position pos, append K/V to cache"]
    E --> F{"reached token budget<br/>or context limit?"}
    F -- no --> D
    F -- yes --> G["emit generated text"]
    E -. "reads cached K/V for all<br/>earlier positions (O(pos))" .-> E
```

Le préremplissage remplit le cache avec le prompt ; le décodage émet un token par
passe avant, et chaque passe ne traite que le nouveau token et lit le reste dans
le cache. La [fiche d'algorithme](ALGORITHM.md) parcourt les versions Python et
Zig ligne par ligne.

## Pratique

Chaque étape tient en une commande.

**Compile le moteur** (Zig 0.16 ; ReleaseFast, le mode de compilation optimisé de
Zig, sans vérifications de sûreté, est le mode conseillé) :

```bash
cd modules/07-inference-internals/zig
zig build            # -> zig-out/bin/tiny-gpt
zig build test       # kernel unit tests: LayerNorm, softmax, GELU, erf
```

**Génère du texte** : la commande phare.

```bash
zig-out/bin/tiny-gpt generate --prompt "ROMEO:" --tokens 200 --temperature 0.8
```

```
ROMEO:
For his a did a day.

LUCENTIO:
Why now, I come the projest their do to put the ...
```

(Le modèle est minuscule et travaille au niveau du caractère : il sait écrire des
mots et indiquer qui parle, mais son texte ne reste pas cohérent. C'est la qualité que tu as vue
à la fin du module 04. Essaie `--top-k 20`, `--top-p 0.9` ou `--seed N`.) À
noter : le contexte de ce checkpoint est de **128 tokens** ; la génération
s'arrête là.

**Prouve qu'il donne les mêmes résultats que PyTorch** (le contrôle de parité et
sa figure) :

```bash
cd ../python
uv run python scripts/parity.py     # asserts max|Δ logit| < 1e-3, draws the scatter
uv run pytest -q                    # the same check, as a test, + the selfcheck below
```

**Régénère toutes les figures :**

```bash
uv run python scripts/figures.py    # KV-cache + quantization figures and figures/results.json
```

**Mesure le cache KV toi-même :**

```bash
cd ../zig
zig-out/bin/tiny-gpt bench                       # tokens/sec, cache on vs off
zig-out/bin/tiny-gpt generate --prompt "ROMEO:" --tokens 120 --no-cache   # the slow path
zig-out/bin/tiny-gpt selfcheck                   # cached decode vs an independent full recompute
```

### L'atelier du cache KV

Le moteur implémente **les deux** stratégies de décodage à partir d'une seule
primitive, `step` (voir [`zig/src/gpt.zig`](zig/src/gpt.zig)). Avec le cache,
chaque pas est en O(contexte) ; avec `--no-cache`, il rejoue toute la séquence, en
O(contexte²) par pas. Pour tester le cache lui-même, `selfcheck` lance un
troisième chemin, `forwardFull` : tout le prompt en une passe, avec une matrice de
scores T×T masquée et sans cache. Ses logits doivent être ceux du décodage avec
cache à chaque position. C'est le cas (max |Δ| = 0), et un bug du cache le fait
échouer : lire la case une position trop tôt donne max |Δ| ≈ 7. Seule la vitesse
change :

| contexte | AVEC cache (tok/s) | SANS cache (tok/s) | accélération |
|--------:|-----------------:|------------------:|--------:|
| 16      | 582              | 72                | 8×      |
| 64      | 507              | 17                | 30×     |
| 128     | 490              | 8                 | **63×** |

(Apple M5, un seul thread, ReleaseFast, Zig scalaire, d'après
[`figures/bench.csv`](figures/bench.csv). Les chiffres absolus sont modestes parce
qu'il n'y a ni SIMD ni BLAS ; c'est la *forme* des courbes qui compte.)

L'accélération grandit avec le contexte : à n tokens, elle vaut environ n/2.
Pourquoi environ n/2, et pas le compte de l'attention ? Sans cache, chaque nouveau
token refait passer tous les tokens précédents dans toutes les matrices de poids :
QKV, projection de sortie, MLP et tête, soit ici 598 144 multiplications-additions
par token. Les scores d'attention n'ajoutent que 768·t à la position t. Sur une
génération de n tokens, cela fait environ n²/2 passages de token contre n. Compter
les deux termes pour les boucles exactes que `bench` exécute donne 7.5×, 31× et
62× à 16, 64 et 128 tokens
([`figures/results.json`](figures/results.json)), proche des 8×, 30× et 63×
mesurés. L'attention seule donnerait 43× à 128 ; elle ne prend le dessus qu'au-delà
de t ≈ 800. À contexte plein, le cache stocke
`2 × 3 layers × 4 heads × 128 × 32 = 98,304` flottants (~384 Ko) ; le
[schéma](figures/kv_cache_schematic.png) dessine exactement cela. Dans un vrai LLM,
c'est ce même tenseur qui rend les longs contextes si gourmands en mémoire.
Llama 3 70B (80 couches, 8 têtes clé/valeur de 128 dimensions, bf16) stocke environ
320 Ko par token : quelque 40 Go pour une seule séquence de 128K tokens, contre
140 Go de poids. Un lot (batch) de telles séquences dépasse la taille des poids.
C'est pourquoi les modèles récents réduisent le cache : l'attention à requêtes
groupées (grouped-query attention, GQA, [arXiv
2305.13245](https://arxiv.org/abs/2305.13245)) partage chaque clé et chaque valeur
entre plusieurs têtes de requête, et l'attention latente multi-têtes (multi-head
latent attention, MLA, [arXiv
2405.04434](https://arxiv.org/abs/2405.04434)) de DeepSeek-V2 stocke à la place un
petit vecteur latent.

### L'atelier de quantification

`quantize` convertit le blob f32 en un fichier int8 **Q8**, par quantification
symétrique par ligne (une échelle f32 par ligne de sortie, des valeurs dans
`[-127, 127]`) :

```bash
cd ../zig
zig-out/bin/tiny-gpt quantize --out tiny_gpt_weights.q8.bin   # 2.48 MB -> 0.63 MB
zig-out/bin/tiny-gpt generate --prompt "ROMEO:" --tokens 120 --q8 tiny_gpt_weights.q8.bin
zig-out/bin/tiny-gpt perplexity --text ../corpus/heldout.txt                       # f32
zig-out/bin/tiny-gpt perplexity --text ../corpus/heldout.txt --q8 tiny_gpt_weights.q8.bin  # int8
```

Résultats sur l'extrait de Shakespeare mis de côté :

| poids | taille du fichier | perplexité | max \|Δ\| des logits vs f32 | décodage |
|---------|----------:|-----------:|-----------------------:|-------:|
| f32     | 2.48 Mo   | 4.6574     | —                      | ~480 tok/s |
| int8 Q8 | 0.63 Mo   | 4.6568     | 0.06                   | ~490 tok/s |

Les tailles, les perplexités et l'écart sur les logits sont dans
[`figures/results.json`](figures/results.json) ; les vitesses de décodage sont dans
`figures/quant_tokens_per_sec.png`. La perplexité découpe le texte en fenêtres de
128 tokens sans recouvrement ; chaque fenêtre commence sans contexte, et aucune
prédiction ne franchit le bord d'une fenêtre.

**Une note honnête sur la vitesse.** Notre moteur *déquantifie* les poids int8 en
f32 au chargement et exécute exactement le même calcul : la vitesse de décodage ne
change donc pas. Le gain que tu peux voir ici est de **3.9× sur le disque**
(en RAM, tout est de nouveau en f32), et ce qui compte, c'est qu'il ne coûte pratiquement rien en qualité. Les
vrais moteurs gagnent aussi en *vitesse*, mais seulement sur de grands modèles
limités par la bande passante mémoire, où lire moins d'octets de poids par token
accélère directement les produits matriciels (et avec de vrais kernels int8). Un
pas matrice-vecteur fait une multiplication-addition par poids lu : deux flops pour
4 octets en f32. Une puce capable de bien plus de flops par octet que cela attend
la mémoire : le pas est *limité par la bande passante* (bandwidth-bound), et moins
d'octets veut dire plus de vitesse. Ici, tout le modèle de 2.48 Mo tient dans les
caches du CPU et notre boucle scalaire est lente : le pas est *limité par le
calcul* (compute-bound). C'est l'arithmétique, pas la lecture, qui fixe le rythme,
et il n'y a pas de bande passante à économiser. L'atelier montre honnêtement le
compromis au lieu de simuler une accélération.

**Le lien avec le monde réel.** GGUF est le format de fichier de llama.cpp pour les
poids. Le format de cet atelier est un `Q8_0` réduit à l'essentiel : le `Q8_0` de
GGUF est aussi symétrique sur 8 bits, mais par **blocs de 32** poids avec une
échelle fp16 par bloc, et non par ligne. Le `Q4_K` que tu vois sur les model cards
de Hugging Face descend à **4 bits**, dans des super-blocs de 256 poids
avec des échelles de sous-bloc sur 6 bits, soit environ 4.5 bits par poids : même
idée, plus agressive, avec plus de comptabilité. Voir la [spécification GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md),
[llama.cpp](https://github.com/ggml-org/llama.cpp) et la
[documentation de Hugging Face sur la quantification](https://huggingface.co/docs/transformers/quantization).

Tout cela est de la quantification *après entraînement* (post-training) : on
entraîne en flottants, on arrondit ensuite. Depuis 2025, certains modèles sont
entraînés sur peu de bits dès le départ. BitNet b1.58 2B4T
([arXiv 2504.12285](https://arxiv.org/abs/2504.12285)) est un modèle de 2B
paramètres dont les poids ne prennent que les valeurs −1, 0 et +1, entraîné ainsi
et exécuté avec ses propres kernels CPU ; les modèles gpt-oss d'OpenAI ont été
publiés avec les poids de leurs experts au format MXFP4, sur 4 bits. Le module 23
revient sur la quantification, et le module 28 entraîne le char-GPT du module 04
avec des poids ternaires.

## Exercices

Des squelettes avec un test qui échoue, dans [`exercises/`](exercises) ; des
réponses vérifiées, dans [`solutions/`](solutions). Chacun réimplémente un kernel
qui existe aussi dans le moteur ; lance-les depuis `zig/` avec
`zig test ../exercises/<file>.zig`.

- **A : LayerNorm** ([`ex_a_layernorm.zig`](exercises/ex_a_layernorm.zig)) :
  implémente le kernel LayerNorm ; le test le compare à des valeurs de référence
  tirées de `torch.nn.LayerNorm`. Attention à la variance biaisée et à `eps`.
- **B : échantillonnage top-p (nucleus)** ([`ex_b_topp.zig`](exercises/ex_b_topp.zig)) :
  implémente la coupure adaptative qui garde le plus petit ensemble de tokens
  atteignant la masse de probabilité `p`, puis renormalise. C'est la routine que le
  moteur exécute derrière `--top-p`.
- **C : perplexité, f32 contre int8** ([`ex_c_perplexity.zig`](exercises/ex_c_perplexity.zig)
  + le script de mesure fourni [`ex_c_perplexity.py`](exercises/ex_c_perplexity.py)) :
  complète la « plomberie » log-softmax/NLL qui traite les logits exportés, puis
  lance le script pour mesurer à quel point l'int8 coûte peu sur du texte mis de
  côté. Le script exécute la commande `perplexity` du moteur déjà compilé, pas ta
  fonction ; c'est `zig test` qui vérifie ton code.

## Bilan : tu sais maintenant…

- charger les poids d'un transformer depuis un format binaire documenté et exécuter
  une passe avant correcte sans framework ;
- dessiner la forme exacte du cache KV et expliquer pourquoi le décodage est en O(n)
  avec lui et en O(n²) sans lui ;
- distinguer le préremplissage du décodage et dire où part le calcul de chaque
  token ;
- implémenter l'échantillonnage par température, top-k et top-p ;
- quantifier un modèle en int8, chiffrer le compromis taille/qualité et le situer
  par rapport aux formats GGUF `Q8_0`/`Q4_K` ;
- défendre l'exactitude de ton moteur avec un test de parité sous 1e-3 face à
  PyTorch.

## Suite

**Le parcours 2 en un coup d'œil.** *Qu'y a-t-il dans un modèle de langage, et
comment le mesurer, l'adapter et le faire tourner ?* 04 : l'attention, un MLP et un
flux résiduel, entraînés sur des caractères, avec des têtes qui apprennent des
tâches différentes. 05 : SmolLM2-360M, dont les deux tiers sont du MLP, garde
cette structure avec des pièces plus récentes. 05½ : des séparations, une matrice
de confusion et une vérification des fuites de données distinguent un vrai gain d'un faux. 06 : LoRA sur
moins de 3% des poids change le comportement, pas les connaissances. 07 : quelques
centaines de lignes de Zig donnent les mêmes résultats que PyTorch ; le cache KV
fait gagner 63× à 128 tokens, et l'int8 divise la taille du fichier par 3.9.

Le [module 08](../08-vision/README.md) ouvre le parcours 3. Les modèles de ce
parcours-ci lisent du texte de gauche à droite ; le module 08 demande si la même
mécanique marche sur des pixels.

## Lectures complémentaires

- **[llama2.c](https://github.com/karpathy/llama2.c)** — le moteur d'inférence en C
  de Karpathy, en un seul fichier ; ce module est son cousin spirituel en Zig.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** et la
  **[spécification GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)** —
  la version de production de tout ce que tu vois ici : de nombreux formats de
  quantification, des kernels SIMD/Metal, le même cache KV.
- **[Documentation de Hugging Face sur la quantification](https://huggingface.co/docs/transformers/quantization)**
  — `Q8_0`, `Q4_K`, GPTQ, AWQ, bitsandbytes en pratique.
- **L'étape suivante, pour de vrai :** récupère un **SmolLM3 au format GGUF** et
  fais-le tourner avec **llama.cpp**. C'est *littéralement* ce que tu viens de
  construire, la même boucle (charger les poids → préremplir → décoder avec le
  cache KV → échantillonner), en plus grand, quantifié plus fort et avec des
  kernels optimisés à la main. Plus rien là-dedans ne sera un mystère.
- **Décoder plus vite qu'un token par passe.** Le décodage spéculatif (speculative
  decoding, [arXiv 2211.17192](https://arxiv.org/abs/2211.17192)) laisse un petit
  modèle brouillon (draft model) proposer plusieurs tokens, que le grand modèle
  vérifie en une seule passe, avec la même distribution de sortie ; EAGLE-3
  ([arXiv 2503.01840](https://arxiv.org/abs/2503.01840)) en est une version
  récente. PagedAttention ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)),
  le cœur de vLLM, stocke le cache KV dans des pages de taille fixe pour qu'un
  serveur puisse loger beaucoup de séquences en mémoire.
