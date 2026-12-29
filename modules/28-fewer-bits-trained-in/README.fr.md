<!-- i18n: source=README.md sha256=212f7bda30c9 -->
# Module 28 : Moins de bits, dès l'entraînement

Le module 23 a arrondi les poids d'un modèle entraîné à 8 et à 4 bits, et l'a payé en
perplexité. Ce module pose deux questions plus difficiles sur les bits :

**La question.** À taille de fichier fixée, entraîner avec très peu de bits bat-il
l'arrondi d'un modèle flottant, et où le cache KV casse-t-il ?

Il a quatre sections, chacune avec une figure et ses chiffres à côté :

1. **Ternaire, dès l'entraînement** : le char-GPT du module 04, avec chaque poids des blocs dans {−1, 0, 1} pendant l'entraînement (BitLinear), face à des modèles flottants arrondis à 4 et 2 bits, à taille de fichier égale.
2. **La conversion en bf16 à l'export** : comment le fichier d'un modèle ternaire peut différer du modèle entraîné, et comment une conversion peut annuler un fine-tuning (affinage).
3. **Le cache KV à la main** : les clés et les valeurs de SmolLM2-360M arrondies à 8, 4, 3 et 2 bits, dans deux dispositions, avec et sans rotation.
4. **À la manière des bibliothèques** : le cache quantifié de mlx-lm, sa perplexité, sa taille et sa vitesse à côté de la version écrite à la main.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/), écrit par
le script qui l'a mesuré. Avant toute exécution, nous avons noté ce que nous attendions ;
[Ce que nous attendions, et ce qui s'est passé](#ce-que-nous-attendions-et-ce-qui-sest-passé)
juge chaque prévision.

C'est le cinquième module du parcours 8, **Bien utiliser les modèles**. Lis-le après le
[module 23](../23-compression/README.md). Ensuite, le
[module 24](../24-reinforcement-learning/README.md) ouvre le parcours 9 avec
l'apprentissage par renforcement.

**🕹 Interactif :** [Moins de bits, dès l'entraînement](../../explorables/28-fewer-bits-trained-in.html) :
rejoue les exécutions à taille égale ; fais passer un poids latent de l'autre côté du
seuil ternaire et regarde la conversion en bf16 ; arrondis les clés en cache d'un vrai
modèle, avec les bits et la disposition de ton choix, et regarde la falaise.

**✅ Quiz :** [10 questions](../../quizzes/28.html) : teste-toi une fois les quatre sections lues.

## Objectifs

À la fin, tu sauras :

- écrire BitLinear : des poids ternaires absmean (mis à l'échelle par la moyenne des |W|), des entrées sur 8 bits et le gradient straight-through ;
- compter les octets d'un modèle, et comparer des modèles à taille de fichier égale, pas à nombre de paramètres égal ;
- dire pourquoi une comparaison équitable règle la forme et le taux de chaque bras, et note sur du texte qu'aucun choix n'a regardé ;
- dire comment une conversion en bf16 à l'export peut changer les codes d'un modèle ternaire ;
- quantifier un cache KV par token et par canal, et dire ce qu'une rotation de Hadamard fait aux valeurs extrêmes ;
- utiliser le cache quantifié de mlx-lm et le vérifier face à ta propre règle.

## Mise en place

La section 1 entraîne 89 petits modèles, soit environ une heure et demie d'entraînement sur
un Mac de 16 Go, en morceaux de 4.5 minutes au plus qui s'interrompent et reprennent ;
chacun des autres scripts prend une minute ou deux. Tu peux lire la leçon sans rien
exécuter. Ce qu'il faut installer, les durées et la mémoire sont en haut de
[Lancer](#lancer) ; les graines sont dans les [notes de labo](#notes-de-labo).

La section 1 lit wikitext comme le fait le module 19. Un token y est un caractère ; le
vocabulaire contient tous les caractères vus au moins 10 fois dans la partie
d'entraînement (316), plus un identifiant pour les plus rares : 317. Les 200 000 derniers
caractères sont mis de côté et coupés en deux moitiés de 100 000 : la moitié de
**réglage** (« tune ») choisit les formes et les taux, la moitié de **mesure** (« report »)
note les gagnants. Aucun choix ne regarde la moitié de mesure.

## 1 · Ternaire dès l'entraînement, face à des flottants arrondis après

Le module 23 arrondissait les poids après l'entraînement. BitNet b1.58 (Ma et al.,
[arXiv:2402.17764](https://arxiv.org/abs/2402.17764), 2024) s'entraîne avec l'arrondi déjà
en place. Chaque couche linéaire des blocs devient une **BitLinear**
(`src/bitlinear.py`) :

```
weights      g = mean |W| over the matrix;  code = clamp(round(W / g), −1, 1);  W′ = code · g
inputs       per token: s = 127 / max |x|;   x′ = clamp(round(x · s), −128, 127) / s
forward      y = x′ W′ᵀ + b
backward     as if both roundings were the identity
```

La dernière ligne (« passe arrière : comme si les deux arrondis étaient l'identité ») est
l'**estimateur straight-through** (« tout droit à travers » ; Bengio et al.,
[arXiv:1308.3432](https://arxiv.org/abs/1308.3432), 2013) : `round` a un gradient nul
presque partout, donc la passe arrière le saute et le gradient arrive sur des poids
**latents** flottants, que l'optimiseur conserve. Seuls les codes et une échelle par
matrice vont dans le fichier. Trois codes demandent log₂ 3 = 1.58 bit, d'où « b1.58 » ;
cinq codes tiennent dans un octet (3⁵ = 243 ≤ 256), donc nous comptons 1.6 bit par poids.
L'exercice (a) montre pourquoi l'entraînement compte : le char-GPT entraîné du module 04,
arrondi en ternaire après l'entraînement, passe de 1.69 à 4.34 nats.

**Quatre bras, deux budgets.** Chaque modèle est de la classe du char-GPT du module 04
(des têtes de 32 canaux), entraîné pendant 1 000 pas de 32 × 128 caractères, soit
4 096 000 caractères en tout, avec AdamW, warmup et décroissance cosinus. Un fichier
contient :

| Bras | Poids des blocs | Tout le reste |
|---|---|---|
| ternaire, dès l'entraînement | 1.6 bit, une échelle sur 16 bits par matrice | 16 bits |
| flottant, arrondi à 4 bits | 4 bits + une échelle et un biais sur 16 bits par groupe de 32 = 5 bits | 16 bits |
| flottant, arrondi à 2 bits | 2 + 1 = 3 bits | 16 bits |
| flottant, stocké sur 16 bits | 16 bits | 16 bits |

« Tout le reste », ce sont les embeddings de token et de position, les LayerNorm et les
biais. Les bras arrondis utilisent la règle affine du module 23 (celle de MLX) après
l'entraînement, sur les poids seulement ; le bras ternaire arrondit aussi ses activations
à 8 bits, un handicap que les bras arrondis n'ont pas. Des groupes de 32, et non de 64,
permettent à la largeur d'être n'importe quel multiple de 32.

Chaque bras reçoit trois formes (la plus profonde, une intermédiaire, et une large à un
seul bloc) dont le fichier s'écarte du budget, 0.5 Mo ou 1.5 Mo, de 10% au plus (ici, 1 Mo vaut
10⁶ octets). À 0.5 Mo, le bras ternaire essaie donc 288 × 1, 160 × 5 et 128 × 10
(largeur × blocs), et le bras 4 bits essaie 192 × 1, 128 × 3 et 96 × 6. Veldanda
([arXiv:2609.29397](https://arxiv.org/abs/2609.29397), 2026) a montré que, sur des modèles
aussi petits, la forme de la référence (baseline) peut à elle seule décider du verdict :
chaque bras suit donc le même protocole, écrit avant toute exécution :

1. la forme intermédiaire aux taux 1e-3, 3e-3 et 1e-2, graine 0, et un cran plus loin si le meilleur est à une extrémité ;
2. les deux autres formes au meilleur taux, graine 0 ;
3. la meilleure forme et le meilleur taux avec les graines 1 et 2.

Les choix utilisent la moitié de réglage ; les tableaux donnent la perte sur la moitié de
mesure, moyenne ± écart type sur les trois graines.

![Perte sur les données mises de côté selon la taille du fichier, quatre bras, avant et après le suivi](figures/matched.png)

**Tel que fixé d'avance :**

| Budget | Bras | Forme, taux | Fichier | Caractères par paramètre | Perte (nats par caractère) |
|---|---|---|---|---|---|
| 0.5 Mo | ternaire | 288 × 1, 1e-2 | 464,034 octets | 3.6 | **1.723** ± 0.041 |
| | 4 bits | 128 × 3, 1e-2 | 493,056 octets | 6.3 | 1.728 ± 0.016 |
| | 2 bits | 128 × 5, 1e-2 | 499,712 octets | 3.9 | 1.949 ± 0.030 |
| | 16 bits | 96 × 2, 1e-2 | 533,184 octets | 15.4 | 1.779 ± 0.008 |
| 1.5 Mo | ternaire | 608 × 1, 3e-3 | 1,446,562 octets | 0.9 | **1.617** ± 0.007 |
| | 4 bits | 160 × 7, 1e-2 | 1,516,160 octets | 1.8 | 1.785 ± 0.037 |
| | 2 bits | 480 × 1, 3e-3 | 1,478,400 octets | 1.4 | 1.692 ± 0.015 |
| | 16 bits | 224 × 1, 3e-3 | 1,410,304 octets | 5.8 | 1.672 ± 0.006 |

Deux choses paraissent anormales dans ce tableau. Le bras 4 bits fait moins bien à 1.5 Mo (1.785) qu'à
0.5 Mo (1.728). Et quatre des huit gagnants ont un seul bloc, alors que le protocole n'a
réglé le taux que sur la forme intermédiaire : ils ont donc tourné à un taux choisi pour
une autre forme. Dans la case 4 bits à 1.5 Mo, la forme à un bloc (384 × 1) a tourné à
1e-2 et obtenu 2.399.

**Suivi, non fixé d'avance.** Nous l'avons écrit après avoir vu le tableau ci-dessus :
`src/followup.py` donne à la forme à un bloc de chaque case son propre taux (même grille,
même règle), puis les graines 1 et 2 à son meilleur taux. Chaque case garde celui des deux
gagnants qui a la perte la plus basse sur la moitié de réglage.

| Budget | Bras | Gagnant | Forme, taux | Perte | Changement |
|---|---|---|---|---|---|
| 0.5 Mo | ternaire | inchangé | 288 × 1, 1e-2 | 1.723 ± 0.041 | |
| | 4 bits | un bloc | 192 × 1, 3e-3 | **1.718** ± 0.006 | −0.010 |
| | 2 bits | un bloc | 256 × 1, 3e-3 | 1.759 ± 0.007 | −0.190 |
| | 16 bits | inchangé | 96 × 2, 1e-2 | 1.779 ± 0.008 | |
| 1.5 Mo | ternaire | inchangé | 608 × 1, 3e-3 | **1.617** ± 0.007 | |
| | 4 bits | un bloc | 384 × 1, 3e-3 | 1.648 ± 0.005 | −0.137 |
| | 2 bits | un bloc | 480 × 1, 1e-3 | 1.695 ± 0.009 | +0.004 |
| | 16 bits | inchangé | 224 × 1, 3e-3 | 1.672 ± 0.006 | |

(Le gagnant 2 bits à 1.5 Mo est passé à 1e-3, qui battait 3e-3 de 0.002 sur la moitié de
réglage avec la graine 0, puis a obtenu une perte plus haute de 0.004 sur la moitié de mesure. Les changements ici, et les
coûts plus bas, sont calculés avant d'arrondir les pertes.)

Ce que l'arrondi a coûté à chaque modèle flottant, le même modèle avant et après (moitié de
mesure, moyenne de trois graines) :

| Budget | Bras (gagnant du suivi) | Avant l'arrondi | Après | Coût |
|---|---|---|---|---|
| 0.5 Mo | 4 bits | 1.713 | 1.718 | 0.006 |
| | 2 bits | 1.661 | 1.759 | 0.098 |
| 1.5 Mo | 4 bits | 1.646 | 1.648 | 0.002 |
| | 2 bits | 1.634 | 1.695 | 0.061 |

Ce que cela montre :

- **À 1.5 Mo, le modèle ternaire gagne sous les deux protocoles** : de 0.031 nat face au
  meilleur flottant arrondi (4 bits), de 0.055 face au flottant 16 bits, de 0.078 face au
  2 bits. Dans le protocole fixé d'avance, l'écart avec le 4 bits, 0.168, venait surtout d'une
  référence mal réglée : donner son propre taux à une seule forme en a retiré 0.137.
- **À 0.5 Mo, le ternaire et le 4 bits sont à égalité.** Après le suivi, le 4 bits est
  devant de 0.005, mais les trois graines du bras ternaire s'étalent de 1.688 à 1.768.
  Réentraîner la graine 0 sur le GPU a donné 1.704, contre 1.688 la première fois
  (`results/export.json`, `base`) : l'entraînement sur MPS n'est pas exactement
  reproductible, donc une part de cette dispersion vient du matériel, pas de la graine.
- **Arrondir à 4 bits après l'entraînement est presque gratuit** ici (0.002 à 0.007 nat) ;
  **arrondir à 2 bits ne l'est pas** (0.03 à 0.19). Le modèle flottant du bras 2 bits à
  0.5 Mo était le meilleur de sa case avant l'arrondi (1.661), et l'arrondi lui a coûté
  0.098.
- **La forme et le taux comptent plus que le format.** Au taux réglé, les trois formes
  d'une même case s'étalent sur 0.18 à 0.65 nat, plus que n'importe quel écart entre les
  gagnants des bras après le suivi (0.08 au plus).

Ce que cela ne montre pas. Ces modèles voient 0.9 à 15 caractères par paramètre, bien moins
que les vrais modèles ; Ouyang et al.
([arXiv:2411.17691](https://arxiv.org/abs/2411.17691), 2024) ont constaté que les basses
précisions nuisent d'autant plus que le modèle s'entraîne longtemps, et ParetoQ (Liu et al.,
[arXiv:2502.02631](https://arxiv.org/abs/2502.02631), 2025) trouve un changement entre 2 et
3 bits : à 3 bits et plus, l'entraînement garde le modèle proche du modèle flottant ; à 2 et
moins, ses représentations changent beaucoup. Un seul corpus, un seul nombre de pas, deux
budgets, trois graines. La forme la plus profonde n'a jamais eu son propre taux. Les bras
arrondis gardent des activations flottantes. Nous avons mesuré la perte, pas la vitesse :
pour tourner vite, un fichier à 1.6 bit a besoin d'un kernel qui dépaquette les codes, comme
le code CPU et GPU publié avec le modèle ouvert BitNet b1.58 2B4T
([arXiv:2504.12285](https://arxiv.org/abs/2504.12285), 2025).

## 2 · La conversion en bf16 à l'export

Le fichier d'un modèle ternaire contient des codes, pas des latents. Sahai et al.
([arXiv:2610.07853](https://arxiv.org/abs/2610.07853), 2026) ont constaté que les outils
d'export de BitNet b1.58 2B4T, de Falcon-E et de BitCPM convertissent les latents en
**bf16** avant d'en tirer les codes. Le bf16 est un flottant sur 16 bits qui couvre le même
intervalle que float32, mais avec seulement 8 bits significatifs. Un latent juste au-dessus du seuil 0.5 · g
peut tomber exactement dessus, et `round` envoie un demi exact vers le voisin pair, 0.
Dans leurs checkpoints, 0.83 à 1.77% des codes diffèrent ; après un fine-tuning à faible
taux, la conversion en a annulé la plus grande part (l'exactitude sur GSM8K, les problèmes
de maths scolaires du module 22, passe de 58.79% à 0.78% pour Falcon-E-1B).

Nos modèles ternaires, exportés des deux façons (`src/matched.py`, toutes les exécutions
ternaires) :

| Modèle | Codes | Basculés par la conversion en bf16 | Exactement sur le seuil en bf16 | Changement de la perte |
|---|---|---|---|---|
| 0.5 Mo, trois graines | 995,328 | 1,255 à 1,566 (0.13 à 0.16%) | 2,530 à 3,051 | moins de 0.001 |
| 1.5 Mo, trois graines | 4,435,968 | 5,420 à 6,028 (0.12 à 0.14%) | 10,318 à 10,422 | moins de 0.001 |

Après un entraînement normal, la conversion change peu de choses. `src/export.py` affine
ensuite le modèle ternaire de 0.5 Mo sur tiny-shakespeare, un texte qu'il n'a jamais vu,
pendant 200 pas à quatre taux constants (AdamW, sans weight decay), et l'exporte deux fois.

![Part des changements de code du fine-tuning que la conversion en bf16 annule, et ce que le fine-tuning a apporté selon l'export](figures/export.png)

| Taux | Codes changés (export fp32) | Annulés par l'export bf16 | Déplacement des latents, médiane (pas de bf16) | Perte sur Shakespeare, export fp32 | export bf16 |
|---|---|---|---|---|---|
| (avant) | | | | 3.346 | 3.349 |
| 1e-6 | 1,614 | 629 (39.0%) | 0.33 | 3.228 | 3.237 |
| 1e-5 | 10,916 | 766 (7.0%) | 2.6 | 2.754 | 2.754 |
| 1e-4 | 45,751 | 389 (0.9%) | 12.3 | 2.041 | 2.041 |
| 1e-3 | 128,019 | 667 (0.5%) | 38.7 | 1.807 | 1.806 |

Plus le taux est petit, plus la part annulée est grande : à 1e-6, le latent médian se
déplace d'un tiers de pas de bf16, et la conversion reprend 39% des changements de code. La
perte s'en ressent à peine (3.228 contre 3.237) : dans ce petit modèle, les embeddings, les
normalisations et les biais restent flottants et portent une grande part de ce que le
fine-tuning apporte. Dans les modèles de Sahai et al., presque chaque poids est un code
ternaire, ce qui explique peut-être pourquoi ils ont vu un effondrement et nous non ; nous
ne l'avons pas testé. Le remède qu'ils ont testé est simple : écrire les codes que calcule
le quantificateur de l'entraînement, à partir des latents en fp32.

## 3 · Le cache KV à la main

Le module 07 a mesuré ce qu'un modèle garde pour chaque token passé : une clé et une valeur
par couche et par tête clé/valeur. SmolLM2-360M a 32 couches et 5 têtes clé/valeur de 64 canaux :
32 × 2 × 5 × 64 × 2 octets = 40 960 octets par token en bf16, soit environ 335 millions
d'octets à 8 192 tokens, presque la moitié des 724 Mo de poids. Arrondir le cache réduit ce
coût.

`src/kvquant.py` écrit un cache qui arrondit ce que le modèle stocke, avec la règle affine du
module 23 par groupes de 64, réécrite ici en opérations MLX (un test la compare à
`mx.quantize` bit pour bit, à 2, 3, 4 et 8 bits). Deux dispositions :

- **par token** : un groupe, ce sont les 64 canaux d'un token dans une tête ;
- **par canal** : un groupe, ce sont 64 tokens d'un même canal.

KIVI (Liu et al., [arXiv:2402.02750](https://arxiv.org/abs/2402.02750), 2024) arrondit les
clés par canal et les valeurs par token, car les clés ont quelques canaux de grande
amplitude. Le troisième choix est une **rotation** : multiplier les clés et les valeurs par
une matrice orthogonale R de 64 × 64 avant l'arrondi, et par Rᵀ après. Les scores
d'attention ne changent pas, puisque (qR)(kR)ᵀ = qkᵀ, mais chaque canal de kR mélange les 64
canaux de k : un seul grand canal se répartit donc sur tous. Nous utilisons une matrice de
Hadamard aléatoire (des entrées ±1 / 8, les lignes multipliées par des signes aléatoires),
comme le fait QuaRot (Ashkboos et al., [arXiv:2404.00456](https://arxiv.org/abs/2404.00456),
2024).

Les poids ne sont pas touchés ; les valeurs sont toujours arrondies par token ; la perplexité
est celle du module 23 (32 736 tokens). Chaque requête lit des clés et des valeurs arrondies,
les siennes comprises, ce qui est plus strict que KIVI, qui garde les tokens récents en
pleine précision.

![Perplexité selon les bits pour quatre réglages, et les canaux des clés d'une tête clé/valeur avant et après la rotation](figures/kv_hand.png)

| Bits | Clés par canal | par canal, avec rotation | Clés par token | par token, avec rotation |
|---|---|---|---|---|
| 16 (intact) | 16.08 | | | |
| 8 | 16.08 | 16.08 | 16.10 | 16.08 |
| 4 | 16.36 | 16.30 | 17.14 | 16.45 |
| 3 | 17.57 | 17.32 | 24.50 | 18.51 |
| 2 | 44.45 | 101.93 | 562.46 | 65.07 |

- 8 bits ne coûtent rien ; 4 bits coûtent 2% par canal et 7% par token.
- **La falaise est entre 3 et 2 bits** dans tous les réglages : à 2 bits, la perplexité vaut
  au mieux 2.8 fois celle du modèle intact, au pire 35 fois.
- Sans la rotation, les clés par canal battent les clés par token à toutes les précisions.
- La rotation aide beaucoup les clés par token (de 562 à 65 à 2 bits), et un peu les clés par
  canal à 3 et 4 bits. À 2 bits, elle **nuit** aux clés par canal (de 44 à 102). Nous ne nous
  y attendions pas. Une supposition, non testée : par canal, les grands canaux ont déjà leur
  propre échelle, et la rotation étale les grandes valeurs de chaque token sur tous les
  canaux, si bien que les pics d'un token à l'autre tombent maintenant dans le groupe de
  chaque canal.
- Dans 11 couches sur 32, au moins une tête clé/valeur a un canal de clés dont le plus grand |k| vaut au moins
  5 fois celui du canal médian (8.64 au plus, couche 0). Après la rotation, le pire rapport
  est de 2.04 (couche 29).

TurboQuant (Zandieh et al., [arXiv:2504.19874](https://arxiv.org/abs/2504.19874), 2025) fait
aussi une rotation, puis utilise un quantificateur scalaire adapté à la distribution
obtenue, et rapporte zéro perte à 3.5 bits par canal. SPECTRA (Zhang et al.,
[arXiv:2608.07915](https://arxiv.org/abs/2608.07915), 2026) nomme la falaise des 2 bits, et
répartit les bits de façon inégale après sa propre rotation.

## 4 · À la manière des bibliothèques : le cache quantifié de mlx-lm

mlx-lm fournit un cache qui stocke des entiers :

```python
from mlx_lm.models.cache import QuantizedKVCache
cache = [QuantizedKVCache(group_size=64, bits=4) for _ in model.layers]
logits = model(tokens, cache=cache)
# or, when generating: stream_generate(model, tok, prompt, kv_bits=4, kv_group_size=64)
```

Il quantifie les clés et les valeurs par token avec `mx.quantize` et calcule l'attention avec
`mx.quantized_matmul`, sans reconstruire les flottants. C'est la disposition par token de la
section 3, sans rotation : les deux devraient donc concorder, et l'écart vient de
l'arithmétique des kernels. (Un piège : mlx-lm envoie dans ce chemin en entiers tout objet
cache qui a un attribut `bits`, donc notre cache écrit à la main nomme son champ `n_bits`.)

![Perplexité de la bibliothèque face à la version à la main, et taille du cache selon le contexte](figures/kv_mlx.png)

| Cache | À la main | mlx-lm | Taille à 1,024 / 4,096 / 8,192 tokens |
|---|---|---|---|
| bf16 | 16.083 | 16.083 | 40.0 / 160.0 / 320.0 Mio |
| 8 bits | 16.099 | 16.099 | 21.3 / 85.0 / 170.0 Mio |
| 4 bits | 17.136 | 17.143 | 11.3 / 45.0 / 90.0 Mio |
| 3 bits | 24.500 | 24.431 | |
| 2 bits | 562.46 | 574.67 | 6.3 / 25.0 / 50.0 Mio |

La taille est le `nbytes` de chaque cache après un prompt de cette longueur (1 Mio vaut
2²⁰ octets ; la figure écrit « MB »). Un cache 4 bits contient 4 bits par valeur, plus une échelle et un biais en bf16
pour 64 valeurs : 4.5 / 16 = 0.28 des octets du bf16, exactement ce que donne `nbytes`.

Les deux colonnes concordent à 0.04% près à 4 bits et à 0.3% près à 3 ; à 2 bits, elles
diffèrent de 2.2%, là où de petites différences d'arithmétique déplacent une perplexité qui a
déjà explosé.

La vitesse, après un prompt de 4 096 tokens, sur 64 tokens en décodage glouton (greedy),
médiane de trois : cache bf16 72.1 tokens par seconde, 8 bits 67.4, 4 bits 68.9. À
4 096 tokens, le cache (160 Mio) est petit à côté des poids, donc un cache plus petit économise
peu de lecture ; ce qu'on gagne, c'est de la mémoire, qui laisse la place à des contextes plus
longs ou à plus de requêtes. L'une des exécutions à 4 bits a donné 124.4, contre 67.5 et 68.9
pour les autres ; la machine était partagée, donc prends ces vitesses comme approximatives.

## Ce que nous attendions, et ce qui s'est passé

Écrit le 2026-10-19, avant toute exécution des quatre scripts (P1 à P6 jugent le protocole
fixé d'avance ; le suivi change P1 et P2 comme indiqué) :

| | Prévision | Résultat | |
|---|---|---|---|
| P1 | le ternaire bat le 2 bits de ≥ 0.10 nat aux deux budgets | 0.226 à 0.5 Mo, 0.075 à 1.5 Mo (suivi : 0.036, 0.078) | manquée |
| P2 | le ternaire bat le 4 bits de ≥ 0.02 aux deux budgets | 0.005 à 0.5 Mo, 0.168 à 1.5 Mo (suivi : −0.005, 0.031) | manquée |
| P3 | le ternaire bat le 16 bits aux deux budgets | de 0.056 et 0.055 | tenue |
| P4 | l'arrondi coûte < 0.03 à 4 bits et > 0.30 à 2 bits | 0.004 à 0.007 à 4 bits ; 0.034 à 0.191 à 2 bits | manquée (la moitié 2 bits) |
| P5 | au taux réglé, les formes s'étalent sur ≥ 0.05 nat dans au moins la moitié des cases | 0.18 à 0.65 dans les huit | tenue |
| P6 | meilleur taux du ternaire ≥ celui du bras 16 bits aux deux budgets | égal aux deux (1e-2, 3e-3) | tenue, à égalité |
| P7 | la conversion en bf16 fait basculer < 0.5% des codes et change la perte de < 0.005 | 0.12 à 0.16% ; moins de 0.001 | tenue |
| P8 | la conversion annule > 50% des changements de code d'un fine-tuning à 1e-6, < 10% à 1e-4 | 39.0% et 0.9% | manquée |
| P9 | KV par canal : 8 bits à moins de 1%, 4 bits à moins de 5% | 0.01% et 1.7% | tenue |
| P10 | à 2 bits, sans rotation, la perplexité fait plus que doubler dans les deux dispositions | 2.8 et 35 fois | tenue |
| P11 | les clés par canal battent les clés par token à 4, 3 et 2 bits | oui aux trois | tenue |
| P12 | la rotation abaisse la perplexité par token à 3 et 2 bits et réduit l'écart | 24.5 à 18.5, 562 à 65 | tenue |
| P13 | une couche ≥ 5× avant la rotation ; < 2× dans toutes les couches après | 8.64 avant ; 2.04 dans la couche 29 après | manquée de justesse |
| P14 | mlx-lm à moins de 0.5% de la règle à la main à toutes les précisions | 0.0, 0.04, 0.3, 2.2% | manquée à 2 bits |
| P15 | cache 4 bits = 0.28 des octets du bf16 | 0.28125 aux trois longueurs | tenue |
| P16 | la vitesse de décodage du cache 4 bits est à moins de 20% d'écart de celle du bf16 | 4% plus lent | tenue |

Dix tenues, six manquées. Nous ne nous attendions pas à ce que le protocole fixé d'avance
soit le point faible, ni à ce que la rotation nuise aux clés par canal à 2 bits.

## Lancer

```bash
cd modules/28-fewer-bits-trained-in/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| Le code du char-GPT du module 04 et ses poids entraînés | 2.5 Mo | versionnés : `../04-attention-transformer/` |
| wikitext-103, les 20 000 000 premiers caractères | environ 12 Mo lus dans un fichier de 157 Mo | `~/.cache/huggingface/mlcourse/` ; réutilisé si un module précédent a mis en cache un extrait plus long du même fichier (sur ce Mac, l'un d'eux contient 21.5 millions de caractères) |
| SmolLM2-360M-Instruct (le tokeniseur seulement) | quelques Mo | cache Hugging Face ; le module 05 l'a déjà téléchargé |
| `mlx-community/SmolLM2-360M-Instruct` (bf16, disposition MLX) | 724 Mo | cache Hugging Face ; le module 23 l'a déjà téléchargé |
| wikitext-103, les 2 premiers groupes de lignes (row groups) | 0.37 Mo | `~/.cache/huggingface/mlcourse/` ; les modules 11, 12 et 23 les ont déjà téléchargés |

**Le garde-fou du portable.** Chaque script importe `src/common.py` avant torch. Il fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` : le GPU
Apple peut prendre au plus 5.92 Go sur ce Mac de 16 Go, et une exécution qui dépasse cette
limite s'arrête sur une erreur au lieu de pousser le Mac dans le swap. MLX n'a pas de plafond
de ce genre, donc les scripts MLX se contentent de mesurer. La section 1 entraîne
89 modèles ; `src/matched.py` entraîne pendant 4.5 minutes au plus par appel, puis interrompt
l'exécution en cours (modèle, optimiseur et pas enregistrés hors du dépôt) et s'arrête ;
l'appel suivant la reprend. Un test vérifie, sur le CPU, qu'une exécution interrompue puis
reprise finit avec les mêmes poids qu'une exécution d'une traite.

| Script | Minutes | Pic RSS | Pic GPU |
|---|---|---|---|
| `src/matched.py`, 61 exécutions en 17 morceaux | 65.8 en tout, morceau le plus long 4.22 | 0.69 Go | 2.21 Go (pilote MPS) |
| `src/followup.py`, 28 exécutions de plus en 8 morceaux | 25.5 en tout, morceau le plus long 4.10 | 0.63 Go | 2.21 Go (pilote MPS) |
| `src/export.py` | 1.07, plus environ 1 pour entraîner une fois son modèle de base (mis en cache) | 0.63 Go | 1.07 Go (pilote MPS) |
| `src/kv_hand.py` | 1.37 | 1.17 Go | 2.03 Go (pic propre à MLX) |
| `src/kv_mlx.py` | 1.38 | 1.23 Go | 2.14 Go (pic propre à MLX) |

D'après les champs `guard` et `chunks` de chaque fichier de résultats.

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1, MLX 0.32.4, mlx-lm 0.32.2, pendant que
d'autres tâches partageaient la machine.

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec `--figures`,
redessine sa figure. `matched.py` et `followup.py` tournent par morceaux de 4.5 minutes au
plus : relance chacun jusqu'à ce qu'il affiche `done` (environ 66 et 26 minutes
d'entraînement sur un M5). `export.py` a besoin de `matched.json` ; `kv_mlx.py` a besoin de
`kv_hand.json`.

```bash
uv run python src/matched.py
```

```bash
uv run python src/followup.py
```

```bash
uv run python src/export.py --figures
```

```bash
uv run python src/kv_hand.py --figures
```

```bash
uv run python src/kv_mlx.py --figures
```

Redessine toutes les figures à partir des JSON versionnés, sans charger aucun modèle :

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
avant de lancer, et chacun tourne sur le CPU en quelques secondes.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_bitlinear.py`** : écris les codes ternaires absmean et l'astuce
  straight-through ; vérifie le gradient ; arrondis en ternaire, après l'entraînement, le
  char-GPT du module 04, et vois ce que cela coûte. Le test compare tes codes à
  `src/bitlinear.py`.
- **(b) `exercise_b_bytes.py`** : compte les octets d'un modèle pour chaque bras et trouve la
  largeur qui remplit 1.5 Mo. Le test compare ton compte à `src/matched.py` et aux vrais
  paramètres du modèle.
- **(c) `exercise_c_kv_layout.py`** : construis une matrice de Hadamard ; arrondis des clés
  inventées, avec deux grands canaux, par token et par canal, avec et sans la rotation. Le
  test vérifie les dispositions et la rotation.

## Tests

```bash
uv run pytest
```

Vingt et un tests, en moins de 10 secondes. Ils comparent nos solutions aux scripts, et la
règle KV écrite à la main à `mx.quantize`, bit pour bit ; ils vérifient qu'une exécution
interrompue puis reprise donne la même chose qu'une exécution d'une traite ; ils confrontent
les résultats versionnés au budget du portable et au protocole, et l'explorable aux résultats.

## Pour aller plus loin

- ParetoQ (Liu et al., [arXiv:2502.02631](https://arxiv.org/abs/2502.02631), 2025) compare 1,
  1.58, 2, 3 et 4 bits avec une seule recette d'entraînement, jusqu'à des milliards de
  paramètres.
- BitNet (Wang et al., [arXiv:2310.11453](https://arxiv.org/abs/2310.11453), 2023) a introduit
  BitLinear avec des poids sur 1 bit ; b1.58 a ajouté le zéro.
- Lance la section 1 plus longtemps : 20 ou 200 caractères par paramètre, là où Ouyang et al.
  prédisent que les basses précisions perdent davantage. Fixe d'avance le croisement, par écrit.
- Affine le modèle ternaire à 1e-6 avec les embeddings, les normalisations et les biais gelés,
  pour que seuls les codes puissent bouger, et exporte-le des deux façons.
- Applique la rotation aux clés par canal seulement dans les couches dont le rapport de
  valeurs extrêmes dépasse 5, et vois si la dégradation à 2 bits de la section 3 disparaît.

## Bilan : tu sais maintenant…

- écrire BitLinear et dire pourquoi il lui faut l'estimateur straight-through ;
- compter en octets le fichier d'un modèle, et dire pourquoi « 1.58 bit » est une affirmation sur le stockage ;
- dire pourquoi une comparaison à taille égale règle la forme et le taux de chaque bras ;
- dire comment une conversion en bf16 peut changer un code ternaire, et quand cela compte ;
- arrondir un cache KV par token et par canal, et dire ce que fait une rotation ;
- vérifier le cache quantifié d'une bibliothèque face à ta propre règle.

## Suite

**La réponse à la question de ce module.** À 1.5 Mo, le modèle ternaire dès l'entraînement a
battu le meilleur flottant arrondi (4 bits) de 0.031 nat ; à 0.5 Mo, les deux étaient à
égalité ; et sur ces petits modèles, arrondir à 4 bits après l'entraînement était presque
gratuit. Le cache KV casse entre 3 et 2 bits, dans tous les réglages.

**Le parcours 8 en un coup d'œil.** *Comment tirer plus d'un modèle entraîné, et comment le
rendre moins coûteux à faire tourner ?* Le module 22 a constaté que plus de tokens au moment
du test faisaient monter l'exactitude, de 61.5% pour une seule chaîne en décodage glouton à
69.5% pour un vote de huit, avec un gain qui diminue quand n grandit. Le module 34 a constaté
que des instructions réglées gagnaient en moyenne 10.3 à 14.1 points sur le jeu de test, et
obtenaient 8.4 à 10.1 points de plus sur le jeu d'entraînement que sur le jeu mis de côté. Le
module 21 a constaté que le lecteur plafonne le système : avec le bon paragraphe à chaque
fois, SmolLM2 obtient 37% de correspondance exacte. Le module 23 a constaté que l'int8 divise
les octets par deux pour 0.04 de perplexité, alors que le 4 bits par ligne la fait plus que
doubler. La réponse de ce module est ci-dessus.

Donc, pour tirer plus d'un modèle entraîné : dépense des tokens sur chaque question, règle les
mots placés devant elle, ou donne-lui le passage qui lui manque. Chaque moyen a son plafond :
le vote ne peut choisir qu'une réponse donnée par un échantillon, le prompt réglé paraît meilleur
qu'il n'est sur les questions qui ont servi à le régler, et le lecteur plafonne ce que la récupération
peut ajouter. Pour le rendre moins coûteux : arrondis les poids à 8 bits presque gratuitement,
ou à 4 bits par groupes pour un coût que tu peux mesurer ; des poids ternaires dès
l'entraînement ont égalé ou battu un flottant arrondi de même taille de fichier ; et n'arrondis pas
le cache KV en dessous de 3 bits.

Le [module 24](../24-reinforcement-learning/README.md) ouvre le parcours 9, qui demande
comment un apprenant progresse sans étiquettes : par la récompense, par un modèle de son
monde, ou par un programme qui vérifie son travail.

## Liens

- Ma et al., [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) (2024) · [BitNet b1.58 2B4T Technical Report](https://arxiv.org/abs/2504.12285) (2025)
- Wang et al., [BitNet: Scaling 1-bit Transformers for Large Language Models](https://arxiv.org/abs/2310.11453) (2023)
- Bengio, Léonard, Courville, [Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432) (2013)
- Liu et al., [ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization](https://arxiv.org/abs/2502.02631) (2025)
- Veldanda, [Baseline Shape Decides the Verdict](https://arxiv.org/abs/2609.29397) (2026)
- Sahai, Raj, Srivastava, [Lost in the bf16 Cast](https://arxiv.org/abs/2610.07853) (2026)
- Ouyang et al., [Low-Bit Quantization Favors Undertrained LLMs](https://arxiv.org/abs/2411.17691) (2024)
- Liu et al., [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) (2024)
- Ashkboos et al., [QuaRot](https://arxiv.org/abs/2404.00456) (2024) · Zandieh et al., [TurboQuant](https://arxiv.org/abs/2504.19874) (2025) · Zhang et al., [SPECTRA](https://arxiv.org/abs/2608.07915) (2026)
- [MLX](https://github.com/ml-explore/mlx) · [mlx-lm](https://github.com/ml-explore/mlx-lm) · [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

## Notes de labo

### Graines

`train.py` appelle `seed_all(seed)` (Python, NumPy, torch) avant de construire
chaque modèle ; ses lots viennent de `torch.Generator().manual_seed(1000 + seed)`, donc deux
bras de même graine lisent les mêmes caractères dans le même ordre. La rotation de la
section 3 tire ses signes de NumPy avec la graine 0. La génération est gloutonne.
