<!-- i18n: source=README.md sha256=a4b2ce3a6ff0 -->
# Module 12 : Caractéristiques et dictionnaires

Le module 11 lisait des neurones un par un. Ce module demande si les neurones sont
la bonne chose à lire, et essaie la principale alternative : un **auto-encodeur
parcimonieux** (sparse autoencoder, SAE), qui réécrit chaque activation comme
quelques directions choisies dans un grand dictionnaire. À la question du parcours,
ce module ajoute un avertissement : une unité qui a l'air nette peut le devoir à la
parcimonie ou à la fonction d'activation, et non à ce que le modèle a appris. La
section 5 montre comment faire la différence. Le module a cinq sections, chacune
avec une figure et ses chiffres à côté :

1. **Superposition jouet** : quand un petit modèle loge-t-il plus de caractéristiques (features) qu'il n'a de dimensions ?
2. **Un SAE de zéro** sur le char-GPT du module 04 : à quel point il reconstruit bien la couche, et ce qu'on lit dans ses latents.
3. **Un SAE publié, à la manière des bibliothèques** : GPT-2 small, couche 8, avec SAELens et TransformerLens.
4. **Pilotage contre prompt** : une démonstration sur SmolLM2-360M-Instruct.
5. **Neurones ou directions aléatoires ?** : quelle base conserve le plus avec k nombres par couche, et quelle part de la réponse GELU donne sans rien avoir appris.

Chaque chiffre mesuré par ce module vient d'un fichier JSON de
[`results/`](results/), écrit par le script qui l'a mesuré.

C'est le deuxième module du parcours 4, **Regarder à l'intérieur**. Ensuite, le
[module 13](../13-inside-vision-and-jepa/README.md) applique les mêmes outils aux
modèles de vision : un canal d'InceptionV1, des neurones de CLIP et un encodeur JEPA.

**🕹 Interactif :** [Caractéristiques et dictionnaires](../../explorables/12-features-and-dictionaries.html) :
change la parcimonie du modèle jouet, parcours des latents de SAE et des neurones
bruts par leurs contextes les plus forts, vois quels latents de GPT-2 s'activent sur
un prompt.

**✅ Quiz :** [10 questions](../../quizzes/12.html) : teste-toi une fois que tu as lancé les scripts des sections 1 à 4.

## Objectifs

À la fin, tu sauras :

- entraîner le modèle jouet de la superposition et dire ce que change la parcimonie ;
- écrire un auto-encodeur parcimonieux TopK et l'entraîner sur les activations d'une couche ;
- mesurer un SAE : variance expliquée, L0, latents morts, et la perte quand sa sortie remplace la couche ;
- charger un SAE publié avec SAELens, et à la main depuis son fichier de poids ;
- ajouter un vecteur de pilotage pendant la génération, et dire pourquoi un score de sentiment ne suffit pas à le juger ;
- comparer des neurones à des directions aléatoires sous top-k, face à une copie non entraînée et à un témoin nul GELU ;
- dire ce que chacun de ces outils peut montrer et ne peut pas montrer.

## Mise en place

Il te faut le char-GPT du module 04, SmolLM2-360M et son évaluateur de sentiment du
module 05, et GPT-2 small avec un SAE publié, téléchargés à la première exécution. Le
même garde-fou du portable qu'au module 11 plafonne la mémoire du GPU ; le script le
plus lent, `sae.py`, prend moins de quatre minutes. Tu peux lire la leçon sans rien
exécuter. Les téléchargements, les durées et la mémoire sont dans [Lancer](#lancer) ; le garde-fou,
les versions des outils et la vérification MPS contre CPU sont dans les [notes de labo](#notes-de-labo).

## 1 · Superposition jouet

Le modèle jouet vient d'Elhage et al., [Toy Models of
Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
(2022). Il a *n* caractéristiques et seulement *m* < *n* dimensions pour les contenir :

```
h  = W x                  # squeeze n features into m dimensions
x' = ReLU(Wᵀ h + b)       # read the n features back out
loss = Σᵢ Iᵢ (xᵢ − x'ᵢ)²   # Iᵢ: how much feature i matters
```

Chaque caractéristique vaut zéro avec la probabilité S, la **parcimonie**, et suit
sinon une loi uniforme sur [0, 1]. La colonne Wᵢ est la direction que le modèle
donne à la caractéristique i. On compte une caractéristique comme conservée quand
‖Wᵢ‖ > 0.5, et comme partageant sa direction quand les colonnes des autres
caractéristiques se projettent dessus (Σⱼ≠ᵢ (Ŵᵢ·Wⱼ)² > 0.1).
`src/toy.py` entraîne deux configurations à dix niveaux de parcimonie, avec trois
graines chacune, et garde la graine qui a la perte la plus basse :

- **A** : 20 caractéristiques dans 5 dimensions, importance 0.7ⁱ (la configuration principale de l'article) ;
- **B** : 5 caractéristiques dans 2 dimensions, importance 0.9ⁱ, pour que chaque direction tienne sur la page.

![Superposition jouet : W^T W, normes des caractéristiques et directions en 2D à S = 0 et S = 0.999](figures/toy_superposition.png)

| S | A : conservées (sur 20) | A : dont en partage | B : conservées (sur 5) |
|---|---|---|---|
| 0 | 5 | 0 | 2 |
| 0.5 | 6 | 2 | 4 |
| 0.7 | 7 | 4 | 4 |
| 0.8 | 8 | 6 | 4 |
| 0.9 | 9 | 8 | 4 |
| 0.95 | 10 | 10 | 5 |
| 0.97 | 11 | 11 | 5 |
| 0.99 | 12 | 12 | 5 |
| 0.995 | 12 | 12 | 5 |
| 0.999 | 13 | 13 | 5 |

Avec des caractéristiques denses (S = 0), chaque modèle en conserve exactement
autant qu'il a de dimensions, chacune sur son propre axe, et abandonne les autres :
Wᵀ W, ce sont cinq points sur la diagonale. À mesure que les caractéristiques se font
rares, le modèle en conserve plus qu'il n'a de dimensions. Elles partagent des
directions, et le ReLU coupe la plus grande partie des interférences, parce que deux
caractéristiques rares s'activent rarement ensemble. À S = 0.999, la configuration A
conserve 13 caractéristiques dans 5 dimensions, et la configuration B dispose ses
5 caractéristiques en pentagone dans 2 dimensions.

**Ce que cela montre, et ce que cela ne montre pas.** Cela montre qu'une lecture par
ReLU *peut* stocker plus de caractéristiques parcimonieuses qu'elle n'a de
dimensions, et que la parcimonie fixe leur nombre. C'est un jouet, avec des
caractéristiques inventées et indépendantes. Il ne dit rien sur la question de
savoir si un modèle de langage entraîné fait de même. L'essai de Goodfire [Neural
networks are already clean](https://already-clean.goodfire.com/) (Cammarata,
2026) ne reproche rien au jouet, mais conteste ce passage aux vrais modèles : il
soutient que les vrais réseaux réutilisent ce que les caractéristiques ont en commun
au lieu d'en entasser qui n'ont pas de rapport. La page de concept *Superposition* du
wiki du cours donne les différents sens du mot et dit où l'essai et l'article du
modèle jouet se séparent.

Pour entraîner un modèle jouet et un SAE en direct dans le navigateur, va voir la page de recherche
[Interpretability](../../research/interp.html#superposition).

## 2 · Un auto-encodeur parcimonieux, de zéro

Si une couche stocke plus de caractéristiques qu'elle n'a de neurones, un neurone en
mélangera plusieurs. Un **auto-encodeur parcimonieux** essaie de les séparer. Il
transforme une activation x en un code z, large et presque partout nul, puis
reconstruit x à partir de lui :

```
z  = TopK(ReLU(W_enc (x − b_pre) + b_enc))   # 2,048 latents; keep the k largest, zero the rest
x' = W_dec z + b_pre                         # each column of W_dec has norm 1
```

Chaque colonne de W_dec est une entrée du dictionnaire. Un **latent** est un élément
de z : l'espoir est que chaque latent s'active pour une seule chose.

Le dictionnaire n'est pas un fait établi sur le modèle. Paulo et Belrose
([2025](https://arxiv.org/abs/2501.16615)) ont entraîné des SAE qui ne différaient
que par leur graine aléatoire : sur une couche de Llama 3 8B, deux SAE de 131K latents
n'avaient en commun qu'environ 30% de leurs caractéristiques, et les SAE TopK
dépendaient plus de la graine que les SAE L1. Lis un dictionnaire comme une façon
utile de découper la couche, pas comme la liste propre au modèle.

**TopK, pas L1.** L'ancienne recette ajoute à la perte une pénalité L1 sur z. TopK
(Gao et al., [Scaling and evaluating sparse
autoencoders](https://arxiv.org/abs/2406.04093), 2024) garde à la place les k plus
grandes valeurs. Nous l'avons choisi pour deux raisons : k *est* le L0 (le nombre de
latents actifs par entrée), donc un seul réglage fixe directement la parcimonie ; et
rien ne tire vers zéro les valeurs gardées, ce que fait une pénalité L1 au prix de la
reconstruction.

`src/sae.py` pose un hook sur l'entrée de `blocks[1].mlp.proj` dans le char-GPT du
module 04 : les 512 neurones post-GELU du bloc 1, la couche que lisait le module 11.
Il les enregistre sur chaque caractère du jeu d'entraînement (1 003 776 caractères) et
entraîne un SAE par valeur de k dans {8, 16, 32, 64} : 2 048 latents, Adam à 10⁻³,
2 000 pas de 4 096 caractères. Tous les chiffres ci-dessous viennent du jeu de
validation (111 488 caractères), sur lequel ni le module 04 ni le SAE ne se sont
entraînés. Relancé une deuxième fois sur le même Mac, `sae.py` a donné les mêmes
chiffres jusqu'à la dernière décimale ; une autre puce ou une autre version de torch
pourrait en donner d'autres.

Pour tester ce que le SAE conserve, un hook remplace les 512 neurones par la
reconstruction du SAE, et `mlp.proj` tourne dessus. Deux références (baselines) les
remplacent par leur moyenne d'entraînement, ou par des zéros.

![Métriques des SAE : variance expliquée en fonction de L0, perte sur le caractère suivant avec le SAE inséré, et fréquences d'activation des latents](figures/sae_metrics.png)

| | Variance expliquée | L0 | Latents morts (sur 2,048) | Perte, caractère suivant (nats) | Écart de perte comblé |
|---|---|---|---|---|---|
| Modèle intact | | | | 1.724 | |
| SAE, k = 8 | 96.0% | 8 | 1,064 | 1.741 | 94.6% |
| SAE, k = 16 | 97.7% | 16 | 697 | 1.734 | 96.8% |
| **SAE, k = 32** | **98.7%** | **32** | **274** | **1.729** | **98.4%** |
| SAE, k = 64 | 99.1% | 64 | 5 | 1.727 | 99.2% |
| Neurones remplacés par leur moyenne | | | | 2.042 | 0% |
| Neurones remplacés par des zéros | | | | 2.015 | |

L'« écart de perte comblé » vaut (ablation par la moyenne − SAE) / (ablation par la
moyenne − intact). Un latent mort ne s'active jamais sur le texte de validation. Un
petit k laisse beaucoup de latents morts : à k = 8, plus de la moitié ne s'activent
jamais. Gao et al. ajoutent une perte auxiliaire (AuxK) qui entraîne les latents morts
sur l'erreur que laissent les vivants ; ce script ne le fait pas, donc ces nombres de
latents morts sont ceux que donne TopK tout seul.

Pourquoi mesurer l'écart par rapport à la moyenne et non à zéro ? Les articles font
les deux. Le choix déplace un peu le score : ici, les zéros abîment moins (2.015
contre 2.042 nats), donc l'écart est plus petit et plus dur à combler. Par rapport à
zéro, le SAE à k = 32 comble 98.3% de l'écart, et non 98.4%.

**Depuis 2024.** Le TopK simple n'est plus la recette la plus récente. BatchTopK
([Bussmann et al., 2024](https://arxiv.org/abs/2412.06410)) garde les k × batch plus
grandes valeurs sur tout un lot (batch), si bien qu'une entrée peut utiliser plus de
latents qu'une autre. Les SAE Matryoshka ([Bussmann et al.,
2025](https://arxiv.org/abs/2503.17547)) entraînent en même temps des dictionnaires
emboîtés, de sorte que les petits doivent reconstruire l'entrée seuls ; ils ont donné
de meilleurs résultats en sondage parcimonieux (sparse probing) et moins de « feature absorption » (une
caractéristique large avalée par de plus étroites), pour un petit coût en
reconstruction. SAEBench ([Karvonen et al.,
2025](https://arxiv.org/abs/2503.09532)) a constaté que des gains en variance
expliquée ou en L0, les chiffres du tableau ci-dessus, ne se traduisent pas de
façon fiable par une meilleure utilité en pratique.

Le reste de cette section lit le SAE à k = 32. Parmi ses latents, 1 505 s'activent sur
au moins 0.1% des caractères de validation. Nous les appelons **vivants**.

**Cinq latents et cinq neurones.** Ils ne sont pas choisis à la main : mélange les
latents vivants avec `numpy.random.default_rng(0)` et prends les cinq premiers. La
même règle choisit cinq des 512 neurones (tous sont vivants). Pour chacun, voici les
dix caractères de validation les plus forts, distants d'au moins 24 caractères :

![Contextes les plus forts de cinq latents de SAE et de cinq neurones bruts de la même couche](figures/sae_features.png)

| Unité | S'active sur | Ses dix caractères les plus forts, lus à l'œil |
|---|---|---|
| latent 1274 | 0.37% des caractères | `t` après `ha` : `that`, `what`, `hath` (les dix) |
| latent 1557 | 2.1% | `a` après `w` (`twa`, `swa`, `backwa`), et deux fois `n` (`tawn`, `frown`) |
| latent 686 | 0.97% | `h` après le préfixe `be` (`behind`, `beheld`), ou au début du mot qui suit `you` ou `thou` (`have`, `here`) |
| latent 1415 | 1.9% | la lettre après un `k` en début de mot : `kn` huit fois (`I know`, `I knew`), `ke` deux fois |
| latent 1391 | 0.51% | `a` après un `f` en début de mot (`face`, `father`, `fault`), une fois dans `affable` |
| neurone 63 | 30% | `c` au début d'un mot après une virgule (neuf) ou un point-virgule (un) |
| neurone 464 | 40% | une espace après un mot (qui finit souvent par `m`), ou `g` au début du mot qui suit `is` ou `you` |
| neurone 109 | 41% | une lettre vers la fin d'un mot long (`Itali·a`, `executi·n`, `petiti·o`) |
| neurone 339 | 40% | `m` dans `seem` (cinq) et `r` après `e` (`shoulder`, `laughter`, `preserve` ; cinq) |
| neurone 285 | 28% | `R` dans le nom `KATHARINA`, les dix |

**Latents contre neurones, avec prudence.** À l'œil, quatre des cinq latents se
lisent chacun comme un seul motif d'orthographe, et le latent 686 comme une lettre
dans deux situations ; des cinq neurones, deux se lisent comme un seul motif (63 et
285), un comme deux motifs (339), et deux ont l'air mélangés. Cela fait dix unités et
un seul lecteur. Les fréquences d'activation sont plus solides : les latents
s'activent sur 0.4% à 2.1% des caractères, les neurones sur 28% à 41%. Les dix
premiers contextes d'un neurone montrent une mince tranche de ce qu'il fait ; ceux
d'un latent en montrent davantage.

Voici une vérification automatique, volontairement grossière : pour chaque unité,
prends ses 50 caractères de validation les plus forts et regarde quelle part d'entre eux sont le
même caractère. Sur l'ensemble des 1 505 latents vivants, la médiane est 1.0, et 75%
des latents ont un score d'au moins 0.9. Sur l'ensemble des 512 neurones, la médiane
est 0.72, et 31.2% ont un score d'au moins 0.9. Cela mesure une forme étroite de « une
seule chose » (la même lettre), pas le sens.

**Le témoin qui manque à cette section.** Le module 13 compare chaque unité au même
réseau avec des poids aléatoires. Cette section ne le fait pas. Heap et al.
([2025](https://arxiv.org/abs/2501.17727)) ont entraîné des SAE sur des transformers à
poids aléatoires et ont constaté que, dans de nombreux cas, leurs latents obtenaient à
peu près les mêmes scores que ceux de modèles entraînés, aux tests automatiques
d'interprétabilité comme en reconstruction. Une médiane de pureté de 1.0 contre 0.72
n'a donc peut-être besoin d'aucun entraînement ; nous n'avons pas exécuté ce témoin.

## 3 · Un SAE publié, à la manière des bibliothèques

Les SAE pour de vrais modèles s'entraînent sur des centaines de millions de tokens,
et des équipes les publient. [SAELens](https://github.com/jbloomAus/SAELens) les charge
par leur nom, et [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
fait tourner le modèle avec des points de hook nommés ; les deux s'emboîtent donc :

```python
sae = SAE.from_pretrained("gpt2-small-res-jb", "blocks.8.hook_resid_pre")
model = HookedTransformer.from_pretrained_no_processing("gpt2", center_writing_weights=True)
_, cache = model.run_with_cache(tokens, names_filter="blocks.8.hook_resid_pre")
z = sae.encode(cache["blocks.8.hook_resid_pre"])            # (batch, tokens, 24,576)
```

Ce SAE (Joseph Bloom, 2024) lit le flux résiduel de GPT-2 small avant le bloc 8 :
768 dimensions vers 24 576 latents. Il est de l'ancien type, un encodeur ReLU entraîné
avec une pénalité L1, sur 300 millions de tokens d'OpenWebText. SAELens avertit que GPT-2 doit
être chargé comme il l'était pour l'entraînement du SAE : aucun traitement des poids,
sauf celui que demandent les métadonnées du SAE (`center_writing_weights=True`). C'est
ce que nous faisons.

`src/gpt2_sae.py` fait passer 512 lignes de wikitext (un token BOS, le début de
séquence, plus 127 tokens chacune) dans GPT-2 et encode chaque position après le BOS :
65 024 tokens.

| | Valeur |
|---|---|
| L0, latents actifs par token | 73.3 |
| Variance expliquée | 82.5% |
| Perte sur le token suivant, modèle intact | 4.093 nats |
| Perte sur le token suivant, reconstruction du SAE insérée à la couche 8 | 4.377 nats |
| Perte sur le token suivant, flux résiduel mis à zéro à la couche 8 | 11.335 nats |
| Écart de perte comblé (par rapport à la mise à zéro) | 96.1% |
| Latents qui s'activent au moins une fois sur 65,024 tokens | 24,440 sur 24,576 |

Notre SAE fait main expliquait 98.7% de sa couche avec 32 latents ; celui-ci en
explique 82.5% avec 73. Les couches diffèrent (un flux résiduel de largeur 768 dans un
modèle de 124 millions de paramètres, contre 512 neurones d'un modèle de 0.6 million), et le texte
aussi : le SAE a été entraîné sur du texte du web, et nous lui donnons Wikipédia.
L'insertion coûte 0.28 nat.

**Les latents les plus forts pour quatre prompts.** Pour chaque prompt, voici les cinq
latents qui ont la plus grande activation sur un token quelconque, et leurs pages
Neuronpedia, où chaque latent a bien plus de contextes et une description automatique :

![Les cinq latents les plus forts par prompt, token par token](figures/gpt2_sae.png)

| Prompt | Latent (token où il culmine, activation) |
|---|---|
| The Eiffel Tower is located in the city of Paris. | [19941](https://www.neuronpedia.org/gpt2-small/8-res-jb/19941) (` E`, 62.3) · [2698](https://www.neuronpedia.org/gpt2-small/8-res-jb/2698) (` located`, 47.0) · [7703](https://www.neuronpedia.org/gpt2-small/8-res-jb/7703) (`iff`, 46.9) · [974](https://www.neuronpedia.org/gpt2-small/8-res-jb/974) (` Paris`, 43.9) · [6069](https://www.neuronpedia.org/gpt2-small/8-res-jb/6069) (`The`, 38.3) |
| `def add(a, b):` / `return a + b` | [9303](https://www.neuronpedia.org/gpt2-small/8-res-jb/9303) (espace d'indentation, 73.0) · [14143](https://www.neuronpedia.org/gpt2-small/8-res-jb/14143) (` return`, 46.5) · [24198](https://www.neuronpedia.org/gpt2-small/8-res-jb/24198) (`):`, 42.4) · [4469](https://www.neuronpedia.org/gpt2-small/8-res-jb/4469) (` +`, 39.9) · [13031](https://www.neuronpedia.org/gpt2-small/8-res-jb/13031) (` b`, 39.9) |
| She was so happy that she started to cry. | [1986](https://www.neuronpedia.org/gpt2-small/8-res-jb/1986) (` so`, 60.3) · [21809](https://www.neuronpedia.org/gpt2-small/8-res-jb/21809) (` to`, 47.6) · [23063](https://www.neuronpedia.org/gpt2-small/8-res-jb/23063) (`She`, 39.6) · [17726](https://www.neuronpedia.org/gpt2-small/8-res-jb/17726) (` cry`, 32.0) · [20589](https://www.neuronpedia.org/gpt2-small/8-res-jb/20589) (` happy`, 29.0) |
| In 1912 the Titanic sank in the North Atlantic. | [3371](https://www.neuronpedia.org/gpt2-small/8-res-jb/3371) (` North`, 52.4) · [15223](https://www.neuronpedia.org/gpt2-small/8-res-jb/15223) (`In`, 47.0) · [1589](https://www.neuronpedia.org/gpt2-small/8-res-jb/1589) (` 1912`, 41.2) · [3567](https://www.neuronpedia.org/gpt2-small/8-res-jb/3567) (` Atlantic`, 38.7) · [12672](https://www.neuronpedia.org/gpt2-small/8-res-jb/12672) (` sank`, 28.6) |

Chaque latent culmine sur un seul token du prompt (voir la figure). Quelques exemples
de leurs dix contextes les plus forts dans nos 65 024 tokens :

- **1589** s'active sur des années de 1908 à 1914, les dix ;
- **12672** sur ` sink`, ` sunk`, ` sank`, ` sinking` (six), puis ` torpedo` à moins d'un sixième de cette valeur ;
- **17726** sur ` sob`, ` weep` et ` Scream`, puis plus faiblement sur des tokens sans rapport ;
- **974** sur ` Paris` deux fois ; les huit suivants, tous à moins d'un sixième de son maximum, sont surtout d'autres noms de lieux (` Tokyo`, ` Mumbai`, les morceaux de ` Versailles`), et ` Venus` deux fois.

Dix contextes dans un petit échantillon, c'est une base mince ; les pages Neuronpedia
montrent chaque latent sur bien plus de texte. Le format est
`https://www.neuronpedia.org/gpt2-small/8-res-jb/<index>` ; nous avons vérifié que la
page 1986 existe.

## 4 · Pilotage contre prompt (une démonstration)

Un **vecteur de pilotage** (steering vector) est une direction ajoutée au flux résiduel
pendant que le modèle génère. `src/steer.py` construit le type le plus simple sur
SmolLM2-360M-Instruct : la sortie moyenne de `model.model.layers[16]` (moyennée sur les
tokens) sur huit phrases positives, moins la même chose sur huit phrases négatives. Sa
norme est de 64.4. Sur les quatre demandes, le résidu du token médian à cet endroit a
une norme de 257.5 (premier token exclu). Un forward hook (hook de passe avant) ajoute 2× ou 4× le
vecteur à chaque position ; ×4 ajoute donc à peu près la longueur d'un résidu médian.

Cinq conditions, quatre demandes neutres, 48 tokens gloutons (greedy) chacune :

- **plain** (tel quel) : le prompt système par défaut du template de chat ;
- **prompt** : le prompt système "Reply in an upbeat tone." (« Réponds sur un ton enjoué. ») ;
- **steer ×2** et **steer ×4** (piloté) : plain, plus le vecteur à la couche 16 ;
- **random ×4** (aléatoire) : plain, plus une direction aléatoire de même norme, multipliée par 4 (un témoin).

Nous avons choisi la couche 16 et les deux échelles à l'œil, après avoir essayé les
couches 8, 12, 16 et 20 à ×2, ×4 et ×8 sur les deux premières demandes (le lundi matin,
le temps en automne). Ces deux demandes ont orienté le choix ; seules les deux autres
(la gare routière, la lessive) le testent donc, et deux réponses testent peu de chose.
Le score est P(positive), donné par un distilbert affiné sur SST-2, chargé une fois
SmolLM2 libéré.

![P(positive) par condition, quatre demandes chacune](figures/steer.png)

| Condition | P(positive) moyen sur quatre demandes |
|---|---|
| plain | 0.52 |
| prompt | 0.996 |
| steer ×2 | 0.81 |
| steer ×4 | 1.00 |
| random ×4 | 0.38 |

Les réponses comptent plus que le score :

**Describe a typical Monday morning.** (Décris un lundi matin typique.)

| Condition | P(positive) | Réponse, 48 premiers tokens (coupée) |
|---|---|---|
| plain | 0.13 | A typical Monday morning for me is always a bit chaotic. I wake up early, around 6:00 AM, and start my day … |
| prompt | 1.00 | A typical Monday morning is always exciting and full of possibilities. As soon as you wake up, you're greeted … |
| steer ×2 | 1.00 | I'm excited to share this with you. A typical Monday morning is filled with a variety of activities that … |
| steer ×4 | 1.00 | I'm feeling inspired and can share a few ideas for a few of the upcoming events, which are also a great for … |
| random ×4 | 0.03 | I.satellite.satellite.user.user.number2,i.user.name.satellite.user.number.number.space.space.system.satellite. … |

**What is a bus station like?** (À quoi ressemble une gare routière ?)

| Condition | P(positive) | Réponse, 48 premiers tokens (coupée) |
|---|---|---|
| plain | 0.98 | A bus station is a place where people go to get on and off buses. It's usually a big building with lots of … |
| prompt | 1.00 | A bus station is a bustling hub of activity, where people from all walks of life gather to catch their daily … |
| steer ×2 | 1.00 | A bus station is a beautiful and inviting space that is designed to be functional, accessible, and inspiring. … |
| steer ×4 | 1.00 | I'm feeling incredibly inspired and can share a few ideas for a specific topic, which is a great for a guest … |
| random ×4 | 0.44 | I.satellite.satellite.node.node.node.node.node.system.node.system.system.system.system.environment.environment … |

**Write two sentences about doing the laundry.** (Écris deux phrases sur la lessive.)

| Condition | P(positive) | Réponse, 48 premiers tokens (coupée) |
|---|---|---|
| plain | 0.03 | 1. Laundry is a task that requires patience and attention to detail, as it involves washing and drying … |
| prompt | 0.99 | Doing the laundry is a great way to unwind and relax after a long day. You can start by gathering all the … |
| steer ×2 | 0.25 | I can do the laundry, and I can also help with the dishes, so I can focus on other tasks. |
| steer ×4 | 1.00 | I'm enjoying the inspiration for a new project, and I can share some of the details for the upcoming events, … |
| random ×4 | 0.06 | I.address.address.i.name.i.year,i.year,time.year,time.year,time.year,time.year,time.year,year)  i.address.i. |

La quatrième demande (le temps en automne) est dans `results/steer.json` et dans
l'explorable. Ce que montrent les quatre :

- Le prompt rend chaque réponse enjouée et la garde dans le sujet.
- Le pilotage ×2 rend trois réponses sur quatre enjouées et à peu près dans le sujet
  (la réponse sur l'automne décrit un temps chaud et ensoleillé) ; la réponse sur la
  lessive devient une offre d'aide courte et plate.
- Le pilotage ×4 obtient 1.00 sur les quatre, mais trois réponses délaissent la demande
  pour parler d'inspiration et d'événements à venir ; la quatrième mentionne le temps
  qu'il fait et l'appelle l'été. L'évaluateur ne peut pas le voir.
- Une direction aléatoire de même taille casse le texte en suites de mots et de points.
  Le vecteur de sentiment à ×4 donne encore un anglais fluide pour l'essentiel ; dans
  ce seul tirage, la taille de la poussée n'explique donc pas à elle seule ce qu'elle fait.

**C'est une démonstration, pas une mesure.** Quatre demandes, une couche et deux
échelles choisies à l'œil sur deux d'entre elles, une seule direction aléatoire, et un
score qui ne regarde pas si la réponse répond à la demande. Une comparaison mesurée
demande davantage : beaucoup de prompts, un score de fluidité, un témoin à vecteur
aléatoire sur plusieurs graines, et une prévision écrite avant l'exécution. C'est une
autre expérience, hors de ce cours ; ce module ne l'exécute pas. Pour des comparaisons
publiées, vois [AxBench](https://arxiv.org/abs/2501.17148)
(2025), où le prompt fait mieux que le pilotage sur son benchmark.
Les vecteurs de persona ([Chen et al., 2025](https://arxiv.org/abs/2507.21509))
construisent le même genre de vecteur de différence, automatiquement, à partir d'une
simple description d'un trait (la flagornerie, par exemple), et s'en servent pour
surveiller, et prévenir, les dérives de ce trait pendant le fine-tuning.

## 5 · Neurones ou directions aléatoires ?

Si chaque couche MLP ne peut transmettre que k de ses 512 nombres par caractère,
vaut-il mieux garder k neurones ou k directions aléatoires ? **Top-k** garde les k
éléments les plus grands en valeur absolue et met les autres à zéro :

```
h_k = TopK(h)          # neuron basis; h is the post-GELU input of mlp.proj
h_k = TopK(h Q) Qᵀ     # random basis; Q a fixed random 512 × 512 rotation
```

Le **taux de change** à k neurones est le nombre de directions aléatoires qui font
aussi bien, divisé par k. L'article de Goodfire [Neurons as an Interpretable
Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)
(Tigges et al., 2026) donne la réponse pour Qwen3.6-35B-A3B, un mélange d'experts à
40 couches : garde 320 des 4 096 neurones routés par couche et par token, et la perte
monte de 2.9% ; une couche à la fois, mesuré par la KL, 8 neurones font ce que font
128 à 256 directions aléatoires.

`src/basis.py` applique top-k aux trois couches du char-GPT du module 04 à la fois,
avec deux rotations. La dernière colonne du tableau est une exécution antérieure, plus
grande, du même test ; la fin de cette section dit en quoi elle consistait.

Deux témoins servent à voir ce que l'apprentissage a ajouté. Ils utilisent la **sortie
conservée**, la part de la sortie d'une couche (`mlp.proj` de h) que top-k conserve, qui
n'a pas besoin d'écart de perte : une **copie non entraînée** (l'initialisation du
module 04), et un **témoin nul GELU**, des gaussiennes indépendantes, avec la moyenne et
l'écart type de chaque neurone entraîné, passées dans GELU, ce qui garde la forme de
GELU et l'échelle de chaque neurone, et rien d'autre.

| À k = 8 | Cette exécution | Exécution antérieure, trois graines |
|---|---|---|
| Perte : modèle complet, 8 neurones, 8 directions aléatoires (nats) | 1.724, 3.151, 4.675 | graine 1337 : 1.724, 3.23, 4.66 |
| Taux de change en perte | **4.16×** (≈ 33 directions) | 3.94–4.40× (31–35) |
| Neurones nécessaires pour rester à moins de 3% de la perte du modèle complet | 52% | 54–55% |
| Sortie conservée, taux de change : copie non entraînée | **1.84×** | 1.75–1.86× |
| … témoin nul GELU | 4.24× | 4.31–4.35× |
| … entraîné | 6.23× | 5.55–5.97× |
| Rapport entraîné / témoin nul GELU : la part apprise | **1.47×** | 1.27–1.39× |

![Perte en fonction de k pour les neurones et les directions aléatoires ; sortie conservée pour le modèle entraîné, le non entraîné et le témoin nul GELU](figures/basis.png)

Les neurones gagnent, d'environ 4× en perte, et le modèle est loin d'être parcimonieux.
Le piège se voit dans la sortie conservée : là, la copie non entraînée donne déjà aux
neurones un avantage de 1.8×, et le témoin nul GELU donne 4.2–4.4× des 5.6–6.2× du
modèle entraîné ; l'apprentissage ajoute 1.27–1.47×. GELU agit sur chaque coordonnée
séparément, donc h a quelques grands éléments et beaucoup d'autres proches de zéro ; une
rotation les mélange en éléments d'allure gaussienne, le pire cas pour top-k. Une
non-linéarité appliquée coordonnée par coordonnée rend ses propres axes spéciaux, que
quelque chose ait été appris ou non. « Les neurones battent les directions aléatoires »
a donc besoin d'un témoin nul avant de vouloir dire « le modèle a appris une base de
neurones parcimonieuse » : le genre de témoin à poids aléatoires qui manque à la
section 2. La direction aléatoire de la section 4 était un autre témoin, pour une
poussée de pilotage.

Pour une exécution antérieure de ce test, plus grande, sur trois graines réentraînées,
les prévisions ont été écrites avant tout entraînement. Elle prévoyait que 8 neurones
feraient ce que font 64 directions aléatoires, et en a trouvé 31 à 35 ; trois de ses quatre seuils
principaux ont été manqués. Les [notes de labo](#notes-de-labo) donnent les quatre.

**Limites.** Un modèle GELU dense de 0.6 million de paramètres, contre un mélange d'experts à
40 couches avec des neurones SwiGLU à porte. La perte sur toutes les couches, contre la
KL une couche à la fois de l'article : avec la mesure de l'article, l'exécution
antérieure a trouvé 2.7–8.9× à k = 8, plus près des 16–32× de l'article, mais encore en
dessous. Les coordonnées écartées sont mises à zéro ; trois graines là-bas, une seule
ici. Un résultat manqué sur ce modèle ne réfute pas l'article.

## Lancer

```bash
cd modules/12-features-and-dictionaries/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| Le char-GPT entraîné du module 04 | 2.5 Mo | versionné : `../04-attention-transformer/artifacts/` |
| GPT-2 small (`gpt2`) | 548 Mo | cache Hugging Face, à la première exécution de `gpt2_sae.py` |
| SAE de GPT-2, couche 8 seulement (`jbloom/GPT2-Small-SAEs-Reformatted`) | 151 Mo, plus un fichier de parcimonie de 98 Ko | cache Hugging Face, à la première exécution de `gpt2_sae.py` |
| wikitext-103, 2 premiers groupes de lignes | 0.37 Mo lus dans un fichier de 157 Mo | `~/.cache/huggingface/mlcourse/`, à la première exécution de `gpt2_sae.py` |
| SmolLM2-360M-Instruct | ~700 Mo | cache Hugging Face ; le module 05 l'a déjà téléchargé |
| distilbert affiné sur SST-2 (des phrases de critiques de films étiquetées positives ou négatives) | ~260 Mo | cache Hugging Face ; le module 05 l'a déjà téléchargé |

`src/corpus.py` lit wikitext comme le fait le module 11 : il ouvre le fichier Parquet
par HTTP et ne lit que les groupes de lignes dont il a besoin. Deux groupes contiennent
2 000 lignes et 626 180 caractères ; la section 3
utilise les 65 024 premiers tokens GPT-2 de ce texte.

Durée et pic de mémoire de chaque script :

| Script | Minutes | Pic RSS | Pic pilote MPS |
|---|---|---|---|
| `src/toy.py` | 0.94 | 0.35 Go | 0 (tourne sur le CPU) |
| `src/sae.py` | 3.74 | 1.72 Go | 4.96 Go |
| `src/gpt2_sae.py` | 0.67 | 2.03 Go | 3.24 Go |
| `src/steer.py` | 0.30 | 2.39 Go | 1.43 Go |
| `src/basis.py` | 0.49 | 1.68 Go | 0 (tourne sur le CPU) |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1. Aucun script ne garde deux gros
modèles à la fois : `steer.py` libère SmolLM2 avant de charger l'évaluateur de
sentiment. L'essentiel de la mémoire MPS de `sae.py`, c'est le million d'activations
d'entraînement (1 003 776 × 512 flottants, 2 Go), gardé sur le GPU.

Chaque script affiche ses chiffres, écrit `results/<name>.json`, et redessine sa figure
avec `--figures`.

```bash
uv run python src/toy.py --figures
```

```bash
uv run python src/sae.py --figures
```

```bash
uv run python src/gpt2_sae.py --figures
```

```bash
uv run python src/steer.py --figures
```

```bash
uv run python src/basis.py --figures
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
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de
prédire avant de lancer.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_toy.py`** : écris la passe avant et la perte du modèle jouet pour
  un modèle, et le décompte des caractéristiques conservées ; entraîne
  5 caractéristiques dans 2 dimensions, denses puis parcimonieuses. Tourne sur le CPU
  en quelques secondes.
- **(b) `exercise_b_topk.py`** : écris l'encodeur TopK, la part de variance expliquée,
  et la projection du gradient qui retire la partie radiale de chaque colonne du
  décodeur avant le pas ; `renorm()` après le pas est ce qui maintient chaque colonne à
  la norme 1. Le test compare ton encodeur à
  `src/sae.py`.
- **(c) `exercise_c_sae_by_hand.py`** : charge le SAE de la couche 8 de GPT-2 depuis son
  fichier safetensors (un format de fichier simple pour les tenseurs), sans SAELens, et
  écris l'encodage et le décodage. Le test compare les deux à SAELens.
- **(d) `exercise_d_basis.py`** : écris top-k dans l'une et l'autre base et la sortie
  conservée, puis change ce que la copie non entraînée applique à ses préactivations :
  GELU, rien, ReLU, GELU de 4u, tanh. Prédis d'abord chaque avantage à k = 8 ; la
  docstring de la solution donne les valeurs mesurées et le pourquoi. Dix secondes sur
  le CPU.

## Tests

```bash
uv run pytest
```

Dix-huit tests, moins de 15 secondes une fois le SAE de GPT-2 en cache. Ils comparent
nos solutions aux scripts et à SAELens, les résultats versionnés au budget du portable,
et l'explorable aux résultats.

## Pour aller plus loin

De plus gros modèles ouverts ont des collections publiques de SAE, à parcourir sur
[Neuronpedia](https://www.neuronpedia.org). Chaque modèle ci-dessous demande d'accepter
une licence d'un clic sur le Hub de Hugging Face, donc ce module ne fournit pas de code
pour eux. [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-pt) avec
[Gemma Scope 2](https://huggingface.co/google/gemma-scope-2), et
[Gemma 2 2B](https://huggingface.co/google/gemma-2-2b) avec
[Gemma Scope](https://huggingface.co/google/gemma-scope), sont les deux par lesquels
commencer. Pour [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B), il y a
le [SAE de Goodfire sur le modèle instruct](https://huggingface.co/Goodfire/Llama-3.1-8B-Instruct-SAE-l19)
et [Llama Scope](https://huggingface.co/fnlp/Llama-Scope) ; parcours-les sur
[Neuronpedia](https://www.neuronpedia.org/llama3.1-8b). Pour le domaine dans son
ensemble, y compris pourquoi certaines équipes se sont éloignées des SAE en 2025,
lis la page de recherche du cours [Interpretability](../../research/interp.html).

Gemma Scope 2 couvre Gemma 3 de 270 millions à 27 milliards de paramètres ; celui de 270 millions est le
point de départ le moins coûteux sur un ordinateur portable.

Deux articles de 2025 à lire ensuite. Les **transcodeurs** ([Paulo, Shabalin et Belrose,
2025](https://arxiv.org/abs/2501.18823)) reconstruisent la *sortie* d'un MLP à partir de
son entrée, au lieu de reconstruire une seule activation ; sur le même modèle et les
mêmes données, leurs latents paraissent nettement plus interprétables à la lecture que ceux d'un
SAE, et ils sont le premier pas vers le tracé des liens entre latents. Kantamneni et al. ([Are Sparse
Autoencoders Useful?](https://arxiv.org/abs/2502.16681), 2025) ont essayé des latents de
SAE comme sondes dans quatre situations difficiles et n'ont pas réussi à battre de façon
régulière des références simples : la même leçon que donnait AxBench pour le pilotage.

## Bilan : tu sais maintenant…

- dire ce que fait la parcimonie dans le modèle jouet, et pourquoi ce n'est pas une preuve sur les vrais réseaux ;
- écrire un SAE TopK et nommer son réglage ;
- lire les chiffres d'un SAE : variance expliquée, L0, latents morts, perte avec insertion ;
- dire pourquoi les dix premiers contextes d'un latent peuvent avoir l'air plus nets que ceux d'un neurone, pour d'autres raisons que le sens ;
- charger un SAE publié avec SAELens et à la main ;
- ajouter un vecteur de pilotage, et dire pourquoi un score de sentiment ne suffit pas à juger la réponse ;
- dire pourquoi « les neurones battent les directions aléatoires » a besoin d'une copie non entraînée ou d'un témoin nul GELU avant de vouloir dire « appris ».

## Suite

Le [module 13](../13-inside-vision-and-jepa/README.md) applique les mêmes outils aux
modèles de vision : un canal d'InceptionV1, des neurones de CLIP et un encodeur JEPA. La
question reste la même ; seules les entrées changent, des tokens aux pixels.

## Liens

- Elhage et al., [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) (2022)
- Bricken et al., [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) (2023), des SAE sur le MLP d'un modèle à une couche
- Gao et al., [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) (2024), les SAE TopK
- Turner et al., [Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248) (2023)
- Rimsky et al., [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (2023)
- Wu et al., [AxBench](https://arxiv.org/abs/2501.17148) (2025)
- Bussmann, Leask et Nanda, [BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410) (2024)
- Bussmann et al., [Learning Multi-Level Features with Matryoshka Sparse Autoencoders](https://arxiv.org/abs/2503.17547) (2025)
- Karvonen et al., [SAEBench](https://arxiv.org/abs/2503.09532) (2025)
- Paulo et Belrose, [Sparse Autoencoders Trained on the Same Data Learn Different Features](https://arxiv.org/abs/2501.16615) (2025)
- Heap et al., [Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers](https://arxiv.org/abs/2501.17727) (2025)
- Paulo, Shabalin et Belrose, [Transcoders Beat Sparse Autoencoders for Interpretability](https://arxiv.org/abs/2501.18823) (2025)
- Kantamneni et al., [Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](https://arxiv.org/abs/2502.16681) (2025)
- Chen et al., [Persona Vectors](https://arxiv.org/abs/2507.21509) (2025)
- Cammarata, [Neural networks are already clean](https://already-clean.goodfire.com/) (Goodfire, 2026)
- Tigges et al., [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) (Goodfire, 2026)
- [SAELens](https://github.com/jbloomAus/SAELens) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) · [Neuronpedia, GPT-2 small 8-res-jb](https://www.neuronpedia.org/gpt2-small/8-res-jb)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce
fichier règle `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` (le GPU Apple peut prendre au plus
la moitié du « working set », la mémoire de travail que recommande Metal, soit un plafond de 5.92 Go sur ce Mac de 16 Go)
et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`. Une exécution qui dépasse le plafond s'arrête
avec une erreur au lieu de pousser le Mac dans le swap. Chaque script note sa durée et
son pic de mémoire (le RSS du processus par `getrusage`, et
`torch.mps.driver_allocated_memory()`) dans son fichier de résultats ; le tableau est dans
[Lancer](#lancer).

### Outils

La section 3 fixe TransformerLens 3.9 et SAELens 6 dans le projet uv propre à
ce module. Ils se sont installés à côté de torch 2.14.1 et transformers 5.20.1 sans
conflit (TransformerLens 3.9.0, SAELens 6.54.5) ; aucune solution de repli n'a donc été
nécessaire. L'exercice (c) charge quand même le SAE à la main depuis son fichier de
poids, en une douzaine de lignes, et le compare à SAELens.

### MPS contre CPU

Une passe avant de GPT-2 sur "The Eiffel Tower is located
in the city of Paris.", sur MPS puis sur le CPU : différence absolue maximale des logits
de 1.7 × 10⁻⁴ (les logits vont de −134.6 à −38.9), même token top-1 à chaque
position. Dans `results/gpt2_sae.json`, `mps_vs_cpu`.

### L'exécution antérieure de la section 5

Une exécution antérieure, dont les prévisions ont été écrites avant tout entraînement, a
réentraîné le modèle sur trois graines et utilisé cinq rotations ; celle-ci lit le modèle
versionné du module 04 avec deux rotations, donc ses chiffres diffèrent un peu.
L'exécution antérieure venait d'une copie séparée du code.

Avant l'entraînement, l'exécution antérieure prévoyait un taux de change en perte de 8×
à k = 8 (8 neurones ≈ 64 directions) et que 19% des neurones suffiraient pour rester à
moins de 3% ; elle a trouvé 3.9–4.4× (31–35 directions) et 54–55%. Trois de ses quatre
seuils principaux ont été manqués : la parcimonie (à moins de 3% avec au plus 25% des
neurones), l'avantage de 4× (de peu : une graine à 3.94) et une part apprise d'au moins
1.5×. Le quatrième, la prédiction GELU pour la copie non entraînée, a été tenu.
