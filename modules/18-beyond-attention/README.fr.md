<!-- i18n: source=README.md sha256=c44e7b032f79 -->
# Module 18 : Au-delà de l'attention

Le module 17 changeait le signal dont un modèle apprend. Celui-ci change l'autre
chose sur laquelle porte le parcours 6 : la mémoire qu'un modèle transporte.

Le module 04 a construit un GPT, et le module 07 lui a donné un cache KV. Pour
écrire chaque nouveau token, ce GPT lit une clé et une valeur pour chaque token qui
précède : sa mémoire grandit donc avec le contexte. Ce module construit des modèles
qui transportent plutôt, d'un token au suivant, un **état** de taille fixe, et les
confronte au petit GPT sur les mêmes données. Il a cinq sections, chacune avec une
figure et ses chiffres à côté :

1. **Un GRU**, un réseau récurrent à portes, de la taille du petit GPT.
2. **Une récurrence linéaire diagonale, puis une sélective**, en PyTorch pur. Les deux sont des modèles à espace d'états (state-space models, SSM) dans le style de Mamba : une couche qui transporte un état de taille fixe et le met à jour par une règle linéaire à chaque token.
3. **GPT, GRU et SSM à budget égal** : la perte de validation après le même temps d'entraînement, puis la mémoire et la vitesse par token généré, jusqu'à 4 096 tokens.
4. **À la manière des bibliothèques** : Mamba-130M contre GPT-2 small avec transformers, et un paragraphe sur RWKV, Hyena et les hybrides.
5. **Les fenêtres glissantes** : une attention qui ne garde que les w derniers tokens, des couches locales et globales, ce qu'un empilement peut encore atteindre, et ce que la fenêtre économise.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

C'est le deuxième module du parcours 6, **Signal et mémoire**. Ensuite, le
[module 27](../27-memory-as-a-matrix/README.md) demande combien un état de
taille fixe peut retenir, et pourquoi le domaine est passé de la décroissance à la
règle delta.

**🕹 Interactif :** [Au-delà de l'attention](../../explorables/18-beyond-attention.html) :
fais avancer un cache KV et deux états récurrents token par token, et pilote une
récurrence à deux états par ses décroissances et sa porte.

**✅ Quiz :** [10 questions](../../quizzes/18.html) : teste-toi une fois que tu as lancé les scripts.

## Objectifs

À la fin, tu sauras :

- écrire à la main un pas de GRU et dire ce que fait sa porte de mise à jour ;
- écrire une récurrence linéaire diagonale et montrer que c'est une convolution ;
- dire ce qui rend une récurrence sélective, et pourquoi cela exclut la convolution ;
- entraîner une récurrence en parallèle, la faire tourner un token à la fois, et vérifier que les deux donnent la même sortie ;
- compter ce qu'un GPT et un modèle récurrent gardent entre deux tokens, et le mesurer ;
- faire tourner Mamba avec transformers sans ses kernels CUDA, et dire lesquels de ses chiffres veulent encore dire quelque chose ;
- construire un masque à fenêtre glissante, calculer jusqu'où porte un empilement de fenêtres, et compter le cache KV que garde un mélange local/global.

## 1 · Un GRU de la taille du petit GPT

**Une seule recette.** Tous les modèles des sections 1 à 3 s'entraînent de la même
façon (`src/train.py`) : AdamW avec un taux d'apprentissage maximal de 10⁻³, 100 pas
de warmup, une décroissance cosinus jusqu'à 10%, un weight decay (décroissance des
poids) de 0.1, des lots (batches) de 64 fenêtres de 128 caractères, pas de dropout.
La recette n'est pas réglée modèle par modèle. Chaque perte de validation est la
moyenne sur les mêmes 100 lots du jeu de validation du module 04.

Un réseau récurrent lit un caractère à la fois et garde un vecteur h. Le GRU (Cho et
al., 2014) y ajoute deux portes, chacune une sigmoïde de l'entrée et de h :

```
r = σ(W_ir x + W_hr h + b_r)          reset: how much of h the candidate may read
z = σ(W_iz x + W_hz h + b_z)          update: how much of h to keep
n = tanh(W_in x + r ⊙ (W_hn h + b_hn)) candidate
h ← (1 − z) ⊙ n + z ⊙ h
```

Quand z est proche de 1 pour un canal, ce canal garde sa valeur d'un pas à l'autre.
L'exercice (a) écrit ce calcul à la main et le compare à `nn.GRU`.

`src/gru.py` construit deux couches GRU de largeur 224, un embedding (plongement) et
une tête de sortie qui partage ses poids : 619 808 paramètres, contre 619 776 pour
le petit GPT. Entre deux tokens, il garde 2 × 224 = 448 flottants.

![Un GRU sur tiny-shakespeare : la perte sur 1 000 pas, face au GPT du module 04](figures/gru.png)

| | Paramètres | Entraînement | Perte de validation (nats) |
|---|---|---|---|
| GRU | 619,808 | 1,000 pas, 59.9 s | 1.833 |
| GPT versionné du module 04 | 619,776 | 5,000 pas, taux maximal 3 × 10⁻⁴, dropout 0.1 | 1.722 |

Le GPT s'est entraîné cinq fois plus longtemps, avec une autre recette : c'est un
repère, pas une comparaison à égalité. Celle-ci vient à la section 3.
Après 1 000 pas, le GRU écrit des noms de personnages, des retours à la ligne et des
mots qui ressemblent à de l'anglais :

```
ROMEO:
Threar this wiselt it Hand expace,
And gelst than of to giventy here hath thin being some one myself for
```

## 2 · Une récurrence linéaire diagonale, puis une sélective

Les deux modèles de cette section sont faits de cinq blocs bâtis sur la même enveloppe, dans
le style de Mamba (Gu et Dao, 2023) : une projection vers deux flux de largeur E, une
courte convolution causale, **la récurrence**, une porte, une projection de retour.
Seule la récurrence diffère.

**Diagonale et fixe.** Chacun des E canaux garde N = 16 nombres, chacun avec sa
propre décroissance :

```
h_t = exp(Δ·A) ⊙ h_{t−1} + Δ·B·x_t      A < 0, so every decay is in (0, 1)
y_t = Σ_n C ⊙ h_t
```

Δ > 0 est une taille de pas apprise : un grand Δ oublie vite et écrit une grande part
de l'entrée, un petit Δ conserve. Le terme d'entrée Δ·B·x est le choix simple de
Mamba ; S4D lui-même en utilise un légèrement différent (le bloqueur d'ordre zéro,
zero-order hold).

Δ, A, B et C sont appris, mais ils sont les mêmes à chaque pas. Déroule la boucle, et
y est une somme pondérée fixe des entrées passées : y_t = Σ_k K[k]·x_{t−k}, avec
K[k] = Σ_n C·B·Δ·exp(k·Δ·A). C'est une convolution : l'entraînement la calcule donc
comme telle, en parallèle sur les 128 positions ; la génération, elle, exécute la
boucle, un token à la fois. C'est la famille S4D (Gu et al., 2022). L'exercice (c)
établit le noyau et vérifie les deux formes.

**Sélective.** Calcule maintenant Δ, B et C à partir de chaque entrée. La
décroissance au pas t dépend de x_t : la couche peut donc décider, token par token,
d'écrire l'entrée dans son état ou de conserver ce qu'elle a. Aucun noyau unique ne
la décrit plus, et la convolution disparaît. Mamba-1 donne à chaque canal et à chaque
état sa propre décroissance. Sa forme matricielle demande alors une matrice (T × T)
par canal et par état, soit 4 480 ici, et la variante rapide, un scan parallèle,
demande un kernel sur mesure ; en PyTorch pur, il ne reste qu'une boucle sur t, bien
trop lente pour entraîner ici. Nous utilisons à la place la forme de Mamba-2 (Dao et
Gu, 2024) : une décroissance par tête et par pas, avec les E canaux répartis en 8
têtes. Une fois déroulée, la sortie est une matrice (T × T) appliquée aux entrées,
causale et décroissante :

```
y_t = Σ_{s ≤ t} (C_t · B_s) · exp(Σ_{r=s+1..t} log a_r) · Δ_s x_s
```

L'entraînement calcule cette matrice ; la génération exécute la boucle avec un état
(P × N) par tête, où P = E / 8 = 35 canaux par tête. L'exercice (b) écrit la boucle
et la compare à la matrice.

`src/ssm.py` entraîne les deux modèles pendant 1 000 pas, comme le GRU. Pour chacun,
la boucle token par token donne les mêmes logits que la forme parallèle, à
7.3 × 10⁻⁶ près (fixe) et 7.9 × 10⁻⁶ près (sélective).

![Perte de validation des deux récurrences et du GRU sur 1 000 pas](figures/ssm.png)

| | Paramètres | Largeur d, canaux E | État entre deux tokens | ms par pas | Perte de validation |
|---|---|---|---|---|---|
| Récurrence linéaire diagonale | 605,484 | 132, 264 | 25,080 flottants | 97.5 | 1.541 |
| Récurrence sélective | 635,260 | 140, 280 | 26,600 flottants | 121.5 | 1.524 |
| GRU (section 1) | 619,808 | | 448 flottants | 59.9 | 1.833 |

Les largeurs diffèrent pour que chaque modèle tombe à moins de 3% des 619 776
paramètres du GPT. Les deux récurrences finissent bien en dessous du GRU après les
mêmes 1 000 pas, et en dessous du GPT du module 04 après ses 5 000 pas. C'est une
seule graine et une exécution courte ; au niveau du caractère, les modèles récurrents
et à espace d'états apprennent souvent plus vite par pas au début, et cette exécution
ne peut pas dire si l'avance dure. La sélectivité fait gagner 0.017 nat ici. Il n'y a
qu'une exécution de chacune ; nous n'avons pas entraîné d'autres graines, donc nous ne pouvons
pas dire quelle part de cet écart est du bruit. Un texte au niveau du caractère a
peut-être aussi moins besoin de sélection que des tâches construites pour l'exiger,
comme se rappeler un token situé loin en arrière. La section 2 de l'explorable
construit une tâche de ce genre avec deux états.

## 3 · GPT, GRU et SSM à budget égal

**S'entraîner pendant le même temps.** `src/compare.py --budget 60` entraîne chaque
modèle de zéro pendant 60 secondes de temps d'entraînement sur ce Mac, évaluation non
comprise. La planification cosinus suit le temps écoulé : chaque modèle reçoit donc
une planification complète. Le GPT a l'architecture du module 04, **réentraînée ici**
avec le même budget et la même recette ; les poids versionnés du module 04 ne sont
notés sur les mêmes lots qu'à titre de référence.

**Devine d'abord.** Le GPT, le GRU et le SSM sélectif s'entraînent chacun pendant 60
secondes. Lequel finit avec la perte de validation la plus basse ?

![Perte de validation selon les secondes d'entraînement, 60 s chacun](figures/compare.png)

| | Pas en 60 s | ms par pas | Tokens d'entraînement par s | Perte de validation |
|---|---|---|---|---|
| GPT | 1,965 | 30.5 | 268,201 | 1.629 |
| GRU | 1,147 | 52.3 | 156,525 | 1.808 |
| SSM sélectif | 505 | 119.0 | 68,848 | 1.575 |
| GPT versionné du module 04 | 5,000 | | | 1.722 |

Le GPT fait quatre fois plus de pas que le SSM, et le SSM finit quand même plus bas :
dans cette exécution, il apprend plus par pas sur ces données. Une perte plus basse
que celle d'un GPT peut aussi vouloir dire qu'un modèle voit les caractères qu'il doit
prédire ; nous avons donc vérifié : en mode entraînement, changer les caractères à
partir de la position t laisse inchangés tous les logits avant t, dans les quatre
modèles, et les cibles sont bien les entrées décalées d'un cran
(`tests/test_solutions.py`). Les échantillons du SSM se lisent comme sa perte le
laisse attendre. Le GPT réentraîné finit aussi en dessous de celui du module 04, en
deux cinquièmes des pas ; le taux d'apprentissage plus élevé ou l'absence de dropout
peuvent l'expliquer, mais nous n'avons testé ni l'un ni l'autre.

**Ce que mesure un temps écoulé égal.** Quel modèle apprend le plus sur cette machine
en ce temps-là. Cela récompense ce qui tourne vite ici, et cela dépend des kernels que
PyTorch possède pour le GPU d'Apple, pas seulement de l'idée. Notre SSM passe son
temps sur une matrice (T × T) par tête et sur de petites opérations élément par
élément ; l'attention du GPT tourne en quelques grands produits matriciels. Un budget,
une graine, une recette : **c'est une démonstration, pas une mesure.** Une mesure
ferait varier le budget et le taux d'apprentissage pour chaque modèle, et répéterait
chaque exécution sur plusieurs graines.

**Ce que chaque modèle garde entre deux tokens.** `src/decode.py` fait avancer chaque
modèle sur 4 096 tokens, avec un lot de 1, et compte les flottants qu'il garde après
chacun, à partir des tenseurs eux-mêmes. Les modèles ne sont pas entraînés (les poids
ne changent ni la mémoire ni le temps), et le GPT reçoit 4 096 positions apprises au
lieu de 128 pour pouvoir aller aussi loin.

![Mémoire entre deux tokens, et temps par token sur le CPU et sur MPS](figures/decode.png)

| Gardé après… | 256 tokens | 1,024 tokens | 4,096 tokens |
|---|---|---|---|
| GPT, cache KV : 2 × 3 couches × 128 flottants par token | 786,432 octets | 3,145,728 octets | 12,582,912 octets |
| État du GRU | 1,792 octets | 1,792 octets | 1,792 octets |
| État du SSM sélectif | 106,400 octets | 106,400 octets | 106,400 octets |

Le GPT ajoute 768 flottants (3 072 octets) par token et dépasse l'état fixe du SSM
après 35 tokens. Sur MPS, la mémoire allouée a augmenté de 786 944, 3 146 240 et
12 583 424 octets pour le GPT, quelques centaines d'octets au-dessus du compte, et de
113 152 octets pour le SSM, les mêmes aux trois points : l'allocateur arrondit chaque
tenseur vers le haut.

| Nouveaux tokens par seconde | 256 tokens | 1,024 tokens | 4,096 tokens |
|---|---|---|---|
| GPT, CPU | 4,525 | 3,195 | 1,707 |
| GRU, CPU | 25,641 | 25,641 | 23,256 |
| SSM sélectif, CPU | 4,587 | 4,546 | 4,673 |
| GPT, MPS | 379 | 406 | 245 |
| GRU, MPS | 5,181 | 5,076 | 5,000 |
| SSM sélectif, MPS | 1,739 | 2,370 | 2,283 |

Chaque chiffre est la moyenne sur les 64 tokens qui précèdent ce point. Sur le CPU, le
GPT ralentit à mesure que son cache grandit, puisque chaque token le lit en entier ;
la vitesse des deux récurrences reste stable. Avec un lot de 1 et des modèles aussi petits, le
GPU d'Apple attend à cause du surcoût de lancement des calculs : chaque modèle est donc
plus lent sur MPS que sur le CPU, et les temps MPS font des sauts (figure, à
droite). Lis la tendance sur le CPU. D'autres tâches partageaient le Mac pendant ces
exécutions : toutes les vitesses sont donc approximatives ici ; les comptes d'octets
sont exacts.

## 4 · À la manière des bibliothèques : Mamba-130M contre GPT-2 small

[`state-spaces/mamba-130m-hf`](https://huggingface.co/state-spaces/mamba-130m-hf)
(129 135 360 paramètres, 24 couches) et GPT-2 small (124 439 808 paramètres,
12 couches) se chargent avec les deux mêmes lignes :

```python
model = AutoModelForCausalLM.from_pretrained("state-spaces/mamba-130m-hf", dtype=torch.float32)
out = model.generate(ids, max_new_tokens=48, do_sample=False)
```

Le chemin rapide de Mamba demande deux paquets CUDA, `mamba-ssm` et `causal-conv1d`.
Sans eux, transformers le signale et se rabat sur du PyTorch pur : le scan sélectif
devient une boucle Python sur les tokens. C'est le chemin suivi ici.
**Le chemin Mamba a tourné sur MPS** (GPU Apple M5), à 135.1 nouveaux tokens par
seconde après un contexte de 960 tokens. **Ces chiffres de vitesse mesurent la boucle
de repli sur ce Mac, pas Mamba tel qu'il tourne sur un GPU CUDA avec ses kernels.**
D'autres tâches partageaient le Mac : ils sont donc approximatifs même pour ce
chemin. Les chiffres de mémoire ne dépendent pas des kernels, et ils tiennent.

![Taille du cache et nouveaux tokens par seconde après 256 et 960 tokens de contexte](figures/hf_compare.png)

| | Après 256 tokens | Après 960 tokens |
|---|---|---|
| Cache de GPT-2 | 18,874,368 octets | 70,778,880 octets |
| Cache de Mamba | 2,949,120 octets | 2,949,120 octets |
| GPT-2, nouveaux tokens par s (MPS) | 123.3 | 114.7 |
| Mamba, nouveaux tokens par s (MPS, boucle de repli) | 136.7 | 135.1 |
| GPT-2, temps de lecture du contexte | 0.03 s | 0.09 s |
| Mamba, temps de lecture du contexte (boucle de repli) | 0.20 s | 0.71 s |

GPT-2 garde 2 × 12 couches × 768 flottants = 73 728 octets par token. Mamba garde 24
couches × 1 536 canaux × (16 états + 4 entrées de convolution) flottants, soit 2.9 Mo,
quel que soit le contexte (transformers garde toute la fenêtre de convolution de 4 ;
nos blocs ne gardent que les 3 entrées précédentes). Le contexte est de 960, et non
de 1 024, parce que GPT-2 n'a que 1 024 positions et que le script génère 33 tokens de
plus. Le cache de GPT-2 égale l'état de Mamba à 40 tokens et le dépasse à 41. La
lecture du contexte montre le coût du repli : GPT-2 lit 960 tokens en une seule passe
parallèle, la boucle les lit un par un.

Les deux réponses gloutonnes (« greedy ») à "The old castle on the hill was"
(48 tokens, coupées) :

| Modèle | Réponse |
|---|---|
| GPT-2 | a great place to live. It was a place where the people lived, where the people worked, where the people were educated, where the people were educated. … |
| Mamba-130M | a great place to visit. It was a very old building, with a great hall and a great staircase. The old castle was built in the thirteenth century, and was destroyed by the Romans in the reign of Augustus. … |

Les deux écrivent avec aisance à cette taille ; GPT-2 se répète, et Mamba affirme une
date fausse avec assurance. Deux réponses ne permettent en rien de dire quel modèle
est le meilleur.

**RWKV, Hyena et les hybrides.** D'autres architectures arrivent au même compromis par
d'autres routes. [RWKV](https://arxiv.org/abs/2305.13048) (Peng et al., 2023 ; il
s'agit de RWKV-4) réécrit l'attention comme une somme courante pondérée, avec une
décroissance apprise par canal : il s'entraîne donc en parallèle comme un transformer
et génère comme un RNN à état fixe. [Hyena](https://arxiv.org/abs/2302.10866) (Poli et
al., 2023) remplace l'attention par de longues convolutions, dont un petit réseau
génère les filtres, en alternance avec des portes ; il les calcule par FFT. Les
hybrides mélangent les deux types de couches :
[Griffin](https://arxiv.org/abs/2402.19427) (De et al., 2024) alterne une récurrence
linéaire à porte et une attention sur une fenêtre locale, et
[Jamba](https://arxiv.org/abs/2403.19887) (Lieber et al., 2024) place une couche
d'attention toutes les quelques couches Mamba. La raison est la dernière ligne du
« À remarquer » de l'explorable : un état fixe est un résumé, et quelques couches
d'attention redonnent la recherche exacte dont la copie ou le rappel ont besoin.
Jelassi et al. le prouvent pour la copie ([Repeat After
Me](https://arxiv.org/abs/2402.01032), 2024) : un transformer à deux couches peut
copier des chaînes de longueur exponentielle, un modèle à état fixe ne le peut pas.
L'article de Mamba-2 rend le lien formel : une récurrence sélective avec une
décroissance par tête est une forme d'attention masquée, la matrice de la section 2.

**Le suivi d'état** (state tracking) est l'autre versant : suivre un compte, ou une
suite d'échanges, au fil du texte ; la parité en est le cas le plus simple. Une
récurrence semble faite pour cela, et pourtant Merrill et al. ([The Illusion of
State](https://arxiv.org/abs/2404.08819), 2024) montrent que les SSM comme Mamba, tout
comme les transformers, ne peuvent pas composer des permutations, et Grazzi et al.
([Negative
Eigenvalues](https://arxiv.org/abs/2411.12537), 2024) qu'une récurrence linéaire dont
les décroissances sont toutes dans (0, 1), comme les nôtres, ne peut pas résoudre la
parité ; autoriser des valeurs négatives règle le problème.

**Depuis 2024 : la règle delta.** L'état de Mamba-2 fait décroître en même temps tout
ce qu'il contient. Gated DeltaNet (Yang, Kautz et Hatamizadeh,
[arXiv 2412.06464](https://arxiv.org/abs/2412.06464), 2024) traite l'état comme une
mémoire qui va des clés aux valeurs et y ajoute une modification ciblée : avant
d'écrire la valeur v sous la clé k, il soustrait ce que l'état renvoie déjà pour k.
RWKV-7 "Goose" (Peng et al., [arXiv 2503.14456](https://arxiv.org/abs/2503.14456),
2025) généralise la même règle avec des portes par canal et des taux d'écriture
appris ; ses auteurs montrent qu'il peut suivre un état et reconnaître tous les
langages réguliers, ce dont on pense qu'un transformer de profondeur fixe est
incapable. Mamba-3 (Lahoti et al., [arXiv 2603.15569](https://arxiv.org/abs/2603.15569),
2026) s'en tient aux décroissances mais donne à l'état des valeurs complexes, pour le
suivi d'état, et rapporte la perplexité de Mamba-2 avec un état deux fois plus petit.

**Les hybrides en production.** En 2025, l'hybride est devenu une architecture de
production. Nemotron-H ([arXiv 2504.03624](https://arxiv.org/abs/2504.03624)) remplace
la plupart des couches d'attention par des couches Mamba et rapporte une inférence
jusqu'à 3× plus rapide que celle de transformers de taille comparable. Falcon-H1
([arXiv 2507.22448](https://arxiv.org/abs/2507.22448)) fait tourner côte à côte une
attention et un SSM dans chaque couche. Kimi Linear
([arXiv 2510.26692](https://arxiv.org/abs/2510.26692)) mélange Kimi Delta Attention,
une règle delta à porte, avec de l'attention, et rapporte jusqu'à 75% de cache KV en
moins et jusqu'à 6× la vitesse de décodage avec un contexte de 1 million de tokens. LFM2
([arXiv 2511.23404](https://arxiv.org/abs/2511.23404)) associe de courtes convolutions
à porte à quelques couches d'attention, pour les téléphones et les ordinateurs
portables, et rapporte un préremplissage et un décodage jusqu'à 2× plus rapides sur
CPU que ceux de modèles de taille comparable.

## 5 · Fenêtres glissantes : une attention au cache plafonné

Ce module demande que faire d'une mémoire qui grandit avec le contexte. Tout garder
est la réponse du GPT ; un état de taille fixe, dans les sections 1 à 4, en est une
deuxième ; un cache plafonné en est une troisième.

Les sections 1 à 4 remplaçaient l'attention. Cette section la garde et limite la
distance à laquelle elle regarde en arrière. L'attention causale complète calcule un score entre chaque token
et tous les précédents : une séquence de T tokens coûte environ T²/2 scores par couche
et par tête, et le cache KV grandit d'une clé et d'une valeur par token dans chaque
couche. Une **fenêtre glissante** de w ne laisse chaque token lire que lui-même et les
w − 1 tokens qui le précèdent. Les scores coûtent alors environ T·w, et le cache cesse
de grandir à w tokens par couche : Mistral 7B le garde dans un tampon circulaire
(rolling buffer), à la case i mod w.

**Ce qu'un empilement peut encore atteindre.** Une couche à fenêtre voit w − 1 tokens
en arrière. La couche suivante lit des sorties qui ont déjà vu chacune w − 1 tokens en
arrière : un empilement de L couches à fenêtre a donc une portée de L·(w − 1). La
fiche de Mistral 7B donne 32 couches avec une fenêtre de 4 096, soit une portée
d'environ 131K tokens. La portée est une borne supérieure : un token lointain doit
être transmis, couche après couche, par les tokens intermédiaires, et à chaque saut il
partage le vecteur du token intermédiaire avec tout ce que celui-ci transporte déjà.

**Couches locales et globales.** La plupart des modèles récents mélangent des couches à
fenêtre (« locales ») et quelques couches complètes (« globales »). Les couches
complètes gardent une recherche exacte à toute distance ; les locales contiennent le
coût. D'après les fiches de l'explorateur d'architectures :

| Modèle | Local : global | Fenêtre | Source |
|---|---|---|---|
| [Mistral 7B](../../explorables/05b-architecture-explorer.html#m=mistral-7b) | toutes locales (32) | 4,096 | [article](https://arxiv.org/abs/2310.06825), tableau 1 |
| [Gemma 2 9B](../../explorables/05b-architecture-explorer.html#m=gemma-2-9b) | 1 : 1 (21 + 21) | 4,096 | config |
| [Gemma 3 27B](../../explorables/05b-architecture-explorer.html#m=gemma-3-27b) | 5 : 1 (52 + 10) | 1,024 | [article](https://arxiv.org/abs/2503.19786), §1–2 |
| [gpt-oss-120b](../../explorables/05b-architecture-explorer.html#m=gpt-oss-120b) | 1 : 1 (18 + 18) | 128 | [model card](https://arxiv.org/abs/2508.10925), §2.2 |
| [Inkling 2 Small](../../explorables/05b-architecture-explorer.html#m=inkling-2-small) | 5 : 1 (40 + 8) | 1,024 | [config](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json) |
| [Llama 4 Maverick](../../explorables/05b-architecture-explorer.html#m=llama-4-maverick) | 3 : 1 (36 + 12) | morceaux de 8,192 | [config](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/blob/main/config.json) |

Les couches locales de Llama 4 lisent **par morceaux** (chunked), pas par fenêtre
glissante : la séquence est coupée en blocs fixes de 8 192 et un token ne lit que son
propre bloc ; le premier token d'un bloc ne voit donc rien avant lui, et le dernier
voit 8 191 tokens. Ses 12 couches globales abandonnent aussi les positions rotatives
(NoPE).

Le rapport de Gemma 3 (section 5.2) donne la raison de son mélange. Dans ses ablations,
passer du 1 : 1 de Gemma 2 à 5 : 1 a eu un "minimal impact on perplexity" (un effet
minime sur la perplexité). Dans sa comparaison de mémoire, un modèle qui n'a que des
couches globales dépense 60% de mémoire en plus pour son cache KV ; avec le mélange
qu'il étiquette "1:3" et des fenêtres de 1 024, cela tombe sous 15%. L'exercice (d)
compte le cache à partir des fiches : à 131 072 tokens, Gemma 3 garde 16.8% de ce que
garderait un empilement entièrement global, et Inkling 2 Small 17.3%.

**L'expérience.** `src/window.py` construit le GPT du module 04 avec
`models.make_gpt`, comme la section 3, et remplace le masque causal de chaque bloc par
sa fenêtre. Rien d'autre ne change : chaque bras a 619 776 paramètres, et chaque bras
garde les positions absolues apprises du module 04, un vecteur pour chacune des 128
places. La fenêtre masque des clés ; elle ne change pas la façon dont un token sait où
il est. Six bras, chacun entraîné avec la recette de ce module pendant 1 000 pas (la
durée des sections 1 et 2), deux graines :

| Bras | Fenêtres, couches 1–3 | Portée de l'empilement |
|---|---|---|
| full | tout, tout, tout | tout le contexte |
| w64 | 64, 64, 64 | 189 |
| w32 | 32, 32, 32 | 93 |
| w16 | 16, 16, 16 | 45 |
| w8 | 8, 8, 8 | 21 |
| mix8 | 8, 8, tout | tout le contexte |

Trois mesures. La perte de validation, sur les mêmes 100 lots que les sections 1 à 3.
La perte à chacune des 128 positions d'une fenêtre de texte : un caractère à la
position t dispose de t caractères précédents, donc la courbe montre combien de
contexte chaque bras utilise. Et une **tâche de copie**, entraînée de zéro pour chaque
bras : 48 lettres au hasard, une barre, puis les mêmes 48 lettres. Chaque lettre de la
seconde moitié est celle qui se trouve 48 positions en arrière : un modèle doit donc
atteindre 48 tokens ; seule la seconde moitié est notée, et le hasard donne
ln 26 = 3.26 nats.

`src/window_cost.py` mesure ensuite ce que la fenêtre économise, sur des copies non
entraînées à 4 096 positions : le cache KV et le temps par token pendant la génération
de 4 096 tokens sur le CPU, avec une fenêtre de 64 gardée dans un tampon circulaire, dans les trois couches (w64) ou dans les deux premières (mix64) ;
et un pas d'entraînement sur des séquences de 512 à 4 096 tokens sur le GPU Apple, avec
la fenêtre calculée de deux façons. Sous forme de masque sur la matrice de scores T × T
complète, comme dans l'entraînement de `window.py`, elle coûte autant que l'attention complète. La
forme **en bandes** (banded) coupe la séquence en blocs de w et ne laisse chaque bloc
lire que lui-même et le bloc précédent : 2w clés par requête au lieu de T. Elle donne
la même sortie que le masque (un test le vérifie).

**Devine d'abord.** Avant de lire la prévision ci-dessous : après 1 000 pas, laquelle
finit avec la perte de validation la plus basse, l'attention complète ou une fenêtre
de 8 ?

**Prévision**, écrite avant l'exécution :

1. Perte de validation : full, w64 et w32 à moins de 0.02 les uns des autres ; w16 moins bon de 0.02–0.05 ; w8 moins bon de 0.05–0.15 ; mix8 à moins de 0.02 de full.
2. Perte par position : full continue de baisser jusqu'à la position 127 ; les bras à fenêtre s'aplatissent au-delà de leur portée.
3. Copie à 48 en arrière : full, w64 et mix8 sous 0.1 nat. w8 et w16, dont les empilements portent à 21 et 45, au niveau du hasard. w32, qui n'atteint 93 qu'en faisant passer chaque lettre par un token intermédiaire, échoue : au-dessus de 2 nats après 1 000 pas.
4. Coût : le cache à fenêtre s'arrête à 2 × 3 × 128 × 64 flottants ; celui de mix64 grandit au tiers du rythme de full. Le temps par token généré reste constant avec la fenêtre et monte avec l'attention complète. À 4 096 tokens, la fenêtre masquée coûte à un pas d'entraînement ce que coûte l'attention complète, et la forme en bandes est au moins 5 fois plus rapide et plus petite.

![Perte de validation des six bras, perte par position, et tâche de copie](figures/window.png)

| Bras | Graine 0 | Graine 1 | Moyenne | Perte de copie | Copie juste |
|---|---|---|---|---|---|
| full | 1.847 | 1.861 | 1.854 | 0.001 | 100% |
| w64 | 1.821 | 1.847 | 1.834 | 0.000 | 100% |
| w32 | 1.817 | 1.841 | 1.829 | 0.047 | 99.2% |
| w16 | 1.789 | 1.755 | 1.772 | 3.258 | 3.8% |
| w8 | 1.672 | 1.677 | 1.675 | 3.258 | 3.8% |
| mix8 | 1.674 | 1.670 | 1.672 | 0.001 | 100% |

Perte de validation en nats sur tiny-shakespeare après 1 000 pas ; perte de copie en
nats sur la seconde moitié, et part de ses lettres que le modèle donne juste. Chaque
bras a pris 30–32 ms par pas : le masque coûte la même chose quel que soit w. Deux
graines de plus pour full, w8 et mix8, ajoutées à la relecture
(`window.py --checks`, `results/window_checks.json`), ont donné 1.857 et 1.835 pour
full, 1.676 et 1.672 pour w8, 1.691 et 1.677 pour mix8 : sur quatre graines, w8 est
de 0.16 à 0.18 en dessous de full.

Plus la fenêtre est petite, plus la perte est basse après 1 000 pas : w8 finit 0.18 nat
en dessous de full. La perte par position de chaque bras s'aplatit dès la position 30 environ,
celle de l'attention complète aussi : dans cette exécution, aucun bras n'utilise donc
le contexte bien au-delà de 30 caractères. Dans la tâche de copie, w8 et w16 ne
quittent jamais le niveau du hasard (3.8%, c'est 1 sur 26), comme leur portée
l'impose ; w32 l'apprend grâce au saut supplémentaire, plus lentement que les autres
(figure, à droite).

**Une longueur d'avance au départ, pas une avance durable.** Comme le résultat allait
contre la prévision, nous avons ajouté une vérification après l'exécution principale
(`window.py --long`) : full contre w8 pendant 4 000 pas, graine 0, avec la même recette
étirée sur cette durée. La relecture l'a répétée aux graines 0, 1 et 2 et a aussi gardé
la perte d'entraînement (`window.py --checks`) :

![Full contre w8 sur 4 000 pas, trois graines : pertes de validation et d'entraînement, et écart entre les deux bras](figures/window_long.png)

| 4,000 pas | Validation, graines 0 / 1 / 2 | Entraînement, à la fin | Positions 32–63 | 96–127 |
|---|---|---|---|---|
| full | 1.544 / 1.539 / 1.531 | 1.27–1.30 | 1.50–1.52 | 1.52 |
| w8 | 1.567 / 1.571 / 1.561 | 1.17 | 1.54–1.55 | 1.55–1.56 |

À chaque graine, w8 mène en validation de 0.22–0.24 nat au pas 400 et de 0.11–0.12 au
pas 1 000 ; les courbes se croisent entre les pas 2 800 et 3 400, et à 4 000
l'attention complète est plus basse de 0.023–0.032. (La première exécution de `--long`
a donné 1.538 et 1.567 à la graine 0 ; d'une exécution à l'autre, le GPU Apple s'écarte
de 0.006 au plus.)

La perte d'entraînement raconte une autre histoire que la perte de validation. Celle de
w8 reste plus basse jusqu'au bout, d'environ 0.1 nat ; sa perte de validation touche
son minimum entre les pas 2 400 et 3 200, puis remonte, alors que celle de l'attention
complète continue de baisser. Tiny-shakespeare a environ 1 million de caractères de
texte d'entraînement, et 4 000 pas de 64 × 128 le lisent plus de 30 fois. L'attention
complète finit donc devant parce que w8 entre plus tôt en surapprentissage, pas parce
qu'elle a appris à utiliser plus de contexte : sa perte par position reste plate au-delà
de la position 30 environ.

Notre lecture, non testée ici : avec des positions absolues apprises, l'attention
complète part sans aucune notion de « proche », et doit apprendre, à partir des données, que les
quelques derniers caractères portent l'essentiel du signal. Une fenêtre l'intègre
d'emblée. Des positions qui encodent la distance (rotatives, ALiBi) donnent à
l'attention complète une partie de ce biais dès le départ : la longueur d'avance y
est donc peut-être plus petite.

![Cache KV et temps par token généré avec une fenêtre de 64, et un pas d'entraînement selon la longueur de la séquence](figures/window_cost.png)

| Génération, CPU | 256 tokens | 1,024 tokens | 4,096 tokens |
|---|---|---|---|
| full : flottants gardés | 196,608 | 786,432 | 3,145,728 |
| w64 : flottants gardés | 49,152 | 49,152 | 49,152 |
| mix64 : flottants gardés | 98,304 | 294,912 | 1,081,344 |
| full : tokens par s | 4,717 | 3,077 | 1,761 |
| w64 : tokens par s | 5,319 | 5,319 | 4,975 |
| mix64 : tokens par s | 5,128 | 3,774 | 3,279 |

| Un pas d'entraînement, MPS | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|
| full : ms | 7.5 | 12.6 | 41.8 | 162.2 |
| fenêtre de 64, en masque : ms | 4.1 | 12.8 | 42.9 | 162.6 |
| fenêtre de 64, en bandes : ms | 3.4 | 5.3 | 9.5 | 18.2 |
| full : Mo alloués par la passe avant | 26.6 | 80.0 | 267.0 | 962.3 |
| en bandes : Mo alloués par la passe avant | 18.2 | 36.4 | 72.8 | 145.5 |

La mémoire est ce que l'allocateur du GPU a gagné entre le début et la fin de la passe
avant : les activations que la passe arrière va lire. La fenêtre masquée alloue
exactement autant que l'attention complète. Les temps sont la médiane de cinq passes,
mesurées pendant que d'autres programmes partageaient le Mac. Les 7.5 ms de l'attention complète
à 512 ne reflètent pas le travail (la fenêtre masquée, le même travail, a pris 4.1) :
l'attention complète est mesurée en premier, et une nouvelle exécution à la relecture a
encore donné 9.4 contre 4.0 ; c'est donc probablement un coût de mise en route que la
première passe chronométrée n'absorbe pas. Cette nouvelle exécution a retrouvé tous les
autres temps à 3% près et tous les comptes d'octets à l'identique ; les comptes
d'octets et de flottants sont exacts.

**Bilan des prévisions.**

1. **Manquée.** À 1 000 pas, l'ordre est l'inverse de la prévision : plus la fenêtre est petite, plus la perte est basse, et mix8 fait jeu égal avec w8, pas avec full ; full, w8 et mix8 gardent cet ordre sur quatre graines. À 4 000 pas, l'attention complète est plus basse de 0.023–0.032 en validation sur trois graines, mais w8 reste plus bas en perte d'entraînement : cette avance tardive vient donc de ce que w8 entre plus tôt en surapprentissage sur ce petit corpus.
2. **Manquée pour l'attention complète.** Sa perte par position s'aplatit dès la position 30 environ, comme les autres ; elle ne continue pas de baisser, ni à 1 000 pas ni à 4 000.
3. **Tenue, sauf pour w32.** full, w64 et mix8 copient parfaitement ; w8 et w16 restent au niveau du hasard. w32 apprend à copier en deux sauts, à 99.2%. Sa portée le confirme : une fenêtre de 32 voit 31 tokens en arrière, deux en voient 62. Dans la nouvelle exécution de la relecture (99.4%), couper l'attention de la couche 1 ou de la couche 2 le fait tomber à 4.7% et 3.3%, le niveau du hasard ; couper la couche 3 laisse 59%. (L'attention complète utilise aussi ses deux premières couches pour la copie : l'ablation seule ne prouve donc pas le saut ; la portée, si.)
4. **Tenue.** Le cache de w64 s'arrête à 49 152 flottants ; celui de mix64 finit à 34% de celui de full ; la génération ralentit de 4 717 à 1 761 tokens par seconde avec l'attention complète et reste proche de 5 000 avec la fenêtre. À 4 096 tokens, le masque coûte ce que coûte l'attention complète, et la forme en bandes est 8.9 fois plus rapide et alloue 6.6 fois moins.

**Ce que cela dit, et ne dit pas.** Sur du Shakespeare au niveau du caractère,
l'essentiel de ce qu'un modèle à 3 couches apprend en quelques milliers de pas se
trouve dans les quelques dernières dizaines de caractères. Une petite fenêtre y donne
une longueur d'avance ; sur un corpus aussi petit, une exécution plus longue finit avec
l'attention complète devant sur le texte mis de côté, de 0.023–0.032 nat, tandis que la
fenêtre colle toujours mieux au texte d'entraînement. Du vrai texte, à une vraie
échelle, a des dépendances longues de milliers de tokens ; c'est pourquoi tous les
modèles récents du tableau sauf Mistral 7B gardent quelques couches globales, comme
mix8 ; la tâche de copie montre ce qu'apporte cette unique couche globale. Un modèle de
caractères à 3 couches n'est pas Gemma 3. Nos exécutions vont dans le même sens que le
choix des labos, des couches locales mêlées à quelques globales, mais elles ne
confirment ni ne réfutent leurs proportions ou leurs fenêtres.

## Mise en place

```bash
cd modules/18-beyond-attention/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| Corpus et GPT entraîné du module 04 | 1.1 Mo de texte, 2.5 Mo de poids | versionnés : `../04-attention-transformer/corpus/` et `artifacts/` |
| GPT-2 small (`gpt2`) | 548 Mo | cache Hugging Face ; le module 12 l'a déjà récupéré |
| Mamba-130M (`state-spaces/mamba-130m-hf`, révision `1e76775f`) | 517 Mo de poids, 2.1 Mo de tokeniseur | cache Hugging Face, à la première exécution de `hf_compare.py` |

La model card de `mamba-130m-hf` ne nomme aucune licence. Le checkpoint d'origine,
[`state-spaces/mamba-130m`](https://huggingface.co/state-spaces/mamba-130m),
et le [code de Mamba](https://github.com/state-spaces/mamba) sont sous Apache-2.0.

La construction du garde-fou de mémoire et la vérification de MPS face au CPU sont dans
les [notes de labo](#notes-de-labo).

Chaque script consigne son temps et son pic de mémoire
(RSS du processus d'après `getrusage`, et `torch.mps.driver_allocated_memory()`) dans
son fichier de résultats :

| Script | Minutes | Pic RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/gru.py` | 1.13 | 0.51 Go | 1.16 Go |
| `src/ssm.py` | 4.08 | 0.52 Go | 1.14 Go |
| `src/compare.py` | 3.34 | 0.57 Go | 1.16 Go |
| `src/decode.py` | 0.31 | 0.63 Go | 1.09 Go |
| `src/hf_compare.py` | 0.13 | 1.13 Go | 1.10 Go |
| `src/window.py` | 8.95 | 0.45 Go | 1.06 Go |
| `src/window.py --long` | 4.34 | 0.49 Go | 1.06 Go |
| `src/window_cost.py` | 0.13 | 0.73 Go | 1.07 Go |
| `src/window.py --checks` (relecture) | 18.03 | 0.48 Go | 1.07 Go |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1, transformers 5.20.1, pendant que
d'autres tâches partageaient le Mac. Les temps portent ce bruit ; les comptes de
mémoire, non.

## Lancer

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec
`--figures`, redessine sa figure. Lance `gru.py` avant `ssm.py`, dont la figure lit les
résultats du GRU.

```bash
uv run python src/gru.py --figures
```

```bash
uv run python src/ssm.py --figures
```

```bash
uv run python src/compare.py --budget 60 --figures
```

```bash
uv run python src/decode.py --figures
```

```bash
uv run python src/hf_compare.py --figures
```

```bash
uv run python src/window.py --figures
```

```bash
uv run python src/window.py --long --figures
```

```bash
uv run python src/window_cost.py --figures
```

```bash
uv run python src/window.py --checks
```

`window.py` prend environ 9 minutes, `--long` environ 4 de plus et `--checks` (les
graines, les paires à 4 000 pas et l'ablation de la copie de la relecture) environ 18,
sur le GPU Apple ; prends d'abord le verrou partagé du GPU si d'autres tâches utilisent
le Mac.

Essaie `--budget 30` ou `--budget 120` avec `compare.py` : l'ordre des trois peut
changer avec le budget. Chaque modèle s'entraîne pendant tout le budget : le script
prend donc un peu plus de trois budgets.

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
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de
prédire avant de lancer. Les quatre tournent sur le CPU en une seconde ou deux.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_gru_cell.py`** : un pas de GRU à la main, à partir des poids
  regroupés de `nn.GRU` ; le test le compare à `nn.GRU` et au GRU de la section 1.
- **(b) `exercise_b_scan.py`** : la récurrence sélective en boucle sur t ; le test la
  compare à la forme matricielle de `src/models.py`.
- **(c) `exercise_c_lti_kernel.py`** : le noyau d'une récurrence diagonale fixe et sa
  convolution causale ; le test compare les deux à la récurrence. Donne ensuite aux
  décroissances une nouvelle valeur à chaque pas : le noyau fixe tombe à côté, et même
  le meilleur noyau commun aux deux séquences, ajusté par moindres carrés, s'écarte
  bien plus que l'erreur d'arrondi du cas fixe. (Une séquence seule a toujours un noyau
  qui lui convient exactement ; c'est le partage d'un même noyau entre plusieurs
  entrées qui échoue.)
- **(d) `exercise_d_window.py`** : le masque à fenêtre glissante, la portée d'un empilement de fenêtres, et la part du cache KV que Gemma 3 27B et Inkling 2 Small gardent à 131 072 tokens, comptée à partir de leurs fiches. Le test les compare à `src/window.py` et aux fiches.

## Tests

```bash
uv run pytest
```

Trente-cinq tests, moins de 10 secondes, aucun téléchargement. Ils comparent nos
solutions au code du module, les résultats versionnés au budget du portable et
l'explorable aux résultats ; ils contrôlent les nombres de paramètres et les tailles
d'état ; ils vérifient que la boucle token par token de chaque modèle donne la même
chose que sa forme parallèle, et qu'aucune forme parallèle ne voit un token futur. Pour
la section 5, ils vérifient qu'aucun bras ne voit un token futur, qu'une fenêtre de w porte à w − 1 tokens en
arrière et pas plus loin, qu'un empilement masque exactement les tokens au-delà de sa
portée, et que la forme en bandes et le cache circulaire donnent la même chose que le
masque ; ils contrôlent aussi les résultats versionnés des fenêtres.

## Bilan : tu sais maintenant…

- écrire un pas de GRU et dire ce que fait un z proche de 1 ;
- montrer qu'une récurrence linéaire fixe est une convolution, et dire pourquoi une récurrence sélective n'en est pas une ;
- entraîner une récurrence en parallèle et générer avec elle en boucle ;
- compter le cache KV d'un GPT et l'état d'un modèle récurrent, pour n'importe quel contexte ;
- dire ce que mesure un temps écoulé égal, et ce qu'il favorise ;
- faire tourner Mamba sans ses kernels, et dire quels chiffres tiennent encore ;
- dire ce qu'une fenêtre économise, ce qu'un empilement de fenêtres peut encore atteindre, et pourquoi les modèles gardent quelques couches globales.

## Suite

[Module 27](../27-memory-as-a-matrix/README.md). Les modèles récurrents d'ici
transportent un état de taille fixe ; le module 27 demande combien un tel état peut
retenir, et pourquoi le domaine est passé de la décroissance à la règle delta.

## Liens

- Cho et al., [Learning Phrase Representations using RNN Encoder-Decoder](https://arxiv.org/abs/1406.1078) (2014), le GRU
- Gu et al., [On the Parameterization and Initialization of Diagonal State Space Models](https://arxiv.org/abs/2206.11893) (2022), S4D
- Gu et Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (2023)
- Dao et Gu, [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (2024), Mamba-2
- Peng et al., [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048) (2023)
- Poli et al., [Hyena Hierarchy](https://arxiv.org/abs/2302.10866) (2023)
- De et al., [Griffin](https://arxiv.org/abs/2402.19427) (2024)
- Lieber et al., [Jamba](https://arxiv.org/abs/2403.19887) (2024)
- Jelassi et al., [Repeat After Me: Transformers are Better than State Space Models at Copying](https://arxiv.org/abs/2402.01032) (2024)
- Merrill et al., [The Illusion of State in State-Space Models](https://arxiv.org/abs/2404.08819) (2024)
- Grazzi et al., [Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues](https://arxiv.org/abs/2411.12537) (2024)
- Yang, Kautz et Hatamizadeh, [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024)
- Peng et al., [RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456) (2025)
- Lahoti et al., [Mamba-3](https://arxiv.org/abs/2603.15569) (2026)
- NVIDIA, [Nemotron-H](https://arxiv.org/abs/2504.03624) (2025) · Zuo et al., [Falcon-H1](https://arxiv.org/abs/2507.22448) (2025) · Kimi Team, [Kimi Linear](https://arxiv.org/abs/2510.26692) (2025) · Amini et al., [LFM2](https://arxiv.org/abs/2511.23404) (2025)
- Beltagy, Peters et Cohan, [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150) (2020)
- Jiang et al., [Mistral 7B](https://arxiv.org/abs/2310.06825) (2023), fenêtre glissante et cache circulaire
- Gemma Team, [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) (2025), section 5.2 sur la proportion local:global
- [Explorateur d'architectures de LLM](../../explorables/05b-architecture-explorer.html#m=gemma-3-27b) : les couches locales et globales de chaque modèle, dessinées d'après sa config
- [`state-spaces/mamba-130m-hf`](https://huggingface.co/state-spaces/mamba-130m-hf) · [documentation de Mamba dans transformers](https://huggingface.co/docs/transformers/model_doc/mamba)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce
fichier règle `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` :
le GPU Apple peut donc prendre au plus la moitié de la mémoire de travail que Metal
recommande, soit 5.92 Go sur ce Mac de 16 Go, et une exécution qui dépasse cette limite
s'arrête sur une erreur au lieu de pousser le Mac dans le swap.

### MPS face au CPU

Une passe avant sur "The old castle on the hill was a place
where", sur MPS puis sur le CPU. GPT-2 : différence absolue maximale des logits de
3.4 × 10⁻⁴ (les logits vont de −138.9 à −31.9). Mamba-130M : 3.7 × 10⁻⁴ (de −82.4 à
56.3). Les deux donnent le même token top-1 à chaque position. Dans
`results/hf_compare.json`, `mps_vs_cpu`.
