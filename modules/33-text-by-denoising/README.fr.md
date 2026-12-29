<!-- i18n: source=README.md sha256=dd0da9c1b01f -->
# Module 33 : Du texte par débruitage

Le module 09 dessinait des images en retirant du bruit pas à pas. Le module 04
écrivait du texte un caractère à la fois, de gauche à droite. Ce module pose une
seule question :

> **Un modèle peut-il écrire du texte en démasquant plutôt que de gauche à
> droite, et quand est-ce mieux ?**

Il prend le petit modèle de caractères du module 04, lui retire son masque causal
et l'entraîne comme modèle de diffusion masquée : on cache une part aléatoire des
caractères derrière un token [MASK], et le modèle apprend à les deviner. Un jumeau
autorégressif, le même réseau entraîné à la façon du module 04, sert d'étalon d'un
bout à l'autre. Six sections, chacune avec une figure et ses chiffres à côté :

1. **Du bruit à une spirale** : le flow matching (appariement de flots) face à DDPM sur la spirale 2D du module 09, le pont entre les images et le texte.
2. **Un modèle de diffusion masquée** : la perte, les vraisemblances sur les données mises de côté, quatre façons de noter un même modèle, et un trou à combler.
3. **Écrire par étapes** : une ligne de 128 caractères en 1 à 128 pas, en révélant au hasard ou le plus sûr d'abord.
4. **Diffusion par blocs avec un cache KV** : de gauche à droite d'un bloc à l'autre, débruitage à l'intérieur de chacun. Un cache KV garde les clés et les valeurs des positions terminées, pour que les pas suivants n'aient pas à les recalculer (module 07).
5. **Le test de répétition des données** : les deux objectifs sur 100 000 caractères, vus jusqu'à 800 fois.
6. **À la manière des bibliothèques** : le paquet `flow_matching` de Meta et l'échantillonneur de LLaDA face à notre code.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré. Ce que nous attendions, écrit avant les
exécutions, est dans [`results/expectations.json`](results/expectations.json) ; les
[notes de labo](#notes-de-labo) en font le bilan. Les leçons de la deuxième partie
procèdent ainsi quand elles le peuvent, et celle-ci le fait déjà : les prévisions
d'abord, le jumeau comme témoin, et les prévisions manquées conservées.

Ce module appartient au parcours 3, **Tour d'horizon**. Il s'appuie sur le
[module 04](../04-attention-transformer/README.md) (le char-GPT, son corpus et sa
recette) et sur le [module 09](../09-diffusion/README.md) (la diffusion, la
spirale, DDPM) ; lis-le après le module 09. Ensuite, le
[module 10](../10-agents/README.md) place un modèle de langage dans une boucle où
ses sorties sont des actions.

**🕹 Interactif :** [Du texte par débruitage](../../explorables/33-text-by-denoising.html) :
regarde une ligne enregistrée se démasquer pas à pas, fais varier le nombre de pas,
déroule une ligne de diffusion par blocs, et lis les courbes de répétition des
données.

**✅ Quiz :** [10 questions](../../quizzes/33.html) : teste-toi une fois les six sections lues.

## Objectifs

À la fin, tu sauras :

- dire quelle cible le flow matching apprend par régression, et pourquoi un seul pas d'échantillonnage tombe sur la moyenne ;
- transformer un transformer autorégressif en modèle de diffusion masquée, et écrire sa perte ;
- dire pourquoi la perte de diffusion est une borne, et noter un modèle exactement dans un ordre fixé ;
- échantillonner une ligne en autant de pas que tu veux, et dire ce que la règle de révélation lui fait ;
- construire le motif d'attention de la diffusion par blocs et son cache KV, et dire ce que chacun économise ;
- lire une courbe de répétition des données et dire quand la diffusion bat le gauche-à-droite, et quand elle ne le bat pas.

## Mise en place

Rien à télécharger depuis le Hub. Chaque script se limite lui-même pour tenir sur
un ordinateur portable : l'allocateur du GPU est plafonné à 3.55 Go, sous le budget
de 4 Go du module, et l'entraînement tourne dans des processus d'au plus
270 secondes, qui enregistrent leur état et continuent dans un nouveau processus.
Tu peux lire la leçon sans rien exécuter. La section [Lancer](#lancer) donne le
temps et la mémoire de chaque script ; les [notes de labo](#notes-de-labo)
expliquent comment ce garde-fou est construit.

## 1 · Du bruit à une spirale

Le module 09 entraînait un petit MLP à prédire le bruit contenu dans un point
bruité (DDPM). Le **flow matching** (Lipman et al., 2022) entraîne le même réseau
sur une cible plus simple. Tire un point de bruit x₀ et un point de données x₁,
place x_t = (1 − t)x₀ + t·x₁ sur le segment qui les relie, et entraîne le réseau
par régression sur la direction du segment :

```python
def fm_target(x0, x1, t):
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    return xt, x1 - x0          # the velocity the network learns at (xt, t)
```

L'échantillonnage part du bruit et suit la vitesse apprise par des pas d'Euler, de
t = 0 à 1. [`src/flow2d.py`](python/src/flow2d.py) reprend la spirale, le MLP et
l'embedding (plongement) temporel du module 09, avec un seul changement : DDPM
utilise ici la planification cosinus de l'exercice (b) du module 09, en temps
continu. Il entraîne les deux modèles pendant 4 000 pas d'Adam avec les mêmes
données, le même taux d'apprentissage et la même graine, et échantillonne chacun à
partir des mêmes 4 000 points de bruit. DDPM est échantillonné de deux façons :
l'échantillonneur stochastique (ancestral) du module 09 et celui, déterministe, de
DDIM (DDIM : le même réseau entraîné, échantillonné sans bruit neuf à chaque pas).
Le score est la distance de Wasserstein-1 par tranches (sliced) à 4 000 points de
la spirale mis de côté (la moyenne, sur 64 directions, de l'écart entre les
projections triées) ; deux tirages de la spirale sont à 0.013 l'un de l'autre, et
le bruit lui-même à 0.253.

![Échantillons à 1, 4 et 64 pas ; distance selon le nombre de pas ; six trajectoires d'échantillonnage](figures/flow.png)

| Pas | 1 | 2 | 4 | 8 | 16 | 64 | 200 |
|---|---|---|---|---|---|---|---|
| Flow matching, Euler | 0.790 | 0.434 | **0.127** | 0.072 | 0.062 | 0.060 | 0.061 |
| DDPM, ancestral | 2.107 | 0.598 | 0.362 | 0.170 | 0.098 | 0.072 | 0.065 |
| DDPM, DDIM | 2.107 | 0.651 | 0.580 | 0.428 | 0.272 | 0.173 | 0.158 |

**Un seul pas tombe sur la moyenne.** À t = 0, la vitesse qui minimise l'erreur
quadratique est E[x₁] − x₀ ; un unique pas d'Euler envoie donc tous les points sur
la moyenne des données : le nuage du flow matching en un pas a un étalement
(écart-type par axe, moyenné sur les deux axes) de 0.13, contre 1 pour les données.
La section 3 retrouve la même chose avec du texte. Le pas unique de DDPM est pire :
au niveau de bruit 1, la planification cosinus ne garde aucun signal, si bien que
son estimation des données divise par presque zéro et atterrit sur ±3, là où DDIM
l'écrête (les [notes de labo](#section-1-après-la-première-exécution) disent
pourquoi cet écrêtage est là).

**Moins de pas.** Le flow matching atteint 0.127 en 4 pas, là où l'échantillonneur
ancestral en demande entre 8 et 16 et où DDIM n'y arrive pas en 200. Deux
prévisions manquées : le flow matching plafonne à 0.060, sans atteindre les 0.04 à
0.05 que nous attendions ; et ses trajectoires ne sont pas droites (longueur du
trajet sur distance entre les extrémités : 1.81 à 64 pas, contre 1.41 pour DDIM).
Chaque paire d'entraînement est reliée par un segment, mais le réseau apprend la
moyenne sur toutes les paires qui passent par un point, et ce champ-là se courbe.

**Des points aux caractères.** Dans du texte, il n'y a pas de ligne droite entre
"the" et du bruit. La diffusion masquée remplace la ligne par un tirage à pile ou
face pour chaque caractère : au temps t, chaque caractère s'est changé en [MASK]
avec une probabilité t. Le flow matching discret (Gat et al., 2024) appelle cela un
chemin de mélange (mixture path), et la section 6 vérifie que la bibliothèque de
Meta calcule la même perte.

## 2 · Un modèle de diffusion masquée

[`src/model.py`](python/src/model.py) reprend le GPT du module 04 (3 couches,
4 têtes, largeur 128, contexte 128, dropout 0.1, embeddings partagés ;
619 904 paramètres avec la ligne [MASK]) et change trois choses : le masque causal
devient un interrupteur, le vocabulaire reçoit une ligne [MASK] que la tête ne
prédit jamais, et la passe avant accepte un motif d'attention, des positions et un
cache KV. Le code du modèle de LLaDA fait le même premier changement et rien de
plus (`is_causal=False`, avec le commentaire "MDM set causal to False").

[`src/diffusion.py`](python/src/diffusion.py) contient le processus et la perte,
telle que LLaDA l'écrit (son équation 3) :

```python
def mdm_loss(model, x0, t):
    xt, masked = mask_line(x0, t, model.cfg.mask_id)     # each character -> [MASK] with probability t
    ce = F.cross_entropy(model(xt).transpose(1, 2), x0, reduction="none")
    return ((ce * masked) / t[:, None]).sum(1).div(x0.size(1)).mean()
```

Le poids 1/t compte. Avec lui, l'espérance de la perte sur t est une borne
supérieure de la log-vraisemblance négative de la ligne (l'ELBO, pour « evidence
lower bound » : une borne inférieure de la log-vraisemblance, donc une borne
supérieure de son opposé), en nats par caractère, la même unité que la perte
autorégressive. MaskGIT, un modèle d'images qui complète des tokens d'image
masqués, a abandonné ce poids et perdu ce lien (LLaDA, Section 2.1). Comme c'est
une borne, chaque comparaison ci-dessous avec la perte exacte du jumeau
autorégressif est biaisée en défaveur de la diffusion.

[`src/train.py`](python/src/train.py) entraîne les deux avec la recette du
module 04 : 5 000 pas d'AdamW sur 64 fenêtres de 128 caractères, taux
d'apprentissage 3e-4 avec warmup et décroissance cosinus. Le jumeau `ar` reproduit
le module 04 : 1.748 nat par caractère sur 256 blocs mis de côté, contre 1.725 au
module 04 sur des fenêtres aléatoires. (Le premier caractère d'un bloc n'a pas de
contexte : le jumeau le note donc avec les fréquences des caractères du texte
d'entraînement ; tous les autres chiffres sont ses propres prédictions.) Une
troisième exécution, `mdm6x`, est le modèle de diffusion à 30 000 pas, six fois le
calcul ; nous l'avons ajoutée après avoir vu le résultat de `mdm`, en écrivant
d'abord sa prévision.

![Perte d'entraînement ; vraisemblance sur les données mises de côté, de sept façons ; un trou de 16 caractères à combler](figures/likelihood.png)

| Modèle | NLL par caractère, données mises de côté (nats) |
|---|---|
| ar, exacte | **1.748** |
| mdm, borne (ELBO ; une deuxième graine de masques : 2.558) | 2.562 |
| mdm, exacte de gauche à droite | 2.521 |
| mdm, exacte de droite à gauche | 2.493 |
| mdm, exacte dans un ordre aléatoire par bloc | 2.557 |
| mdm6x, borne | 2.060 |
| mdm6x, exacte de gauche à droite | 2.061 |
| unigramme (fréquences des caractères seules) | 3.358 |

**À calcul égal, la diffusion est loin derrière.** L'écart est de 0.81 nat par
caractère, plus que les 0.15 à 0.6 que nous attendions. Six fois plus
d'entraînement en comble 62% (2.060), et la courbe descendait encore. De grandes
études estiment qu'il faut à un modèle de diffusion 16 fois le calcul d'un modèle
autorégressif pour l'égaler, quand on le note par l'ELBO ; Wang et al. (2026)
ramènent ce facteur à 12.8 avec une notation exacte, et entre 3.0 et 7.8 avec la
diffusion par blocs et un encodeur-décodeur. Ce modèle jouet a eu besoin de plus de
6 fois.

**Noter un même modèle de quatre façons.** Un modèle de diffusion masquée qui
révèle un caractère à la fois dans un ordre fixé définit une vraie distribution de
probabilité ; on peut donc le noter exactement dans cet ordre (`ordered_nll`). Dans
un ordre aléatoire, le score exact est de 2.557, à un cheveu des 2.562 de la
borne : la borne est la moyenne de ce score sur les ordres. Un ordre fixé donné
peut donc tomber d'un côté ou de l'autre de la borne ; dans la section 5, le
gauche-à-droite tombe au-dessus. De gauche à droite, c'est un peu mieux (2.521), et
de droite à gauche encore mieux (2.493). Le modèle n'a pas de direction préférée,
et c'est ce que veut montrer le test d'inversion de LLaDA : il retrouve le vers
précédent d'un poème à peu près aussi bien que le suivant.

**Combler un trou.** Dans chaque bloc mis de côté, nous avons caché les caractères
56 à 71 et les avons remplis par décodage glouton (greedy). Les modèles de
diffusion voient les deux côtés ; le jumeau, qui ne sait que continuer un texte,
voit la gauche.

| Qui remplit les caractères 56-71 | Caractères justes | Caractère 71 (le dernier) |
|---|---|---|
| ar, côté gauche seul | **0.144** | 0.070 |
| mdm, les deux côtés | 0.117 | 0.281 |
| mdm6x, les deux côtés | **0.144** | 0.375 |
| mdm6x, côté gauche seul (56-127 cachés) | 0.107 | 0.062 |

Nous nous attendions à ce que le côté droit l'emporte de 10 points. C'est une égalité : un
modèle de 0.6 M de paramètres remplit le milieu d'un trou de 16 caractères avec des
mots passe-partout ("you you you"), d'un côté comme de l'autre. Le côté droit aide
bien là où il le peut, à la fin du trou : 0.375 contre 0.062 sans lui (panneau de
droite). Une vérification ajoutée après ces résultats : cacher un seul caractère
(position 63) et le deviner. mdm6x, qui voit les deux côtés, a 73.4% de bonnes
réponses ; le jumeau, qui voit la gauche, 53.9% ; `mdm` 42.2%.

## 3 · Écrire par étapes

[`sample_mdm`](python/src/diffusion.py) part de 128 tokens [MASK]. À chaque pas, il
devine tous les caractères cachés d'un coup et garde k de ces propositions ; le
reste demeure caché. k vaut 128 divisé par le nombre de pas. Lesquelles garder,
c'est la règle :

- **aléatoire** ("random") : k positions cachées au hasard. À un caractère par pas, cela échantillonne la distribution propre du modèle dans un ordre aléatoire.
- **confiance** ("confidence") : les k propositions auxquelles le modèle donne la plus haute probabilité. LLaDA appelle cela « low-confidence remasking », le remasquage des moins sûres (il recache celles dont il est le moins sûr) ; MaskGIT l'utilisait pour les images.

[`src/sample.py`](python/src/sample.py) écrit 64 lignes à température 1 pour chaque
réglage et les note de trois façons : le **score de mots** (part de mots entiers
présents dans le texte d'entraînement), la **NLL du juge** (la NLL par caractère que
le jumeau donne à la ligne) et les **4-grammes distincts** (la répétition).

![Score de mots, NLL du juge et 4-grammes distincts selon le nombre de pas, pour les deux règles et les deux modèles](figures/steps.png)

| mdm6x | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| aléatoire : score de mots | 0.13 | 0.25 | 0.29 | 0.34 | 0.39 | 0.41 | 0.44 | 0.42 |
| aléatoire : NLL du juge | 5.81 | 4.42 | 3.61 | 3.24 | 3.04 | 2.85 | 2.79 | 2.75 |
| confiance : score de mots | 0.13 | 0.28 | 0.53 | 0.69 | 0.76 | 0.82 | 0.89 | 0.95 |
| confiance : 4-grammes distincts | 0.97 | 0.74 | 0.50 | 0.35 | 0.28 | 0.21 | 0.15 | 0.10 |

Pour comparer, les échantillons du jumeau lui-même : score de mots 0.74, NLL du juge
1.59, 4-grammes distincts 0.59 ; le texte mis de côté : 0.94, 1.73, 0.56.

**Un pas : chaque caractère tout seul.** En un seul pas, chaque caractère est deviné
à partir d'une ligne entièrement [MASK], indépendamment des autres : la ligne n'est
donc que fréquences de caractères, rien de plus (score de mots 0.13, NLL du juge
5.8), tout comme le pas unique de la section 1 tombait sur la moyenne :

```
 \noe aedwe.ttEresSel u  b nn e\n eit r s  maa ce foe, whrreo lnlwlb\nahRaiko okddr ...
```

**Plus de pas, plus de cohérence.** À 8 pas aléatoires, environ 16 caractères par pas :

```
ounds kng in he hisgsighfrthe annind ceug\nhe all restought,\nAme, amow,\n\nAndinkshands; wherpend ...
```

et à 128, un à la fois :

```
 tit obody waides,\nAnd for'd seantled ses,\nWe graver takinkex to machonght, all f\nI ldake bof im ...
```

**La règle de confiance achète des mots au prix de la répétition.** À partir de
4 pas, elle bat la règle aléatoire de 0.24 à 0.52 en score de mots avant arrondi (`mdm` : de 0.13 à 0.43). Mais elle
choisit d'abord les propositions les plus sûres, et à cette taille les plus sûres
sont "the" et "you" : à 128 pas, ses lignes atteignent un score de mots de 0.95,
au-dessus de celui du jumeau, mais seuls 10% de leurs 4-grammes sont distincts (les
lignes du jumeau : 59%) :

```
are in the the you your your you you you you yould be of to me you is youre, if you you with ...
```

Les auteurs de LLaDA constatent le même compromis à 8 milliards de
paramètres : le remasquage des moins sûres bat le remasquage aléatoire sur tous les benchmarks (GSM8K, des problèmes de maths
de niveau école primaire : 70.0 contre 21.3, leur tableau 9), et ils suggèrent
qu'il agit comme l'échantillonnage à température abaissée (annealed sampling) des
modèles autorégressifs, en réduisant la diversité. Aucune des deux règles n'égale
les lignes du jumeau sur les trois mesures à la fois. Avec le modèle entraîné au
même calcul que le jumeau (`mdm`), les lignes en ordre aléatoire ne dépassent jamais
un score de mots de 0.19.

**Coût.** Chaque pas est une passe sur les 128 positions ; 128 pas coûtent donc
128 passes sur la ligne, contre, pour le jumeau et son cache KV, 127 passes d'une
seule nouvelle position chacune. La section 4 comble une partie de cet écart.

## 4 · Diffusion par blocs avec un cache KV

Une ligne de diffusion peut s'écrire par blocs : de gauche à droite d'un bloc à
l'autre, avec un débruitage à l'intérieur de chacun (Arriola et al., 2025). Un bloc
se voit lui-même et voit les blocs terminés avant lui. Des blocs de 1 redonnent un
modèle autorégressif ; un seul bloc de 128 est le modèle de la section 2. Deux
exécutions, `bd4` et `bd16`, entraînent le même réseau pour des blocs de 4 et de
16 caractères avec la même recette.

L'entraînement voit tous les blocs d'un coup : on lui donne la ligne bruitée et la
ligne propre côte à côte, 256 positions, sous un seul motif d'attention
([`block_mask`](python/src/diffusion.py), exercice c) :

```
noisy block b -> noisy block b, clean blocks before b
clean block b -> clean blocks up to b
clean         -> never the noisy half
```

Chaque bloc tire son propre taux de masquage. L'échantillonnage marche ensuite comme
un modèle autorégressif avec un cache : on débruite le bloc b pendant qu'il porte
son attention sur les clés et valeurs en cache des blocs 0 à b − 1, puis on repasse
une fois le bloc terminé pour enregistrer ses propres clés et valeurs. Les blocs
terminés ne changent plus jamais, donc leurs clés et valeurs restent valides ; dans
la diffusion masquée simple, rien n'est définitif avant la fin, donc rien ne peut
être mis en cache.

![Borne selon la longueur des blocs ; positions calculées par ligne ; temps écoulé et score de mots](figures/block.png)

| Modèle | Borne, données mises de côté (nats/caractère) |
|---|---|
| ar (blocs de 1, exacte) | 1.748 |
| bd4 | 2.148 |
| bd16 | 2.373 |
| mdm (un bloc de 128) | 2.562 |

Plus les blocs sont petits, plus la borne est serrée : le même ordre que dans
l'étude d'échelle de Wang et al. (avec un encodeur-décodeur, leur écart de calcul
tombe de 7.8 fois pour des blocs de 32 à 3.0 pour des blocs de 4).

| Un caractère par pas, 64 lignes, le plus sûr d'abord | Appels au réseau | Positions calculées | Secondes | Score de mots |
|---|---|---|---|---|
| ar, cache | 127 | 127 | 0.24 | 0.74 |
| ar, sans cache | 127 | 8,128 | 0.45 | 0.74 |
| bd4, cache | 160 | 640 | 0.25 | 0.52 |
| bd4, sans cache | 128 | 8,448 | 0.53 | 0.52 |
| bd16, cache | 136 | 2,176 | 0.33 | 0.56 |
| bd16, sans cache | 128 | 9,216 | 0.59 | 0.56 |
| mdm | 128 | 16,384 | 1.10 | 0.62 |

Avec et sans le cache, les modèles par blocs ont écrit les mêmes caractères à toutes
les positions, à partir des mêmes tirages aléatoires. Le cache divise le nombre de
positions calculées par 4 à 13 ; le temps écoulé baisse moins (bd16 : 0.33 s contre
1.10 s pour mdm, soit 3.3 fois moins), car ce réseau est assez petit pour que le nombre
d'appels, et non leur taille, fixe une bonne part du temps. Une prévision manquée :
les lignes de bd16 n'ont pas battu celles de mdm en score de mots (0.56 contre
0.62), même si elles se répètent moins (4-grammes distincts 0.28 contre 0.08, dans
[`results/block.json`](results/block.json)).

## 5 · Le test de répétition des données

Prabhudesai et al. (2025) et Ni et al. (2025) ont constaté que, quand les données
uniques sont rares et doivent être revues encore et encore, la diffusion masquée
dépasse l'entraînement autorégressif : les masques aléatoires font apprendre le même
texte dans de nombreux ordres, une augmentation de données intégrée, si bien que le
modèle surapprend plus tard. Prabhudesai et al. ont utilisé 25 à 100 millions de
tokens uniques et des modèles de 7 millions à 2.5 milliards de paramètres ; sur 100 millions de
tokens, la diffusion a atteint sa meilleure perte à 500 époques, le modèle
autorégressif à 50. Ici : le même réseau de 0.6 M, les deux objectifs, sur les
100 000 premiers caractères du jeu d'entraînement, trois graines chacun, notés à
chaque époque repère sur les 256 blocs mis de côté ; puis une fois sur le jeu
d'entraînement entier. Le taux d'apprentissage est de 1e-3, constant après le
warmup, si bien qu'une seule exécution donne tous les repères. Une troisième série,
autorégressive, utilise un dropout de 0.3, la réponse habituelle au surapprentissage.

![Score sur les données mises de côté selon les époques, sur 100 000 caractères et sur le jeu d'entraînement entier](figures/repeat.png)

| 100,000 caractères, moyenne de 3 graines | 1 | 4 | 16 | 32 | 64 | 128 | 200 |
|---|---|---|---|---|---|---|---|
| ar, dropout 0.1 (exacte) | 3.744 | 2.894 | 2.569 | 2.421 | **2.287** | 2.333 | 2.538 |
| ar, dropout 0.3 (exacte) | 3.754 | 2.920 | 2.600 | 2.544 | 2.434 | 2.361 | 2.346 |
| mdm (borne) | 3.773 | 3.380 | 3.362 | 3.333 | 3.025 | 2.648 | **2.498** |
| mdm (exacte de gauche à droite) | 3.774 | 3.390 | 3.376 | 3.357 | 3.047 | 2.679 | 2.556 |

**Ce qui s'est passé.** Le jumeau est au mieux à l'époque 64 (2.287), puis il
surapprend : à l'époque 200, sa perte sur son propre texte est de 0.93 et sa perte
sur les données mises de côté de 2.538. Le modèle de diffusion stagne près du niveau
unigramme (3.36) pendant 30 époques, puis descend, et il descend encore à 200. À
l'époque 200, sa borne (2.498) est sous les 2.538 du jumeau : un croisement à nombre
d'époques égal. Ce n'est pas une victoire. Le jumeau arrêté à sa meilleure époque
garde 0.21 nat d'avance, et le jumeau avec un dropout de 0.3 en a 0.15 à 200 époques
(2.346).

**Continuer plus loin.** Comme la courbe de diffusion descendait encore, nous avons
poursuivi la graine 0 jusqu'à 800 époques, en écrivant d'abord la prévision : 2.395
à 400 et 2.339 à 800, toujours en baisse, toujours 0.05 au-dessus du meilleur score
du jumeau. À cette taille, la réponse est donc « pas encore » : la diffusion continue
de progresser avec les répétitions longtemps après que le jumeau s'est arrêté, mais
en 800 époques elle n'atteint pas le meilleur score du jumeau. Les articles ont
constaté que le croisement arrive plus tôt pour les modèles plus grands ; un modèle
de 0.6 M qui a besoin de 30 époques pour quitter le niveau unigramme en est loin.

**Sur le jeu d'entraînement entier** (1 003 855 caractères, une graine, 64 époques),
aucun des deux ne surapprend et le jumeau mène à tous les repères : 1.544 contre
2.143 à l'époque 64.

## 6 · À la manière des bibliothèques

**`flow_matching` de Meta.** Le paquet qui accompagne le guide de 2024 de Lipman et
al. contient les deux sortes de flots que ce module construit à la main.
[`src/library.py`](python/src/library.py) compare chacune à la nôtre :

| Vérification | Résultat |
|---|---|
| `AffineProbPath` + `CondOTScheduler` contre `fm_target` (512 paires) | x_t et vitesse égaux, écart 0 |
| `ODESolver`, Euler, 16 pas, contre `sample_fm` | écart 0 |
| `MixtureDiscreteProbPath` (source entièrement [MASK], planification linéaire) + `MixturePathGeneralizedKL` contre notre perte, 128 lignes | 2.60456 pour les deux ; plus grand écart relatif 2.4 × 10⁻⁷ |
| la même, sans recopier les caractères non masqués | 5.52 |
| `MixtureDiscreteEulerSolver` pilotant `mdm`, 128 pas : score de mots | 0.140 (le nôtre, règle aléatoire : 0.152) |

Deux détails comptent. Le temps de la bibliothèque va dans l'autre sens (t = 1, ce
sont les données), donc son 1/(1 − t) est notre 1/t. Et sa perte a un terme
supplémentaire aux positions qui ne sont pas masquées ; il ne s'annule que si le
modèle recopie ces caractères avec une probabilité de 1 (le report, « carry-over »,
comme dans MDLM, le modèle de langage à diffusion masquée de Sahoo et al.). Notre
modèle ne prédit rien aux positions non masquées ; l'enveloppe les recopie donc, et
sans cela la perte de la bibliothèque donne 5.52 au lieu de 2.60.

**L'échantillonneur de LLaDA.** LLaDA publie son échantillonneur sous le nom
`generate()` dans [github.com/ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA), lu
au commit `9182493`. Le dépôt n'a pas de licence ; nous avons donc retapé la
fonction (`llada_generate`, sans ses options réservées au chat) plutôt que de la
copier. Avec les mêmes tirages aléatoires, elle écrit les mêmes caractères que notre
échantillonneur par confiance, à 16 et à 128 pas. Son option `block_length` fait
tourner le modèle de diffusion simple bloc par bloc, sans entraînement pour les blocs
(LLaDA appelle cela « semi-autoregressive remasking », le remasquage
semi-autorégressif). Sur `mdm`, blocs de 16, 128 pas : score de mots 0.48 et
4-grammes distincts 0.28, contre 0.60 et 0.08 pour un seul bloc (0.62 à la section 4, une autre exécution) ; le `bd16`, entraîné
pour cela, obtient 0.56 et 0.28.

LLaDA 8 B lui-même demande environ 16 Go en bfloat16, quatre fois le budget de ce
module ; aucun petit modèle de diffusion masquée ne se trouve dans le cache local, si
bien que cette section sur les bibliothèques tourne sur nos propres modèles.

## Les prévisions manquées

Chaque prévision a été écrite avant son exécution ; vingt et une tenues, dix
manquées. Le bulletin complet, et ce qui a changé après les exécutions, sont dans les
[notes de labo](#notes-de-labo).

Les prévisions manquées qui changent ce que le module enseigne, numérotées comme dans
le bulletin : E6 et E11 (à cette taille, un calcul égal laisse le modèle de diffusion
écrire des mots qui n'existent pas ; il faut six fois le calcul pour obtenir des
mots), E9 (voir des deux côtés n'aide qu'aux bords du trou), et E31 (le croisement
dû à la répétition des données tient à nombre d'époques égal, mais pas contre un
jumeau arrêté à son meilleur point).

## Lancer

```bash
cd modules/33-text-by-denoising/python
```

```bash
uv sync
```

Le corpus est le tiny-shakespeare du module 04 (1 115 394 caractères, 65 distincts),
copié dans [`corpus/`](corpus/). `uv sync` installe `flow_matching` 1.0.10 de Meta
depuis PyPI pour la section 6 (licence CC BY-NC ; il importe `tqdm` sans le déclarer,
le projet l'ajoute donc).

Chaque processus note son temps et son pic de mémoire dans [`results/guards.jsonl`](results/guards.jsonl) :

| Script | Processus | Le plus long | Total | Pic RSS | Pic pilote MPS |
|---|---|---|---|---|---|
| `src/flow2d.py` | 1 | 0.15 min | 0.15 min | 0.32 Go | 0 (CPU) |
| `src/train.py --main` : ar, mdm | 2 | 3.99 min | 7.0 min | 0.51 Go | 1.09 Go |
| `src/train.py --main` : bd4, bd16 | 7 | 4.53 min | 27.3 min | 0.50 Go | 2.07 Go |
| `src/train.py --main` : mdm6x | 7 | 4.53 min | 28.5 min | 0.50 Go | 1.09 Go |
| `src/train.py --repeat`, 100,000 caractères (9 exécutions) | 9 | 3.45 min | 27.0 min | 0.50 Go | 1.09 Go |
| `src/train.py --repeat`, jeu d'entraînement entier (2 exécutions) | 4 | 4.53 min | 17.1 min | 0.51 Go | 1.09 Go |
| `src/train.py --repeat`, 800 époques (1 exécution) | 3 | 4.53 min | 10.8 min | 0.50 Go | 1.09 Go |
| `src/evaluate.py` | 1 | 0.50 min | 0.50 min | 0.45 Go | 3.06 Go |
| `src/sample.py` | 1 | 0.29 min | 0.29 min | 0.55 Go | 1.06 Go |
| `src/block.py` | 1 | 0.30 min | 0.30 min | 0.73 Go | 1.14 Go |
| `src/library.py` | 1 | 0.58 min | 0.58 min | 0.64 Go | 0 (CPU) |

Mesuré sur un Apple M5 avec 16 Go, Python 3.12, torch 2.14.1, pendant que d'autres
tâches tournaient sur la machine. L'entraînement sur MPS n'est pas reproductible au
bit près ; les parties CPU le sont.

Chaque script affiche ses chiffres et écrit son JSON. L'ordre compte : les scripts de
mesure chargent les checkpoints que `train.py` écrit dans `artifacts/runs/` (7.5 Mo
chacun avec l'état de l'optimiseur ; absents de git), ou à défaut les copies 16 bits
versionnées dans `artifacts/models.pt` (6.3 Mo). Les longues exécutions se font en
plusieurs processus courts, l'un après l'autre.

```bash
uv run python src/flow2d.py                      # section 1, 10 seconds on the CPU
```

```bash
uv run python src/train.py --main                # ar, mdm, bd4, bd16, mdm6x: about 65 minutes on MPS
uv run python src/train.py --repeat              # 12 runs: about 55 minutes on MPS
uv run python src/train.py --export              # artifacts/models.pt
```

```bash
uv run python src/evaluate.py                    # section 2
uv run python src/sample.py                      # section 3
uv run python src/block.py                       # section 4
uv run python src/repeat.py                      # section 5, from results/runs/
uv run python src/library.py                     # section 6, on the CPU
```

Redessine toutes les figures à partir des JSON versionnés, sans charger de modèle, et
réécris le bloc de données de l'explorable :

```bash
uv run python src/figures.py
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de
prédire avant de lancer, et tourne en quelques secondes sur le CPU.
Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier
donne sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos
solutions.

- **(a) `exercise_a_masked_loss.py`** : écris le processus de masquage et la perte
  pondérée par 1/t ; prédis la perte d'un modèle non entraîné à trois taux de
  masquage. Le test compare les deux à `src/diffusion.py`.
- **(b) `exercise_b_unmask.py`** : écris un pas de démasquage, le plus sûr d'abord ou
  de gauche à droite, et le calendrier de révélation. Le test les compare à
  l'échantillonneur.
- **(c) `exercise_c_block_mask.py`** : écris le motif d'attention de la diffusion par
  blocs sur [noisy ; clean] (bruité ; propre) ; compte les paires autorisées pour des
  blocs de 1, 4, 16 et 128. Le test le compare à `src/diffusion.py`.

## Tests

```bash
uv run pytest
```

Trente-neuf tests, quelques secondes, aucun entraînement. Ils comparent les solutions
à `src/` ; ils vérifient que des blocs de 128 donnent la diffusion masquée simple et
des blocs de 1 un modèle causal ; que les caches KV ne changent aucun caractère ; que
chaque processus respecte le garde-fou du portable ; que les résultats versionnés
concordent entre eux ; les comparaisons avec les bibliothèques ; et l'accord de
l'explorable avec les résultats.

## Pour aller plus loin

- Entraîne `mdm6x` plus longtemps : la courbe de la section 2 descendait encore à
  30 000 pas. Où l'écart avec le jumeau se stabilise-t-il ?
- Échantillonne avec la règle de confiance à température 0.8 et 1.2, et regarde le
  score de mots et les 4-grammes évoluer en sens inverse.
- Note les modèles par blocs exactement dans leur propre ordre, bloc par bloc, comme
  le font Wang et al. (2026), et compare avec leur borne.
- Lance le test de répétition des données à une taille où les articles ont vu le
  croisement : le même code avec `n_layer=6, d_model=256` (environ 5 M de paramètres)
  tient dans le garde-fou en davantage de morceaux. Écris d'abord ce que tu attends.

## Bilan : tu sais maintenant…

- dire quelle cible le flow matching apprend par régression, et ce que donne un seul pas de n'importe lequel de ces échantillonneurs ;
- écrire la perte de la diffusion masquée, et dire pourquoi elle est une borne alors que celle du jumeau n'en est pas une ;
- noter un modèle de diffusion masquée exactement dans un ordre fixé ;
- dire ce que la règle de confiance apporte et ce qu'elle coûte ;
- dessiner le motif d'attention de la diffusion par blocs et dire pourquoi ses blocs terminés peuvent être mis en cache ;
- lire une courbe de répétition des données, et dire ce que « la diffusion bat l'autorégressif » voulait dire ici, et ce que cela ne voulait pas dire.

## Suite

Le [module 10](../10-agents/README.md) clôt le parcours 3 et la première partie. Ce
module et les deux précédents changeaient ce que le modèle lit ou écrit ; le module 10
change ce qu'il fait de sa sortie : il agit.

## Liens

- Nie et al., [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (2025) : LLaDA
- Arriola et al., [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573) (2025)
- Prabhudesai et al., [Diffusion Beats Autoregressive in Data-Constrained Settings](https://arxiv.org/abs/2507.15857) (2025)
- Ni et al., [Diffusion Language Models are Super Data Learners](https://arxiv.org/abs/2511.03276) (2025)
- Wang et al., [Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models](https://arxiv.org/abs/2610.17590) (2026)
- Lipman et al., [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) (2024) ; [flow_matching sur PyPI](https://pypi.org/project/flow-matching/)
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (2022)
- Gat et al., [Discrete Flow Matching](https://arxiv.org/abs/2407.15595) (2024)
- Sahoo et al., [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) (2024) : MDLM, report (carry-over)
- Shi et al., [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329) (2024)
- Austin et al., [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) (2021) : D3PM
- Chang et al., [MaskGIT: Masked Generative Image Transformer](https://arxiv.org/abs/2202.04200) (2022)
- Zheng et al., [Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling](https://arxiv.org/abs/2409.02908) (2024) : pourquoi l'échantillonneur tire en float64

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce fichier règle
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3` et
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2`, ce qui plafonne l'allocateur du GPU à 3.55 Go,
sous le budget de 4 Go du module, et fixe torch à 4 threads. L'entraînement tourne sur
le GPU (MPS) dans des processus d'au plus 270 secondes d'entraînement ; une exécution
s'enregistre et continue dans un nouveau processus.

### Section 1, après la première exécution

Deux corrections ont été faites après la première exécution, toutes deux dans DDIM :
l'estimation des données est écrêtée à ±3, et l'estimation du bruit est recalculée à
partir de l'estimation écrêtée. Sans elles, DDIM divergeait (des points à 10⁸).

### Écrit avant les exécutions

[`results/expectations.json`](results/expectations.json) donne la liste de ce que nous
attendions, écrite avant toute exécution dont les chiffres figurent ici, avec ce que
nous avions déjà vu à ce moment-là : un test rapide des échantillonneurs sur des
réseaux non entraînés, et un essai pilote de 200 pas sur trois objectifs (supprimé, non
présenté ici). Deux groupes ont été ajoutés plus tard, chacun avant sa propre exécution, et
le fichier le dit : E29 et E30, après le résultat de `mdm`, pour `mdm6x` ; E31, après
les exécutions de 200 époques, pour celle de 800 époques. Après les exécutions, nous
avons changé deux choses dans la section 1 (l'écrêtage de DDIM, et l'échantillonneur
ancestral ajouté à côté de DDIM), ajouté la vérification sur un seul caractère dans la
section 2, et corrigé une erreur de journalisation dans `train.py` : la moyenne de la
perte sur 50 pas ne passait pas d'un morceau à l'autre, si bien que les journaux
versionnés contiennent une moyenne écourtée par morceau, que `figures.py` écarte. Aucun
modèle et aucune mesure n'ont changé.

Vingt et une tenues, dix manquées. Les lignes E9 à E13 mesurent `mdm`, pas `mdm6x`.

| | Prévu | Mesuré | Verdict |
|---|---|---|---|
| E1 | un pas s'effondre vers le centre : étalement sous 0.3, W1 au-dessus de 0.3 (les deux échantillonneurs) | flow matching : 0.13, 0.79 ; DDIM : étalement 1.88, points sur l'écrêtage à ±3 | manquée (la moitié DDIM) |
| E2 | W1 du flow matching sous 0.05 à 16 pas, sous 0.04 à 64 | 0.062, 0.060 | manquée |
| E3 | à 4 pas, le flow matching bat DDIM | 0.127 contre 0.580 | tenue |
| E4 | trajectoires du flow matching plus droites que celles de DDIM, sous 1.2 | 1.81 contre 1.41 | manquée |
| E5 | le jumeau à moins de 0.08 des 1.725 du module 04 | 1.748 | tenue |
| E6 | borne de la diffusion 0.15 à 0.6 au-dessus du jumeau | 0.81 au-dessus | manquée |
| E7 | de gauche à droite sous la borne ; de droite à gauche à moins de 0.1 du gauche-à-droite | 2.521 < 2.562 ; 2.493 | tenue |
| E8 | ordre aléatoire à moins de 0.05 de la borne | 2.557 contre 2.562 | tenue |
| E9 | les deux côtés battent le jumeau de 10 points sur le trou ; la gauche seule à moins de 5 | 0.117 contre 0.144 ; 0.095 | manquée |
| E10 | un pas : score de mots sous 0.3, NLL du juge au-dessus de 3 | 0.13, 5.74 | tenue |
| E11 | le score de mots monte avec les pas ; aléatoire à 128 à moins de 0.1 des lignes du jumeau | mdm aléatoire plat, de 0.13 à 0.19 ; 0.16 contre 0.74 | manquée |
| E12 | de 4 à 16 pas, la confiance bat l'aléatoire de 0.1 | +0.13, +0.28, +0.28 | tenue |
| E13 | à 128 pas, la confiance se répète plus que l'aléatoire | 4-grammes distincts 0.08 contre 0.88 | tenue |
| E14 | la borne classe ar < bd4 < bd16 < mdm | 1.748 < 2.148 < 2.373 < 2.562 | tenue |
| E15 | avec et sans cache, accord à 99% des positions | 100% | tenue |
| E16 | bd16 avec cache au moins deux fois plus rapide que mdm | 0.33 s contre 1.10 s | tenue |
| E17 | score de mots de bd16 au moins égal à celui de mdm | 0.56 contre 0.62 | manquée |
| E18 | 100,000 caractères : le meilleur du jumeau avant l'époque 32, puis une hausse de 0.2 d'ici 200 | meilleur à 64 ; hausse 0.25 | manquée (la moitié sur l'époque) |
| E19 | la borne de la diffusion reste à moins de 0.03 de sa valeur la plus basse jusqu'à l'époque 64 (lu comme : jamais 0.03 au-dessus de son meilleur jusque-là) | elle n'est jamais montée | tenue |
| E20 | à l'époque 200, la borne de la diffusion sous le jumeau | 2.498 contre 2.538 | tenue |
| E21 | le meilleur du jumeau 0.05 sous le meilleur de la diffusion | 2.287 contre 2.498 | tenue |
| E22 | dropout 0.3 : meilleur score plus bas qu'avec dropout 0.1, hausse plus petite | 2.346 contre 2.287 ; pas de hausse | manquée (la première moitié) |
| E23 | jeu d'entraînement entier : pas de croisement d'ici l'époque 64 | jumeau devant à tous les repères | tenue |
| E24 | la perte de la bibliothèque égale la nôtre avec le report (carry-over), en diffère sans | 2.4 × 10⁻⁷ ; 5.52 contre 2.60 | tenue |
| E25 | échantillonneur de la bibliothèque à moins de 0.05 du nôtre à 128 pas | 0.140 contre 0.152 | tenue |
| E26 | l'échantillonneur de LLaDA retapé égale le nôtre | égal à 16 et 128 pas | tenue |
| E27 | mdm en semi-autorégressif à la LLaDA : 0.03 sous le bd16 entraîné | 0.48 contre 0.56 | tenue |
| E28 | chemin et solveur d'Euler de la bibliothèque égaux aux nôtres | écart 0 | tenue |
| E29 | borne de mdm6x d'au plus 2.15 | 2.060 | tenue |
| E30 | lignes de mdm6x en ordre aléatoire à 128 pas : score de mots d'au moins 0.4 | 0.42 | tenue |
| E31 | 800 époques sur 100,000 caractères : la diffusion sous le meilleur du jumeau | 2.339 contre 2.287 | manquée |
