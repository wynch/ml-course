<!-- i18n: source=README.md sha256=05e3d40c66ae -->
# Module 29 : Apprendre du neuf sans perdre l'ancien

Quand un petit modèle apprend une nouvelle tâche, qu'oublie-t-il, et un seul
nombre prédit-il combien ?

Le module 06 affinait un modèle de chat et ne regardait que la nouvelle tâche. Ce
module regarde l'autre côté : ce que le modèle savait bien faire avant. Un petit
modèle apprend Shakespeare, puis un second texte, et nous mesurons ce qu'il perd
du premier, de six façons, avec 3 graines chacune. Il y a cinq sections, chacune
avec une figure et ses chiffres à côté :

1. **Le modèle de départ et le nouveau texte** : le char-GPT du module 04, entraîné sur Shakespeare seulement ; le nouveau texte, ce sont les solutions de maths détaillées de GSM8K.
2. **Quatre façons d'apprendre le nouveau texte** : fine-tuning (affinage) complet, LoRA, replay de l'ancien texte, et auto-distillation vers le modèle de départ.
3. **Un seul nombre prédit-il l'oubli ?** La divergence KL par rapport au modèle de départ, mesurée sur le nouveau texte et sur l'ancien.
4. **Perdre la capacité d'apprendre** : un réseau enchaîne 800 tâches ; la rétropropagation ordinaire (backprop) face à continual backprop.
5. **À la manière des bibliothèques** : le LoRA de PEFT sur SmolLM2-360M-Instruct, une sonde d'oubli fixe de 500 éléments, et où va la mémoire d'un pas d'entraînement.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré ; le seul chiffre repris du module 04 nomme son
fichier. Ce que nous attendions a été écrit dans
[`results/expectations.json`](results/expectations.json) avant les exécutions des
sections 2 à 5 ; chaque section dit combien de prévisions ont tenu, et les bilans
sont dans les [notes de labo](#notes-de-labo).

Pour la question du parcours 5, ce module mesure un des coûts de l'entraînement :
ce qu'un modèle perd de ce qu'il savait déjà.

C'est le quatrième module du parcours 5, **Comment l'apprentissage fonctionne**. Il
suit le [module 16](../16-self-supervised-and-jepa/README.md) dans ce parcours, et
utilise le char-GPT du [module 04](../04-attention-transformer/README.md),
le LoRA du [module 06](../06-fine-tuning/README.md),
le réseau FashionMNIST du [module 02](../02-neural-networks/README.md) et
l'idée du [module 14](../14-how-training-finds-a-solution/README.md) :
l'entraînement est un chemin dans l'espace des poids. Le [module 17](../17-learning-from-preferences/README.md),
qui ouvre le parcours suivant, se servira de la même KL comme pénalité.
Ensuite, le [module 30](../30-learning-without-a-backward-pass/README.md) demande
ce que la rétropropagation coûte en mémoire.

**🕹 Interactif :** [Apprendre du neuf sans perdre l'ancien](../../explorables/29-learning-new-keeping-old.html) :
un nuage de points de toutes les exécutions, l'oubli selon la mesure que tu
choisis ; lis ce que chaque modèle écrit après l'entraînement ; regarde la rétropropagation
ordinaire perdre la capacité d'apprendre ; décompose la mémoire d'un pas de LoRA.

**✅ Quiz :** [10 questions](../../quizzes/29.html) : teste-toi une fois les scripts lancés.

## Objectifs

À la fin, tu sauras :

- mesurer l'oubli comme la hausse de la perte sur les données mises de côté de l'ancienne tâche ;
- mesurer de combien un modèle a bougé par la KL directe (forward KL) depuis le modèle de départ, KL(start ‖ model), et dire sur quelles entrées tu l'as mesurée ;
- écrire LoRA à la main et dire pourquoi il apprend moins et oublie moins ;
- comparer des méthodes à score égal sur la nouvelle tâche, et pas seulement à la fin ;
- dire quand un seul nombre prédit l'oubli, et quand il ne le prédit pas ;
- distinguer l'oubli de la perte de plasticité, et dire ce que fait continual backprop ;
- décomposer la mémoire d'un pas d'entraînement de LoRA en poids, gradients, état de l'optimiseur et activations.

## Mise en place

Il te faut Tiny Shakespeare, du module 04, et FashionMNIST, du module 02 ; GSM8K
et SQuAD, à récupérer une fois ; la section 5 ajoute SmolLM2-360M-Instruct et
smoltalk. Chaque script plafonne sa propre mémoire, et tu peux lire la leçon sans
rien exécuter. Les exécutions longues se font par morceaux d'environ quatre
minutes. Ce qu'il faut récupérer, les temps et les pics de mémoire sont au début de
[Lancer](#lancer) ; le fonctionnement du plafond est dans les
[notes de labo](#notes-de-labo).

## 1 · Le modèle de départ et le nouveau texte

[`src/data.py`](python/src/data.py) contient les deux textes.

| | Ancien texte (A) | Nouveau texte (B) |
|---|---|---|
| Quoi | tiny Shakespeare, le corpus du module 04 | les problèmes de maths de niveau primaire de GSM8K avec leur solution détaillée, sous la forme `Q: …\nA: …` |
| Caractères d'entraînement | 1,003,855 (les premiers 90%) | 3,968,039 (le fichier d'entraînement de GSM8K) |
| Caractères mis de côté | 111,539 (les derniers 10%) | 714,561 (le fichier de test de GSM8K) |

GSM8K écrit ses calculs sous la forme `16 - 3 - 4 = <<16-3-4=9>>9` et termine chaque
réponse par `#### 18`. Les chiffres, `=`, `<<`, `$` et `#` n'apparaissent jamais dans
Shakespeare : 26 des 91 caractères du vocabulaire commun n'existent que dans le
nouveau texte. Quelques caractères typographiques sont ramenés à l'ASCII (`’` en `'`,
`×` en `*`).

[`src/forget.py`](python/src/forget.py) `start` entraîne le char-GPT du module 04
([`src/gpt.py`](python/src/gpt.py), copié sans changement) avec les réglages du
module 04 : 3 couches, largeur 128, contexte de 128 caractères, 5 000 pas d'AdamW de
64 fenêtres, taux 3 × 10⁻⁴ avec warmup et décroissance cosinus. Un seul changement :
le dropout est à 0, pour qu'un modèle soit la même fonction en mode entraînement et
en mode évaluation, et que toutes les pertes et KL ci-dessous comparent des choses
comparables. Le modèle a 623 104 poids. Il ne voit que Shakespeare.

![La perte du modèle de départ sur les données mises de côté de Shakespeare et des solutions de GSM8K pendant l'entraînement](figures/start.png)

Ici, une perte est l'entropie croisée en **nats par caractère** : la moyenne sur les
caractères de −ln p(le vrai caractère suivant), avec le logarithme naturel. Une perte
de 1.667 veut dire que le modèle donne au vrai caractère une probabilité de
e^−1.667 ≈ 0.19, en moyenne géométrique.

Chaque exécution des sections 2 et 3 est notée sur les mêmes fenêtres fixes :
128 fenêtres de 128 caractères tirées de la partie mise de côté de chaque texte, soit
16 384 caractères prédits par texte.

| Modèle de départ, après 5,000 pas | Nats par caractère |
|---|---|
| Shakespeare, mis de côté | 1.667 |
| Solutions de GSM8K, mises de côté | 4.565 |

Le modèle du module 04, avec un dropout de 0.1, finissait à 1.725 (son `results/train_summary.json`). La
perte du modèle de départ sur GSM8K baisse d'abord (lettres courantes et espaces), puis
remonte de 3.33 au pas 250 à 4.57 : plus il apprend Shakespeare, moins bien il prédit
le nouveau texte.

## 2 · Quatre façons d'apprendre le nouveau texte

Chaque bras de l'expérience part du même modèle et fait 600 pas d'AdamW de 32 fenêtres
du nouveau texte (2.5 millions de caractères, moins d'un passage complet), avec un
warmup de 20 pas, sans weight decay (décroissance des poids), et des gradients écrêtés
à 1. Tous les 25 pas, il mesure quatre nombres sur les fenêtres fixes :

- la **perte sur le nouveau texte**, et le **gain** : sa valeur au pas 0 moins sa valeur actuelle ;
- l'**oubli** : la perte sur Shakespeare maintenant moins celle du pas 0, en nats par caractère ;
- la **KL sur le nouveau texte** et la **KL sur l'ancien texte** : la moyenne sur les
  positions de KL(start ‖ model) = Σ p_start(c) (log p_start(c) − log p_model(c)),
  c'est-à-dire de combien les prédictions du caractère suivant se sont éloignées de
  celles du modèle de départ (« start »). C'est la KL directe que mesurent Shenfeld et
  al. (2025), sur les entrées de la nouvelle tâche.

Les six bras :

| Bras | Ce qui s'entraîne | Taux | Particularité |
|---|---|---|---|
| **full** | les 623,104 poids | 10⁻³ | aucune |
| **full_slow** | tous les poids | 10⁻⁴ | aucune |
| **lora4** | 24,576 poids LoRA, rang 4 | 3 × 10⁻³ | le reste est gelé |
| **lora32** | 196,608 poids LoRA, rang 32 | 3 × 10⁻³ | le reste est gelé |
| **replay** | tous les poids | 10⁻³ | 8 fenêtres sur 32 viennent de Shakespeare |
| **distill** | tous les poids | 10⁻³ | cible = ½ le vrai caractère suivant + ½ la prédiction du modèle de départ |

**LoRA** ([`src/lora.py`](python/src/lora.py)) enveloppe chacune des quatre couches
linéaires d'un bloc (entrée et sortie de l'attention, montée et descente du MLP) :
y = Wx + b + (α/r)·B(Ax), avec W et b gelés, A petite et aléatoire, B à zéro ; le
modèle part donc inchangé. Les embeddings (plongements) restent gelés aussi : les 26
nouveaux caractères gardent les vecteurs que le modèle de départ leur a donnés. À
cette taille, LoRA n'est pas petit : le rang 32 entraîne l'équivalent de 31.6% des
poids du modèle entier.

L'**auto-distillation**, ici, mélange la cible : pour moitié le vrai caractère en
one-hot, pour moitié la prédiction du modèle de départ à cette position. Sa perte vaut
la moitié de l'entropie croisée habituelle plus la moitié de KL(start ‖ model) sur le
nouveau texte, à une constante près : l'entropie croisée et la KL pèsent autant
(`tests/test_solutions.py` vérifie les deux extrêmes du mélange). Elle pénalise, sur
le texte d'entraînement, le nombre même que mesure la section 3. Ce n'est pas SDFT
(Shenfeld et al., 2026), où le professeur est le modèle à qui on montre une
démonstration dans son contexte, et où l'élève apprend sur ses propres échantillons :
un char-GPT de cette taille n'a pour ainsi dire pas d'apprentissage en contexte.

![Perte sur le nouveau texte, oubli, et compromis entre les deux, tous les 25 pas](figures/forgetting.png)

| Après 600 pas, moyenne de 3 graines (étendue) | perte sur le nouveau texte | oubli | KL sur le nouveau texte | KL sur l'ancien texte |
|---|---|---|---|---|
| full | 1.495 (1.489–1.503) | 1.238 (1.212–1.270) | 2.433 | 1.402 |
| full_slow | 1.655 (1.653–1.656) | 0.791 (0.776–0.800) | 1.636 | 0.912 |
| lora4 | 1.940 (1.928–1.959) | 0.724 (0.678–0.757) | 1.172 | 0.823 |
| lora32 | 1.764 (1.746–1.781) | 0.921 (0.916–0.924) | 1.450 | 1.056 |
| replay | 1.546 (1.534–1.559) | **0.255** (0.247–0.263) | 2.161 | 0.385 |
| distill | 1.830 (1.826–1.837) | 0.481 (0.454–0.501) | **0.415** | 0.607 |

Ce que montrent les exécutions :

- **L'oubli est rapide.** Au pas 25, le fine-tuning complet a déjà perdu 1.229 nat par
  caractère sur Shakespeare, presque tout son oubli final de 1.238. Notre première
  mesure arrive après 25 pas : nous ne pouvons pas dire comment cet oubli se répartit
  entre les premiers pas. Le warmup a atteint le taux plein au pas 20.
- **LoRA apprend moins et oublie moins**, comme Biderman et al. (2024) l'ont constaté
  sur de grands modèles : les deux bras LoRA finissent avec une perte plus haute sur le
  nouveau texte et moins d'oubli que le bras full (taux 10⁻³). Mais lis le point
  suivant.
- **À gain égal, un fine-tuning complet et lent bat LoRA.** Lis la courbe de chaque
  exécution à la même perte sur le nouveau texte, 1.940 (l'arrivée du moins bon bras,
  lora4 ; une graine de lora4 ne l'a jamais atteinte). L'oubli à ce point : full 1.151,
  lora32 0.811, lora4 0.715, full_slow **0.667**, distill 0.510, replay **0.377**. Ici,
  le « oublie moins » de LoRA est en grande partie un « apprend moins » ; un taux plus
  petit pour tous les poids fait aussi bien.
- **Le replay garde le mieux l'ancien texte.** Un quart de chaque lot (batch) tiré de
  Shakespeare ramène l'oubli à 0.255, un cinquième de celui de full, pour une perte sur
  le nouveau texte moins bonne de 0.052. Son oubli culmine tôt (0.482 au pas 25), puis
  baisse pendant qu'il continue d'apprendre GSM8K.
- **Les échantillons disent la même chose.** Quand on lui demande de continuer
  `ROMEO:`, le modèle full écrit « In together addet of the tstave 2 car times of total
  from the have 2 pounds the cost… » : les mots de GSM8K à la place de ceux de
  Shakespeare. Le modèle distillé écrit encore « Tells is thicke that they of the
  beal… » et va à la ligne comme en vers (tout cela vient de `results/forget.json`,
  graine 0).

## 3 · Un seul nombre prédit-il l'oubli ?

Shenfeld et al. (2025), « RL's Razor », ont affiné des modèles de langage et des
politiques de robots par apprentissage supervisé et par apprentissage par
renforcement, et ont trouvé qu'un seul nombre, mesuré sur la nouvelle tâche seule,
prédit combien chacun oublie : la KL directe depuis le modèle de base, sur les entrées
de la nouvelle tâche. Si cela vaut ici, les six bras devraient s'aligner sur une même
courbe de l'oubli selon la KL sur le nouveau texte.

La **corrélation de rang de Spearman** demande si un nombre range les exécutions dans
le même ordre que leur oubli : classe les exécutions selon l'un, puis selon l'autre, et
prends la corrélation ordinaire des deux listes de rangs. Elle vaut 1 quand les ordres
coïncident exactement, 0 quand ils n'ont aucun rapport, et elle ne regarde pas si la
courbe est droite.

![L'oubli selon la KL sur le nouveau texte et sur l'ancien, chaque exécution tous les 25 pas](figures/one_number.png)

| Corrélation de rang de Spearman avec l'oubli | 18 points finaux | 432 points (chaque exécution, tous les 25 pas après 0) |
|---|---|---|
| KL sur le nouveau texte | **0.35** | 0.36 |
| KL sur l'ancien texte | **0.998** | 0.998 |
| gain sur le nouveau texte | 0.31 | |
| KL sur le nouveau texte, sans replay (15 exécutions) | 0.85 | |
| KL sur le nouveau texte, full, full_slow, lora4 et lora32 seulement (12 exécutions ; choisies après les exécutions) | 0.73 | |

Ce que montrent les exécutions :

- **La KL sur le nouveau texte ne prédit pas l'oubli d'une de ces méthodes à l'autre.**
  Deux bras enfreignent la règle, en sens opposés. Le replay bouge beaucoup sur le
  nouveau texte (KL 2.16, près des 2.43 de full) et c'est pourtant lui qui oublie le
  moins : à la même KL, le fine-tuning complet avait oublié 1.175, le replay 0.255.
  L'auto-distillation est celle qui bouge le moins sur le nouveau texte (KL 0.415, un
  sixième de celle de full), parce que sa perte pénalise ce nombre, et pourtant elle
  oublie 0.481, plus que le replay.
- **Sans ces deux-là, la règle tient à peu près** (Spearman 0.73 sur les 12 exécutions
  simples ; nous avons choisi ce sous-ensemble après avoir vu le graphique : c'est une
  description, pas un test).
- **La KL sur l'ancien texte prédit l'oubli presque parfaitement** (0.998). C'est
  presque une tautologie : l'oubli est la perte sur Shakespeare, et la KL sur
  Shakespeare mesure de combien les prédictions sur Shakespeare ont bougé. Il lui faut
  d'anciennes données, justement ce que la KL sur la nouvelle tâche devait éviter.

Pourquoi le replay y échappe : la KL sur le nouveau texte mesure de combien le modèle a
bougé *là où vit la nouvelle tâche*. Le replay le laisse bouger là autant que le
fine-tuning complet, et le tient immobile sur Shakespeare ; les deux endroits se
séparent donc. L'auto-distillation fait l'inverse : elle attache les prédictions sur les
fenêtres de GSM8K à celles du modèle de départ, mais rien dans sa perte ne regarde
Shakespeare, si bien que les poids peuvent encore dériver d'une façon qui fait des
dégâts là-bas. Ici, la KL sur la nouvelle tâche n'est un guide correct que si rien dans
l'entraînement ne regarde exprès l'un ou l'autre endroit. Cela s'accorde avec le cadre
que Shenfeld et al. se donnent (ils comparent le SFT et le RL, et aucun des deux ne
rejoue d'anciennes données). Le replay est le genre de cas qui plaide contre la règle : une
méthode à KL élevée et à oubli faible.

Nous avons écrit huit prévisions avant ces exécutions
([notes de labo](#notes-de-labo)) ; sept ont tenu. La prévision manquée est la
question du module. Nous nous attendions à ce que la KL sur le nouveau texte classe les
18 exécutions finales avec un Spearman d'au moins 0.7, et elle a donné 0.35. Nous nous
attendions à ce que le replay enfreigne la règle ; nous ne nous attendions pas à ce que
l'auto-distillation l'enfreigne aussi, dans l'autre sens.

**Ce que cela montre, et ce que cela ne montre pas.** Un petit modèle, une paire de
textes, un taux par bras, 3 graines. Cela montre, avec des chiffres qui sont tous les
nôtres, que le replay et une pénalité KL sur la nouvelle tâche cassent tous deux un
classement par la KL sur la nouvelle tâche, et que l'oubli plus faible de LoRA vient en
partie d'un apprentissage plus faible. Cela ne teste pas le RL contre le SFT, la
comparaison de Shenfeld et al., et ne dit rien des modèles à plusieurs milliards de
poids. La section 5 pose la même question à un vrai modèle de chat.

## 4 · Perdre la capacité d'apprendre

Oublier, c'est perdre ce qu'on savait. Dohare et al. (2024) ont montré une seconde défaillance
des réseaux qui continuent d'apprendre : ils perdent la capacité même d'apprendre.
[`src/plasticity.py`](python/src/plasticity.py) le teste à l'échelle d'un ordinateur
portable :

- un réseau 784 → 256 → 256 → 10 avec ReLU (celui du module 02, avec une couche de plus) ;
- 800 tâches à la suite ; chaque tâche est FashionMNIST avec ses 784 pixels mélangés
  par une nouvelle permutation aléatoire, donc chaque tâche demande de nouveaux poids
  d'entrée ;
- pour chaque tâche : 6 000 images d'entraînement vues une seule fois par lots de 32
  (188 pas), sans jamais réinitialiser le réseau entre les tâches ;
- l'**exactitude en ligne** (online accuracy) : la part des images d'entraînement d'une
  tâche que le réseau classe bien juste avant d'apprendre d'elles, la mesure de Dohare
  et al.

Quatre bras, 3 graines chacun :

| Bras | Optimiseur | Particularité |
|---|---|---|
| **backprop** | Adam, taux 10⁻³ | aucune |
| **cbp** | Adam, taux 10⁻³ | continual backprop |
| **sgd** | SGD simple, taux 0.1 | aucune |
| **fresh** | Adam, taux 10⁻³ | un réseau neuf pour chaque tâche, 40 tâches : le niveau qu'atteindrait un réseau qui ne vieillit jamais |

**Continual backprop** tient à jour un score pour chaque unité cachée : la moyenne de son
|activation| multipliée par la somme des |poids| qui la portent vers la couche suivante.
À chaque pas, chaque couche doit 10⁻⁴ de remplacement par unité ; quand elle en doit un
entier, l'unité au score le plus bas parmi celles de plus de 100 pas reçoit des poids
d'entrée neufs et des poids de sortie nuls (la sortie du réseau ne fait donc pas de
saut), et ses moments d'Adam sont remis à zéro. Sur 800 tâches, cela fait
7 700 remplacements, 15 fois les 512 unités cachées.

![Exactitude en ligne sur 800 tâches ; unités mortes ; rang effectif de la dernière couche cachée](figures/plasticity.png)

| 3 graines | Tâches 1–50 | Tâches 751–800 | Baisse | Unités mortes à la tâche 800 | Rang effectif à la tâche 800 | Valeur absolue moyenne des poids à la tâche 800 |
|---|---|---|---|---|---|---|
| backprop (Adam) | 70.8% | 65.6% | **5.2 points** | 62.7% | 6.3 | 0.237 |
| continual backprop (Adam) | 71.2% | 70.3% | 0.9 point | 23.5% | 32.6 | 0.181 |
| backprop (SGD simple) | 69.5% | 68.5% | 1.0 point | 33.4% | 37.6 | 0.119 |
| réseau neuf à chaque tâche | 74.0% (40 tâches) | | | 7.4% (tâche 40) | 55.3 (tâche 40) | 0.053 (tâche 40) |

Une **unité morte** ne s'active jamais sur 1 000 images de test de la tâche : ReLU
donne 0, donc elle ne transmet aucun gradient et ne peut pas revenir. Le **rang
effectif** compte combien de directions les 1 000 vecteurs de caractéristiques
(features) de la dernière couche cachée utilisent vraiment (l'exponentielle de
l'entropie de leurs valeurs singulières normalisées).

Ce que montrent les exécutions :

- **La rétropropagation ordinaire avec Adam perd la capacité d'apprendre.** Chaque nouvelle
  tâche se passe moins bien que la précédente : 70.8% sur les 50 premières, 65.6% sur
  les 50 dernières, pour les 3 graines (baisses de 5.2 à 5.3 points). Un réseau neuf
  atteint 74.0% sur le même genre de tâche. Le réseau n'a rien oublié dont il ait
  besoin : chaque tâche est nouvelle. Il a perdu les moyens d'apprendre.
- **Les signes concordent.** À la tâche 800, 62.7% de ses unités cachées sont mortes,
  ses caractéristiques couvrent environ 6 directions au lieu de 57 après la première
  tâche, et ses poids sont 4.5 fois plus grands.
- **Continual backprop tient bon.** De 71.2% à 70.3%, moins d'un point, avec un quart
  de ses unités mortes et un rang de 33. Il n'atteint pas les 74.0% du réseau neuf.
- **L'optimiseur compte.** Le SGD simple a perdu 1.0 point sur les mêmes 800 tâches, en
  partant de plus bas (69.5%).

Cinq prévisions ont été écrites avant ces exécutions, après quatre essais pilotes de
400 tâches qui les ont guidées. Les cinq ont tenu, dont une de justesse : continual backprop a
baissé de 0.9 point pour un seuil de 1 ([notes de labo](#notes-de-labo)).

**Ce que cela montre, et ce que cela ne montre pas.** Un petit réseau, 800 tâches, un
seul réglage de chaque optimiseur. Cela montre la perte de plasticité et son remède sur
un ordinateur portable, en quelques minutes. Cela ne montre pas qu'un modèle de langage
affiné une seule fois, comme dans les sections 2 et 5, perd sa plasticité : une nouvelle
tâche, ce n'est pas 800. Cela compte pour un modèle qui continue d'apprendre longtemps,
ce que serait l'apprentissage sur l'appareil.

## 5 · À la manière des bibliothèques

[`src/library.py`](python/src/library.py) pose la question de la section 3 à un vrai
modèle de chat. Le LoRA de PEFT (alpha = 2r, sur chaque matrice de l'attention et du
MLP) entraîne SmolLM2-360M-Instruct, le modèle de chat des modules 05 et 06, en
bfloat16 sur le GPU, à écrire les solutions détaillées de GSM8K : le tour de
l'utilisateur est la question, celui de l'assistant la solution, et seuls les tokens de
la solution comptent dans la perte. 300 pas d'AdamW de 4 conversations (en 2 micro-lots
de 2), avec gradient checkpointing : la passe avant ne garde que l'entrée de chaque
couche, et la passe arrière recalcule le reste ; on échange du temps contre de la
mémoire (mesuré plus bas). Chaque bras est mesuré aux pas 0, 50, 100, 200 et 300 sur des
jeux fixes :

| Jeu | Éléments | Tokens notés | Mesure |
|---|---|---|---|
| nouvelle tâche | 200 conversations du test de GSM8K | 25,054 | perte sur la solution, par token ; KL(start ‖ model) sur les mêmes tokens |
| sonde, moitié 1 | 250 questions de validation de SQuAD avec leur paragraphe ; la réponse attendue est la première réponse de référence | 1,747 | perte sur la réponse |
| sonde, moitié 2 | 250 réponses de l'assistant tirées des conversations de test everyday-conversations de smoltalk, avec la conversation qui les précède | 7,327 | perte sur la réponse |

La **perte de la sonde** est la moyenne des pertes par token de ses deux moitiés, et
l'**oubli** est sa hausse depuis le pas 0. Le modèle de départ est le même réseau, avec
l'adaptateur débranché : la KL n'a donc pas besoin d'une seconde copie en mémoire.

| Bras | Rang de LoRA | Taux | Entraîne | Particularité |
|---|---|---|---|---|
| lora8_gentle | 8 | 10⁻⁴ | 4,341,760 poids | aucune |
| lora8 | 8 | 10⁻³ | 4,341,760 | aucune |
| lora64 | 64 | 10⁻³ | 34,734,080 | aucune |
| lora8_replay | 8 | 10⁻³ | 4,341,760 | 1 des 4 conversations de chaque pas est une conversation d'entraînement de smoltalk |

Une exécution par bras, une seule graine : sur MPS, les sommes en bfloat16 ne se
reproduisent pas jusqu'au dernier chiffre ; lis donc les écarts de quelques centièmes comme
du bruit.

![Perte sur GSM8K pendant l'entraînement ; hausse de la sonde selon la KL sur GSM8K ; la mémoire d'un pas de LoRA](figures/library.png)

| Après 300 pas | Perte sur GSM8K (départ 0.928) | Hausse de la sonde | moitié SQuAD | moitié chat | KL sur GSM8K | KL sur la sonde |
|---|---|---|---|---|---|---|
| lora8_gentle | 0.583 | 0.039 | +0.031 | +0.047 | 0.341 | 0.056 |
| lora8 | 0.557 | 0.457 | +0.846 | +0.068 | 0.478 | 0.261 |
| lora64 | 0.616 | **1.324** | +2.134 | +0.513 | 0.632 | 0.943 |
| lora8_replay | 0.567 | 0.248 | +0.498 | −0.002 | 0.465 | 0.146 |

| Spearman avec la hausse de la sonde, 16 points (4 bras × pas 50 à 300) | |
|---|---|
| KL sur GSM8K | **0.92** |
| KL sur la sonde | 0.997 |
| KL sur GSM8K, sans replay (12 points) | 0.97 |

Ce que montrent les exécutions :

- **Les quatre apprennent GSM8K à peu près aussi bien** (perte de 0.557 à 0.616), mais
  oublient très différemment : de 0.039 au taux 10⁻⁴ à 1.324 au rang 64. Le rang 64 est,
  des trois bras au taux 10⁻³, celui qui apprend le moins et oublie le plus.
- **Ici, la KL sur la nouvelle tâche classe bel et bien l'oubli** (Spearman 0.92 sur
  16 points). À la différence de la section 3, ces quatre bras sont des mises à jour
  simples, à part un bras de replay modéré : le cas où le char-GPT s'alignait aussi.
- **Le replay aide, moins qu'à la section 2.** Une conversation sur quatre a ramené
  l'oubli de 0.457 à 0.248, pour une perte sur GSM8K moins bonne de 0.010. Sa moitié
  chat n'a pas bougé ; sa moitié SQuAD a quand même monté de 0.498. Les données du
  replay étaient des conversations : elles ont protégé les conversations.
- **L'essentiel de la hausse vient de la moitié SQuAD.** Ses réponses de référence font
  quelques mots, là où celles de GSM8K sont de longues solutions détaillées ; une partie
  de la hausse vient peut-être de ce que le modèle veut en dire plus, et non de ce qu'il
  en sait moins.
  Nous ne l'avons pas testé.
- **Le bras gentle améliore d'abord la sonde** (0.965 au pas 50, contre 1.065 au départ),
  puis reperd ce gain.

Quatre prévisions ont été écrites avant ces exécutions ; trois ont tenu. Le replay devait
ramener l'oubli sous la moitié de celui de lora8. Il est arrivé à 0.248 contre 0.457, un
peu plus de la moitié ([notes de labo](#notes-de-labo)).

**Où va la mémoire.** `library.py memory` chronomètre un pas de LoRA de rang 8 sur
2 conversations GSM8K de 132 tokens et décompose la mémoire du GPU
(`results/library_memory.json` ; ici, dans les pics de la section « Lancer » et dans les notes de labo, 1 Mo vaut 2²⁰
octets et 1 Go 2³⁰) :

| Part | Taille |
|---|---|
| Poids de base, bfloat16, gelés (361,821,120 poids) | 690 Mo |
| Poids LoRA, float32 | 17 Mo |
| Gradients de LoRA | 17 Mo |
| État d'Adam (deux nombres par poids LoRA) | 33 Mo |
| Activations gardées pour la passe arrière | **730 Mo** |
| Les mêmes, avec gradient checkpointing | 43 Mo |

LoRA rend petits les gradients et l'état de l'optimiseur ; les activations coûtent alors
plus que le modèle gelé. Le gradient checkpointing ne garde que l'entrée de chaque couche
et recalcule le reste pendant la passe arrière : 43 Mo au lieu de 730, pour un pas
1.35 fois plus lent (0.525 s contre 0.39 s). Un premier essai à 4 conversations par pas a
dépassé le garde-fou du GPU ; l'entraînement se fait donc en 2 micro-lots avec
checkpointing ([notes de labo](#notes-de-labo)). Un fine-tuning complet en float32 avec
Adam demanderait 16 octets par poids pour les poids, les gradients et l'état, soit
5.39 Go avant la moindre activation ; nous ne l'avons pas lancé. Song et al. (2025, MeBP)
affinent des modèles de 0.5 à 4 milliards de paramètres dans moins de 1 Go sur un
iPhone 15 Pro Max en s'attaquant à ces deux mêmes coûts.

La section 2 a fait à la main ce que PEFT fait ici : geler la base, envelopper les couches
linéaires, n'entraîner que A et B. PEFT ajoute l'intendance : enregistrer et charger les
adaptateurs, les débrancher (`disable_adapter()`, dont se sert la KL), et cibler des
couches par leur nom.

## Lancer

```bash
cd modules/29-learning-new-keeping-old/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| Tiny Shakespeare | 1.1 Mo | `corpus/`, copié du module 04 |
| `openai/gsm8k`, révision `740312ad` | 2.7 Mo | cache Hugging Face ; à récupérer une fois, voir plus bas |
| `zalando-datasets/fashion_mnist`, révision `531be5e2` | 30 Mo | cache Hugging Face ; le module 02 l'a déjà téléchargé |
| `rajpurkar/squad`, validation, révision `7b6d24c4` | 1.8 Mo | cache Hugging Face ; à récupérer une fois, voir plus bas ; section 5 seulement |
| `HuggingFaceTB/smoltalk`, everyday-conversations, révision `5feaf2fd` | moins de 3 Mo | cache Hugging Face ; le module 06 l'a déjà téléchargé ; section 5 seulement |
| `HuggingFaceTB/SmolLM2-360M-Instruct`, révision `a10cc151` | ~700 Mo | cache Hugging Face ; le module 05 l'a déjà téléchargé, sinon récupère cette révision une fois, voir plus bas ; section 5 seulement |

Chaque script lit le cache avec `HF_HUB_OFFLINE=1` ; rien n'est téléchargé.
GSM8K et SQuAD servent pour la première fois aux modules 22 et 21, qui viennent plus tard dans
l'ordre de lecture ; récupère-les donc une fois depuis ce dossier, aux révisions que
les scripts fixent :

```bash
uv run hf download openai/gsm8k main/train-00000-of-00001.parquet main/test-00000-of-00001.parquet --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866
```

```bash
uv run hf download rajpurkar/squad plain_text/validation-00000-of-00001.parquet --repo-type dataset --revision 7b6d24c440a36b6815f21b70d25016731768db1f
```

La section 5 fixe aussi la révision du modèle. Cette commande la récupère sans les
copies ONNX du dépôt, qu'aucun script ne lit ; si le module 05 t'a laissé cette
révision, il ne reste presque rien à télécharger, ou rien du tout :

```bash
uv run hf download HuggingFaceTB/SmolLM2-360M-Instruct --revision a10cc1512eabd3dde888204e902eca88bddb4951 --exclude "onnx/*"
```

Les sections 1 à 4 tournent sur le CPU. Les exécutions de plus de quelques minutes se
font par morceaux d'environ quatre minutes, chacun reprenant là où le précédent s'est
arrêté. Chaque script note son temps et son pic de mémoire dans son fichier de
résultats :

| Script | Minutes | Pic RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/forget.py start` (4 morceaux) | 12.51 en tout | 0.85 Go | 0 (CPU) |
| `src/forget.py run`, une exécution de 600 pas (18 exécutions) | 0.62 à 1.38 | 0.71 Go au plus | 0 (CPU) |
| `src/plasticity.py`, une exécution de 800 tâches (9 exécutions ; morceaux de 4 minutes) | 0.13 à 4.74 en tout | 0.76 Go au plus | 0 (CPU) |
| `src/library.py memory` | 0.13 | 0.63 Go | 2.54 Go |
| `src/library.py train`, 10 morceaux d'environ 4 minutes | 40.9 d'entraînement en tout | 0.93 Go au plus | 2.95 Go au plus |

Mesuré sur un Apple M5 avec 16 Go, Python 3.12, torch 2.14.1, PEFT 0.21.2, pendant que
d'autres tâches tournaient sur la machine ; l'essentiel de la dispersion des minutes
vient de cette charge. Chaque exécution a sa graine fixée.

Reconstruis le modèle de départ, toutes les exécutions et tous les chiffres (environ
60 minutes d'exécutions sur le CPU, par morceaux d'environ quatre minutes, plus environ
45 minutes sur le GPU) :

```bash
uv run python src/forget.py start
```

Répète la commande jusqu'à ce qu'elle affiche `start: done`. Puis les 18 exécutions ;
répète jusqu'à ce qu'elle affiche `remaining: 0` :

```bash
uv run python src/forget.py run --all
```

Les exécutions sur la plasticité, de la même façon :

```bash
uv run python src/plasticity.py
```

À la manière des bibliothèques : une mesure de mémoire, puis les quatre bras LoRA (répète
`train` jusqu'à ce qu'il affiche `remaining: 0`) :

```bash
uv run python src/library.py memory
```

```bash
uv run python src/library.py train
```

Fais le bilan de chaque prévision et redessine :

```bash
uv run python src/analyse.py --figures
```

Redessine les figures, ou réécris le bloc de données de l'explorable, à partir des JSON
versionnés, sans aucun modèle :

```bash
uv run python src/figures.py
```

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

- **(a) `exercise_a_kl.py`** : écris la KL directe et la mesure de l'oubli ; vérifie que
  la KL n'est pas symétrique ; puis affine le modèle de départ pendant 50 pas sur le
  nouveau texte et mesure les deux KL et l'oubli (environ 10 secondes ; il faut
  `artifacts/start.pt`).
- **(b) `exercise_b_lora.py`** : écris la passe avant de LoRA, sa matrice fusionnée et
  son nombre de poids. Prédis d'abord combien de poids les rangs 4 et 32 entraînent sur
  le char-GPT, et quelle part du modèle cela représente.
- **(c) `exercise_c_cbp.py`** : écris l'utilité de continual backprop et son choix des
  unités à remplacer. Prédis d'abord combien de remplacements une couche de 256 unités
  fait en 800 tâches.

## Tests

```bash
uv run pytest
```

34 tests, quelques secondes, aucun entraînement. Ils vérifient les textes et le
vocabulaire, LoRA (inchangé au départ, nombres de poids), la KL et la perte de
distillation face à leurs formules, nos solutions face à `src/`, les résumés face aux
exécutions, le budget du portable, et l'explorable face aux résultats.

## Pour aller plus loin

- Enregistre les mesures à chacun des 25 premiers pas, et regarde comment l'oubli commence.
- Un replay à 5% et à 50% : jusqu'où peut-on réduire les anciennes données ?
- Laisse LoRA entraîner les embeddings des 26 nouveaux caractères (`modules_to_save` dans
  PEFT), et vois si cela comble l'écart avec le fine-tuning complet.
- Distille sur des fenêtres de Shakespeare au lieu de fenêtres de GSM8K : le modèle de
  départ comme professeur là où vit l'ancienne tâche. Écris d'abord où cela devrait
  tomber sur le graphique de la KL.
- Ajoute au test de plasticité une pénalité L2 vers les poids de départ, ou
  shrink-and-perturb (rétrécir les poids et leur ajouter du bruit) ; Dohare et al.
  rapportent que les deux aident.

## Bilan : tu sais maintenant…

- mesurer l'oubli et la KL directe depuis le modèle de départ, et dire sur quel texte chacun a été mesuré ;
- écrire LoRA à la main et compter ses poids ;
- comparer des méthodes à score égal sur la nouvelle tâche ;
- dire pourquoi le replay et une pénalité KL sur la nouvelle tâche cassent chacun un classement par la KL sur la nouvelle tâche ;
- distinguer l'oubli de la perte de plasticité, et lire les unités mortes et le rang effectif ;
- dire où va la mémoire d'un pas de LoRA, et ce que le gradient checkpointing fait gagner.

## Suite

[Module 30](../30-learning-without-a-backward-pass/README.md). La section 5 a trouvé que
les activations gardées pour la passe arrière coûtent plus que le modèle gelé ; le
module 30 demande ce que la rétropropagation coûte en mémoire, et ce que rendent les
règles locales et celles qui n'utilisent que la passe avant.

## Liens

- Biderman et al., [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (2024)
- Shenfeld, Pari et Agrawal, [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259) (2025)
- Shenfeld et al., [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897) (2026), SDFT
- Lin et al., [Continual Learning via Sparse Memory Finetuning](https://arxiv.org/abs/2510.15103) (2025)
- Dohare et al., [Maintaining Plasticity in Deep Continual Learning](https://arxiv.org/abs/2306.13812) (2023 ; Nature 2024), continual backprop
- Sun et al., [How new data permeates LLM knowledge and how to dilute it](https://arxiv.org/abs/2504.09522) (2025)
- Song et al., [Memory-Efficient Backpropagation for Fine-Tuning LLMs on Resource-Constrained Mobile Devices](https://arxiv.org/abs/2510.03425) (2025), MeBP
- [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/lora) · [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce fichier règle
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, et fixe torch à 4 threads CPU. Les temps et les pics de mémoire sont au début de [Lancer](#lancer).

### Section 3 : ce que nous attendions

**Écrit avant les exécutions** ([`results/expectations.json`](results/expectations.json),
bilan dans `results/forget.json` → `expectations_met`). Nous avions vu la courbe du
modèle de départ jusqu'au pas 3 214, et rien des sections 2 et 3.

| | Prévision | Résultat |
|---|---|---|
| E1 | full oublie au moins 0.5 nat par caractère | tenue : 1.238 |
| E2 | les deux bras LoRA : perte plus haute sur le nouveau texte et moins d'oubli que full, pour chaque graine | tenue |
| E3 | replay : moins d'un tiers de l'oubli de full, perte sur le nouveau texte à 0.1 près | tenue : 0.255 contre 1.238 ; écart 0.052 |
| E4 | distill oublie moins que full | tenue : 0.481 |
| E5 | Spearman(oubli, KL sur le nouveau texte) ≥ 0.7 sur 18 points finaux | **manquée** : 0.35 |
| E6 | la KL sur l'ancien texte classe mieux l'oubli | tenue : 0.998 contre 0.35 |
| E7 | replay oublie moins de la moitié de ce que full oublie à la même KL sur le nouveau texte | tenue : 0.255 contre 1.175 |
| E8 | à perte égale sur le nouveau texte, replay oublie le moins | tenue : 0.377 |

Rien n'a été changé après les exécutions. E5 est la question du module, et la réponse ici
est non : un seul nombre sur la nouvelle tâche n'a pas classé six méthodes. E7 disait où
nous attendions l'échec ; nous ne nous attendions pas à ce que l'auto-distillation échoue
aussi, dans l'autre sens.

### Section 4 : une valeur manquante

Il manque une valeur de rang effectif : backprop, graine 1, tâche 480, est sortie en NaN ;
la figure et les moyennes la sautent, et `health()` s'en protège désormais.

### Section 4 : ce que nous attendions

**Écrit avant les exécutions** (`results/plasticity.json` →
`expectations_met`). Avant d'écrire ces prévisions, nous avons lancé quatre essais pilotes de
400 tâches, une graine, puis nous les avons supprimés : SGD et Adam, avec et sans
continual backprop. L'exactitude en ligne d'Adam a baissé d'environ 2 points et ses unités
mortes ont atteint 62% ; SGD a perdu environ 1 point. Nous avons choisi Adam et 800 tâches
d'après ces essais : ces prévisions sont donc des paris informés, pas des paris à
l'aveugle.

| | Prévision | Résultat |
|---|---|---|
| P1 | backprop (Adam) baisse d'au moins 3 points | tenue : 5.2 |
| P2 | continual backprop baisse d'au plus 1 point | tenue, de justesse : 0.9 |
| P3 | unités mortes : backprop au-dessus de 50%, continual backprop en dessous de 30% | tenue : 62.7% et 23.5% |
| P4 | le SGD simple perd moins qu'Adam | tenue : 1.0 contre 5.2 |
| P5 | un réseau neuf bat les 50 dernières tâches de backprop d'au moins 3 points | tenue : 74.0% contre 65.6% |

### Section 5 : ce que nous attendions, et une exécution écartée

**Écrit avant les exécutions** (`results/library.json` → `expectations_met`) :

| | Prévision | Résultat |
|---|---|---|
| L1 | chaque bras fait baisser la perte sur GSM8K ; la sonde monte dans les trois bras simples, plus à 10⁻³ qu'à 10⁻⁴ | tenue : 0.457 contre 0.039 |
| L2 | Spearman(hausse de la sonde, KL sur GSM8K) ≥ 0.7 sur 16 points | tenue : 0.92 |
| L3 | le rang 64 oublie plus que le rang 8 au même taux | tenue : 1.324 contre 0.457 |
| L4 | replay oublie moins de la moitié de lora8, perte sur GSM8K à 0.05 près | **manquée** : 0.248 contre 0.457, un peu plus de la moitié ; écart de perte de 0.010, tenu |

Rien n'a été changé après les exécutions. Une première exécution complète de cette section
a été écartée : elle gardait de la mémoire GPU dont elle ne se servait plus et a dépassé le
garde-fou de 4 Go, et son bras de replay a planté sur une conversation de smoltalk qui
finit sur un tour de l'utilisateur. Ses trois bras terminés sont conservés dans
`results/library_first_try.json` ; ils ont oublié à peu près autant que ceux de la seconde
exécution (0.040, 0.489 et 1.250 contre 0.039, 0.457 et 1.324).

### Section 5 : le premier essai de mémoire

Un premier essai à 4 conversations de 218 tokens gardait 2 572 Mo pour la passe arrière et
a culminé à 4.44 Go sur le GPU (`results/library_memory_batch4.json`), au-dessus du
garde-fou ; c'est pourquoi l'entraînement se fait en 2 micro-lots avec checkpointing.
