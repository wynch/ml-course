<!-- i18n: source=README.md sha256=09415dc0be10 -->
# Module 26 : RL avec un vérificateur

Quand un programme note la réponse, que change vraiment l'apprentissage par
renforcement dans un modèle de langage ?

Le module 24 a entraîné une politique à partir de récompenses sur CartPole. Le
module 22 s'est terminé sur les modèles de raisonnement, entraînés par
renforcement contre une règle qui vérifie la réponse finale. Ce module réunit les
deux à l'échelle d'un jouet. Un petit modèle additionne des nombres à 3 chiffres ;
un programme dit juste ou faux ; le modèle apprend de cela seul. Il y a quatre
sections, chacune avec une figure et ses chiffres à côté :

1. **Le modèle de base** : le char-GPT du module 04, entraîné sur des additions et arrêté tôt, pour qu'il ait juste 59% du temps.
2. **GRPO, Dr. GRPO et RLOO à la main** : trois façons de transformer les récompenses d'un groupe en poussée, 3 graines chacune.
3. **Ce qui a changé, et deux témoins** : pass@1 face à pass@k, la longueur des réponses, la distance au modèle de base, et des récompenses à pile ou face.
4. **À la manière des bibliothèques** : le `GRPOTrainer` de TRL avec LoRA sur SmolLM2-360M-Instruct, mêmes additions, même règle.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré. Nos prévisions ont été écrites dans
[`results/expectations.json`](results/expectations.json) avant les exécutions des
sections 2 et 3 ; les [notes de labo](#notes-de-labo) font le bilan de chacune.

C'est le troisième module du parcours 9, **Agir et planifier**. Il vient après le
[module 25](../25-world-models-and-planning/README.md) dans l'ordre de lecture, et
utilise le gradient de politique du
[module 24](../24-reinforcement-learning/README.md), le plafond pass@k du
[module 22](../22-reasoning-at-test-time/README.md), la KL à un modèle de référence du
[module 17](../17-learning-from-preferences/README.md) et le char-GPT du
[module 04](../04-attention-transformer/README.md).
Ensuite, le [module 35](../35-evolution-with-an-llm-mutator/README.md) garde le
vérificateur et abandonne les mises à jour des poids : un modèle de langage propose
des programmes, et le vérificateur garde ou jette chacun d'eux.

**🕹 Interactif :** [RL avec un vérificateur](../../explorables/26-rl-with-a-checker.html) :
inverse les récompenses d'un groupe et regarde les trois avantages ; rejoue les
courbes d'entraînement ; fais glisser k et compare pass@k avant et après.

**✅ Quiz :** [10 questions](../../quizzes/26.html) : teste-toi une fois que tu as lancé les scripts.

## Objectifs

À la fin, tu sauras :

- écrire une récompense de vérificateur et les avantages de groupe de GRPO, Dr. GRPO et RLOO ;
- dire pourquoi RLOO et Dr. GRPO donnent le même entraînement avec Adam, et ce que fait la division par la longueur de GRPO ;
- lire pass@k avec l'estimateur sans biais, et dire ce que signifierait un croisement avec le modèle de base ;
- lire la KL au modèle de base comme une mesure de la distance dont l'entraînement a déplacé la politique ;
- lancer un témoin à récompenses aléatoires et dire ce qu'il écarte ;
- lancer la même recette avec TRL et LoRA sur un vrai modèle de chat.

## Mise en place

```bash
cd modules/26-rl-with-a-checker/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| Rien, pour les sections 1 à 3 | | les additions, le modèle et le vérificateur sont fabriqués ici |
| `HuggingFaceTB/SmolLM2-360M-Instruct`, révision `a10cc151` | ~700 Mo | le cache de Hugging Face ; le module 05 ou 17 l'a déjà téléchargé ; seule la section 4 en a besoin |

**Le garde-fou du portable.** Chaque script importe `src/common.py` avant torch. Ce
fichier règle `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, et fixe torch à 4 threads CPU.
Les sections 1 à 3 tournent sur le CPU : le modèle a 59 376 poids, et à cette taille
le CPU est rapide et reproductible. Les exécutions de plus de quelques minutes se font
par morceaux de moins de cinq minutes, chacun reprenant là où le précédent s'est arrêté.
Chaque script note son temps et son pic de mémoire dans son fichier de résultats :

| Script | Minutes | Pic de RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/sft.py` | 1.69 | 0.85 Go | 0 (CPU) |
| `src/rl.py --base` | 0.88 | 0.79 Go | 0 (CPU) |
| `src/rl.py`, une exécution de 300 pas (15 exécutions) | 2.08 à 4.13 | 0.93 Go au plus | 0 (CPU) |
| `src/library.py`, chaque étape ou morceau (6 en tout) | 1.97 à 4.27 | 0.75 Go au plus | 2.39 Go au plus |

Mesuré sur un Apple M5 avec 16 Go, Python 3.12, torch 2.14.1, TRL 1.14.2, pendant que
d'autres tâches tournaient sur la machine ; l'essentiel de l'écart entre les durées
vient de cette charge. Chaque exécution et chaque évaluation a sa graine ; entraîné deux
fois, le modèle de base est sorti identique à l'octet près.

## 1 · Le modèle de base

[`src/task.py`](python/src/task.py) contient la tâche et le vérificateur. Un prompt
est `374+485=`, avec deux nombres de 100 à 999. Une réponse finit par `.` et suit
l'un de deux styles :

| Style | Réponse | Caractères |
|---|---|---|
| direct | `859.` | 4 à 5 |
| détaillé (« worked » dans les figures) | `[4+5=9,7+8+0=15,3+4+1=8]859.` | 27 à 31 |

Le style détaillé additionne colonne par colonne depuis la droite, retenue comprise,
puis écrit la somme : une chaîne de pensée, posée par écrit. Le **vérificateur** ne lit
que le nombre qui suit le dernier `]` (ou la réponse entière s'il n'y en a pas) : la
récompense vaut 1 si ce nombre est égal à la somme et que la réponse s'est terminée,
0 sinon. Il ne note jamais les étapes.

[`src/sft.py`](python/src/sft.py) entraîne le char-GPT du module 04
([`src/gpt.py`](python/src/gpt.py), copié sans changement) avec la perte sur le
caractère suivant, sur des exemples à 80% directs et à 20% détaillés. Nous l'avons fait
plus petit que celui du module 04, 2 couches de largeur 48, pour qu'il soit encore en
train d'apprendre quand nous l'arrêtons : entraîné assez longtemps, un modèle de cette
taille apprend complètement l'addition à 3 chiffres, et le RL n'a alors plus rien à
faire. 3 000 pas d'Adam de 256 exemples, taux 10⁻³ ; 500 additions de test sont mises de
côté et ne servent à aucun entraînement, ici comme dans la section 2.

![Exactitude du modèle de base pendant l'entraînement, par style ; exactitude de chaque style à l'arrêt](figures/base.png)

| Modèle de base, 500 additions de test, 128 échantillons chacune à température 1 | Valeur |
|---|---|
| Juste, un échantillon (pass@1) | 59.1% |
| Juste, glouton (greedy : toujours le caractère le plus probable) | 58.4% |
| Échantillons dans le style détaillé | 24.7% |
| Échantillons directs justes | 48.5% |
| Échantillons détaillés justes | 91.2% |
| Longueur moyenne des réponses | 10.7 caractères |

Le modèle de base connaît déjà une meilleure façon de répondre : les réponses détaillées
sont justes 91.2% du temps, les directes 48.5%. Mais il ne choisit le style détaillé
qu'un quart du temps, à peu près aussi souvent que dans ses données d'entraînement. Le
décodage glouton le choisit pour 2% des additions (`results/sft.json`). C'est sur
cet écart que le RL peut travailler.

## 2 · GRPO, Dr. GRPO et RLOO à la main

[`src/rl.py`](python/src/rl.py) fait tourner la même boucle pour toutes les méthodes. À
chacun de ses 300 pas, elle :

1. tire 32 additions d'entraînement ;
2. échantillonne pour chacune un **groupe** de G = 8 réponses, à température 1 ;
3. note les 256 réponses avec le vérificateur ;
4. transforme les 8 récompenses de chaque groupe en 8 **avantages** : de combien pousser chaque réponse vers le haut ou vers le bas ;
5. fait un pas d'Adam (taux 5 × 10⁻⁵) sur la perte du gradient de politique : l'opposé de l'avantage, multiplié par la log-probabilité de chaque caractère de la réponse.

L'étape 5 est le REINFORCE du module 24. Il n'y a pas de réseau de valeur : c'est le
groupe qui sert de référence (baseline). Les méthodes diffèrent par l'étape 4 et par la
façon dont l'étape 5 additionne les caractères (le 32 ci-dessous est la longueur maximale permise d'une réponse, en caractères) :

| Méthode | Avantage de la réponse i | Les caractères d'une réponse sont |
|---|---|---|
| **GRPO** (Shao et al., 2024) | (rᵢ − moyenne du groupe) / (écart type du groupe + 10⁻⁴) | moyennés sur la longueur de la réponse elle-même |
| **Dr. GRPO** (Liu et al., 2025) | rᵢ − moyenne du groupe | sommés, puis divisés par 32 pour toutes les réponses |
| **RLOO** (Ahmadian et al., 2024) | rᵢ − moyenne des 7 autres | sommés, puis divisés par 32 pour toutes les réponses |

Trois faits découlent des formules, avant toute exécution :

- **Un groupe dont les 8 réponses ont le même score n'apprend rien au modèle** : chaque avantage vaut 0. À mesure que le modèle progresse, plus de groupes sont entièrement justes, et la poussée faiblit.
- **RLOO, c'est Dr. GRPO fois 8/7.** rᵢ − (S − rᵢ)/7 = (8/7)(rᵢ − S/8), où S est la somme du groupe. Adam divise chaque pas par une moyenne glissante de la taille du gradient, donc un facteur constant s'annule.
- **La moyenne sur la longueur de GRPO favorise les réponses fausses longues.** Une réponse de 28 caractères d'avantage −1 reçoit, sur chaque caractère, 1/7 de la poussée d'une réponse de 4 caractères. Dr. GRPO supprime cette moyenne, et le biais avec elle (`tests/test_solutions.py` vérifie le 1/7).

Le GRPO de l'article DeepSeekMath écrête aussi la mise à jour et ajoute une pénalité KL.
L'**écrêtage** (clip), repris de PPO (module 24), surveille, pour chaque caractère d'une
réponse, le rapport entre sa probabilité sous la nouvelle politique et sous l'ancienne : une fois qu'un
lot l'a poussé au-delà de 0.8 ou de 1.2, ce caractère ne reçoit plus aucune poussée de
ce lot. Nous faisons un seul pas par lot : ce rapport vaut donc 1 et l'écrêtage n'agit
jamais (le dernier témoin de la section 3 l'active). Nous n'utilisons pas de pénalité KL,
comme Dr. GRPO et comme TRL par défaut, et nous mesurons la KL à la place.
La **KL au modèle de base** (divergence de Kullback-Leibler, module 17) dit de combien le
modèle entraîné trouve ses propres réponses plus probables que ne les trouve le modèle de
base, en moyenne, en unités de log : 0 quand les deux sont d'accord, plus grande à mesure
qu'ils s'écartent. Nous la mesurons en **nats** (log naturel) par réponse, sommée sur les
caractères de la réponse.

![Récompense, part de réponses détaillées, KL au modèle de base et longueur des réponses fausses sur 300 pas](figures/training.png)

| Après 300 pas, moyenne de 3 graines (intervalle) | GRPO | Dr. GRPO | RLOO |
|---|---|---|---|
| pass@1 | 94.0% (93.9–94.2) | 94.9% (94.7–95.1) | 94.9% (94.7–95.1) |
| Glouton | 99.9% | 99.7% | 99.8% |
| Réponses détaillées | 99.2% | 98.4% | 98.4% |
| Réponses détaillées justes | 94.3% | 95.5% | 95.5% |
| Longueur moyenne des réponses | 29.0 | 28.8 | 28.9 |
| Longueur des réponses fausses, pas 100–290 | **26.4** | 24.2 | 24.1 |
| Groupes tout justes ou tout faux, pas 100–290 | 55.5% | 61.3% | 60.7% |
| KL au modèle de base, nats par réponse | 1.40 | 1.36 | 1.36 |

Ce que montrent les exécutions :

- **Les trois méthodes font monter pass@1 de 59.1% à environ 94–95%.** L'essentiel du gain arrive dans les 50 premiers pas.
- **C'est surtout un changement de style.** La part de réponses détaillées passe de 24.7% à plus de 98%, et la réponse moyenne de 10.7 caractères à environ 29. L'exactitude à l'intérieur du style détaillé bouge moins : de 91.2% à 94–96%. Le RL a trouvé la façon de répondre que le modèle de base réussissait déjà bien, et en a fait son choix par défaut. C'est, en petit, ce qui arrive aux chaînes de R1-Zero, qui s'allongent pendant l'entraînement (module 22, section 4) : aucune récompense ne demandait des réponses plus longues ; les réponses plus longues étaient plus souvent justes.
- **RLOO et Dr. GRPO sont ici une seule méthode.** Avec la même graine, ils ont échantillonné les mêmes réponses et affiché la même récompense de lot à chaque pas journalisé avant les pas 110, 180 et 170 des trois graines ; ensuite, l'arrondi des flottants fait différer un échantillon et les exécutions se séparent, de moins de 0.5 point à la fin.
- **GRPO garde des réponses fausses plus longues** : 26.4 caractères contre 24.2 et 24.1, sur les pas 100 à 290, avec les 3 graines (intervalles 26.2–26.5 contre 23.5–24.7). Son pass@1 finit environ 0.8 point plus bas. Les deux vont dans le sens que décrivent Liu et al. (2025) ; ici l'effet est petit, puisque chaque réponse fait au plus 31 caractères.
- **Le modèle s'est éloigné d'environ 1.4 nat par réponse du modèle de base**, et a cessé de bouger une fois la plupart des groupes entièrement justes.

## 3 · Ce qui a changé, et deux témoins

**pass@1 face à pass@k.** pass@k est la probabilité qu'au moins un essai sur k soit
juste : le « au moins un des n est juste » du module 22. À partir de n = 128 échantillons
dont c justes, l'estimation sans biais est 1 − C(n − c, k) / C(n, k) (Chen et al., 2021).

Yue et al. (2025) ont trouvé que les modèles entraînés de cette façon gagnent à pass@1,
mais que leur modèle de base, non entraîné, gagne à grand k : l'entraînement resserre le
modèle sur des réponses qu'il donnait déjà, et en perd certaines qu'il trouvait parfois.
Ici, cela se verrait à un croisement : la courbe du modèle de base passerait au-dessus de
celle du modèle entraîné.

![pass@k du modèle de base et de chaque bras ; pass@k moins celui du modèle de base](figures/passk.png)

| pass@k, 500 additions de test | k = 1 | 2 | 4 | 8 | 16 | 128 |
|---|---|---|---|---|---|---|
| Modèle de base | 59.1% | 76.3% | 89.0% | 96.8% | 99.56% | 100% |
| GRPO | 94.0% | 99.38% | 99.94% | 99.995% | 100% | 100% |
| Dr. GRPO | 94.9% | 99.50% | 99.93% | 99.99% | 99.999% | 100% |
| RLOO | 94.9% | 99.55% | 99.95% | 99.99% | 99.999% | 100% |
| Récompense aléatoire | 4.6% | 8.1% | 13.1% | 19.3% | 26.1% | 44.5% |
| Récompense aléatoire, 4 pas écrêtés | 2.4% | 3.9% | 5.9% | 8.6% | 12.1% | 27.7% |

**Pas de croisement.** Les modèles entraînés égalent ou battent le modèle de base à chaque
k. Le modèle de base a juste au moins une fois en 128 essais sur chacune des 500 additions
de test, et chaque modèle entraîné aussi : aucune addition n'est perdue. Le test ne peut
pas montrer de croisement ici, pour une raison simple : à k = 16, le modèle de base est
déjà à 99.56%, il ne reste donc pas de place au-dessus de lui. Sur cette tâche, le modèle
de base « connaît » chaque réponse ; le RL lui a fait dire la bonne en premier. Cela
s'accorde avec la lecture de Yue et al., celle d'un resserrement (le gain est dans le
choix, pas dans de nouvelles réponses), sans mettre à l'épreuve leur affirmation que
quelque chose se perd. Pour la tester, il faut une tâche plus difficile, où le modèle de
base rate certaines additions même à grand k.

**Deux témoins avec des récompenses à pile ou face.** Si la récompense ne porte aucune
information, le RL aide-t-il encore ? R. Shao et al. (2025 ; pas le Shao de l'article de
GRPO) ont fait gagner 21.4 points sur MATH-500, un test de 500 problèmes de maths de
concours, à un modèle de maths Qwen2.5 avec des récompenses aléatoires, contre 29.1 avec
les vraies, et en ont trouvé la cause dans l'écrêtage de GRPO, qui favorise ce que le
modèle fait déjà souvent ; d'autres familles de modèles n'ont rien gagné. Nos témoins
distribuent des 1 au hasard, au vrai taux de réussite du lot : ils donnent donc autant de
1 que le vérificateur en donnerait, aux réponses fausses aussi souvent qu'aux justes :

- **random** (récompense aléatoire) : GRPO, un pas par lot, comme plus haut ;
- **random_clip** (la même, avec écrêtage) : GRPO avec 4 pas d'Adam par lot et l'écrêtage de PPO à 0.2, le réglage où Shao et al. voient l'écrêtage à l'œuvre.

Aucun des deux n'aide. Les deux démolissent le modèle : pass@1 tombe de 59.1% à 4.6%
(de 2.0 à 9.2 selon la graine) et à 2.4% (de 1.0 à 4.6), et la KL au modèle de base grimpe à 12.8
et à 24.6 nats par réponse, neuf à dix-huit fois celle des exécutions à vraie récompense.
Les avantages tirés à pile ou face ont une moyenne nulle sur de nombreux tirages, mais
chaque pas reste un pas d'Adam entier dans une direction aléatoire, et rien ne ramène le
modèle en arrière : pas de pénalité KL et, contrairement aux exécutions à vraie
récompense, presque aucun groupe à scores tous égaux au départ (2% des groupes au pas 0,
contre 17%) pour amortir les pas. Les dégâts se nourrissent ensuite d'eux-mêmes : quand
le modèle empire, le taux du tirage baisse avec le vrai taux, et plus de groupes ont 0
partout. Nous y voyons une marche aléatoire ; nous n'avons pas testé cette lecture.

**Écrit avant les exécutions**
([`results/expectations.json`](results/expectations.json)) : six prévisions sur huit
tenues. Les deux manquées sont celles des témoins à récompenses aléatoires (E6, E7). Nous
pensions que le tirage à pile ou face laisserait le modèle près du modèle de base, et il
l'a démoli. Les [notes de labo](#notes-de-labo) font le bilan de chaque prévision et
disent ce que nous avions vu avant de les écrire.

Rien n'a été changé après les exécutions. Ce sont les deux prévisions manquées qui
apprennent le plus : sur ce modèle, une récompense qui ne suit pas la vérité ne laisse pas
le modèle tranquille ; elle le démolit. Cela s'accorde avec la remarque de Shao et al.
eux-mêmes, que le gain dû aux récompenses aléatoires dépend du modèle ; cela ne dit pas
pourquoi leur modèle Qwen a gagné.

**Ce que cela montre, et ce que cela ne montre pas.** Une seule tâche, un seul petit modèle, un
seul taux d'apprentissage, 3 graines. Cela montre, sur un modèle dont chaque chiffre est de nous,
qu'une récompense de vérificateur peut faire monter pass@1 de 35 points surtout par
le choix d'un style que le modèle de base avait déjà, que RLOO et Dr. GRPO coïncident
avec Adam, et que la moyenne sur la longueur de GRPO laisse des réponses fausses plus
longues. Cela ne met pas le croisement à l'épreuve, et ne dit pas comment tout cela passe
à l'échelle de modèles à des milliards de poids.

## 4 · À la manière des bibliothèques

[`src/library.py`](python/src/library.py) lance la même recette avec le `GRPOTrainer` de
TRL et un adaptateur LoRA (module 06 : de petites matrices de rang faible entraînées à
côté de poids gelés ; rang 16 sur chaque matrice d'attention et de MLP) sur
SmolLM2-360M-Instruct, le modèle de chat des modules 05 et 17, en bfloat16 sur le GPU. Le
prompt est un tour de chat, `What is 374+485? Reply with the number
only.` (« Combien font 374+485 ? Réponds par le nombre seulement. ») ; les additions sont tirées de la même
façon, et les 200 additions de test sont les 200 premières des 500 de la section 1. Les
réglages suivent la section 2 là où TRL le permet : `loss_type="grpo"`,
`scale_rewards="group"`, `beta=0` (pas de pénalité KL), 8 réponses par addition à
température 1, 4 additions par pas, 120 pas, taux 10⁻⁴, réponses coupées à 16 tokens. Le
vérificateur est une simple fonction Python que TRL appelle avec chaque lot de réponses.

**Il a fallu changer le vérificateur une fois.** Le modèle ignore la consigne « number
only » (le nombre seulement) et répète la question : `865 + 673 = 1548`. Un premier
vérificateur lisait le premier nombre de la réponse : il lisait donc la question, et
donnait au modèle non entraîné 0.0% en glouton
(`results/library_base_first_number.json`). Le vérificateur lit maintenant le dernier
nombre. Deux morceaux d'entraînement avaient commencé avec le premier vérificateur (l'un
des deux en float32, avant le passage à bfloat16) ; nous les avons arrêtés et supprimés
tous les deux. Le module garde les deux évaluations du modèle non entraîné. Un programme
de récompense est du code, et il lui faut des tests comme à tout autre code :
`tests/test_solutions.py` le vérifie sur des réponses écrites à la main.

![Récompense du vérificateur pendant l'entraînement ; pass@k avant et après, avec l'exactitude gloutonne avant](figures/library.png)

| SmolLM2-360M-Instruct, 200 additions de test, 16 échantillons chacune | Avant | Après 120 pas |
|---|---|---|
| pass@1 (un échantillon, température 1) | 22.1% | 78.8% |
| pass@4 | 59.9% | 86.9% |
| pass@16 | 91.0% | 91.0% |
| Glouton | 68.5% | 80.5% |
| Longueur des réponses, en tokens | 11.4 | 14.5 |
| Additions justes au moins une fois sur 16, seulement avant / seulement après | 16 | 16 |

L'entraînement a pris 15.0 minutes en quatre morceaux ; la récompense de lot est passée de
18% au pas 5 à 92% en moyenne sur les pas 105 à 120 (`results/library_train.json`).

Ce que montre l'exécution :

- **L'essentiel du gain de pass@1 comble l'écart entre l'échantillonnage et le décodage glouton.** Échantillonné à température 1, le modèle non entraîné a juste 22.1% du temps ; en glouton, 68.5%. Avec l'entraînement, la réponse la plus probable est passée de 68.5% à 80.5% d'additions justes, et les échantillons se sont mis d'accord avec elle.
- **À k = 16, les deux se rejoignent : 91.0% chacun.** 16 additions que le modèle de base avait justes au moins une fois sur 16 ne le sont plus jamais après l'entraînement, et 16 autres le deviennent. C'est le resserrement que décrivent Yue et al., à petite échelle, compensé ici par autant de gains ; 200 additions et une graine sont trop peu pour dire quel côté l'emporte.
- **Le format a bougé aussi.** Après l'entraînement, les réponses gloutonnes se lisent `865 + 673 = 1538.` : la même forme, la bonne somme plus souvent.

La section 2 a fait à la main ce que `GRPOTrainer` fait ici : échantillonner un groupe,
appeler la fonction de récompense, normaliser à l'intérieur du groupe, pondérer la
log-probabilité de chaque token. TRL ajoute la mise en lots, la génération, LoRA, les
journaux et la reprise à partir de checkpoints, et nomme chaque choix de la section 2 dans
sa configuration : `loss_type="dr_grpo"` avec `scale_rewards="none"` donnerait Dr. GRPO.

## Lancer

Reconstruis le modèle de base, chaque exécution et chaque chiffre (environ 50 minutes
d'exécutions par morceaux, sur le CPU) :

```bash
uv run python src/sft.py
```

```bash
uv run python src/rl.py --base
```

```bash
uv run python src/rl.py --all
```

Répète la dernière commande jusqu'à ce qu'elle affiche `remaining: 0` ; elle saute les
exécutions dont le fichier existe. Fais ensuite le bilan des exécutions et redessine :

```bash
uv run python src/analyse.py --figures
```

À la manière des bibliothèques, avec moins de cinq minutes par commande ; répète `train`
jusqu'à ce qu'elle affiche `remaining steps: 0` :

```bash
uv run python src/library.py base
```

```bash
uv run python src/library.py train
```

```bash
uv run python src/library.py after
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
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer, et tourne en une seconde, sans entraînement.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_advantages.py`** : écris les trois avantages et affiche-les pour
  quatre groupes. Prédis d'abord ce que reçoit, sous chaque règle, la seule réponse juste
  d'un groupe de 8.
- **(b) `exercise_b_pass_at_k.py`** : écris le pass@k sans biais et sa courbe sur les 500
  additions de test ; affiche-la pour le modèle de base et pour chaque exécution de graine
  0, et compare avec le tableau de la section 3.
- **(c) `exercise_c_loss.py`** : écris comment la perte additionne les caractères d'une
  réponse, des deux façons. Prédis d'abord de combien la poussée sur chaque caractère
  d'une réponse de 28 caractères est plus petite avec GRPO.

## Tests

```bash
uv run pytest
```

37 tests, quelques secondes, sans entraînement. Ils vérifient la tâche et les deux
vérificateurs sur des cas écrits à la main, nos solutions face à `src/`, chaque pass@k
face aux décomptes par addition, le résumé face aux exécutions, le budget du portable, et
l'explorable face aux résultats.

## Pour aller plus loin

- Ajoute une pénalité KL au bras à récompenses aléatoires (β = 0.04, comme dans DeepSeekMath)
  et regarde si elle retient le modèle près du modèle de base. Écris d'abord ce que tu
  prévois.
- Rends la tâche plus difficile (des additions à 4 chiffres, ou un modèle de base arrêté
  plus tôt), pour que le modèle de base rate certaines additions même à k = 128, et cherche
  de nouveau le croisement.
- Entraîne sur une seule addition, comme le font Wang et al. (2025) avec un seul problème
  de maths, et mesure pass@1 sur les 500 additions de test.
- Donne au style détaillé sa propre récompense et regarde si les étapes deviennent plus
  exactes, ou seulement plus longues.

## Bilan : tu sais maintenant…

- écrire une récompense de vérificateur et les trois avantages de groupe ;
- dire pourquoi un groupe entièrement juste n'apprend rien au modèle, et ce que cela fait vers la fin de l'entraînement ;
- dire pourquoi RLOO et Dr. GRPO sont une seule méthode avec Adam, et ce que fait la moyenne sur la longueur de GRPO ;
- lire pass@k face à pass@1 et dire ce que signifierait un croisement, et quand un test ne peut pas en montrer ;
- dire pourquoi un témoin à récompenses aléatoires compte, et ce qu'il a montré ici ;
- lancer GRPO avec TRL et LoRA, et lire ses journaux.

## Suite

Le [module 35](../35-evolution-with-an-llm-mutator/README.md) garde le vérificateur et
abandonne les mises à jour des poids : un modèle de langage propose des programmes, et seul
le décompte du vérificateur décide lesquels survivent.

## Liens

- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024), qui introduit GRPO
- Ahmadian et al., [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740) (2024), RLOO
- Liu et al., [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (2025), Dr. GRPO
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- Yue et al., [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (2025)
- Liu et al., [ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models](https://arxiv.org/abs/2505.24864) (2025), qui contredit Yue et al.
- Shao et al., [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947) (2025)
- Wang et al., [Reinforcement Learning for Reasoning in Large Language Models with One Training Example](https://arxiv.org/abs/2504.20571) (2025)
- Wang et al., [Tina: Tiny Reasoning Models via LoRA](https://arxiv.org/abs/2504.15777) (2025)
- Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (2021), l'estimateur sans biais de pass@k
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017), l'écrêtage
- [GRPOTrainer de TRL](https://huggingface.co/docs/trl/grpo_trainer) · [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

## Notes de labo

### Le bilan des prévisions

**Écrit avant les exécutions** ([`results/expectations.json`](results/expectations.json),
bilan dans `results/rl.json` → `expectations_met`). Avant de les écrire, nous avions vu le
modèle de base et deux essais pilotes de GRPO, graine 0, qui ont servi à choisir le taux
d'apprentissage (3 × 10⁻⁴ déplaçait la politique de 0.9 nat en un pas ; 5 × 10⁻⁵ non) ;
les deux essais ont été supprimés.

| | Prévision | Résultat |
|---|---|---|
| E1 | chaque bras à vraie récompense atteint pass@1 ≥ 85%, avec chaque graine | tenue : 93.9% au moins |
| E2 | RLOO et Dr. GRPO finissent à 2 points au plus l'un de l'autre | tenue : 94.9% et 94.9% |
| E3 | les réponses fausses de GRPO sont plus longues que celles de Dr. GRPO de ≥ 1 caractère | tenue : 26.4 contre 24.2 |
| E4 | part de réponses détaillées au-dessus de 90% dans chaque exécution à vraie récompense | tenue : 98.1% au moins |
| E5 | pas de croisement ; au plus 5 additions perdues par exécution | tenue, mais le test ne laissait pas de place (voir plus haut) |
| E6 | random : pass@1 à moins de 5 points de 59.1%, KL sous 0.3 | **manquée** : 4.6%, KL 12.8 |
| E7 | random_clip : le style direct, plus probable, progresse ; pass@1 baisse de 0 à 10 points | **manquée** : part de réponses détaillées de 32% à 98% selon la graine, pass@1 2.4% |
| E8 | KL au modèle de base au-dessus de 1 nat dans chaque exécution à vraie récompense | tenue : 1.32 au moins |
