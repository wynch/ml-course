<!-- i18n: source=README.md sha256=e251af5ece04 -->
# Module 24 : Apprentissage par renforcement

Jusqu'ici, chaque apprenant s'ajustait à des données réunies avant
l'entraînement : des exemples étiquetés, du texte brut, des images sans
étiquettes (module 16), ou les choix d'un juge entre deux réponses (module 17).
Ici, l'apprenant agit, et le monde répond par un nombre, la récompense. Personne
ne dit quelle action était la bonne ; l'apprenant doit essayer des choses et
garder ce qui paie.

**Parcours 9 · Agir et planifier** demande : *Comment un apprenant progresse-t-il
sans étiquettes : par la récompense, par un modèle de son monde, ou par un
programme qui vérifie son travail ?* Ce module apprend par la seule récompense ;
le module 25 donne à l'agent un modèle de son monde, s'en sert pour planifier, et
découvre que ce modèle peut laisser l'agent de côté ; le module 26 entraîne un
modèle de langage contre un programme qui vérifie sa réponse ; le module 35 garde
le vérificateur et abandonne les mises à jour des poids ; le module 36 confronte
un modèle de langage à un noyau de preuve, seul et en essaim ; le module 31
apprend un modèle du monde à partir de pixels et demande ce qui corrige l'échec du
module 25. Deux fils alternent : les modèles du monde (25, puis 31) et les
vérificateurs (26, puis 35, puis 36).

Ce module construit quatre apprenants de zéro, chacun un cran au-dessus du
précédent, tous sur le CPU et sans bibliothèque de RL :

1. **Les bandits** : un seul choix, répété : ε-glouton (ε-greedy), UCB1 et échantillonnage de Thompson, regret sur 10 000 tirages, 20 graines.
2. **Le Q-learning tabulaire** : une grille de 10 × 10 avec des murs, nombre de déplacements jusqu'au but sur 300 épisodes, 20 graines.
3. **REINFORCE** sur CartPole, écrit à la main à partir de ses équations du mouvement, 3 graines.
4. **PPO** sur le même CartPole, 3 graines, avec son écrêtage (clip) montré à l'œuvre.

Chaque nombre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

C'est le premier module du parcours 9, **Agir et planifier**. Ensuite, le
[module 25](../25-world-models-and-planning/README.md) donne à l'agent un modèle
de son monde et s'en sert pour planifier.

**🕹 Interactif :** [Apprentissage par renforcement](../../explorables/24-reinforcement-learning.html) :
joue au bandit à la main contre les trois règles ; rejoue un épisode de CartPole
après entraînement ; parcours les courbes d'entraînement et l'écrêtage.

**✅ Quiz :** [10 questions](../../quizzes/24.html) : teste-toi une fois que tu as lancé les scripts.

## Objectifs

À la fin, tu sauras :

- dire ce que mesure le regret, et pourquoi explorer sans fin le fait croître en ligne droite ;
- écrire ε-glouton, UCB1 et l'échantillonnage de Thompson pour un bandit de Bernoulli ;
- écrire la mise à jour du Q-learning et comparer une valeur apprise à un parcours en largeur ;
- écrire les équations du mouvement de CartPole et comparer un pas à une valeur calculée à la main ;
- écrire REINFORCE : la log-probabilité de chaque action, pondérée par le retour qui l'a suivie ;
- écrire l'objectif écrêté de PPO, et dire quand l'écrêtage supprime le gradient ;
- lire trois graines comme un intervalle, et non une exécution comme un résultat.

## Mise en place

```bash
cd modules/24-reinforcement-learning/python
```

```bash
uv sync
```

Rien n'est téléchargé. Chaque apprenant et chaque environnement est écrit ici ;
`torch` porte les deux petits réseaux de politique.

**Le garde-fou du portable.** Chaque script importe `src/common.py` avant torch. Ce
fichier fixe `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` :
une exécution qui grossit trop s'arrête avec une erreur au lieu de pousser le Mac
dans le swap. Rien ici ne touche au GPU : les réseaux ont moins de 5 000 poids
chacun, et un pas sur le CPU coûte moins que ne coûterait le transfert des données. Chaque
script note son temps et son pic de mémoire dans son fichier de résultats :

| Script | Minutes | Pic de RSS |
|---|---|---|
| `src/bandits.py` | 0.01 | 0.22 Go |
| `src/qlearning.py` | 0.03 | 0.20 Go |
| `src/reinforce.py` | 0.75 | 0.31 Go |
| `src/ppo.py` | 0.37 | 0.30 Go |
| `src/ppo.py --lr 2.5e-3 --name ppo_fast` | 0.38 | 0.30 Go |
| `src/ppo.py --lr 2.5e-3 --no-clip --name ppo_fast_noclip` | 0.36 | 0.30 Go |

Le pic de mémoire du pilote MPS est de 0 dans chaque exécution.

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1, un seul thread CPU pour torch.

## 1 · Les bandits

Un bandit est une rangée de machines à sous. Tire un bras : il paie 1 avec la
probabilité propre à ce bras, sinon 0. Les cinq bras d'ici paient avec des
probabilités de 0.2, 0.4, 0.5, 0.6 et 0.7 ; le joueur ne sait pas quel bras est
lequel. À chaque tirage, il doit choisir entre le bras qui a le mieux payé
jusque-là (exploiter) et un bras qu'il connaît moins (explorer).

Le **regret** note ce choix. Après t tirages, c'est la somme, sur ces tirages, de
(probabilité du meilleur bras − probabilité du bras tiré) : le nombre attendu de
gains perdus face à un joueur qui aurait connu le meilleur bras dès le départ. (Nous
additionnons des probabilités, pas les résultats réels des pièces : la chance
n'entre pas dans le score.) Tirer au hasard perd 0.7 − 0.48 = 0.22 par tirage,
donc 2 200 sur 10 000 tirages.

`src/bandits.py` écrit trois règles :

```
ε-greedy   with probability 0.1 a random arm; else the best average so far
UCB1       each arm once; then argmax of  mean + sqrt(2 ln t / n)
Thompson   draw p̃ ~ Beta(1 + wins, 1 + losses) for each arm; pull the largest p̃
```

UCB1 (Auer, Cesa-Bianchi et Fischer, 2002) ajoute un bonus, grand pour un bras
tiré seulement quelques fois (n petit) sur les t tirages faits jusque-là, et qui
diminue quand n augmente. L'échantillonnage de Thompson (Thompson, 1933) garde une
croyance sur la probabilité de chaque bras et agit d'après une seule valeur
échantillonnée dans cette croyance : un bras dont il est peu sûr l'emporte donc de
temps en temps.

Chacune des 20 graines mélange les bras et a ses propres pièces. Les quatre
joueurs (les trois règles et un joueur au hasard) voient les mêmes pièces : le
bras a, au tirage t, paie si u[t, a] < p[a], avec une seule table u partagée par
graine.

![Regret sur 10 000 tirages, 20 graines : médiane et intervalle, échelles linéaire et log–log](figures/bandits.png)

| Règle | Regret après 10,000 tirages, médiane (intervalle sur 20 graines) | Regret à 1,000 tirages, médiane | Meilleur bras, 1,000 derniers tirages, médiane | Tirages du bras 0.6, médiane |
|---|---|---|---|---|
| au hasard | 2,207 (2,181–2,231) | 219 | 20.3% | 1,993 |
| ε-glouton, ε 0.1 | 237 (213–439) | 39 | 92.2% | 291 |
| UCB1 | 228 (185–279) | 80 | 95.4% | 957 |
| Thompson | 43 (24–89) | 25 | 99.6% | 160 |

Ce que disent les nombres :

- **ε-glouton n'arrête jamais d'explorer.** Une fois qu'il connaît le meilleur
  bras, il en tire encore un au hasard 10% du temps, ce qui coûte
  0.1 × 0.22 = 0.022 par tirage. Sur les 5 000 derniers tirages, son regret a
  augmenté de 110, comme ce taux le prédit (5 000 × 0.022 = 110).
- **UCB1 explore de moins en moins** : sur les 5 000 derniers tirages, son regret a
  augmenté de 47. Pourtant il dépense beaucoup au début. Son plus gros coût est le
  bras 0.6, à 0.1 seulement du meilleur : 957 tirages, soit environ 96 de ses 228.
  Du tirage 10 au tirage 9 325, le regret médian d'UCB1 sur 20 graines est
  au-dessus de celui d'ε-glouton ; à partir du tirage 9 350, il est en dessous
  (nous avons enregistré chaque tirage jusqu'à 100, puis un sur 25). À 10 000, les
  deux intervalles se chevauchent. D'après les pentes, UCB1 devrait creuser
  l'écart ; nous n'avons pas lancé d'exécution plus longue pour le vérifier.
- **Thompson** a le regret médian le plus bas à chaque point enregistré à partir du
  tirage 75, et son intervalle sur 20 graines, 24–89, est en dessous de ceux des
  deux autres.
- L'intervalle d'ε-glouton est le plus large, 213–439 ; nous n'avons pas examiné sa
  pire graine.

Jusqu'où le regret peut-il descendre ? Lai et Robbins (1985) ont prouvé que toute
règle qui marche sur tous les bandits de ce type doit, quand t croît sans limite,
perdre au moins environ C · ln t, où C est la somme, sur les bras perdants, de
(écart) / KL(p, p_best), et où KL est la divergence de Kullback–Leibler entre deux
pièces. Pour ces bras, C = 9.2, donc C ln 10 000 = 85. La médiane de Thompson, 43,
est sous cette ligne. Cela ne contredit rien : la borne parle du long terme, et dit
peu de chose sur 10 000 tirages.

Un seul jeu de cinq bras et un seul ε : une démonstration, pas une mesure.

## 2 · Le Q-learning tabulaire

Le bandit n'avait qu'un état. Une grille en a beaucoup, et une action change l'état
qui vient ensuite. `src/qlearning.py` construit une grille de 10 × 10 : départ en
haut à gauche, but en bas à droite, deux murs percés chacun d'une ouverture, si bien
que le chemin court serpente par les deux ouvertures. Quatre déplacements ; un
déplacement vers un mur ou hors de la grille laisse l'agent où il est. Chaque
déplacement coûte 1 (récompense −1), sans actualisation : la valeur d'une case sous
la meilleure politique est donc l'opposé de son nombre de déplacements jusqu'au but.
Un parcours en largeur (BFS) donne ce nombre exactement ; le plus court chemin
depuis le départ prend 36 déplacements. L'itération sur les valeurs, sur la même
grille, donne les mêmes valeurs pour chaque case, ce qui vérifie le code de la
grille.

Le Q-learning (Watkins, 1989) tient une table Q(case, déplacement) et, après chaque
déplacement, rapproche un peu une entrée de ce qu'il vient de voir :

```
Q(s, a) ← Q(s, a) + α · (r + max over a' of Q(s', a') − Q(s, a))       α = 0.5
```

Il choisit ses déplacements de façon ε-gloutonne (ε 0.1) et part de Q = 0 partout.
Comme chaque déplacement coûte 1, un déplacement jamais essayé paraît meilleur que
tous ceux déjà essayés : partir de 0 pousse l'agent vers ce qu'il n'a pas essayé.

![Déplacements par épisode sur 300 épisodes, 20 graines ; valeurs apprises et chemin glouton de la graine 0](figures/qlearning.png)

| | Médiane sur 20 graines | Intervalle |
|---|---|---|
| Déplacements dans l'épisode 1 | 640.5 | 438–978 |
| Déplacements en moyenne, 50 derniers épisodes | 40.0 | 39.6–40.7 |
| Longueur du chemin glouton | 36 dans 20 graines sur 20 | |
| Cases où le déplacement glouton est l'un des meilleurs | 100% | 100% pour chaque graine |

La courbe d'entraînement se stabilise près de 40 déplacements, au-dessus des 36 du
plus court chemin : les 10% de déplacements au hasard coûtent encore quelques
détours par épisode. Suivre la table de façon gloutonne, sans déplacement au hasard,
donne le plus court chemin dans 20 graines sur 20, et le déplacement glouton est l'un
des meilleurs dans chaque case libre pour chaque graine. Le long du chemin glouton,
max Q est à moins de 0.083 de l'opposé de la distance BFS. Ici, le résultat de chaque
déplacement est certain, et avec α 0.5 chaque mise à jour ne fait faire à Q que la moitié du
chemin vers sa cible : après 300 épisodes, il reste une petite erreur. Plus
d'épisodes devraient la réduire ; nous ne les avons pas lancés.

Une seule grille et un seul ε : une démonstration, pas une mesure.

## 3 · CartPole, à la main, et REINFORCE

### L'environnement

Une perche tient debout sur un chariot qui roule le long d'un rail. À chaque pas
(0.02 s), l'agent pousse le chariot vers la gauche ou vers la droite avec 10 N. La
récompense est de 1 par pas ; l'épisode se termine quand la perche penche de plus de
12°, quand le chariot quitte le rail (|x| > 2.4 m), ou après 500 pas. Une politique
qui n'échoue jamais obtient 500.

`src/cartpole.py` l'écrit à partir des équations de Barto, Sutton et Anderson
([Neuronlike adaptive elements that can solve difficult learning control
problems](https://doi.org/10.1109/TSMC.1983.6313077), 1983), avec leurs deux
termes de frottement mis à 0. Pour un état (x, ẋ, θ, θ̇), où θ est l'angle de la
perche par rapport à la verticale et F = ±10 N :

```
temp = (F + m·l·θ̇²·sin θ) / (M + m)
θ̈    = (g·sin θ − cos θ · temp) / (l · (4/3 − m·cos²θ / (M + m)))
ẍ    = temp − m·l·θ̈·cos θ / (M + m)

x ← x + τ·ẋ,   ẋ ← ẋ + τ·ẍ,   θ ← θ + τ·θ̇,   θ̇ ← θ̇ + τ·θ̈        (Euler, τ = 0.02 s)
```

| Constante | Valeur |
|---|---|
| g | 9.8 m/s² |
| M, masse du chariot | 1.0 kg |
| m, masse de la perche | 0.1 kg |
| l, la moitié de la longueur de la perche | 0.5 m |
| F | ±10 N |
| τ | 0.02 s |
| limites | 12° (0.2094 rad), 2.4 m, 500 pas |
| départ | chacun des quatre nombres uniforme dans [−0.05, 0.05] |

Les constantes, les limites, l'ordre d'Euler et l'état de départ sont ceux de
CartPole-v1 dans Gymnasium (Towers et al., [arXiv:2407.17032](https://arxiv.org/abs/2407.17032),
2024), le successeur maintenu du gym d'OpenAI, qui avait repris la dynamique du code
C écrit par Sutton pour l'article de 1983. Florian
([Correct equations for the dynamics of the cart-pole
system](https://coneural.org/florian/papers/05_cart_pole.pdf), 2007) signale une
erreur dans le terme de frottement de l'article ; avec un frottement de 0, comme
ici, elle est sans effet.

Trois tests de `tests/test_cartpole.py` vérifient le code :

- **Un pas depuis le repos, à la main.** Pousse à droite depuis (0, 0, 0, 0) : temp =
  100/11, θ̈ = −600/41, ẍ = 400/41, donc après un pas ẋ = 8/41 = 0.19512 m/s
  et θ̇ = −12/41 = −0.29268 rad/s, x et θ valant toujours 0. Le code donne ces
  valeurs à 10⁻¹⁵ près. Pousser le chariot à droite fait pencher la perche à gauche.
  Les fractions découlent des seules équations ; nous n'avons pas lancé Gymnasium
  pour comparer, puisque le module n'utilise aucune bibliothèque de RL.
- **Un calcul indépendant.** Les deux équations d'Euler–Lagrange d'un chariot
  portant une tige uniforme, résolues comme un système linéaire 2 × 2 en 200 états
  tirés au hasard, donnent la même chose que la forme close ci-dessus à 10⁻¹⁰ près.
- Les limites terminent un épisode là où elles le doivent, et la copie vectorisée
  qu'utilise PPO avance exactement comme la version simple.

### REINFORCE

La politique est un réseau, 4 → 64 → 2 avec tanh, qui donne la probabilité de chaque
poussée. REINFORCE (Williams, 1992) joue un épisode avec elle, puis rend chaque
action jouée plus probable, en proportion du retour qui l'a suivie :

```
G_t  = r_t + γ·r_{t+1} + γ²·r_{t+2} + …                  γ = 0.99
loss = − Σ_t log π(a_t | s_t) · (G_t − mean G) / std G
```

Soustraire le retour moyen de l'épisode et diviser par sa dispersion est une astuce
courante qui garde une taille de pas régulière. Ce n'est pas la référence (baseline)
des manuels, qui ne doit pas dépendre de l'action qu'elle sert à noter ; ici, la
moyenne et la dispersion viennent des actions du même épisode, donc l'estimation est
biaisée. Cela change aussi ce qui est appris. Avec une récompense de 1 par pas, G_t
baisse le long de chaque épisode : les premières actions sont poussées vers le haut
et les dernières, juste avant la fin, vers le bas, quelle que soit la longueur de
l'épisode. Un épisode coupé à 500 pas reçoit le même traitement, alors que rien n'a
échoué. Liu et al. ([Dr.
GRPO](https://arxiv.org/abs/2503.20783), 2025) ont constaté que la division de GRPO
par la dispersion de son groupe biaise aussi ses mises à jour, et l'ont supprimée.
`src/reinforce.py` utilise Adam avec un taux de 0.01 et tourne pendant 200 000 pas
d'environnement par graine. Nous avons pris ce taux dans la pratique courante, sans
le régler.

![Retour au fil de l'entraînement, REINFORCE et PPO, 3 graines chacun](figures/cartpole.png)

| Graine | Épisodes | Premier épisode de 500 pas, au pas | 20 derniers épisodes, retour moyen | Politique gloutonne, moyenne de 20 épisodes de test |
|---|---|---|---|---|
| 0 | 568 | 9,781 | 121.0 | 121.2 |
| 1 | 595 | 7,804 | 260.2 | 500.0 |
| 2 | 824 | 13,684 | 337.6 | 500.0 |

Les trois graines ont atteint un épisode de 500 pas en 13 684 pas au plus, et deux ont
fini avec une politique gloutonne qui tient la perche pendant les 500 pas dans chacun
des 20 épisodes de test. Pas la graine 0 : après de longues périodes à 500, ses
retours ont chuté, et sa politique gloutonne finale tient environ 121 pas. La moyenne
sur 20 épisodes de la graine 2 a chuté elle aussi, jusqu'à 75 à un moment, puis est en
partie remontée. Le pas de REINFORCE suit les retours bruités d'un seul épisode, et
rien n'empêche un mauvais pas de défaire une bonne politique. C'est le problème que
l'écrêtage de PPO est censé corriger. La poussée vers le bas des derniers pas des
épisodes coupés contribue-t-elle à la chute de la graine 0 ? Nous ne l'avons pas
testé ; une exécution qui saute ces pas le dirait.

Le test glouton (toujours la poussée la plus probable, 20 épisodes par graine) mesure
la politique finale ; la courbe d'entraînement mesure la politique qui échantillonne,
pendant qu'elle apprend. Les deux peuvent différer.

## 4 · PPO

PPO (Schulman et al., [Proximal Policy Optimization
Algorithms](https://arxiv.org/abs/1707.06347), 2017) ajoute trois choses à
REINFORCE. Un second réseau, le critique, apprend la valeur de chaque état : une
action est donc jugée sur ce qu'elle a fait de mieux que prévu (l'avantage A, tiré de
GAE avec λ 0.95). Chaque lot (batch) d'expérience sert à plusieurs pas de gradient, et
non à un seul. Et pour empêcher ces pas de déplacer la politique trop loin, PPO écrête
le rapport entre la nouvelle probabilité et l'ancienne :

```
ρ = π_new(a | s) / π_old(a | s)
L = mean( min( ρ·A,  clip(ρ, 1 − 0.2, 1 + 0.2)·A ) )
```

Quand A > 0, faire monter ρ au-delà de 1.2 ne rapporte rien, donc le gradient cesse de
le pousser vers le haut ; quand A < 0, faire descendre ρ sous 0.8 ne rapporte rien. Un
échantillon parti dans le mauvais sens garde son gradient. La **fraction écrêtée**
(clip fraction) est la part des échantillons dont le rapport est sorti de [0.8, 1.2]
pendant une mise à jour. Un échantillon peut y être compté et garder son gradient :
avec A > 0 et ρ = 0.7, c'est le terme non écrêté qui est le plus petit.

`src/ppo.py` suit les réglages par défaut du `ppo.py` de CleanRL pour CartPole
(Huang et al., [CleanRL](https://github.com/vwxyzjn/cleanrl), 2022) : 4
environnements × 128 pas par lot, 4 époques de 4 mini-lots, Adam à 2.5 ×
10⁻⁴ qui descend linéairement jusqu'à 0, bonus d'entropie de 0.01, poids de 0.5 pour
la perte de valeur, norme du gradient limitée à 0.5, deux couches tanh de 64 unités
pour l'acteur et pour le critique. Deux changements : le budget est de 200 000 pas,
le même que celui de REINFORCE, et non les 500 000 de CleanRL ; et la perte du
critique n'est pas écrêtée.

| Réglage | Graine | Premier épisode de 500 pas, au pas | 20 derniers épisodes, moyenne | Politique gloutonne, moyenne de 20 épisodes de test | Fraction écrêtée, moyenne sur l'exécution |
|---|---|---|---|---|---|
| taux 2.5 × 10⁻⁴ (CleanRL) | 0 | 23,332 | 500.0 | 500.0 | 0.04% |
| | 1 | 23,292 | 178.7 | 190.2 | 0.05% |
| | 2 | 18,640 | 472.6 | 500.0 | 0.08% |
| taux 2.5 × 10⁻³ | 0 | 8,864 | 500.0 | 500.0 | 4.6% |
| | 1 | 4,852 | 500.0 | 500.0 | 4.0% |
| | 2 | 7,720 | 500.0 | 500.0 | 3.6% |
| taux 2.5 × 10⁻³, sans écrêtage | 0 | 6,136 | 9.1 | 9.7 | 5.7% |
| | 1 | 7,984 | 190.1 | 189.4 | 15.2% |
| | 2 | 10,496 | 108.9 | 110.8 | 13.9% |

Au taux de CleanRL, PPO a appris plus lentement que REINFORCE ici : en 200 000 pas,
seule la graine 0 a vu sa moyenne sur 20 épisodes atteindre 500 (à 160 000 pas), et la
graine 1 a fini avec une politique gloutonne qui tient environ 190 pas. Son écrêtage
n'a presque jamais agi : en moyenne, 0.04–0.08% des échantillons sont sortis de
[0.8, 1.2]. Avec un taux si petit, quatre époques déplacent à peine la politique, et
l'écrêtage n'a rien à arrêter. CleanRL tourne pendant 500 000 pas ; pas nous.

Nous avons donc ajouté deux exécutions, après avoir vu celle-là : le même PPO à dix
fois ce taux, avec et sans l'écrêtage. Nous n'avons essayé que ce taux-là. Avec
l'écrêtage, la moyenne sur 20 épisodes des trois graines a atteint 500 entre 40 000 et
60 000 pas et y a fini, et la politique gloutonne a tenu la perche 500 pas dans les
60 épisodes de test. Environ 4% des échantillons sont sortis de la bande lors d'une
mise à jour moyenne. Sans l'écrêtage, chaque graine a aussi atteint tôt un épisode de
500 pas, puis s'est effondrée : les moyennes sur 20 épisodes finissent à 9, 190 et 109,
et la politique gloutonne de la graine 0 tient environ 10 pas, à peu près comme le
réseau non entraîné, qui pousse à droite à chacun des 8 pas de son épisode enregistré.

![PPO à deux taux d'apprentissage, avec et sans l'écrêtage : retour, fraction écrêtée, dispersion du rapport](figures/ppo_clip.png)

Le graphique de droite montre pourquoi. Dans les 100 premières mises à jour de la
graine 0, sans l'écrêtage, environ 11% des échantillons ont fini une mise à jour avec
un rapport sous 0.525 et environ 5% au-dessus de 1.475 : une seule mise à jour changeait
certaines probabilités d'action d'environ la moitié ou plus. Avec l'écrêtage, moins de
0.5% des échantillons sont allés aussi loin. La fraction écrêtée tombe à 0 vers la fin
de chaque exécution parce que le taux y descend à 0. (Sans l'écrêtage, la « fraction
écrêtée » compte les échantillons qui auraient été écrêtés.)

Au taux le plus élevé, l'écrêtage était la seule différence entre les deux réglages :
avec lui, les trois graines ont fini à 500 ; sans lui, les trois se sont effondrées.
Les exécutions sans écrêtage limitaient quand même la norme du gradient à 0.5 et
laissaient quand même le taux descendre à 0 ; les deux limitent aussi la taille du pas.
Un seul taux et trois graines : cela s'accorde avec la raison d'être de PPO, mais ne la
prouve pas en général.

Trois graines et un seul budget par réglage, et un taux de REINFORCE non réglé : cette
section montre ce que fait chaque méthode sur une tâche, pas laquelle est la
meilleure. Une démonstration, pas une mesure.

**Où cela mène.** Les modèles de langage sont maintenant affinés avec le même gradient
de politique. Chaque prompt est un état, chaque réponse une action, et un vérificateur
ou un modèle de récompense donne la récompense. GRPO (Shao et al.,
[arXiv:2402.03300](https://arxiv.org/abs/2402.03300), 2024) abandonne le critique de
PPO : il échantillonne plusieurs réponses à un même prompt et prend la récompense
moyenne du groupe comme référence. Il garde l'écrêtage de PPO ; le reste est REINFORCE
avec une référence construite à partir d'échantillons. RLOO (Ahmadian et al.,
[arXiv:2402.14740](https://arxiv.org/abs/2402.14740), 2024) laisse chaque réponse hors
de sa propre moyenne, ce qui évite que la référence dépende de l'action qu'elle sert à
noter ; dans leurs tests, il a battu PPO.
Le [module 26](../26-rl-with-a-checker/README.md) construit GRPO et RLOO à la main, sur
un GPT de caractères qui additionne des nombres.
Le module 17 entraîne à partir de préférences ; le module 22 demande ce que ce type
d'entraînement apporte au raisonnement.

## Lancer

Chaque script affiche ses nombres, écrit `results/<name>.json` et, avec
`--figures`, redessine sa figure.

```bash
uv run python src/bandits.py --figures
```

```bash
uv run python src/qlearning.py --figures
```

```bash
uv run python src/reinforce.py --figures
```

```bash
uv run python src/ppo.py
uv run python src/ppo.py --lr 2.5e-3 --name ppo_fast
uv run python src/ppo.py --lr 2.5e-3 --no-clip --name ppo_fast_noclip --figures
```

Redessine toutes les figures à partir des JSON versionnés, sans entraînement :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable à partir des JSON :

```bash
uv run python src/export_explorable.py
```

Chaque exécution a sa graine (générateurs numpy et `torch.manual_seed`), et les réseaux
tournent sur un seul thread CPU. Une seconde exécution de `bandits.py`,
`qlearning.py` et `ppo.py` (taux par défaut) a donné les mêmes nombres.

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chaque exercice te demande
de prédire avant de lancer.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_bandit_rules.py`** : écris UCB1 et l'échantillonnage de Thompson
  pour 20 bandits à la fois, et fais-les courir l'un contre l'autre sur 2 000 tirages.
  Le test compare les deux à `src/bandits.py`, choix par choix.
- **(b) `exercise_b_cartpole_step.py`** : écris un pas de CartPole à partir des
  équations. Le test le compare aux fractions exactes 8/41 et −12/41, et à
  `src/cartpole.py` en 100 états tirés au hasard.
- **(c) `exercise_c_ppo_clip.py`** : écris l'objectif écrêté de PPO et la fraction
  écrêtée. Le test vérifie un cas calculé à la main, où le gradient doit s'annuler, et
  l'accord avec `src/ppo.py`.

## Tests

```bash
uv run pytest
```

Trente et un tests, en 3 secondes environ, sans entraînement. Ils comparent CartPole au
pas calculé à la main et aux équations d'Euler–Lagrange, nos solutions aux scripts, les
résultats versionnés au budget du portable et à des réponses connues (regret du joueur
au hasard, constante de Lai–Robbins, BFS, chaque état rejoué qui découle du précédent),
et l'explorable aux résultats.

## Bilan : tu sais maintenant…

- définir le regret et lire une courbe de regret en échelles linéaire et logarithmique ;
- dire pourquoi le regret d'ε-glouton croît en ligne droite et pourquoi celui d'UCB1 s'infléchit ;
- écrire la mise à jour du Q-learning, et dire pourquoi Q = 0 au départ fait explorer l'agent quand chaque déplacement coûte 1 ;
- établir un pas de CartPole à la main ;
- écrire REINFORCE, et dire pourquoi un seul mauvais épisode peut le défaire ;
- écrire l'objectif écrêté de PPO, et dire pour quels échantillons l'écrêtage supprime le gradient ;
- lire un résultat sur trois graines comme un intervalle.

## Suite

[Module 25](../25-world-models-and-planning/README.md). Ici, chaque apprenant a appris
par essais dans le monde lui-même ; le module 25 donne à l'agent un modèle de son monde,
pour qu'il puisse essayer des déplacements dans sa tête et planifier.

## Liens

- Sutton et Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), 2e édition (2018) : bandits (chap. 2), Q-learning (chap. 6), REINFORCE (chap. 13)
- Thompson, On the likelihood that one unknown probability exceeds another in view of the evidence of two samples, Biometrika (1933)
- Lai et Robbins, Asymptotically efficient adaptive allocation rules, Advances in Applied Mathematics (1985)
- Auer, Cesa-Bianchi et Fischer, Finite-time Analysis of the Multiarmed Bandit Problem, Machine Learning (2002)
- Watkins, Learning from Delayed Rewards, thèse de doctorat (1989)
- Barto, Sutton et Anderson, [Neuronlike adaptive elements that can solve difficult learning control problems](https://doi.org/10.1109/TSMC.1983.6313077), IEEE Transactions on Systems, Man, and Cybernetics 13(5), 834–846 (1983)
- Florian, [Correct equations for the dynamics of the cart-pole system](https://coneural.org/florian/papers/05_cart_pole.pdf) (2007)
- Williams, Simple statistical gradient-following algorithms for connectionist reinforcement learning, Machine Learning (1992)
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (2015)
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017)
- Towers et al., [Gymnasium: A Standard Interface for Reinforcement Learning Environments](https://arxiv.org/abs/2407.17032) (2024)
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024) : GRPO
- Ahmadian et al., [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740) (2024) : RLOO
- Liu et al., [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (2025) : Dr. GRPO
- Huang et al., [CleanRL](https://github.com/vwxyzjn/cleanrl) (2022), et [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (2022)
