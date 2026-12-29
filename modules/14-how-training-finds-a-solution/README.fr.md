<!-- i18n: source=README.md sha256=76f871d6f151 -->
# Module 14 : Comment l'entraînement trouve une solution

Dans le module 02, SGD et Adam étaient écrits à la main ; les modules suivants appellent
un optimiseur et passent à la suite. Celui-ci regarde ce que fait l'optimiseur : à quelle
vitesse chaque type descend une perte, comment le taux d'apprentissage et sa planification
changent la réponse, à quoi ressemble la perte autour de l'endroit où l'entraînement
s'arrête, et un cas où la réponse arrive longtemps après que la perte d'entraînement a
annoncé que c'était fini.

**Parcours 5 · Comment l'apprentissage fonctionne** demande : *Que fait l'entraînement à un
réseau, et que coûte-t-il ?* Ce module regarde l'optimiseur trouver une solution ;
le module 15 mesure la forme que laisse un réseau entraîné ; le module 16 entraîne un
encodeur sans étiquettes et montre comment il peut s'effondrer ; le module 29 mesure ce
qu'un modèle oublie quand il apprend quelque chose de nouveau ; le module 30 mesure ce que
la rétropropagation coûte en mémoire, et ce qu'en rendent les règles locales et celles qui
n'utilisent que la passe avant.

Ce module a quatre sections, chacune avec une figure et ses chiffres à côté :

1. **Des optimiseurs sur des pertes jouets** : SGD, momentum et Adam sur deux pertes en 2D, nombre de pas jusqu'à une perte < 10⁻³.
2. **Les trois mêmes sur le MLP du module 02** : quatre taux d'apprentissage chacun, constant contre warmup + cosinus ; puis à la manière de Hugging Face.
3. **La perte autour d'un réseau entraîné** : des coupes en 1D et en 2D et la plus grande valeur propre de la hessienne, petit lot contre grand lot.
4. **Grokking** : l'addition mod 97, weight decay 1.0 contre 0.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

C'est le premier module du parcours 5, **Comment l'apprentissage fonctionne**. Ensuite, le
[module 15](../15-geometry-of-representations/README.md) mesure la forme que laisse un
réseau entraîné : régions linéaires, dimension intrinsèque et CKA.

**🕹 Interactif :** [Comment l'entraînement trouve une solution](../../explorables/14-how-training-finds-a-solution.html) :
fais courir les trois optimiseurs sur une perte en 2D depuis n'importe quel départ, à
n'importe quel taux ; parcours la grille des taux d'apprentissage ; rejoue les courbes de
grokking pas à pas.

**✅ Quiz :** [10 questions](../../quizzes/14.html) : teste-toi une fois que tu as lancé les cinq scripts.

## Objectifs

À la fin, tu sauras :

- écrire SGD, momentum et Adam sous forme de règles de mise à jour, et dire ce que chacun ajoute ;
- dire pourquoi le meilleur taux d'apprentissage dépend de l'optimiseur, et lire un balayage de taux d'apprentissage ;
- écrire un warmup linéaire suivi d'une décroissance en cosinus, et le configurer dans `transformers` ;
- couper une surface de perte le long de directions normalisées par filtre ;
- calculer la plus grande valeur propre de la hessienne à partir de produits hessienne-vecteur, et dire ce qu'elle t'apprend et ce qu'elle ne t'apprend pas ;
- lancer une expérience de grokking et dire ce que le weight decay y a changé.

## Mise en place

Il te faut FashionMNIST, du module 02 ; aucun modèle n'est téléchargé. Chaque script
reste sous les cinq minutes sur un ordinateur portable de 16 Go et plafonne sa propre
mémoire. Tu peux lire la leçon sans rien exécuter. Ce qu'il faut installer, les durées et
les pics de mémoire sont au début de [Lancer](#lancer) ; le fonctionnement du plafond et
une vérification MPS contre CPU sont dans les [notes de labo](#notes-de-labo).

## 1 · Des optimiseurs sur des pertes jouets

Trois règles de mise à jour, pour un vecteur de paramètres p et son gradient g :

```
SGD        p ← p − lr·g
momentum   v ← 0.9·v + g;            p ← p − lr·v
Adam       m ← β₁·m + (1 − β₁)·g;    s ← β₂·s + (1 − β₂)·g²     # β₁ = 0.9, β₂ = 0.999
           p ← p − lr · m̂ / (√ŝ + 10⁻⁸)   # m̂ = m / (1 − β₁ᵗ), ŝ = s / (1 − β₂ᵗ), t = step count
```

Le momentum (inertie) garde une somme courante des gradients passés : les pas qui vont dans
le même sens s'additionnent, ceux qui changent de signe s'annulent. Adam divise le pas de
chaque coordonnée par la taille de ses gradients récents : toutes les coordonnées avancent
donc à peu près à la même allure.
(Kingma et Ba, [Adam](https://arxiv.org/abs/1412.6980), 2014.)

`src/optim_toy.py` écrit les trois en NumPy et les lance sur deux pertes :

- **une cuvette inclinée** : une quadratique 25 fois plus raide en travers qu'en long,
  tournée de 30° pour que ses axes ne coïncident avec aucune coordonnée (une cuvette alignée
  sur les axes avantagerait la mise à l'échelle d'Adam, qui se fait par coordonnée) ;
  départ (−1.6, 1.4) ;
- **Rosenbrock** : (1 − x)² + 100 (y − x²)², une vallée courbe dont le minimum est en
  (1, 1) ; départ (−1.2, 1).

Chaque optimiseur tourne à 37 taux d'apprentissage, de 10⁻⁴ à 10^0.5, espacés d'un facteur
10^0.125, et on compte les pas jusqu'à ce que la perte passe pour la première fois sous
10⁻³, avec un plafond de 10 000. Il n'y a pas de lots : « SGD » désigne donc ici la simple
descente de gradient.

![Trajectoires des trois optimiseurs à leur meilleur taux, et nombre de pas jusqu'à la cible à chaque taux](figures/optim_toy.png)

| | Cuvette : meilleur taux | Cuvette : pas | Cuvette : taux qui atteignent la cible | Rosenbrock : meilleur taux | Rosenbrock : pas | Rosenbrock : taux qui atteignent la cible |
|---|---|---|---|---|---|---|
| SGD | 0.075 | 43 | 20 sur 37 | 0.0018 | 3,660 | 4 sur 37 |
| momentum | 0.013 | 18 | 26 sur 37 | 0.0032 | 164 | 13 sur 37 |
| Adam | 1.78 | 31 | 32 sur 37 | 1.33 | 182 | 29 sur 37 |

Sur Rosenbrock, momentum et Adam demandent tous deux environ 20 fois moins de pas que la
descente de gradient à son meilleur taux. Sur la cuvette, les trois se tiennent dans un
facteur 2.5. Lis les chiffres de la cuvette avec prudence : près de son meilleur taux, le
nombre de pas du momentum saute de 76 à 18 puis à 56 sur trois taux voisins (le graphique du
bas) ; ce 18 tient donc à un taux chanceux, pas à une tendance. Deux autres faits tiennent sur tout le
balayage. La descente de gradient est celle qui atteint la cible au plus petit nombre de
taux : à partir de 0.1, elle diverge sur la cuvette, comme prévu pour une quadratique dont la
plus grande courbure est 25 (la limite est 2/25 = 0.08). Adam est celui qui atteint la cible
au plus grand nombre de taux, 32 et 29 sur 37, et il ne diverge à aucun des 37, sur aucune
des deux pertes : diviser par la taille du gradient garde le pas de chaque coordonnée proche
du taux (au plus quelques fois ce taux), quel que soit le gradient.

Ce que ça montre, et ce que ça ne montre pas : deux pertes à deux dimensions, un départ
fixe, et aucun bruit. Les vraies pertes ont des millions de dimensions et des gradients
bruités. Prends-le comme une image de ce que fait chaque règle, pas comme un classement.

## 2 · Les trois mêmes sur le MLP du module 02

Le module 02 construisait un MLP 784 → 256 → 10 en NumPy. `src/common.py` le reconstruit en
torch, avec la même initialisation de He, et charge FashionMNIST de la même façon :
20 000 images d'entraînement tirées avec la graine 0, et les 10 000 images de test au complet.

`src/optim_mlp.py` l'entraîne avec `torch.optim.SGD`, avec SGD et un momentum de 0.9,
et avec `torch.optim.Adam`, à quatre taux d'apprentissage (3 × 10⁻⁴, 3 × 10⁻³, 0.03,
0.3), par lots (batch) de 128, pendant 10 époques (1 570 pas). Toutes les exécutions partent
des mêmes poids et voient les lots dans le même ordre. Chacune est faite deux fois : avec un
taux constant, et avec **warmup + cosinus** : le taux monte de 0 à sa valeur de base sur les
premiers 10% des pas (157), puis redescend à 0 le long d'un demi-cosinus.

```python
def warmup_cosine(step, warmup, total):          # multiplier on the base rate
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))
```

![Exactitude de test des 24 exécutions, et exactitude de test par époque au meilleur taux de chaque optimiseur](figures/optim_mlp.png)

Exactitude de test après 10 époques, graine 0 :

| | lr 3 × 10⁻⁴ | lr 3 × 10⁻³ | lr 0.03 | lr 0.3 |
|---|---|---|---|---|
| SGD, constant | 60.7% | 75.6% | 81.3% | **83.5%** |
| SGD, warmup + cosinus | 48.1% | 70.8% | 82.0% | **85.8%** |
| momentum, constant | 75.6% | 83.3% | **85.6%** | 72.8% |
| momentum, warmup + cosinus | 70.8% | 82.0% | **85.9%** | 85.3% |
| Adam, constant | 85.4% | **86.1%** | 82.4% | 19.3% |
| Adam, warmup + cosinus | 84.1% | **87.2%** | 86.1% | 21.8% |

Chaque optimiseur a son propre intervalle de bons taux. Le meilleur taux est 0.3 pour SGD (le haut
de la grille : un taux plus élevé ferait peut-être mieux), 0.03 pour momentum, et
3 × 10⁻³ pour Adam. Le momentum, avec v ← 0.9 v + g, fait des pas environ 10 fois plus longs
que SGD au même taux, ce qui s'accorde avec le facteur 10 entre leurs meilleurs taux. À 0.3,
les pas d'Adam, coordonnée par coordonnée, sont bien trop longs et il finit à 19–22%, même
si aucune exécution n'a renvoyé NaN.

Quelle part d'un écart est du bruit ? La meilleure case de chaque ligne, relancée avec les
graines 1 et 2 (nouveaux poids initiaux et nouvel ordre des lots) :

| Meilleure case | Graine 0 | Graine 1 | Graine 2 | Dispersion, avant arrondi |
|---|---|---|---|---|
| SGD, constant, lr 0.3 | 83.5% | 84.4% | 81.2% | 3.1 points |
| SGD, warmup + cosinus, lr 0.3 | 85.8% | 86.0% | 85.7% | 0.3 |
| momentum, constant, lr 0.03 | 85.6% | 86.3% | 85.8% | 0.7 |
| momentum, warmup + cosinus, lr 0.03 | 85.9% | 85.9% | 85.8% | 0.1 |
| Adam, constant, lr 3 × 10⁻³ | 86.1% | 86.3% | 86.8% | 0.7 |
| Adam, warmup + cosinus, lr 3 × 10⁻³ | 87.2% | 87.3% | 87.3% | 0.1 |

Au meilleur taux, warmup + cosinus a battu le taux constant pour SGD et Adam sur les
trois graines : 85.7–86.0% contre 81.2–84.4% pour SGD, 87.2–87.3% contre
86.1–86.8% pour Adam. Pour momentum, les deux se chevauchent. La planification a aussi
réduit la dispersion entre graines chez les trois, de 0.7–3.1 points à 0.1–0.3. Une raison
probable, non testée ici : le taux tombe à 0 à la fin, donc les derniers pas cessent de
rebondir. Aux petits taux, la planification nuit : avec un taux sous sa valeur de base
pendant presque toute l'exécution, le réseau bouge simplement moins en 10 époques.

Ce sont trois graines, un réseau et un jeu de données : une démonstration, pas une mesure.

**Depuis 2024.** Deux choix plus récents que tu croiseras en 2026. La planification
**warmup-stable-decay** ([Wen et al.,
2024](https://arxiv.org/abs/2410.05192)) garde le taux constant et ne le fait chuter, vite,
qu'à la fin : une exécution n'a donc pas à fixer sa durée d'avance ; cette planification est désormais
courante dans le pré-entraînement des modèles de langage. **Muon** met à jour chaque matrice
de poids le long d'une version orthogonalisée de son momentum ; Liu et al. ([2025](https://arxiv.org/abs/2502.16982)), qui
l'ont porté à grande échelle, rapportent environ deux fois l'efficacité de calcul d'AdamW
dans leurs exécutions de passage à l'échelle. Ce module ne teste ni l'un ni l'autre.

### À la manière de Hugging Face

`transformers` fournit la même planification et choisit l'optimiseur par son nom.
`src/hf_way.py` compare cette planification à la nôtre, puis entraîne le même MLP avec
`Trainer` :

```python
from transformers import Trainer, TrainingArguments, get_cosine_schedule_with_warmup

sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=157, num_training_steps=1570)

args = TrainingArguments(
    optim="sgd", optim_args="momentum=0.9",      # or "sgd", or "adamw_torch"
    learning_rate=0.03, weight_decay=0.0,
    lr_scheduler_type="cosine", warmup_steps=0.1, # a float below 1 is a share of all steps
    num_train_epochs=10, per_device_train_batch_size=128, use_cpu=True,
)
```

`get_cosine_schedule_with_warmup` et notre `warmup_cosine` donnent le même taux
à chacun des 1 570 pas (écart maximal 0.0). Son premier pas a un taux de 0 : la
première mise à jour ne change donc rien. Avec un weight decay de 0, `"adamw_torch"` est
simplement Adam.

| `optim=` | `optim_args=` | Taux | Classe torch | Exactitude de test | Boucle à la main, graines 0, 1, 2 |
|---|---|---|---|---|---|
| `"sgd"` | aucun | 0.3 | `SGD` | 85.65% | 85.82%, 85.96%, 85.70% |
| `"sgd"` | `"momentum=0.9"` | 0.03 | `SGD` | 85.54% | 85.86%, 85.92%, 85.81% |
| `"adamw_torch"` | aucun | 3 × 10⁻³ | `AdamW` | 87.26% | 87.21%, 87.33%, 87.32% |

`Trainer` mélange ses lots à sa façon : compare donc à la dispersion entre graines, pas à
une seule exécution. Adam tombe dans l'intervalle de la boucle écrite à la main ; SGD tombe
0.05 point en dessous, et momentum 0.3 point en dessous. Trois graines donnent un intervalle
étroit, donc une exécution qui mélange autrement peut tomber juste à côté ; nous n'avons pas
lancé `Trainer` avec d'autres graines pour le vérifier.

## 3 · La perte autour d'un réseau entraîné

Où l'entraînement s'arrête-t-il ? Une idée répandue : les petits lots trouvent des vallées
larges et plates, les grands lots des vallées étroites et pointues, et les larges
généralisent mieux (Keskar et al., [On Large-Batch Training for Deep
Learning](https://arxiv.org/abs/1609.04836), 2016). Un résultat plus récent touche au même
réglage : Marek et al. ([2025](https://arxiv.org/abs/2507.07101)) ont entraîné des modèles
de langage de façon stable avec des tailles de lot descendant jusqu'à 1, une fois le β₂
d'Adam ajusté selon la taille du lot. `src/landscape.py` regarde un seul cas.

Deux copies du MLP, mêmes poids initiaux, SGD avec un momentum de 0.9 au taux
0.05 : l'une avec des lots de 32, l'autre avec des lots de 2 048. Chacune s'entraîne jusqu'à
ce que sa perte sur tout le jeu d'entraînement descende pour la première fois à 0.25 ou
moins, avec une vérification après chaque époque : les deux s'arrêtent donc à peu près à la
même perte d'entraînement. Puis, pour chaque réseau :

- **une coupe en 1D** : la perte en θ + a·d pour a de −1 à 1, où d est une direction
  aléatoire remise à l'échelle filtre par filtre : chaque ligne de chaque matrice de poids
  de d reçoit la norme de la même ligne de θ, et les composantes de biais de d valent 0 (Li et
  al., [Visualizing the Loss Landscape of Neural
  Nets](https://arxiv.org/abs/1712.09913), 2018). Sans cette remise à l'échelle, un réseau
  aux poids plus grands paraîtrait plus plat pour cette seule raison ;
- **une coupe en 2D** : θ + a·d₁ + b·d₂, sur une grille de 31 × 31 ;
- **la plus grande valeur propre de la hessienne** (la matrice des dérivées secondes de
  la perte) : la courbure le long de la direction où la perte se courbe le plus.
  La méthode de la puissance itérée renvoie la valeur propre la plus grande en valeur
  absolue ; près d'un minimum, c'est la plus grande tout court. La hessienne de 203 530
  paramètres a 4 × 10¹⁰ coefficients, trop pour la construire. La puissance itérée n'a besoin
  que de produits hessienne-vecteur, et chacun coûte environ deux calculs de gradient : une
  passe arrière qui garde son graphe, puis une seconde à travers lui. 100 itérations ;
  l'estimation a changé de moins de 10⁻⁵ sur les dix dernières.

Les pertes sont mesurées sur les mêmes 5 000 images d'entraînement et 5 000 images de test
pour les deux réseaux.

![Coupes en 1D (entraînement et test) et en 2D autour des réseaux à petit lot et à grand lot](figures/landscape.png)

| | Lot de 32 | Lot de 2,048 |
|---|---|---|
| Époques jusqu'à une perte d'entraînement ≤ 0.25 | 21 | 83 |
| Pas | 13,125 | 830 |
| Perte / exactitude d'entraînement | 0.249 / 90.7% | 0.247 / 91.6% |
| Perte / exactitude de test | 0.465 / 84.8% | 0.384 / 86.2% |
| Plus grande valeur propre de la hessienne | 2.2 | 35.2 |
| Norme des poids | 49.7 | 25.9 |
| Perte d'entraînement en a = −1 / +1 (coupe en 1D) | 1.03 / 0.95 | 1.70 / 1.20 |

La première moitié de l'idée tient ici : le réseau à grand lot se trouve là où la perte se
courbe 16 fois plus fort, et ses coupes montent plus vite des deux côtés. La seconde moitié
ne tient pas : c'est le réseau à grand lot qui a la *meilleure* exactitude de test, 86.2%
contre 84.8%. Une seule paire d'exécutions ne peut pas dire dans quel sens va le lien en
général ; elle peut dire que la sharpness (acuité) seule n'a pas prédit l'exactitude de test
ici.

Deux mises en garde. Les poids du réseau à petit lot sont deux fois plus grands, et la plus
grande valeur propre dépend de l'échelle : la même fonction écrite avec des poids remis à
l'échelle peut avoir une hessienne très différente (Dinh et al., [Sharp Minima Can
Generalize For Deep Nets](https://arxiv.org/abs/1703.04933), 2017). Les coupes sont
normalisées par filtre ; la valeur propre ne l'est pas. Et les deux valeurs propres
se trouvent sous 2(1 + 0.9) / 0.05 = 76, la courbure au-dessus de laquelle la descente de
gradient avec ce taux et ce momentum est instable sur une quadratique. À l'initialisation,
la plus grande valeur propre était de 23.7. L'exécution à grand lot, dont les pas portent peu
de bruit, a fini à 35.2, environ la moitié de cette limite ; celle à petit lot a fini bien en
dessous. Cohen et al. ([Gradient Descent on Neural Networks Typically Occurs at the
Edge of Stability](https://arxiv.org/abs/2103.00065), 2021) ont constaté que
l'entraînement sur le jeu entier à chaque pas pousse la sharpness jusqu'à la limite ; nous ne
l'avons pas suivie pendant l'entraînement.

Une paire d'exécutions, une paire de directions aléatoires : une démonstration, pas une mesure.

## 4 · Grokking

Power et al. ([Grokking](https://arxiv.org/abs/2201.02177), 2022) ont entraîné de
petits transformers sur des tables comme a + b mod p. L'exactitude d'entraînement atteignait
vite 100% ; l'exactitude de test restait longtemps proche du hasard, puis montait
à 100%. Le weight decay faisait arriver cette montée plus tôt.

`src/grok.py` reproduit l'expérience à une taille qui tient en moins de 5 minutes.
La tâche est (a + b) mod 97 sur les 9 409 paires possibles ; une part fixe de 30% (2 823, graine de
séparation 0) forme le jeu d'entraînement, et les 6 586 autres le jeu de test. Le modèle est
un transformer à une couche sans LayerNorm : d_model 128, 4 têtes, largeur de MLP
512, ReLU, positions apprises ; 222 208 paramètres. Il lit a et b comme deux
tokens et répond à la dernière position.

Le **weight decay** (décroissance des poids) réduit un peu chaque poids à chaque pas, de
lr × wd × w, si bien que les poids dont la perte n'a pas besoin s'effacent. AdamW applique
cette réduction à part du pas de gradient d'Adam (Loshchilov et Hutter, [Decoupled
Weight Decay Regularization](https://arxiv.org/abs/1711.05101), 2017) ; au
taux 10⁻³ et avec un weight decay de 1.0, chaque poids perd 0.1% par pas.

AdamW sur le jeu d'entraînement entier à chaque pas, taux 10⁻³, β₁ = 0.9 et β₂ = 0.98 (0.999 dans la section 1), même séparation et mêmes poids initiaux dans les deux exécutions. La seule
différence : un weight decay de 1.0 ou de 0.

**La règle, écrite avant la première exécution.** Une exécution a *grokké* quand
l'exactitude de test (sur les 6 586 paires qui ne servent jamais à l'entraînement) est d'au
moins 95% à un pas d'évaluation. Chaque exécution dure 20 000 pas, sans arrêt précoce. On
évalue tous les 10 pas jusqu'au pas 500, puis tous les 100 pas. Pour chaque exécution, on
rapporte le premier pas évalué où l'exactitude d'entraînement est de 100%, et le premier où
l'exactitude de test est d'au moins 95%, ou « non atteint en 20k ». Nous avons fixé le seuil et
le plafond avant de construire ce module ([notes de labo](#notes-de-labo)).

![Exactitude d'entraînement et de test, perte et norme des poids sur 20 000 pas, weight decay 1.0 et 0](figures/grok.png)

| | Weight decay 1.0 | Weight decay 0 |
|---|---|---|
| Exactitude d'entraînement, première fois à 100% | pas **130** | pas **120** |
| Exactitude de test, première fois ≥ 95% | pas **5,900** | **non atteint en 20k** |
| Exactitude de test au pas 2,000 | 7.5% | 2.4% |
| Exactitude de test au pas 20,000 | 100% | 4.5% |
| Norme des poids, départ → pic → pas 20,000 | 36.7 → 57.2 → 32.2 | 36.7 → 80.6 (monte encore) |

Avec un weight decay de 1.0, le modèle colle à son jeu d'entraînement dès le pas 130, puis
l'exactitude de test se traîne : 7.5% au pas 2 000, 15.5% à 4 000, 30% à 5 000. Elle
franchit 50% au pas 5 400 et 95% au pas 5 900, et atteint 100% pour la première fois au
pas 6 600. Le modèle a généralisé environ 45 fois plus tard qu'il n'a mémorisé. En chemin,
la perte de test est montée à 24.6 au pas 1 300, bien au-dessus des 4.57 d'une réponse
uniforme sur 97 possibilités : le modèle qui mémorisait se trompait avec assurance sur les
paires jamais vues. Après le saut, l'exécution n'est pas parfaitement calme : au pas 16 500,
les exactitudes d'entraînement et de test ont chuté ensemble, à 83.8% et 83.3%, le temps
d'une évaluation, puis sont revenues à 100% ; un creux plus petit, à 99.9% d'exactitude
d'entraînement, est arrivé au pas 19 600. Une cause probable, non testée ici : à taux fixe,
Adam continue de faire des pas d'à peu près la taille du taux même près du fond, et de temps
en temps l'un d'eux va trop loin. L'exécution sans weight decay fait pareil : six évaluations
isolées sous 100% d'exactitude d'entraînement, la plus basse à 89.3% au pas 19 100.

Avec un weight decay de 0, le modèle colle à son jeu d'entraînement dès le pas 120 et
l'exactitude de test ne décolle jamais : 4.5% au pas 20 000, contre 1.03% pour le
hasard. La norme de ses poids monte à 188 évaluations sur 245, jusqu'à 80.6 au dernier
pas. Avec un weight decay de 1.0, la norme culmine à 57.2 et redescend à 32.2 pendant que
l'exactitude de test grimpe. Cela s'accorde avec la lecture habituelle du grokking : beaucoup de
réglages des poids collent au jeu d'entraînement, et le weight decay pousse sans cesse vers
de plus petits, qui sont ici ceux qui calculent la somme. Deux exécutions ne peuvent pas
prouver cette lecture. Elles montrent que, dans ce montage et en 20 000 pas, c'est le weight
decay qui a décidé si le modèle généralisait ou non.

Cette lecture n'est plus toute l'histoire. Prieto et al. ([Grokking at the
Edge of Numerical Stability](https://arxiv.org/abs/2501.04697), 2025) ont fait remonter
l'échec sans weight decay aux logits : une fois le jeu d'entraînement appris, le moyen le
moins coûteux de baisser la perte est d'amplifier tous les logits, jusqu'à ce que
le softmax en float32 arrondisse à des 0 et des 1 exacts et que le gradient ne porte plus
d'information (« softmax collapse », l'effondrement du softmax). Avec un softmax qui ne peut
pas s'effondrer, ou un gradient privé de cette part d'amplification, leurs modèles ont
grokké sans weight decay. Notre exécution s'accorde avec cette explication : avec un weight decay de 0,
les logits finaux vont de −2 198 à −366, contre −115.2 à 11.5 avec un weight decay de 1.0. La
perte d'entraînement enregistrée ne permet pas de distinguer les deux exécutions : elle
affiche 0.0 à cinq décimales à 157 des 246 pas évalués sans weight decay, et à 102 avec. Nous
n'avons pas testé le remède.

Une seule graine par exécution, et l'arithmétique du GPU n'est pas identique au bit près
d'une exécution à l'autre : prends donc les numéros de pas comme approximatifs. Une deuxième
exécution du cas weight decay 1.0 a franchi 95% au pas 6 000 au lieu de 5 900, et ses creux
d'exactitude d'entraînement sont tombés à d'autres pas : les creux ne sont pas un trait fixe
de l'exécution ([notes de labo](#notes-de-labo)). Une démonstration, pas une mesure.

Nanda et al. ([Progress measures for grokking via mechanistic
interpretability](https://arxiv.org/abs/2301.05217), 2023) ouvrent le modèle
qui grokke et découvrent qu'il additionne en tournant selon quelques fréquences ; c'est
là qu'il faut aller ensuite.

## Lancer

```bash
cd modules/14-how-training-finds-a-solution/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| FashionMNIST (`zalando-datasets/fashion_mnist`) | 34 Mo | cache Hugging Face ; le module 02 l'a déjà récupéré |

Aucun modèle n'est téléchargé. Chaque réseau est ici entraîné de zéro.

Chaque script note sa durée et son pic de mémoire (le RSS du processus par `getrusage`, et
`torch.mps.driver_allocated_memory()`) dans son fichier de résultats :

| Script | Minutes | Pic RSS | Pic pilote MPS |
|---|---|---|---|
| `src/optim_toy.py` | 0.03 | 0.21 Go | 0 (NumPy, CPU) |
| `src/optim_mlp.py` | 0.49 | 1.10 Go | 0 (CPU) |
| `src/hf_way.py` | 0.11 | 1.15 Go | 0 (CPU) |
| `src/landscape.py` | 0.27 | 1.13 Go | 0 (CPU) |
| `src/grok.py --wd 1.0` | 2.31 | 0.62 Go | 1.05 Go |
| `src/grok.py --wd 0` | 2.29 | 0.50 Go | 1.05 Go |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1. Les scripts du MLP tournent sur le
CPU avec quatre threads : un réseau 784 → 256 → 10 est trop petit pour que le GPU soit rentable.

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec
`--figures`, redessine sa figure.

```bash
uv run python src/optim_toy.py --figures
```

```bash
uv run python src/optim_mlp.py --figures
```

```bash
uv run python src/hf_way.py
```

```bash
uv run python src/landscape.py --figures
```

```bash
uv run python src/grok.py --wd 1.0 --figures
```

```bash
uv run python src/grok.py --wd 0 --figures
```

Redessine toutes les figures à partir des JSON versionnés, sans aucun entraînement :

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
avant de lancer.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_optimisers.py`** : écris les pas de momentum et d'Adam en
  NumPy et fais-les courir sur Rosenbrock. Le test compare les deux à
  `src/optim_toy.py`, et Adam à `torch.optim.Adam`.
- **(b) `exercise_b_schedule.py`** : écris warmup + cosinus. Le test le compare
  à `get_cosine_schedule_with_warmup` sur les 1 570 pas.
- **(c) `exercise_c_sharpness.py`** : écris un produit hessienne-vecteur et la méthode de la
  puissance itérée. Le test les vérifie sur une quadratique aux valeurs propres connues, et
  les compare à `src/landscape.py` sur un petit MLP.

## Tests

```bash
uv run pytest
```

Dix-neuf tests, en 6 secondes environ, sans aucun entraînement. Ils comparent nos
solutions aux scripts et à `transformers`, les résultats versionnés au budget du
portable, les pas du grokking à la règle, et l'explorable aux résultats.

## Bilan : tu sais maintenant…

- écrire SGD, momentum et Adam, et dire ce que momentum et Adam ajoutent ;
- dire pourquoi chaque optimiseur a son propre meilleur taux d'apprentissage ;
- écrire warmup + cosinus, et le configurer avec `TrainingArguments` ;
- comparer deux exécutions à la dispersion entre graines avant d'interpréter un écart ;
- couper une perte le long de directions normalisées par filtre, et calculer la plus grande valeur propre de la hessienne sans la hessienne ;
- dire ce que l'idée des vallées pointues et plates a prédit ici et ce qu'elle a manqué ;
- énoncer une règle de grokking avant l'exécution, et lire l'exécution à l'aune de cette règle.

## Suite

[Module 15](../15-geometry-of-representations/README.md). Ce module a regardé
le chemin que prend l'entraînement ; le module 15 mesure la forme à laquelle arrive le
réseau entraîné : régions linéaires, dimension intrinsèque et CKA.

## Liens

- Kingma et Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (2014)
- Loshchilov et Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (2017), AdamW
- Loshchilov et Hutter, [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) (2016), les planifications cosinus
- Keskar et al., [On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima](https://arxiv.org/abs/1609.04836) (2016)
- Dinh et al., [Sharp Minima Can Generalize For Deep Nets](https://arxiv.org/abs/1703.04933) (2017)
- Li et al., [Visualizing the Loss Landscape of Neural Nets](https://arxiv.org/abs/1712.09913) (2018)
- Cohen et al., [Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability](https://arxiv.org/abs/2103.00065) (2021)
- Power et al., [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177) (2022)
- Nanda et al., [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) (2023)
- Wen et al., [Understanding Warmup-Stable-Decay Learning Rates](https://arxiv.org/abs/2410.05192) (2024)
- Liu et al., [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (2025)
- Prieto et al., [Grokking at the Edge of Numerical Stability](https://arxiv.org/abs/2501.04697) (2025)
- Marek et al., [Small Batch Size Training for Language Models](https://arxiv.org/abs/2507.07101) (2025)
- [Optimiseurs et planifications de `transformers`](https://huggingface.co/docs/transformers/main_classes/optimizer_schedules)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce fichier fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` (le GPU Apple peut prendre au plus la moitié de
la mémoire de travail que Metal recommande, soit un plafond de 5.92 Go sur ce Mac de 16 Go) et
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`. Une exécution qui dépasse le plafond s'arrête
sur une erreur au lieu de pousser le Mac dans le swap. La durée et la mémoire de
chaque script sont au début de [Lancer](#lancer).

### MPS contre CPU

À la fin de chaque exécution de grokking, le modèle final évalue
les 9 409 paires sur MPS, puis sur le CPU. Weight decay 1.0 : écart absolu maximal
entre les logits 2.7 × 10⁻⁵ (logits de −115.2 à 11.5) ; weight decay 0 :
8.5 × 10⁻⁴ (logits de −2 198 à −366). Même réponse sur chaque paire dans les deux cas. Dans
`results/grok_wd1.json` et `grok_wd0.json`, `mps_vs_cpu`.

### Quand la règle du grokking a été fixée

Nous avons fixé le seuil de 95%
et le plafond de 20 000 pas dans le plan du cours avant de construire ce module. Nous
avons écrit le calendrier d'évaluation et les deux pas rapportés dans `src/grok.py`
avant sa première exécution, mais nous les avons versionnés en même temps que les résultats :
l'historique seul ne peut donc pas montrer qu'ils sont venus en premier.

### La deuxième exécution de grokking

Une deuxième exécution du cas weight
decay 1.0, mêmes graines et même machine, s'est écartée de celle-ci dès le pas 30 :
l'exactitude d'entraînement a de nouveau atteint 100% pour la première fois au pas 130,
l'exactitude de test a franchi 95% au pas 6 000 au lieu de 5 900, et ses creux d'exactitude
d'entraînement sont tombés à d'autres pas (le plus bas, 95.5%, au pas 19 300). Les creux ne
sont pas un trait fixe de l'exécution.
