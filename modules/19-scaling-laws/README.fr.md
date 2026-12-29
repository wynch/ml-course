<!-- i18n: source=README.md sha256=1fd1b8ad3207 -->
# Module 19 : Lois d'échelle

Les grands modèles de langage se planifient avec des **lois d'échelle** : des courbes qui
disent comment la perte baisse quand on ajoute des paramètres, des données ou du calcul.
Ce module trace de telles courbes de zéro, sur six petits modèles que tu entraînes sur ce
Mac, et demande jusqu'où on peut s'y fier.

**Parcours 7 · Échelle et contexte** demande : *Que gagne un modèle avec plus de taille et
de données, et avec des exemples dans son prompt ?* Ce module mesure ce qu'apportent la
taille et les données, sur six petits modèles ; le module 20 mesure ce qu'apportent des
exemples dans le prompt, d'abord sur un transformer construit pour ajuster des droites,
puis sur un vrai modèle de langage.

Ce module a cinq sections, chacune avec une figure et ses chiffres à côté :

1. **Six char-GPT** : le modèle du module 04 en six largeurs, de 51 000 à 3.2 millions de paramètres, sur les mêmes 4 millions de caractères.
2. **Ajuster les lois** : l'exposant de L(N) à 4 millions de tokens, L(D) pour les deux plus grands, et d'abord une vérification de la fonction d'ajustement.
3. **La taille optimale à calcul donné** : à chaque budget de calcul C = 6ND, quelle taille donne la perte la plus basse ?
4. **Kaplan et Chinchilla** : ce que disent les lois publiées, et ce qu'un ajustement jouet ne peut pas dire.
5. *Un détour :* **Mélange d'experts** : le GPT du module 04 avec son MLP divisé en experts ; paramètres totaux contre paramètres actifs, et comment un routeur répartit les tokens.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

C'est le premier module du parcours 7, **Échelle et contexte**. Ensuite, le
[module 20](../20-in-context-learning/README.md) demande comment un transformer peut
apprendre à partir des exemples de son prompt.

**🕹 Interactif :** [Lois d'échelle](../../explorables/19-scaling-laws.html) :
parcours les six courbes réelles, fais glisser N et D sur une surface ajustée et lis la
perte et le coût, vois quelle taille gagne à chaque budget.

**✅ Quiz :** [10 questions](../../quizzes/19.html) : teste-toi une fois que tu as lancé les scripts.

## Objectifs

À la fin, tu sauras :

- compter à la main les paramètres hors embeddings N d'un GPT, et son calcul d'entraînement C = 6ND (environ six opérations par paramètre et par token d'entraînement ; la section 3 l'explique) ;
- entraîner une famille de modèles avec une seule recette et lire leurs courbes de perte sur du texte mis de côté ;
- ajuster une loi de puissance dans l'espace log-log, après avoir vérifié la fonction d'ajustement sur des données dont la réponse est connue ;
- dire ce qu'une bande de bruit tirée de deux graines te permet d'affirmer, et ce qu'elle ne permet pas ;
- trouver la perte la plus basse à chaque budget de calcul, et dire pourquoi une grille jouet peut faire croire à un optimum ;
- énoncer ce que Kaplan et al. et Chinchilla ont trouvé, et pourquoi ils étaient en désaccord ;
- dire ce qu'est un mélange d'experts, compter ses paramètres totaux et actifs, et écrire son routeur et sa perte d'équilibrage.

## 1 · Six char-GPT

Le texte est fait des 5 000 000 premiers caractères de wikitext-103, le corpus des
modules 11 et 12. Un token est ici un caractère, pris dans un vocabulaire de 141
caractères, plus un identifiant pour tous les plus rares.

Le modèle est le GPT du module 04, inchangé : blocs pre-norm, attention causale écrite à
la main, un MLP quatre fois plus large, positions apprises, et une couche de sortie qui
partage ses poids avec la table des tokens. On fixe 4 couches, 4 têtes et un contexte de
128 caractères, et on ne change que la largeur d :

| d | N, hors embeddings | Tous les paramètres |
|---|---|---|
| 32 | 50,880 | 59,520 |
| 48 | 113,184 | 126,144 |
| 64 | 200,064 | 217,344 |
| 96 | 447,552 | 473,472 |
| 160 | 1,237,440 | 1,280,640 |
| 256 | 3,159,552 | 3,228,672 |

**N** compte chaque paramètre sauf les tables de tokens et de positions, comme le font
Kaplan et al. (2020) ; il vaut environ 12 · couches · d². L'exercice (a) l'établit.

**Une seule recette pour les six.** AdamW (betas 0.9, 0.99, weight decay (décroissance des
poids) 0.1, ceux du module 04), écrêtage du gradient à 1.0, dropout 0. Le taux
d'apprentissage monte pendant 100 pas de warmup jusqu'à 3 × 10⁻⁴, puis **reste constant**.
Chaque pas prend 32 fenêtres de 128 caractères, soit 4 096 tokens ; 977 pas font
4 001 792 tokens : 31 264 fenêtres de 129 caractères (128 entrées et le caractère
suivant), tirées sans remise parmi les 38 372 fenêtres des 4 950 000 premiers caractères.
Une exécution voit 81% de la partie d'entraînement, et aucune fenêtre deux fois. Les
50 000 derniers caractères sont mis de côté ; la perte sur les données mises de côté est
l'entropie croisée moyenne sur 390 fenêtres de 128, en nats par caractère.

Pourquoi constant : sans décroissance, le modèle après D tokens est exactement celui que
donnerait une exécution arrêtée à D tokens. Une seule exécution donne donc la perte à
chaque D, et la section 3 peut utiliser tous les checkpoints. Une planification qui décroît
vers la fin donnerait des pertes finales plus basses, et lierait chaque checkpoint à la
longueur prévue.

Hägele et al. ([arXiv 2405.18392](https://arxiv.org/abs/2405.18392), 2024)
gardent les deux. On entraîne à taux constant et, pour chaque longueur voulue, on crée une
branche où le taux décroît jusqu'à zéro sur une courte portion finale, un « cooldown »
(refroidissement). Ils trouvent que cela passe à l'échelle aussi fiablement qu'une
planification cosinus de cette longueur : une longue exécution et quelques branches peu
coûteuses en remplacent donc beaucoup. Cette planification « warmup-stable-decay »
(montée, plateau, décroissance) est aujourd'hui courante pour cette raison. On se passe des
cooldowns : chaque chiffre donné ici est une perte à taux constant.

**Deux graines pour les deux plus petits.** d 32 et d 48 tournent aussi avec la graine 1
(une autre initialisation, et un autre tirage de 81% des fenêtres, dans un autre ordre).
L'écart entre leurs deux graines est la seule mesure du bruit que nous ayons, et il mélange les deux
sources : les poids de départ et le texte vu par chaque exécution. Chaque figure le montre
sous forme de bande.

![Perte sur les données mises de côté en fonction des tokens pour six tailles, avec les références unigramme et bigramme](figures/loss_curves.png)

| d | 0.25M tokens | 0.5M | 1M | 2M | 4M | 4M, graine 1 |
|---|---|---|---|---|---|---|
| 32 | 4.503 | 3.799 | 3.132 | 2.683 | 2.492 | 2.486 |
| 48 | 4.302 | 3.471 | 2.857 | 2.553 | 2.430 | 2.432 |
| 64 | 4.172 | 3.244 | 2.693 | 2.485 | 2.380 | |
| 96 | 3.807 | 2.889 | 2.554 | 2.429 | 2.239 | |
| 160 | 3.231 | 2.595 | 2.451 | 2.302 | 2.031 | |
| 256 | 2.763 | 2.490 | 2.387 | 2.122 | 1.855 | |

Deux références (baselines), comptées sur la partie d'entraînement (lissage « plus un ») et
évaluées sur le texte mis de côté : une table des fréquences de caractères seuls donne
3.169 nats, une table de paires de caractères 2.446.

Ce que montrent les courbes :

- À chaque nombre de tokens, un modèle plus large a une perte plus basse.
- Les trois plus petits finissent près de la table de bigrammes (2.49, 2.43 et 2.38 contre
  2.45) : après 4 millions de caractères, ils n'ont guère appris plus que des paires de lettres.
- Les plus grands descendent vite vers le niveau des bigrammes, s'aplatissent à côté, puis
  redescendent (d 256 passe de 2.39 à 1 million de tokens à 1.86 à 4 millions). Aucun n'a
  cessé de descendre.
- Les deux graines s'accordent de près à 4 millions de tokens (écarts de 0.006 et 0.002),
  moins au début (0.066 pour d 48 à 0.25 million).

Un texte de d 256 à 4 millions de tokens, le début de 160 caractères écrits après « The » à température 1 :
`The of staw ted d0 , Binde , Heng , prifuse mading of the Astariels , gen deat Zhay Fady wadden od tos her bages`.
La longueur des mots et les espaces sont justes, la plupart des mots ne le sont pas ;
l'explorable a un échantillon de chaque taille.

## 2 · Ajuster les lois

Une **loi de puissance** L = c · N^(−α) est une droite dans l'espace log-log :
log L = log c − α log N. L'ajustement est donc une droite des moindres carrés à travers les
points (log N, log L), et α est l'opposé de sa pente.

**Vérifie d'abord la fonction d'ajustement.** Avant d'y mettre la moindre vraie perte,
`src/fit.py` lui donne des pertes fabriquées avec α = 0.1 aux six vrais N, avec un bruit
d'écart type 0.01 sur log L. La graine 0 redonne α = 0.1003 ; sur 1 000 tirages, moyenne
0.1000, écart type 0.0029, de 0.090 à 0.111. Une fonction d'ajustement qui échouerait ici
ôterait tout sens aux chiffres qui suivent. L'exercice (b) l'écrit.

![L en fonction de N à 4 millions de tokens avec la droite ajustée ; L en fonction de D avec les ajustements des deux plus grands](figures/fit.png)

**L(N) à 4 millions de tokens.** Les six pertes de la graine 0 donnent **α = 0.074**, avec
R² = 0.962 dans l'espace log. Avec la graine 1 à la place pour les deux plus petits : α
0.073, R² 0.960. Chaque passage à la taille supérieure baisse la perte de 0.050 à 0.208
nats, soit entre 9 et 37 fois le plus grand écart entre graines (0.0056).

Trois raisons de prendre ce chiffre avec prudence :

- **Les points se courbent.** Les résidus par rapport à la droite, du plus petit modèle au
  plus grand, sont −0.030, +0.004, +0.025, +0.023, 0.000, −0.021 (en log L) : la perte
  baisse lentement de d 32 à 64 (0.11 nats) et vite de 64 à 256 (0.53). Une seule droite
  résume grossièrement six points.
- **α bouge avec le budget.** Le même ajustement à des checkpoints plus précoces donne :

  | Tokens | 0.25M | 0.5M | 1M | 2M | 4M |
  |---|---|---|---|---|---|
  | α | 0.121 | 0.107 | 0.064 | 0.053 | 0.074 |
  | R² | 0.957 | 0.980 | 0.928 | 0.976 | 0.962 |

  Comme aucun modèle n'a fini d'apprendre à 4 millions de tokens, cet α dit à quelle
  vitesse chaque taille apprend en 977 pas à un seul taux d'apprentissage, autant que ce
  que chaque taille pourrait atteindre.
- **Le bruit n'est mesuré qu'à deux tailles.** Les plus grandes ont tourné avec une seule
  graine chacune.

**L(D) pour les deux plus grands.** L'ajustement de log L sur log D aux checkpoints de 0.5,
1, 2 et 4 millions de tokens donne β = 0.115 (R² 0.960) pour d 160 et β = 0.144
(R² 0.956) pour d 256. Quatre points sur des courbes qui s'aplatissent puis redescendent :
ici aussi, une loi de puissance n'est qu'un ajustement approximatif.

**Un ajustement conjoint, pour l'explorable.** Une seule formule pour toute la grille, de la
forme utilisée par Chinchilla :

```
L(N, D) = E + A / N^α + B / D^β
```

Ajustée aux 42 checkpoints de la graine 0 après le warmup (recherche sur grille pour α et β,
moindres carrés sur L pour E, A et B ; Chinchilla minimisait plutôt une perte de Huber sur
log L, qui donne moins de poids aux valeurs aberrantes : les deux ajustements ne sont donc
pas les mêmes) : E = 0.842, A = 10.2, B = 2 375, α = 0.18, β = 0.58. Elle s'écarte des
vrais points de 0.109 nats en moyenne quadratique, et jusqu'à 0.331 (d 32 à 0.5 million de
tokens), parce que les vraies courbes s'aplatissent près du niveau des bigrammes et que
cette forme ne le peut pas. E, le plancher que la formule atteint avec N et D infinis, est
la valeur, quelle qu'elle soit, qui ajuste la courbe à cette fenêtre ; ce n'est pas
une limite mesurée du texte anglais.

## 3 · La taille optimale à calcul donné

L'entraînement coûte environ **C = 6ND** opérations en virgule flottante : 2N par token pour
la passe avant, environ 4N pour la passe arrière. À C donné, faut-il entraîner un grand
modèle sur peu de tokens, ou un petit sur beaucoup ?

Avec un taux d'apprentissage constant, chaque checkpoint tient lieu d'une exécution de cette
longueur ; chaque taille donne donc une courbe de la perte en fonction de C.
`src/frontier.py` prend les checkpoints d'après le warmup, interpole la courbe de chaque
taille en log-log et, à 40 budgets espacés régulièrement en log C de 1.5 × 10¹¹ à
7.6 × 10¹³, garde la taille dont la perte est la plus basse. L'exercice (c) l'écrit.

![Perte en fonction du calcul pour six tailles ; la meilleure taille à chaque budget](figures/frontier.png)

| Meilleure taille | Aux budgets de | à | Son exécution s'arrête à |
|---|---|---|---|
| d 32 | 1.5 × 10¹¹ | 1.2 × 10¹² | 1.2 × 10¹² |
| d 48 | 1.4 × 10¹² | 2.7 × 10¹² | 2.7 × 10¹² |
| d 64 | 3.1 × 10¹² | 4.3 × 10¹² | 4.8 × 10¹² |
| d 96 | 5.1 × 10¹² | 9.6 × 10¹² | 1.1 × 10¹³ |
| d 160 | 1.1 × 10¹³ | 2.9 × 10¹³ | 3.0 × 10¹³ |
| d 256 | 3.4 × 10¹³ | 7.6 × 10¹³ | 7.6 × 10¹³ |

Aux 40 budgets, le gagnant est la **plus petite taille dont l'exécution atteint encore ce
budget** : partout où deux tailles se recouvrent, la plus petite, entraînée sur plus de
tokens, a la perte la plus basse. Chaque taille gagne jusqu'à ce que son exécution s'arrête
à 4 millions de tokens, puis passe le relais à la suivante. Avec la graine 1 pour d 32 et
48, le gagnant est le même aux 40 budgets.

Cet escalier ne situe donc pas un optimum entre les tailles. Il suit les endroits où nos
exécutions s'arrêtent. La perte de la frontière remonte même à chaque passage de relais
(2.494 à 1.2 × 10¹² avec d 32, 2.544 à 1.4 × 10¹² avec d 48), ce qu'un véritable optimum ne
fait jamais : avec plus de calcul, on peut toujours faire au moins aussi bien. Ce que la
grille dit, en revanche, c'est qu'à ces budgets plus de tokens valent mieux que plus de paramètres,
et que nous avons manqué de tokens avant de trouver où cela s'inverse.

**Tokens par paramètre** (D / N) : à 4 millions de tokens, le rapport va de 78.7 (d 32) à
1.27 (d 256) ; d 64 tombe à 20.0, la règle empirique de Chinchilla (section 4). Selon cette
règle, d 96 et les tailles au-dessus manquent de données à tous les budgets d'ici, ce qui
cadre avec la victoire du plus petit modèle dans chaque recouvrement.

Une droite à travers les marches (N du gagnant en fonction de C, en laissant de côté les
budgets où d 256 gagne, puisqu'il n'y avait rien de plus grand pour le battre) a une pente
de 0.76. L'ajustement conjoint de la section 2 implique N_opt ∝ C^0.763 (β / (α + β)). Les
deux s'accordent, et tous deux sont proches du 0.73 de Kaplan, mais le premier mesure un
escalier et le second prolonge une formule qui s'écarte des données, jusqu'à 0.33 nats.
Ne prends ni l'un ni l'autre pour une loi.

**C'est une démonstration, pas une mesure.** Pour trouver une vraie taille optimale à calcul
donné, il faut à chaque taille des exécutions assez longues pour dépasser son meilleur
point, un taux d'apprentissage réglé pour elle, plusieurs graines, et une prévision écrite
avant l'exécution.

**6ND sous-estime le coût des petits modèles.** Les scores d'attention coûtent environ
2 · couches · contexte · d opérations de plus par token dans la passe avant, que 6ND laisse
de côté. (On compte ici toute la matrice de scores 128 × 128, parce que notre attention la
calcule en entier puis masque le futur ; un kernel causal en ferait environ la moitié.)
Cela représente 24% de la passe avant à d 32 et 4% à d 256
(`results/frontier.json`, `flops_note`). En tenir compte décalerait vers la droite les
courbes des petits modèles.

## 4 · Kaplan et Chinchilla

Kaplan et al., [Scaling Laws for Neural Language
Models](https://arxiv.org/abs/2001.08361) (OpenAI, 2020), ont entraîné des transformers de
768 paramètres hors embeddings à 1.5 milliard, sur du texte du web, en tokens de
sous-mots. La perte suivait des lois de puissance en N, en D et en calcul sur de nombreux
ordres de grandeur, avec α_N ≈ 0.076 et α_D ≈ 0.095, et dépendait peu de la forme du modèle
à N fixé. Pour un budget de calcul fixé, ils ont trouvé N_opt ∝ C^0.73 : consacre à la
taille l'essentiel d'un budget plus grand, et arrête l'entraînement bien avant la
convergence.

Hoffmann et al., [Training Compute-Optimal Large Language
Models](https://arxiv.org/abs/2203.15556) (DeepMind, 2022), « Chinchilla », ont entraîné plus
de 400 modèles de 70 millions à 16 milliards de paramètres et trouvé que N_opt et D_opt
croissent tous deux à peu près comme C^0.5 : environ 20 tokens par paramètre. Chinchilla,
70 milliards de paramètres sur 1 400 milliards de tokens, a battu Gopher, 280 milliards de
paramètres sur 300 milliards de tokens, à calcul égal. La forme qu'ils ajustent est celle de
la section 2, avec E = 1.69, α = 0.34, β = 0.28 (par leur troisième méthode, qui ajuste cette
formule à toutes les exécutions à la fois). Ils ont attribué une bonne part de l'écart avec
Kaplan à la planification du taux d'apprentissage : les checkpoints intermédiaires de Kaplan
venaient d'exécutions dont la planification était réglée pour une longueur plus grande, le
piège qu'évite le taux constant de la section 1. Des travaux ultérieurs ont trouvé d'autres
causes : compter N sans les embeddings à petite échelle (Pearce et Song, [Reconciling Kaplan
and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907), 2024), et le coût de la
couche de sortie, le warmup et le réglage de l'optimiseur (Porian et al., [Resolving
Discrepancies in Compute-Optimal Scaling of Language
Models](https://arxiv.org/abs/2406.19146), 2024). Une réplication de cette troisième méthode
a trouvé ses valeurs ajustées difficiles à reproduire (Besiroglu et al., [Chinchilla Scaling:
A replication attempt](https://arxiv.org/abs/2404.10102), 2024) ; leur nouvel ajustement donne
α ≈ 0.35 et β ≈ 0.37, toujours près de 20 tokens par paramètre. Schaeffer et al.
([arXiv 2509.23963](https://arxiv.org/abs/2509.23963), 2025) trouvent que la prescription
résiste à la façon dont on compte les paramètres des modèles et à des erreurs notables dans
ces comptes, même si elle est surtout sensible aux erreurs qui les poussent tous dans le même
sens.

**Depuis Chinchilla : entraîner plus petit, plus longtemps.** Chinchilla ne minimise que le
calcul d'entraînement. Un modèle qui répondra à beaucoup de requêtes coûte aussi du calcul à
chaque réponse et, en le comptant, Sardana et al.
([arXiv 2401.00448](https://arxiv.org/abs/2401.00448), 2023) trouvent qu'il devrait être plus
petit et entraîné plus longtemps ; leurs modèles ont continué à progresser jusqu'à 10 000
tokens par paramètre. Gadre et al. ([arXiv 2403.08540](https://arxiv.org/abs/2403.08540),
2024) montrent que de telles exécutions « surentraînées » restent prévisibles : à partir de
104 modèles, ils prédisent une exécution 32 fois au-delà du rapport de Chinchilla. L'article
sur Llama 3 (Grattafiori et al., [arXiv 2407.21783](https://arxiv.org/abs/2407.21783),
2024) choisit la taille de son modèle de 405 milliards de paramètres pour qu'elle soit à peu
près optimale à calcul donné sur un corpus d'environ 15 000 milliards de tokens, et entraîne
ses modèles plus petits "much longer than is compute-optimal" (bien plus longtemps que
l'optimum à calcul donné), pour qu'ils servent mieux au même coût d'inférence.

**Comment ajuster avec un petit budget.** Choshen, Zhang et Andreas ([A Hitchhiker's
Guide to Scaling Law Estimation](https://arxiv.org/abs/2410.11840), 2024)
estiment plus de 1 000 lois à partir de 485 modèles publiés. Ils trouvent qu'ajuster sur les
checkpoints intermédiaires, et pas seulement sur les pertes finales, rend une loi bien plus
exacte, et que les graines varient tellement que plusieurs petits modèles valent parfois
mieux qu'un seul grand. Ce module suit le premier conseil, puisque ses ajustements utilisent
tous les checkpoints d'après le warmup, et en partie le second : deux graines des plus petits
modèles mesurent le bruit, mais aucun ajustement n'en fait la moyenne. Gemstones (McLeish et
al., [arXiv 2502.06857](https://arxiv.org/abs/2502.06857), 2025), sur plus de 4 000
checkpoints, trouve que les prescriptions changent avec les formes de modèles et les
checkpoints choisis pour l'ajustement : une raison de plus de prendre les nôtres avec
prudence.

Notre α = 0.074 est proche du 0.076 de Kaplan, et notre exposant de N_opt, 0.76, est proche
de leur 0.73. Ne tire rien de ces deux coïncidences : des caractères au lieu de sous-mots,
six petites tailles sur un intervalle étroit, et des exécutions qui s'arrêtent avant qu'aucun
modèle ait fini d'apprendre. Elles ne confirment ni ne testent aucun des deux articles.

**Ce qu'un ajustement jouet ne peut pas dire :**

- **Le plancher.** E demande des exécutions assez longues pour s'aplatir ; les nôtres ne le
  font jamais.
- **L'exposant hors de l'intervalle.** Six tailles sur un facteur 62 en N, avec une courbure
  visible, disent peu de chose d'un facteur 1 000 au-delà.
- **Le rapport optimal à calcul donné.** La section 3 montre que des exécutions qui s'arrêtent
  toutes au même nombre de tokens font apparaître un faux escalier ; ce rapport demande des exécutions
  qui dépassent le meilleur point de chaque taille.
- **L'effet de la recette.** Nous avons utilisé un seul taux d'apprentissage pour toutes les
  tailles. Le meilleur taux change en général avec la taille, donc le régler pour chacune
  pourrait changer α. Le remède habituel est μP (Yang et al., [Tensor Programs
  V](https://arxiv.org/abs/2203.03466), 2022) : une façon d'adapter à la largeur
  l'initialisation et le taux d'apprentissage de chaque couche, pour que le meilleur taux ne
  bouge pas quand le modèle grandit. La section 5 vérifie notre taux sur des modèles de largeur 128
  entraînés avec la même recette : chaque bras finit 0.15 à 0.23 nats plus bas à 10⁻³
  qu'au 3 × 10⁻⁴ de ce module ; le taux utilisé ici est donc trop bas pour des exécutions
  aussi courtes.

## 5 · Mélange d'experts : paramètres totaux contre paramètres actifs

Cette section est un détour par l'architecture : le module 20 n'en a pas besoin, et tu peux
y revenir plus tard.

Un mélange d'experts a sa place dans une leçon sur l'échelle parce qu'il coupe en deux « la
taille du modèle » : les paramètres qu'il a, et les paramètres que chaque token utilise.

Les sections 1 à 4 comptent un seul N par modèle : chaque paramètre travaille sur chaque
token. Un **mélange d'experts** (mixture of experts, MoE) rompt avec cela. Il remplace le MLP
d'un bloc par E MLP plus petits, les **experts**, et un **routeur** : une application linéaire
qui donne à chaque token un score pour chacun des E experts. Seuls les k experts les mieux
notés tournent sur ce token, et leurs sorties sont additionnées, pondérées par le routeur. Le
modèle a donc beaucoup de paramètres au **total**, mais chaque token n'utilise que les
paramètres **actifs** : l'attention, le routeur et k experts. Le calcul d'entraînement suit le
nombre d'actifs, C ≈ 6 · N_active · D, alors que ce que le modèle peut stocker croît avec le
total.

Mixtral 8x7B, d'après sa fiche : 8 experts par couche, 2 par token, 46.7 milliards de
paramètres au total et 12.9 milliards actifs
([Jiang et al., 2401.04088](https://arxiv.org/abs/2401.04088), section 2.1).
Il utilise 25% de ses experts mais 27.6% de ses paramètres, puisque l'attention et les
embeddings sont communs à tous les tokens (exercice d).

**Les pièces, telles que les vrais modèles les utilisent.** Chaque chiffre ci-dessous est lu
dans la fiche du modèle, dans l'explorateur d'architectures ; chaque lien l'y ouvre.

| Pièce | Ce qu'elle fait | Dans les fiches |
|---|---|---|
| routage top-k | softmax sur les scores des experts, on garde les k plus grands, on renormalise leurs poids | [Mixtral 8x7B](../../explorables/05b-architecture-explorer.html#m=mixtral-8x7b) : top-2 sur 8. [Llama 4 Maverick](../../explorables/05b-architecture-explorer.html#m=llama-4-maverick) : top-1 sur 128, plus un expert partagé, une couche sur deux ; 400 milliards au total, 17 milliards actifs |
| experts à grain fin | beaucoup d'experts étroits au lieu de quelques larges, pour qu'un token choisisse un mélange plus fin | [DeepSeekMoE 16B](../../explorables/05b-architecture-explorer.html#m=deepseek-moe-16b) : 64 experts de largeur 1 408, chacun un quart d'un MLP standard, top-6. [Qwen3 235B-A22B](../../explorables/05b-architecture-explorer.html#m=qwen3-235b-a22b) : 128 experts de largeur 1 536, top-8, 235.1 milliards au total, 22.2 milliards actifs. [Inkling 2 Small](../../explorables/05b-architecture-explorer.html#m=inkling-2-small) : 384 experts, 8 routés, 594 milliards au total, 17 milliards actifs |
| experts partagés | un ou deux experts que chaque token fait tourner, pour ce dont tous les tokens ont besoin ; les experts routés peuvent alors se spécialiser | DeepSeekMoE 16B : 2 partagés. [DeepSeek-V3](../../explorables/05b-architecture-explorer.html#m=deepseek-v3) : 256 routés et 1 partagé, top-8, 671 milliards au total, 37 milliards actifs |
| une perte d'équilibrage | un terme ajouté à la perte, minimal quand les tokens se répartissent uniformément entre les experts | celle de Switch Transformer (plus bas). Qwen3 235B-A22B : une perte d'équilibrage de charge calculée sur le lot (batch) global |
| un biais d'équilibrage | aucun terme de perte : un biais par expert, ajouté à son score seulement pour choisir les k premiers, relevé un peu quand l'expert est inoccupé et abaissé un peu quand il est chargé | DeepSeek-V3 ([Wang et al., 2408.15664](https://arxiv.org/abs/2408.15664)). Inkling 2 Small : "a learned bias only steers the top-8 choice" (un biais appris n'oriente que le choix des 8 premiers) |
| premières couches denses | les premiers blocs gardent un MLP simple | DeepSeek-V3 : les 3 premiers sur 61. DeepSeekMoE 16B : le premier sur 28 ; son article dit que l'équilibre de charge converge plus lentement dans la première couche |

Les sources sont celles de chaque fiche : les articles de Mixtral, de DeepSeekMoE
([2401.06066](https://arxiv.org/abs/2401.06066)), de DeepSeek-V3
([2412.19437](https://arxiv.org/abs/2412.19437)) et de Qwen3
([2505.09388](https://arxiv.org/abs/2505.09388)), le billet de Meta sur Llama 4 et sa
configuration, et la model card et la configuration d'Inkling 2 Small.

**Pourquoi équilibrer.** Un routeur qui envoie la plupart des tokens à un seul expert gaspille
les autres et, sur de nombreuses puces, c'est l'expert le plus chargé qui impose le rythme.
Pire, le phénomène s'entretient : l'expert qui reçoit plus de tokens apprend plus vite,
obtient de meilleurs scores, et en reçoit encore plus. Shazeer et al.
([1701.06538](https://arxiv.org/abs/1701.06538), 2017), qui ont apporté la couche à porte
parcimonieuse (sparsely gated) aux modèles de langage, ont ajouté des pertes d'équilibrage dès
le départ. Switch Transformer (Fedus, Zoph et Shazeer,
[2101.03961](https://arxiv.org/abs/2101.03961), 2021) envoie chaque token à un seul expert et
utilise un seul terme, E · Σ_e f_e · P_e, où f_e est la part des tokens routés vers l'expert e
et P_e sa probabilité moyenne selon le routeur. Il vaut 1 quand les deux sont uniformes, et
grandit quand les deux se concentrent sur les mêmes experts. L'exercice (d) l'écrit.

**L'expérience.** `src/moe.py` importe le `model.py` du module 04 (par son chemin, comme le
fait le module 18), le construit en largeur 128 avec 4 couches et 4 têtes, la forme de la
famille de la section 1, et remplace le MLP de chaque bloc. Mêmes données, même recette qu'à la
section 1 : 977 pas de 32 × 128 caractères, un taux constant de 3 × 10⁻⁴, deux graines par
bras. N compte les paramètres hors embeddings comme à la section 1 ; « actifs » laisse de
côté les experts qu'un token n'utilise pas.

| Bras | Partie feed-forward de chaque bloc |
|---|---|
| dense | le MLP du module 04, 128 → 512 → 128 |
| dense_wide | un seul MLP 128 → 2 048 → 128 : la taille totale des bras MoE |
| moe8 | 8 experts de largeur 256, top-2 : la taille active de dense, le total de dense_wide |
| moe8_bal | la même, plus la perte d'équilibrage de Switch avec un poids de 0.01 |
| moe32_bal | 32 experts de largeur 64, top-8, perte d'équilibrage : grain fin |
| moe30s_bal | 1 expert partagé de largeur 128 et 30 routés de largeur 64, top-6, perte d'équilibrage |
| moe8_all | 8 experts de largeur 256, les 8 tournent, mélangés selon les poids du routeur : aucune parcimonie |

Le dernier bras est un témoin que nous avons ajouté après l'exécution des six premiers,
pour savoir d'où venait leur gain ; il ne figurait pas dans la prévision.

Pour aller vite sur le GPU Apple, le script fait tourner chaque expert sur chaque token et
multiplie par zéro ceux qui ne sont pas choisis. Une répartition (dispatch) qui ne fait tourner
chaque expert que sur ses propres tokens donne les mêmes sorties et les mêmes gradients (les
tests le vérifient), mais elle était plusieurs fois plus lente dans nos essais. Les temps
écoulés ci-dessous ne sont donc pas ce qu'économise un vrai kernel de MoE ; ce sont les nombres
de paramètres qui comptent.

**Prévision**, écrite avant l'exécution :

1. Perte sur les données mises de côté : dense_wide sous tous les bras MoE, tous les bras MoE sous dense, aux deux graines. Les bras MoE comblent 30–60% de l'écart entre les deux.
2. Grain fin (moe32_bal) et expert partagé (moe30s_bal) à moins de 0.02 de moe8_bal, légèrement plus bas s'il y a une différence.
3. Sans le terme d'équilibrage, dans au moins une couche, le plus chargé des 8 experts prend plus de deux fois sa part équitable (plus de 25% des places). Avec lui, chaque expert reste entre 0.5 et 1.5 fois sa part équitable.
4. Le terme d'équilibrage coûte au plus 0.01 nats.
5. Au moins un expert de la première couche prend surtout des espaces ou de la ponctuation, à plus de deux fois leur part dans le texte.

Nous tiendrions un écart pour réel au-dessus de 0.02 nats, d'après les écarts entre graines de
la section 1 à 4 millions de tokens (0.002 à 0.006).

![Perte sur les données mises de côté en fonction de N, bras MoE à leur nombre de paramètres actifs (plein) et total (creux) ; charge des experts avec et sans le terme d'équilibrage](figures/moe.png)

| Bras | Actifs | Total | Graine 0 | Graine 1 | Graine 2 | Moyenne |
|---|---|---|---|---|---|---|
| dense | 0.79M | 0.79M | 2.111 | 2.110 | 2.085 | 2.102 |
| dense_wide | 2.37M | 2.37M | 2.128 | 2.149 | 2.173 | 2.150 |
| moe8 | 0.80M | 2.38M | 2.007 | 1.980 | 1.982 | 1.990 |
| moe8_bal | 0.80M | 2.38M | 1.977 | 1.972 | 1.963 | 1.971 |
| moe32_bal | 0.81M | 2.40M | 1.954 | 1.968 | 1.973 | 1.965 |
| moe30s_bal | 0.81M | 2.40M | 1.936 | 1.957 | 1.959 | 1.951 |
| moe8_all | 2.38M | 2.38M | 2.028 | 2.024 | 2.011 | 2.021 |

Les colonnes « Actifs » et « Total » comptent les paramètres hors embeddings, N. La perte sur
les données mises de côté est en nats par caractère après 4 millions de tokens. Les graines 0
et 1 sont dans `results/moe.json` ; la graine 2 a été ajoutée à la relecture
(`moe.py --controls`, `results/moe_controls.json`). La dispersion des trois graines atteint
0.045 (dense_wide) et va de 0.014 à 0.027 pour les autres. Un pas prenait 21.5 ms pour dense,
53.1 pour dense_wide et 58–68 pour les bras MoE, qui font tous tourner chaque expert.

Le bras dense tombe sur la courbe de la section 1 : son 2.110 à 0.79 million se place entre
d 96 (0.45 million, 2.239) et d 160 (1.24 million, 2.031), et à moins de 0.05 de la droite de
la section 2 en log L (un test le vérifie). Les bras MoE, avec les mêmes 0.8 million de
paramètres actifs, atteignent 1.95–1.99, une perte que la section 1 n'atteint qu'entre d 160 et
d 256 (3.16 millions, 1.855).

**Vérifications ajoutées à la relecture.** Deux résultats ci-dessus semblaient trop beaux pour
être crus sur parole : chaque bras MoE battait un modèle dense trois fois plus gros que
dense, et ce modèle dense plus large faisait moins bien que dense. La relecture a cherché à savoir si la
comparaison était équitable, avec deux témoins, tous deux dans `results/moe_controls.json` :

- **dense_gated** : 8 experts de largeur 64, les 8 tournent, mélangés selon les poids du routeur. C'est la taille de dense (0.80 million) avec la porte du routeur : la sortie de chaque expert est multipliée par un poids qui dépend du token, un produit que le MLP simple n'a pas.
- **Le taux d'apprentissage.** Le taux de la section 1, 3 × 10⁻⁴, n'a jamais été réglé. Nous avons relancé chaque bras à 10⁻³ (graines 0 et 1), et dense, dense_wide et moe8_bal à trois autres taux (graine 0).

| Bras | 3 × 10⁻⁴, 3 graines | 10⁻³, 2 graines |
|---|---|---|
| dense | 2.102 | 1.926 |
| dense_wide | 2.150 | 1.929 |
| dense_gated | 2.079 | 1.845 |
| moe8 | 1.990 | 1.842 |
| moe8_bal | 1.971 | 1.818 |
| moe32_bal | 1.965 | 1.777 |
| moe30s_bal | 1.951 | 1.775 |
| moe8_all | 2.021 | 1.840 |

| Graine 0 | 10⁻⁴ | 3 × 10⁻⁴ | 6 × 10⁻⁴ | 10⁻³ | 2 × 10⁻³ |
|---|---|---|---|---|---|
| dense | 2.368 | 2.111 | 1.976 | 1.922 | 1.876 |
| dense_wide | 2.349 | 2.128 | 2.018 | 1.927 | 1.828 |
| moe8_bal | 2.310 | 1.977 | 1.864 | 1.822 | 1.778 |

Il en découle trois choses. D'abord, le taux de la recette est bien trop bas pour cette
longueur : chaque bras est 0.15–0.23 nats plus bas à 10⁻³, et le meilleur taux se trouve à
2 × 10⁻³ ou au-dessus pour les trois bras balayés. Ensuite, la contre-performance de
dense_wide venait du taux : à 2 × 10⁻³, il est 0.048 sous dense. Enfin, la porte explique
l'essentiel du gain des MoE à taille active égale : à 10⁻³, dense_gated est 0.081 sous dense, et
moe8_bal seulement 0.027 sous dense_gated. Le MoE continue de battre les deux bras denses à tous
les taux essayés, mais son avance sur dense_wide se réduit quand le taux monte : 0.18 nats à
3 × 10⁻⁴, 0.11 à 10⁻³ (moyennes), 0.05 à 2 × 10⁻³ (graine 0 seulement).

**À quel point le routeur répartit les tokens uniformément.** Part des places routées que prend
chaque expert sur tous les tokens mis de côté, comparée à la part équitable 1/E ; l'expert le
plus chargé et le moins utilisé sur les quatre couches et les graines 0 et 1 :

| Bras | Expert le plus chargé | Expert le moins utilisé |
|---|---|---|
| moe8, sans le terme | 2.77 × la part équitable (couche 1, graine 0) | 0.01 × la part équitable |
| moe8_bal | 1.30 × | 0.73 × |
| moe32_bal | 1.46 × | 0.59 × |
| moe30s_bal | 1.63 × | 0.60 × |

Aucun expert n'est resté totalement inutilisé, même sans le terme, mais dans la couche 1 de la
graine 0 un expert a pris 35% des places et un autre 0.1%.

**Ce que prennent les experts.** Pour chaque expert, les caractères d'entrée des tokens routés
vers lui, comparés à l'ensemble du texte (19.4% d'espaces, 27.7% de voyelles minuscules, 43.5%
de consonnes minuscules, 3.1% de ponctuation), graine 0 :

| Bras, couche, expert | Part des places | Ses tokens | Les plus fréquents |
|---|---|---|---|
| moe8_bal, couche 0, expert 4 | 11.2% | 86.9% d'espaces | espace, g, 0 |
| moe8_bal, couche 0, expert 3 | 16.3% | 71.8% de voyelles | e, a, i |
| moe8_bal, couche 0, expert 2 | 13.1% | 97.6% de consonnes | t, n, r |
| moe30s_bal, couche 0, expert 9 | 3.2% | 98.9% d'espaces | espace, p, u |
| moe30s_bal, couche 0, expert 19 | 3.7% | 99.6% de voyelles | e, a, o |
| moe8 (sans le terme), couche 1, expert 6 | 1.7% | 75.2% de ponctuation | , . = |

Les tokens des experts spécialisés dans les espaces se trouvent en moyenne 4 caractères après le début de leur
mot : l'espace qui termine un mot. Dans la couche 0, c'est la séparation facile : le routeur y
lit l'embedding du caractère après une seule couche d'attention, donc le caractère lui-même est
l'essentiel de ce qu'il voit. Les couches plus profondes mélangent davantage ;
`results/moe.json` liste tous les experts. Une copie réentraînée de moe8_bal, graine 0, a séparé
la couche 0 de la même façon, avec les mêmes numéros d'experts.

**Bilan des prévisions.**

1. **Manquée.** Chaque bras MoE a battu les deux bras denses, à chaque graine et aux deux taux. dense_wide n'a pas battu dense à 3 × 10⁻⁴ (2.150 contre 2.102), mais la relecture a montré que cela venait du taux : à 2 × 10⁻³, il est 0.048 plus bas. L'essentiel du gain des MoE à taille active égale vient de la porte du routeur, pas des experts supplémentaires : dense_gated, à la taille de dense, prend 0.081 des 0.108 d'avance de moe8_bal à 10⁻³ (0.022 sur 0.131 à 3 × 10⁻⁴, dans la dispersion entre graines). Le témoin moe8_all, ajouté après la première exécution, va dans le même sens : il fait tourner les 8 experts et bat quand même dense_wide.
2. **Non démontrée au taux de la recette, tenue à 10⁻³.** À 3 × 10⁻⁴, avec trois graines, moe32_bal est 0.006 sous moe8_bal et moe30s_bal 0.020 dessous, tous deux dans la dispersion entre graines. À 10⁻³, tous deux sont environ 0.04 sous moe8_bal, deux fois la dispersion de deux graines.
3. **Tenue.** Sans le terme, l'expert le plus chargé a atteint 2.77 × sa part équitable ; avec lui, les 8 sont restés entre 0.73 et 1.30 ×.
4. **Tenue, et mieux que prévu :** le terme a fait baisser la perte, de 0.019 à 3 × 10⁻⁴ et de 0.024 à 10⁻³ (moyennes). Au premier taux, c'est moins que la dispersion entre graines ; au second, les graines des deux bras ne se recouvrent pas.
5. **Tenue.** L'expert 4 de la couche 0 prend 86.9% d'espaces, 4.5 fois leur part.

Les écarts entre graines étaient plus grands que ceux de la section 1, jusqu'à 0.045 sur trois
graines ; le seuil de 0.02 que nous avions fixé était donc trop fin pour cette expérience.

**Ce que cela dit et ne dit pas.** Un modèle de caractères à 4 couches sur 4 millions de
caractères n'est pas un modèle de 600 milliards de paramètres sur des milliers de milliards de
tokens. Ici, un MoE bat un modèle dense de même taille active à tous les taux essayés, comme les
labos le rapportent à grande échelle. Mais l'essentiel de cette avance est la porte du routeur,
qu'un modèle dense de même taille peut avoir aussi ; les experts, au-delà d'elle, ont ajouté
0.027 nats à 10⁻³. Face à un modèle dense de même taille totale, l'avance est tombée de 0.18 à
0.05 nats quand le taux est monté à 2 × 10⁻³, et nous n'avons trouvé le meilleur taux d'aucun
bras : cette expérience ne peut donc pas dire ce que donne la comparaison quand chacun est à son meilleur.
Les grands modèles denses ont déjà une porte dans chaque MLP (SwiGLU, dans le tableau des
changements ultérieurs du module 04) ; un MLP à GELU comme le nôtre n'en a pas, ce qui peut
donner à la porte du routeur plus de valeur ici que là-bas. Une seule longueur, trois graines :
cela ne confirme ni ne réfute les choix des labos.

## Mise en place

```bash
cd modules/19-scaling-laws/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| Le code du char-GPT du module 04 | 7 Ko | copié dans `src/char_gpt.py` ; aucun poids nécessaire, chaque modèle s'entraîne de zéro. Le `src/moe.py` de la section 5 importe plutôt le `model.py` du module 04 lui-même |
| wikitext-103, les 5 000 000 premiers caractères | environ 12 Mo lus dans un fichier de 157 Mo | `~/.cache/huggingface/mlcourse/`, à la première exécution de `train.py` ; réutilisé si les modules 11 ou 12 ont déjà mis en cache un extrait plus long |

`src/corpus.py` lit wikitext comme le font les modules 11 et 12 : il ouvre le fichier Parquet
par HTTP et lit des groupes de lignes (row groups) jusqu'à avoir les caractères qu'il lui faut.
Wikitext est sous licence CC BY-SA 3.0. Un token est ici un caractère. Le vocabulaire est fait
de tous les caractères vus au moins 10 fois dans la partie d'entraînement (141), plus un
identifiant pour tous les plus rares.

La construction du garde-fou mémoire, la vérification de MPS contre le CPU et une exécution
antérieure qui concordait avec celle-ci sont dans les [notes de labo](#notes-de-labo).

Chaque script note sa durée et son pic de mémoire (le RSS du processus par `getrusage`, et
`torch.mps.driver_allocated_memory()`, lu à chaque évaluation sur les données mises de côté, en
gardant la plus grande valeur) dans son fichier de résultats :

| Script | Minutes | Pic RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/train.py --d 32` (deux graines) | 0.40 | 0.61 Go | 1.13 Go |
| `src/train.py --d 48` (deux graines) | 0.47 | 0.59 Go | 1.18 Go |
| `src/train.py --d 64` | 0.27 | 0.61 Go | 1.19 Go |
| `src/train.py --d 96` | 0.33 | 0.62 Go | 1.22 Go |
| `src/train.py --d 160` | 0.50 | 0.63 Go | 1.10 Go |
| `src/train.py --d 256` | 0.87 | 0.65 Go | 1.14 Go |
| `src/fit.py` | 0.01 | 0.32 Go | 0 (CPU seulement) |
| `src/frontier.py` | 0.00 | 0.21 Go | 0 (CPU seulement) |
| `src/moe.py` (six bras, deux graines) | 11.31 | 0.59 Go | 2.27 Go |
| `src/moe.py --arms moe8_all` | 2.15 | 0.61 Go | 1.13 Go |
| `src/moe.py --controls` (35 exécutions, relecture) | 30.57 | 0.53 Go | 2.28 Go |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1. Les six tailles s'entraînent en 2.8 minutes.

## Lancer

Chaque appel de `train.py` entraîne une taille, affiche sa perte et écrit
`results/train_d<d>.json` ; `--figures` redessine les courbes.

```bash
for d in 32 48 64 96 160 256; do uv run python src/train.py --d $d; done
```

```bash
uv run python src/fit.py --figures
```

```bash
uv run python src/frontier.py --figures
```

```bash
uv run python src/moe.py
```

`moe.py` entraîne les sept bras de la section 5, deux graines chacun, en 13 minutes
environ sur le GPU Apple ; `--arms moe8_all` relance un bras et l'intègre aux résultats.
`--controls` lance les vérifications de la relecture (une troisième graine, dense_gated, cinq
taux d'apprentissage) en 31 minutes environ ; prends d'abord le verrou partagé du GPU.

Redessine toutes les figures à partir des JSON versionnés, sans entraîner aucun modèle :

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
avant de lancer. Les quatre tournent sur le CPU en une seconde.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_count.py`** : compte à la main N pour le bloc du module 04, et le calcul
  C = 6ND. Le test compare ton compte au modèle pour les six largeurs.
- **(b) `exercise_b_fit.py`** : écris la fonction d'ajustement log-log et les pertes
  synthétiques, et vois de combien l'α ajusté s'écarte à trois niveaux de bruit. Le test
  compare ta fonction à `src/fit.py` et à la réponse connue.
- **(c) `exercise_c_frontier.py`** : interpole la perte de chaque taille à un budget donné et
  choisis la meilleure taille. Le test compare les 40 budgets à
  `results/frontier.json`.
- **(d) `exercise_d_router.py`** : le routeur top-k, la perte d'équilibrage de Switch, et les paramètres actifs de Mixtral 8x7B comptés d'après sa fiche. Le test les compare à `src/moe.py` et à la fiche.

## Tests

```bash
uv run pytest
```

Vingt-huit tests, en moins de 10 secondes, sans aucun entraînement. Ils comparent nos solutions
aux scripts, les résultats versionnés au budget du portable, à la bande entre
graines et à la frontière, et l'explorable aux résultats ; pour la section 5, ils vérifient que
les experts multipliés par zéro donnent les mêmes sorties et les mêmes gradients qu'une vraie
répartition, les tailles des bras, et que le bras dense se trouve sur la droite de la
section 2.

## Bilan : tu sais maintenant…

- compter N pour un GPT et dire pourquoi on laisse les embeddings de côté ;
- dire pourquoi un taux d'apprentissage constant permet à une seule exécution d'en représenter beaucoup, de longueurs différentes ;
- ajuster une loi de puissance et dire ce qu'écarte la vérification sur des données synthétiques ;
- dire pourquoi l'α = 0.074 obtenu ici bouge avec le budget de tokens ;
- expliquer pourquoi le gagnant de chaque budget est ici la plus petite taille qui l'atteint ;
- énoncer les réponses de Kaplan et de Chinchilla sur la taille optimale à calcul donné, et une raison de leur différence ;
- dire pourquoi le calcul d'entraînement d'un MoE suit ses paramètres actifs, et ce que font le routage top-k, les experts partagés, les experts à grain fin et un terme d'équilibrage.

## Suite

[Module 20](../20-in-context-learning/README.md). Ce module a mesuré ce qu'apportent plus de
paramètres et plus de données, par l'entraînement. Le module 20 demande ce qu'apportent des
exemples dans le prompt, sans rien changer aux poids.

## Liens

- Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020)
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022), Chinchilla
- Pearce et Song, [Reconciling Kaplan and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907) (2024)
- Porian et al., [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146) (2024)
- Besiroglu et al., [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102) (2024)
- Schaeffer et al., [Evaluating the Robustness of Chinchilla Compute-Optimal Scaling](https://arxiv.org/abs/2509.23963) (2025)
- Hägele et al., [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392) (2024), warmup-stable-decay
- Sardana et al., [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448) (2023)
- Gadre et al., [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540) (2024)
- Grattafiori et al., [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024)
- Choshen, Zhang et Andreas, [A Hitchhiker's Guide to Scaling Law Estimation](https://arxiv.org/abs/2410.11840) (2024)
- McLeish et al., [Gemstones: A Model Suite for Multi-Faceted Scaling Laws](https://arxiv.org/abs/2502.06857) (2025)
- Yang et al., [Tensor Programs V](https://arxiv.org/abs/2203.03466) (2022), μP
- Shazeer et al., [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) (2017)
- Fedus, Zoph et Shazeer, [Switch Transformers](https://arxiv.org/abs/2101.03961) (2021)
- Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024)
- Jiang et al., [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024)
- Wang et al., [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) (2024)
- [Explorateur d'architectures de LLM](../../explorables/05b-architecture-explorer.html#m=deepseek-v3) : tous les modèles MoE de la base du cours, leurs experts dessinés d'après leur configuration
- Merity et al., [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843) (2016), qui a introduit wikitext-103

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Il fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` :
le GPU Apple peut prendre au plus 5.92 Go sur ce Mac de 16 Go, et une exécution qui dépasse
cette limite s'arrête sur une erreur au lieu de pousser le Mac dans le swap.

### Une exécution antérieure

Une exécution antérieure de la même recette, depuis une copie séparée du code sous torch
2.14.0, a donné des pertes sur les données mises de côté à moins de 0.001 de celles de la
section 1 à chaque taille.

### MPS contre CPU

Après l'entraînement, chaque script fait une passe avant sur 8 fenêtres
mises de côté, sur MPS puis sur le CPU. Pour d 256 : différence absolue maximale des logits de
1.5 × 10⁻⁵ (les logits vont de −8.2 à 11.3), même perte jusqu'au dernier chiffre affiché, même
caractère top-1 à chaque position. Dans `results/train_d256.json`, `mps_vs_cpu` ; les
autres tailles restent à moins de 2.1 × 10⁻⁵.
