<!-- i18n: source=README.md sha256=198e6ecb8646 -->
# Module 17 : Apprendre des préférences

Les modules 05 et 06 enseignaient à un modèle en lui montrant de bonnes réponses.
Ce module enseigne plutôt par des choix : un juge voit deux réponses et dit
laquelle est la meilleure.

**Parcours 6 · Signal et mémoire** demande : *Que peut-on changer à part les données : le
signal dont un modèle apprend, et la mémoire qu'il transporte ?* Il est plus facile de dire
laquelle de deux réponses est la meilleure que d'en écrire une bonne : on peut donc
recueillir des choix là où les bonnes réponses sont rares. Ce module change le signal,
qui devient un choix entre deux réponses ; le module 18 change la mémoire, qui devient un
état de taille fixe transporté de token en token à la place d'un cache KV qui grandit ;
le module 27 demande combien un tel état peut retenir, et pourquoi le domaine est passé
de la décroissance à la règle delta.

Ce module a quatre sections, chacune avec ses chiffres et, sauf la section 2, une figure :

1. **Bradley-Terry** : des scores tirés de choix, d'abord sur des objets inventés, puis sous forme de tête de récompense sur un vrai modèle.
2. **DPO à la main** : la perte établie à partir de Bradley-Terry et d'une pénalité KL, vérifiée contre TRL.
3. **DPO à la manière des bibliothèques** : TRL + LoRA sur SmolLM2-360M-Instruct, 200 pas.
4. **Le biais de longueur** : dans les données, dans la tête de récompense, dans DPO.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

C'est le premier module du parcours 6, **Signal et mémoire**. Ensuite, le
[module 18](../18-beyond-attention/README.md) remplace l'attention par un état
transporté de token en token.

**🕹 Interactif :** [Apprendre des préférences](../../explorables/17-learning-from-preferences.html) :
fais glisser les scores des objets et regarde les probabilités des paires, déplace β et
regarde la perte DPO d'une paire, lis des réponses avant et après l'entraînement.

**✅ Quiz :** [10 questions](../../quizzes/17.html) : teste-toi une fois que tu as lancé les scripts.

## Objectifs

À la fin, tu sauras :

- ajuster des scores de Bradley-Terry à partir de choix par paires, et dire combien de choix demande un classement ;
- entraîner une tête de récompense linéaire sur un modèle gelé et la mesurer sur des paires mises de côté ;
- établir la perte DPO à partir de Bradley-Terry et d'une pénalité KL, et la calculer à la main ;
- lancer DPO avec TRL et LoRA, et lire sa récompense implicite, ses journaux et ses réponses ;
- dire pourquoi la longueur d'une réponse peut passer pour de la qualité, et vérifier si c'est le cas.

## 1 · Bradley-Terry : des scores tirés de choix

Un juge préfère l'objet i à l'objet j avec la probabilité

```
P(i beats j) = σ(sᵢ − sⱼ) = 1 / (1 + exp(−(sᵢ − sⱼ)))
```

où s est un score caché, un par objet. C'est le modèle de **Bradley-Terry**
(1952). Seules les différences de scores comptent : ajoute le même nombre à tous les
scores et aucune probabilité ne change. Pour une liste de paires (gagnant, perdant), les
scores qui rendent les choix les plus vraisemblables minimisent

```
loss(s) = mean over pairs of −log σ(s_winner − s_loser)
```

Pour une paire, le gradient vaut −(1 − σ(s_w − s_l)) sur le score du gagnant et
l'opposé sur celui du perdant : un choix que les scores prédisent déjà bien pousse
peu.

### 1a · À la main, sur des objets inventés

`src/bt_synthetic.py` donne à 12 objets des scores cachés, simule un juge qui
suit la formule sur des paires tirées au hasard, puis ajuste les scores à partir des
seuls résultats, par descente de gradient (écrite en entier, avec numpy seulement), en
fixant la moyenne à zéro.

![Bradley-Terry : scores ajustés contre scores cachés, et qualité du classement retrouvé selon le nombre de comparaisons](figures/bt_synthetic.png)

À partir de 1 000 comparaisons, l'ajustement classe les objets avec un τ de Kendall de
0.970 par rapport à l'ordre caché (1 veut dire le même ordre), et une erreur de score
de 0.28 au plus. Les scores ajustés expliquent les choix un peu mieux que les scores
cachés (perte de 0.4412 contre 0.4448 ; des scores tous nuls donnent log 2 = 0.6931) :
avec des données finies, l'ajustement suit aussi le bruit.

Sur 20 juges simulés par taille :

| Comparaisons | τ de Kendall (moyenne) | τ (le pire des 20) | RMSE des scores | Ordre exact |
|---|---|---|---|---|
| 30 | 0.545 | 0.212 | 3.146 | 0 sur 20 |
| 100 | 0.791 | 0.606 | 1.019 | 0 sur 20 |
| 300 | 0.894 | 0.788 | 0.416 | 1 sur 20 |
| 1,000 | 0.920 | 0.849 | 0.221 | 0 sur 20 |
| 3,000 | 0.959 | 0.909 | 0.112 | 4 sur 20 |
| 10,000 | 0.985 | 0.939 | 0.065 | 11 sur 20 |

Quelques centaines de choix suffisent à retrouver à peu près le classement, mais
l'ordre exact en demande beaucoup plus. Deux des douze scores cachés ne sont séparés
que de 0.075, et avec un juge qui ne choisit le meilleur des deux que 52% du temps, il
faut des milliers de comparaisons avant que l'ordre de cette paire se fixe. Un objet qui
ne perd jamais n'a pas de score optimal fini ; le petit terme L2 de l'ajustement le
garde fini, et à 30 comparaisons de tels scores partent quand même très loin
(RMSE 3.1).

### 1b · Une tête de récompense sur un vrai modèle

Maintenant, les objets sont des réponses et le juge est la note de GPT-4 dans
UltraFeedback. Un **modèle de récompense** donne à chaque réponse un score r, et
Bradley-Terry l'entraîne sur des paires : perte = −log σ(r(préférée) − r(rejetée)).

Les paires viennent d'UltraFeedback : chaque ligne contient un prompt, une réponse
préférée (« chosen ») et une réponse rejetée (« rejected »), et la note que GPT-4 donne
à chacune. La tête de récompense s'entraîne sur 2 000 paires, et chaque section
calcule ses scores sur des paires mises de côté, tirées des mêmes 500 ;
[Mise en place](#mise-en-place) dit comment elles ont été choisies.

`src/reward_head.py` garde gelé SmolLM2-360M-Instruct, le modèle que tu as ouvert dans
le module 05. Chaque couple (prompt, réponse), mis dans le template de chat, traverse
les 18 premiers des 32 blocs du modèle ; à cet endroit, le flux résiduel au dernier
token de la réponse est un vecteur h de 960 nombres. « Dernier token » veut dire le
dernier token du tour mis en forme par le template, le saut de ligne après
`<|im_end|>` ; à ce moment-là, le modèle a lu toute la réponse. La récompense est
linéaire, r = w · h (une fois chacun des 960 nombres standardisé). Seul w est entraîné :
L-BFGS (un optimiseur qui estime la courbure à partir des quelques derniers gradients ;
sur un petit problème convexe comme celui-ci, il converge en quelques centaines de pas)
sur la perte de Bradley-Terry, avec une pénalité L2 dont le poids a été choisi entre
10⁻³ et 10³ par validation croisée à 5 plis (folds) sur les paires d'entraînement
(elle a retenu 1.0). (La grille a été élargie une fois, sur les seuls plis
d'entraînement ; [notes de labo](#notes-de-labo).)
Nous avons choisi le dernier token comme caractéristique (feature) principale avant
l'exécution ; la moyenne sur les tokens de la réponse est rapportée à côté.

![Exactitude sur les paires mises de côté, et marge de récompense selon le rapport des longueurs](figures/reward_head.png)

| Récompense | Exactitude sur les paires mises de côté (500 paires) | Exactitude d'entraînement |
|---|---|---|
| hasard | 0.500 | |
| la réponse la plus longue gagne (sans modèle) | 0.574 | |
| tête sur le résidu du dernier token (principale) | 0.658 | 0.717 |
| tête sur le résidu moyen de la réponse | 0.668 | 0.754 |

Une lecture linéaire de la couche du milieu d'un modèle gelé de 360 millions de
paramètres, entraînée sur 2 000 paires, retrouve le choix de GPT-4 sur environ deux
paires sur trois. Elle bat « la réponse la plus longue gagne » de 8 points ; avec 500
paires mises de côté, chaque exactitude a une erreur type d'environ 2 points. Ses scores
suivent aussi la longueur : sur les 1 000 réponses mises de côté, la récompense a une
corrélation de 0.30 avec le log de la longueur de la réponse, et sur les paires dont les
deux réponses n'ont pas la même longueur, la tête est d'accord avec « la plus longue
gagne » 66% du temps. La section 4 détaille ce point.

## 2 · DPO, établi et calculé à la main

RLHF (Christiano et al., [2017](https://arxiv.org/abs/1706.03741) ; Ouyang et
al., 2022, en ont fait la recette d'InstructGPT) entraîne un modèle de récompense comme
dans la section 1, puis entraîne le modèle de langage π à obtenir une récompense élevée
sans trop s'éloigner d'une référence gelée π_ref, d'habitude le modèle d'avant cette
étape :

```
maximise over π:   E_{y ~ π(·|x)} [ r(x, y) ]  −  β · KL( π(·|x) ‖ π_ref(·|x) )
```

KL(π ‖ π_ref), la divergence de Kullback-Leibler, est la moyenne, sur des réponses
tirées de π, de log π(y|x) − log π_ref(y|x) : zéro quand les deux modèles sont d'accord,
et d'autant plus grande que π s'éloigne. β règle jusqu'où π peut aller.
Le module 29 se servait d'une KL au modèle de départ pour mesurer de combien le
fine-tuning (affinage) avait déplacé un modèle ; ici, une KL au modèle de départ est une
pénalité qui retient π près de π_ref. Cet objectif a une solution optimale exacte, connue
avant DPO ; l'apport de DPO (Rafailov et al., 2023) est de s'en servir pour éliminer
Z(x) :

```
π*(y|x) = π_ref(y|x) · exp(r(x, y) / β) / Z(x)
```

Z(x) est une somme sur toutes les réponses possibles : personne ne peut la calculer.
Prends le log et isole la récompense :

```
r(x, y) = β · log( π*(y|x) / π_ref(y|x) ) + β · log Z(x)
```

Mets cela dans Bradley-Terry. Seule compte la différence de deux récompenses pour le
même prompt, donc β log Z(x) s'annule :

```
P(y_w beats y_l) = σ( β log π(y_w|x)/π_ref(y_w|x)  −  β log π(y_l|x)/π_ref(y_l|x) )

loss_DPO = −log σ( β [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )
```

C'est **DPO** : Bradley-Terry où le score d'une réponse, la **récompense
implicite**, est β fois son log-rapport, et où le modèle qu'on entraîne est le modèle de
récompense. Pas de modèle de récompense séparé, pas d'échantillonnage pendant
l'entraînement. log π(y|x) est la somme des log-probabilités des tokens de la réponse.
Quand π est égal à π_ref, chaque log-rapport vaut 0 et chaque perte vaut log 2.

`src/dpo_by_hand.py` construit le `DPOTrainer` de TRL sur SmolLM2-360M-Instruct avec un
adaptateur LoRA, comme le fait la section 3. La référence de TRL est le même modèle,
adaptateur désactivé. Un adaptateur neuf ne change rien (ses matrices B partent de
zéro), donc le script remplit B de petits nombres aléatoires. Les deux matrices de
l'adaptateur sont tirées avec la graine 0 : relancer donne les mêmes chiffres. Il calcule ensuite
la perte deux fois sur huit paires mises de côté : à la main, à partir des logits du
modèle, en une douzaine de lignes de torch, et avec le `compute_loss` de TRL.

| Huit paires mises de côté, β 0.1 | À la main | TRL 1.14.2 |
|---|---|---|
| perte | 0.725244 | 0.725241 |
| récompense implicite moyenne, préférée | −0.07829 | −0.07829 |
| récompense implicite moyenne, rejetée | −0.02228 | −0.02228 |
| exactitude de la récompense | 0.25 | 0.25 |
| log π(préférée) moyen | −281.01366 | −281.01360 |

Les deux sont d'accord à 2 × 10⁻⁶ près sur la perte, avant arrondi. Il se trouve que l'adaptateur
aléatoire donne l'avantage à la réponse rejetée sur six paires sur huit, donc la perte
est au-dessus de log 2 ; cela ne change rien à la vérification. Adaptateur désactivé, la
perte de chaque paire est 0.693147, soit log 2. TRL compte comme tokens de la réponse
tout ce qui suit le template du prompt : `<|im_end|>` et le saut de ligne qui le suit en
font donc partie ; la version à la main fait pareil. TRL a traité les huit paires en
quatre lots (batch) de deux : huit d'un coup demandaient 2 Go par copie des logits, plus
que le plafond MPS.

## 3 · DPO avec TRL et LoRA

`src/dpo_train.py` entraîne SmolLM2-360M-Instruct avec le `DPOTrainer` de TRL et un
adaptateur LoRA de rang 16 sur chaque projection de l'attention et du MLP, comme le
module 06 pour le SFT : 8 683 520 paramètres entraînables, 2.3% des 370 504 640 du
modèle enveloppé. β 0.1, taux d'apprentissage 5 × 10⁻⁵, planification cosinus, 10 pas de
warmup, une paire par lot et 4 lots par pas, fp32 sur MPS.

Deux configurations partagent tous les réglages sauf le budget :

| Configuration | Pas | Paires vues | Paires mises de côté | Prompts mis de côté | Minutes |
|---|---|---|---|---|---|
| preview | 40 | 160 | 100 | 16 | 3.27 |
| full | 200 | 800 | 200 | 32 | 13.58 |

L'entraînement n'utilise que les paires DPO dont le prompt et la réponse tiennent en 384
tokens (1 459 sur 2 717) : avec des paires plus longues, même une par une, l'exécution
dépassait le plafond MPS de 5.92 Go, et chaque pas prenait trop de temps pour le budget de
15 minutes. Les paires mises de côté gardent la limite de 640 tokens. Cette coupe change
ce dont DPO apprend : dans les 1 459 paires courtes, la réponse préférée n'est la plus
longue que 50.7% du temps (médiane de 75 tokens contre 76), alors que les paires mises de
côté donnent 57% (148 contre 122.5). Les paires d'entraînement ne portent presque aucun
signal « la plus longue gagne », et DPO s'entraîne sur des réponses courtes mais est testé
sur de plus longues. Les deux configurations lisent les premières paires mises de côté ;
les prompts de génération viennent de la fin de cette liste, donc les deux ne se
recouvrent pas.

![DPO, configuration full : perte, récompenses implicites, exactitude sur les paires mises de côté](figures/dpo_full.png)

Avant l'entraînement, la politique est la référence : chaque récompense implicite vaut
donc 0 et l'exactitude n'est pas définie. La métrique de TRL compte une égalité comme une
erreur et affiche 0. Le point de comparaison utile est la préférence du modèle de référence
lui-même, log π_ref(préférée) contre log π_ref(rejetée).

| Paires mises de côté | preview (100) | full (200) |
|---|---|---|
| la log-prob de la référence désigne la préférée (avant) | 0.47 | 0.47 |
| la même, par token | 0.55 | 0.53 |
| la récompense implicite désigne la préférée (après) | 0.56 | 0.585 |
| la réponse la plus longue gagne | 0.55 | 0.558 |
| variation moyenne de log π, réponses préférées | +0.23 nats | −0.05 nats |
| variation moyenne de log π, réponses rejetées | +0.22 nats | −0.48 nats |

Après 200 pas, la récompense implicite désigne la réponse préférée sur 58.5% des 200
paires mises de côté ; avec 200 paires, une erreur type vaut environ 3.5 points : c'est
donc au-dessus du hasard, mais de peu, et la configuration preview de 40 pas (56%) ne se
distingue pas du hasard. La perte d'entraînement, notée tous les 5 pas, était sous log 2 à
34 points sur 40, entre 0.638 et 0.727, avec une moyenne de 0.677 sur les 100 derniers
pas. Dans l'exécution full, le modèle y est surtout arrivé en rendant les réponses
rejetées moins probables : leur log-probabilité a baissé de 0.48 nat en moyenne, celle des
préférées de 0.05. Il est courant que les deux baissent ; Razin et al.
([2024](https://arxiv.org/abs/2410.08847)) appellent cela « likelihood displacement »
(déplacement de la vraisemblance) et montrent que la probabilité peut aller vers des
réponses de sens opposé. La perte demande seulement que l'écart grandisse.

**Les réponses.** Sur 32 prompts mis de côté, en décodage glouton (greedy), 160 nouveaux
tokens au plus, avant et après l'exécution full :

| Réponses, 32 prompts | Avant | Après |
|---|---|---|
| tokens, moyenne | 103.1 | 98.0 |
| tokens, médiane | 118 | 135.5 |
| coupées à 160 tokens | 15 | 15 |
| perplexité selon la référence (médiane) | 1.946 | 1.899 |
| perplexité selon la référence (moyenne) | 1.949 | 1.980 |

La tête de récompense de la section 1 préfère la nouvelle réponse sur 39% des 32 prompts
(une égalité compte pour moitié). Sept réponses sont identiques avant et après ; trois se
sont allongées et neuf ont raccourci. Les 13 autres ont changé mais ont atteint la limite
de 160 tokens les deux fois : leur longueur ne peut donc montrer aucun changement
(`results/dpo_full.json`, `samples`). La perplexité selon la référence dit à quel point
l'ancien modèle trouve les nouvelles réponses probables, pas si elles se lisent bien ;
une réponse peut s'éloigner de la référence et se lire tout aussi bien. Cette perplexité a à
peine bougé : la médiane a un peu baissé, la moyenne a un peu monté. La tête de récompense de la
section 1 a préféré l'ancienne réponse plus souvent que la nouvelle. Cette tête est un juge
faible (0.658 sur les paires mises de côté) et en partie un juge de longueur : cela dit
donc peu de chose sur la qualité, dans un sens comme dans l'autre.

Deux réponses qui ont changé (texte complet dans `results/dpo_full.json`) :

| Prompt (coupé) | Avant | Après |
|---|---|---|
| une tâche de coréférence (« identify the shortest continuous text span… ») | 108 tokens qui expliquent la résolution de coréférence | `The question should be "What should be unnecessary?"` (10 tokens) |
| un e-mail à « Michael » sur les offres de prix de HexaChem | 76 tokens, une réponse courte qui l'interroge sur ses besoins | 120 tokens, le même début plus un paragraphe sur l'amélioration du produit |

**C'est une démonstration, pas une mesure.** Une exécution par configuration, une graine,
un taux d'apprentissage choisi avant l'exécution et jamais réglé, 200 paires mises de
côté, 32 prompts lus à l'œil, et un juge (la tête de récompense) faible et qui penche vers
la longueur. Cela montre ce que sont les chiffres de DPO et comment les lire, pas à quel
point DPO marche. Une comparaison mesurée demande plusieurs graines, un balayage du
taux d'apprentissage, beaucoup plus de prompts, un juge plus fort que le modèle, et une
prévision écrite avant l'exécution.

## 4 · Le biais de longueur

Dans UltraFeedback, la réponse préférée est plus souvent la plus longue. Un modèle qui
apprend « plus long, c'est mieux » obtient un bon score sans rien apprendre sur la qualité.
`src/length_bias.py` cherche cela à trois endroits ; il ne charge aucun modèle.

![La longueur dans les données, et l'exactitude selon la réponse la plus longue](figures/length_bias.png)

**Dans les données.** Sur les 7 904 paires à un seul tour et sans égalité qui ont été lues
(avant le filtre à 640 tokens), la réponse préférée a plus de mots dans 54.7% des paires
(médiane de 151 mots contre 122). Le déséquilibre est le plus faible quand les deux notes
de GPT-4 sont proches :

| Écart de note | Paires | La préférée est la plus longue | Rapport de longueur médian |
|---|---|---|---|
| jusqu'à 1 | 3,415 | 51.4% | 1.03 |
| 1 à 2 | 1,870 | 59.1% | 1.16 |
| 2 à 3 | 864 | 57.2% | 1.20 |
| plus de 3 | 1,755 | 55.4% | 1.22 |

**Une récompense qui ne voit que la longueur.** Entraîne r = w · log(tokens) avec la même
perte sur les mêmes 2 000 paires : w sort positif (0.149) et l'exactitude sur les paires
mises de côté est de 0.574, comme « la réponse la plus longue gagne ». La tête à 960
caractéristiques y ajoute 8 points (exercice (c)).

**L'exactitude selon la réponse la plus longue**, sur les paires mises de côté dont les
deux réponses n'ont pas la même longueur :

| Paires mises de côté | La préférée est la plus longue | La préférée est la plus courte |
|---|---|---|
| tête de récompense (500 paires : 285 et 211) | 0.775 | 0.502 |
| log-prob de la référence, avant DPO (200 paires : 111 et 88) | 0.144 | 0.875 |
| récompense implicite de DPO, après l'exécution full (les mêmes 200) | 0.613 | 0.545 |

La tête de récompense a raison trois fois sur quatre quand la réponse préférée est la plus
longue, et elle est au niveau du hasard quand c'est la plus courte. Une bonne part de ce
qu'elle a appris est peut-être la longueur, ou des choses qui vont avec la longueur.

La log-probabilité du modèle de référence penche de l'autre côté, et fort : une somme de
log-probabilités baisse à chaque token, donc la réponse la plus courte obtient presque
toujours la plus élevée. C'est pour cela que son exactitude globale (0.47) est proche du
hasard. DPO compare des log-rapports : cet effet s'annule donc entre π et π_ref au début de
l'entraînement, et seulement là. Dès que π bouge, une variation du log-rapport par token
s'additionne sur tous les tokens de la réponse, si bien qu'une réponse plus longue reçoit
une récompense implicite plus grande, de même signe ; c'est pour cela que SimPO divise par
la longueur. La configuration preview de 40 pas montre nettement ce penchant : sa récompense
implicite désigne la réponse préférée sur 0.745 des 55 paires où celle-ci est la plus
longue, et sur 0.333 des 45 où elle est la plus courte. Après l'exécution full, l'écart est
plus petit (0.613 contre 0.545), et avec 111 et 88 paires il reste dans le bruit. La coupe
de la section 3 aux paires de moins de 384 tokens compte ici aussi : dans ces paires
d'entraînement, la réponse préférée n'est la plus longue que 50.7% du temps, donc cette
exécution avait peu de signal de longueur à apprendre.

**Dans les réponses.** Sur 32 prompts, les réponses de l'exécution full ne se sont pas
allongées en moyenne : la moyenne passe de 103.1 à 98.0 tokens, mais la médiane monte, 118 → 135.5, et 15 sur 32 ont atteint la
limite de 160 tokens avant comme après, ce qui cache tout allongement au-delà. Des paires
d'entraînement courtes et équilibrées en longueur sont une raison de ne pas attendre
d'allongement ici. Dans les exécutions publiées, la longueur augmente souvent au fil d'un
entraînement DPO plus long ; 200 petits pas à ce taux d'apprentissage ne l'ont pas montré.
Park et al. (2024) ajoutent pour cette raison un terme de longueur à la perte DPO ;
l'option `ld_alpha` de TRL (LD-DPO) est un autre remède.

## Mise en place

```bash
cd modules/17-learning-from-preferences/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| SmolLM2-360M-Instruct | ~700 Mo | cache de Hugging Face ; le module 05 l'a déjà téléchargé |
| `trl-lib/ultrafeedback_binarized`, 8 groupes de lignes (row groups) d'entraînement et le fichier de test, qui en a un seul | 18.8 Mo lus sur 133 Mo de Parquet | `~/.cache/huggingface/mlcourse/`, à la première exécution de `src/data.py` |

**Les données.** [`trl-lib/ultrafeedback_binarized`](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)
(révision `47124cb`, aucune licence à accepter d'un clic) est la version remise en forme par TRL de
[`HuggingFaceH4/ultrafeedback_binarized`](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized),
qui est sous licence MIT et construit à partir d'[UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback)
(MIT). La fiche de TRL ne nomme ni licence ni source ; le nom, les colonnes et les nombres
de paires (62 135 + 1 000, contre 61 135 + 2 000 chez H4) pointent vers H4. Les scripts
téléchargent les paires dans ton cache ; le module n'en distribue aucune, à part les 32
prompts cités dans `results/` et dans l'explorable. Chaque ligne contient un prompt, une
réponse préférée et une réponse rejetée, et la note de GPT-4 pour chacune.
`src/data.py` ouvre les fichiers Parquet par HTTP et ne lit que les groupes de lignes
dont il a besoin, comme le module 11 avec wikitext. Un groupe de lignes contient
ici 1 000 paires, donc 2 000 paires d'entraînement en demandent plus d'un : le script lit
8 groupes d'entraînement et le fichier de test, 18.8 Mo en tout.

Il garde les paires à un seul tour dont les deux réponses diffèrent, dont les deux notes
diffèrent (1 096 paires sur 9 000 sont des égalités, où « chosen » est arbitraire), et dont
le prompt et la réponse tiennent en 640 tokens dans le template de chat de SmolLM2. Il
reste 4 717 paires d'entraînement et 594 paires de test. La répartition :

| Jeu | Paires | Tirées de | Utilisées par |
|---|---|---|---|
| entraînement de la récompense | 2,000 | train | la tête de récompense de la section 1 ; l'exercice (c) |
| entraînement DPO | 2,717 (1,459 sous 384 tokens) | train, le reste | la section 3 |
| mises de côté | 500 | test | les sections 1 à 4 |

La construction du garde-fou de mémoire, les versions figées des outils et la vérification
de MPS contre le CPU sont dans les [notes de labo](#notes-de-labo).

Chaque script note son temps et son pic de mémoire (le RSS du processus, lu par
`getrusage`, et `torch.mps.driver_allocated_memory()`) dans son fichier de résultats :

| Script | Minutes | Pic de RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/bt_synthetic.py` | 0.17 | 0.22 Go | 0 (tourne sur le CPU) |
| `src/reward_head.py` | 3.93 | 2.68 Go | 3.45 Go |
| `src/dpo_by_hand.py` | 0.25 | 2.49 Go | 3.72 Go |
| `src/dpo_train.py --config preview` | 3.27 | 2.58 Go | 4.92 Go |
| `src/dpo_train.py --config full` | 13.58 | 4.57 Go | 5.09 Go |
| `src/length_bias.py` | 0.00 | 0.62 Go | 0 (aucun modèle) |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1. La configuration DPO full est le seul
script d'ici autorisé à dépasser 5 minutes ; la configuration preview en est la version de 5
minutes, avec tous les réglages identiques sauf le budget.

## Lancer

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec
`--figures`, redessine sa figure. Télécharge d'abord les paires (aucun modèle, 18.8 Mo) :

```bash
uv run python src/data.py
```

```bash
uv run python src/bt_synthetic.py --figures
```

```bash
uv run python src/reward_head.py --figures
```

```bash
uv run python src/dpo_by_hand.py
```

```bash
uv run python src/dpo_train.py --config preview --figures
```

La configuration full prend environ 14 minutes :

```bash
uv run python src/dpo_train.py --config full --figures
```

`length_bias.py` lit les résultats des scripts ci-dessus :

```bash
uv run python src/length_bias.py --figures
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
solutions de référence sont dans [`solutions/`](solutions/). Chaque exercice te demande de
prédire avant de lancer.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_bt.py`** : écris le gradient de Bradley-Terry et l'ajustement ;
  retrouve douze scores cachés à partir de 30, puis de 1 000 choix simulés. Tourne sur le
  CPU en une seconde.
- **(b) `exercise_b_dpo_loss.py`** : écris la log-probabilité de la réponse à partir des
  logits, et la perte DPO à partir de quatre sommes ; lance-la sur le lot enregistré par la
  section 2 et compare avec le chiffre de TRL.
- **(c) `exercise_c_length_reward.py`** : une récompense à une seule caractéristique, le log
  de la longueur de la réponse ; entraîne-la sur les 2 000 paires et note-la sur les 500
  mises de côté. Demande les paires en cache, aucun modèle.

## Tests

```bash
uv run pytest
```

Dix-sept tests, en moins de 5 secondes. Ils comparent nos solutions aux scripts et au lot
TRL enregistré, les résultats versionnés au budget du portable, et l'explorable aux
résultats. Aucun test ne charge de modèle.

## Pour aller plus loin

- **Les modèles de récompense à grande échelle.** [RewardBench 2](https://arxiv.org/abs/2506.01937)
  (Malik et al., 2025) classe des modèles de récompense publiés ; ils y obtiennent environ
  20 points de moins que sur le premier RewardBench, et ses scores suivent les résultats de
  best-of-N et de PPO. Le `RewardTrainer` de TRL en entraîne un sur un modèle entier, pas
  sur une tête posée sur un modèle gelé.
- **Bradley-Terry est un choix parmi d'autres.** Sun, Shen et Ton
  ([2024](https://arxiv.org/abs/2411.04991)) montrent qu'un modèle de récompense doit
  seulement garder le bon ordre des réponses, et qu'un simple classifieur binaire convient
  aussi bien.
- **Le reward hacking (détournement de la récompense).** Optimise à fond une politique sur
  une récompense approchée, comme la tête de la section 1 : cette récompense continue de
  monter, tandis que le score d'un juge plus fort monte d'abord, puis baisse. Gao, Schulman
  et Hilton,
  [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (2022).
- **D'autres pertes.** `DPOConfig(loss_type=…)` de TRL propose IPO, qui limite jusqu'où la
  marge est poussée, et d'autres ; [KTO](https://arxiv.org/abs/2402.01306)
  ne demande que « bon » ou « mauvais » pour chaque réponse, pas des paires ;
  [ORPO](https://arxiv.org/abs/2403.07691) et [SimPO](https://arxiv.org/abs/2405.14734)
  se passent du modèle de référence.
- **Les méthodes en ligne.** DPO s'entraîne sur des paires fixes, écrites ici par d'autres
  modèles. PPO, comme dans RLHF, et GRPO échantillonnent plutôt des réponses du modèle
  actuel pendant l'entraînement et les notent ; TRL a un `GRPOTrainer`. Tajwar et al.
  ([2024](https://arxiv.org/abs/2404.14367)) constatent qu'échantillonner le modèle actuel,
  et faire baisser la vraisemblance des mauvaises réponses, bat les objectifs hors ligne.
  Depuis DeepSeek-R1 ([2025](https://arxiv.org/abs/2501.12948)),
  là où un programme peut vérifier la réponse (maths, code), l'apprentissage par
  renforcement avec ce vérificateur a largement remplacé les paires de préférences pour
  entraîner le raisonnement. Le [module 24](../24-reinforcement-learning/README.md)
  construit le gradient de politique sur lequel reposent ces méthodes ; le module 06 renvoie
  aux deux.

## Bilan : tu sais maintenant…

- ajuster des scores de Bradley-Terry et dire pourquoi seules les différences sont identifiées ;
- dire combien de choix demande un classement, et pourquoi des objets proches en demandent plus ;
- entraîner et mesurer une tête de récompense, et la comparer à une référence (baseline) fondée sur la longueur ;
- établir la perte DPO à partir de l'objectif régularisé par la KL, et dire pourquoi Z(x) disparaît ;
- calculer la perte DPO à la main et retrouver le chiffre d'une bibliothèque ;
- lire l'exactitude de la récompense implicite de DPO, et dire pourquoi elle n'est pas définie au pas 0 ;
- chercher un biais de longueur dans un résultat sur des préférences.

## Suite

[Module 18](../18-beyond-attention/README.md). Ce module a changé le signal dont un modèle
apprend ; le module 18 change la mémoire qu'il transporte : d'un cache KV qui grandit avec
le contexte, on passe à un état de taille fixe.

## Liens

- Bradley et Terry, *Rank analysis of incomplete block designs* (Biometrika, 1952)
- Christiano et al., [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741) (2017), l'origine de RLHF
- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022), la recette d'InstructGPT
- Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023)
- Cui et al., [UltraFeedback](https://arxiv.org/abs/2310.01377) (2023)
- Park et al., [Disentangling Length from Quality in Direct Preference Optimization](https://arxiv.org/abs/2403.19159) (2024)
- Razin et al., [Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847) (2024)
- [TRL DPOTrainer](https://huggingface.co/docs/trl/dpo_trainer) · [PEFT](https://huggingface.co/docs/peft)

## Notes de labo

### La grille de la tête de récompense

La première exécution utilisait une grille plus étroite et a retenu une valeur au bord ; nous avons
donc élargi la grille une fois et relancé : un choix fait après avoir vu des résultats, mais
sur les plis d'entraînement, jamais sur les paires mises de côté.

### L'arrêt en cours de route

L'arrêt en cours de passe avant est exact : sur une réponse de test, le résidu lu par le
hook au bloc 18 est égal, jusqu'au dernier chiffre, au `hidden_states[18]` d'une passe avant
complète.

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce fichier fixe
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` :
le GPU Apple peut prendre au plus 5.92 Go sur ce Mac de 16 Go, et une exécution qui dépasse
ce plafond s'arrête avec une erreur au lieu de pousser le Mac dans le swap.

### Les outils

Le projet uv du module fige TRL 1.14.2 et PEFT 0.21.2, à côté de
transformers 5.20.1. TRL 1.15.0 a échoué sur ce Mac : son trainer DPO appelle un kernel
fusionné de log-prob qui a besoin de Triton, que PyTorch ne fournit que sous Linux.
La 1.14.2 a un chemin en PyTorch pur.

### MPS contre CPU

Une passe avant de SmolLM2 sur un prompt et une réponse mis de côté
(503 tokens), sur MPS puis sur le CPU : différence absolue maximale entre les logits de
1.05 × 10⁻⁴ (les logits vont de −29.8 à 32.8), même token en tête à chaque position.
Le résidu de la couche 18 diffère d'au plus 0.0078, sur des valeurs qui vont jusqu'à 22 883
en valeur absolue. Dans `results/reward_head.json`, `mps_vs_cpu`.
