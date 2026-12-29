<!-- i18n: source=README.md sha256=86d0982aaefb -->
# Module 32 : L'explication est-elle réelle ?

Les modules 11 et 12 lisaient des neurones et entraînaient un auto-encodeur
parcimonieux (SAE), et ils ont trouvé des unités qui semblaient nettes ; le
module 13 lisait des modèles de vision face à un témoin à poids aléatoires.
Sembler net n'est pas une preuve. Ce module pose une seule question :

> **Quels résultats d'interprétabilité résistent à un modèle aux poids
> aléatoires, à une deuxième graine et à une vérité connue ?**

Pour y répondre, il construit un modèle dont nous connaissons les unités, puis
note les outils habituels face à lui. Il a six sections, chacune avec une figure
et ses chiffres à côté :

1. **Un modèle dont les neurones sont la vérité** : un transformer à deux couches sur TinyStories, dont les MLP ne gardent que 8 neurones sur 2 048 par token.
2. **Noter les dictionnaires face à la vérité** : un SAE et un transcodeur ajustés sur un MLP, notés selon leur capacité à trouver ses neurones.
3. **Le témoin à poids aléatoires** : les mêmes dictionnaires et les mêmes scores sur une copie du modèle qui n'a jamais été entraînée.
4. **Une deuxième graine** : quels latents reviennent quand seule la graine change, et si ce sont les vrais.
5. **Un graphe d'attribution, puis l'ablation** : quels neurones pilotent une prédiction, et si leur mise à zéro le confirme.
6. **À la manière des bibliothèques** : SAELens sur GPT-2 small et sur deux GPT-2 à poids aléatoires.

Avant toute exécution, nous avons écrit ce que chaque expérience devait montrer
([`results/expectations.json`](results/expectations.json)) ; les
[notes de labo](#notes-de-labo) en font le bilan, et la dernière section dit ce
qui résiste. Huit prévisions sur seize ont été tenues. Chaque chiffre de ce README
vient d'un fichier JSON de [`results/`](results/), écrit par le script qui l'a mesuré.

C'est le quatrième module du parcours 4, **Regarder à l'intérieur**, après le
[module 11](../11-inside-a-language-model/README.md), le
[module 12](../12-features-and-dictionaries/README.md) et le
[module 13](../13-inside-vision-and-jepa/README.md). Ensuite, le
[module 14](../14-how-training-finds-a-solution/README.md) ouvre le parcours 5.

**🕹 Interactif :** [L'explication est-elle réelle ?](../../explorables/32-is-the-explanation-real.html) :
parcours les latents avec le vrai neurone à côté de chacun, passe du modèle
entraîné au modèle aléatoire, et clique dans un graphe d'attribution pour voir
l'effet réel de l'ablation de chaque neurone.

**✅ Quiz :** [10 questions](../../quizzes/32.html) : teste-toi une fois les six sections lues.

## Objectifs

À la fin, tu sauras :

- construire un modèle dont les unités sont connues, et dire ce que cela apporte ;
- noter un dictionnaire face à une vérité connue avec les meilleurs cosinus (MMCS) ;
- utiliser le témoin à poids aléatoires, et dire quels scores il change et lesquels il ne change pas ;
- apparier deux dictionnaires un à un, et lire ce que l'accord entre graines t'apprend ;
- calculer une attribution comme activation × gradient dans un modèle gelé, et la tester par ablation ;
- entraîner un SAE avec SAELens sur un modèle que tu fournis, y compris un modèle à poids aléatoires.

## Mise en place

Il te faut TinyStories, téléchargé à la première exécution, et GPT-2 small avec
son SAE du module 12. Le garde-fou du portable du module 11 sert ici aussi, réglé
plus serré pour tenir le module sous 4 Go ; chaque longue tâche s'arrête et
s'enregistre au bout de 4.5 minutes, puis reprend où elle s'était arrêtée. Tu peux
lire la leçon sans rien exécuter. Les téléchargements, les morceaux, les temps et
la mémoire sont dans [Lancer](#lancer) ; la construction du garde-fou et les
exécutions plantées ou écartées, dans les [notes de labo](#notes-de-labo).

## 1 · Un modèle dont les neurones sont la vérité

Pour noter un outil qui prétend trouver les caractéristiques (features) d'un
modèle, il faut les connaître. Dans un réseau normal, tu ne les connais pas.
Korznikov et al. ([2026](https://arxiv.org/abs/2610.19907)) construisent un modèle
où tu les connais : chaque MLP est large, et une porte TopK ne garde que quelques
neurones par token. Nous en construisons une petite copie :

```
h   = TopK_8(ReLU(W_in · LN(x) + b_in))      2,048 neurons, 8 kept per token
out = W_out · h + b_out                      added to the residual stream
```

Chaque sortie du MLP est b_out plus au maximum 8 colonnes de W_out, chacune
multipliée par un facteur. La colonne i de W_out est la **valeur** du neurone i, la
direction qu'il écrit ; la ligne i de W_in est sa **clé**, la direction qu'il lit.
Le modèle calcule avec exactement ces unités : elles sont donc la vérité que tout
dictionnaire devrait trouver.

`src/model.py` a deux blocs, un flux résiduel de largeur 128, 4 têtes d'attention,
des fenêtres de 128 tokens et une tête de sortie qui partage ses poids avec
l'embedding des tokens : 1 726 976 paramètres. Leur modèle a 5 couches, un flux de
largeur 256, 8 192 neurones et k = 8. La **référence dense** remplace chaque MLP
parcimonieux par un simple MLP GELU de 512 neurones (937 472 paramètres).
`src/train.py` entraîne les deux de la même façon : 8 000 pas de 64 fenêtres
(65.5M tokens, environ 16 passages sur les histoires d'entraînement), AdamW, taux
3 × 10⁻³ avec warmup et décroissance en cosinus. Tous les 1 000 pas, un neurone
parcimonieux qui ne s'est jamais activé dans l'intervalle reçoit une nouvelle clé
aléatoire, comme dans leur article ; c'est arrivé à 2 959 neurones au pas 2 000 et
à 1 470 au pas 4 000.

![Perte d'entraînement des deux modèles ; neurones réinitialisés](figures/testbed.png)

| Modèle | Perte sur les données mises de côté (nats par token) | Neurones vivants à la fin |
|---|---|---|
| MLP parcimonieux, 8 sur 2,048 | 2.368 | 1,995 et 2,013 sur 2,048 (blocs 0 et 1) |
| MLP GELU denses, 512 | 2.320 | tous |

« Vivant » veut dire : actif sur au moins 1 token mis de côté sur 100 000. Le modèle
parcimonieux paie sa porte 0.048 nat. Remplacer toute la sortie du MLP du bloc 1
par sa moyenne fait monter la perte sur les 2¹⁸ premiers tokens mis de côté de
2.297 à 2.838 : ce MLP compte donc.

**Ses neurones sont-ils plus faciles à lire ?** Un score tient lieu
d'auto-interprétation (auto-interp), la chaîne où un modèle de langage lit les contextes qui activent le
plus une unité, écrit une explication, puis s'en sert pour prédire où l'unité
s'active. Ici, une règle joue le rôle du modèle de langage :

- **expliquer** : les 3 tokens les plus fréquents parmi les 50 plus fortes
  activations de l'unité sur la première moitié de 2¹⁸ tokens mis de côté ;
- **détecter** : sur la seconde moitié, dire qu'un token est « fortement actif »
  quand l'unité atteint 20% de son maximum de la première moitié ; le prédire à
  partir de « le token courant est-il l'un des 3 ? » ; noter l'exactitude équilibrée
  (moyenne des taux de réussite sur les tokens actifs et sur les tokens
  silencieux ; 0.5 est le hasard).

Le neurone parcimonieux médian du bloc 1 obtient **0.76** (moitié centrale de 0.65
à 0.88 ; 1 875 neurones s'activent assez souvent pour être notés) ; le neurone
dense médian, **0.56** (de 0.53 à 0.61). Le modèle de langage qui sert de juge dans
l'article donnait 0.866 contre 0.605, sur leur modèle plus grand. La règle est
étroite : elle ne voit que le token courant. Un deuxième chiffre montre ce qu'elle
rate. Le **R² par token** est la part de l'activation d'une unité, sur la seconde
moitié, qu'explique sa moyenne sur chaque token dans la première moitié. Les
neurones denses obtiennent 0.25, les neurones parcimonieux 0.04 : un neurone
parcimonieux s'active sur quelques tokens, mais seulement dans certains contextes,
et le token seul prédit donc mal sa force.

## 2 · Noter les dictionnaires face à la vérité

Deux dictionnaires, chacun avec la forme exacte du vrai MLP (2 048 latents, TopK
k = 8), ajustés sur le MLP du bloc 1 avec 2²⁰ tokens d'entraînement :

- un **SAE** reconstruit la sortie du MLP à partir d'elle-même, comme au module 12 ;
- un **transcodeur** (Dunefsky et al., [2024](https://arxiv.org/abs/2406.11944))
  prédit la sortie du MLP à partir de son entrée : il doit donc faire le travail du MLP.

Les deux s'entraînent pendant 3 000 pas de 4 096 tokens avec Adam à 10⁻³, les
colonnes du décodeur maintenues à la norme 1, avec trois graines chacun. Le score
est le **MMCS** de l'article (mean max cosine similarity, moyenne des similarités
cosinus maximales) : pour chaque vrai neurone vivant, le cosinus le plus élevé
entre son vecteur valeur et une colonne du décodeur, puis la moyenne. Un neurone
compte comme **retrouvé** à partir d'un cosinus de 0.9. Pour situer : 2 048
directions aléatoires en 128 dimensions donnent un MMCS de 0.30 (exercice a).

![Meilleur cosinus de chaque vrai neurone ; MMCS par dictionnaire et par graine](figures/truth.png)

| Dictionnaire, modèle entraîné | MMCS (graines 0, 1, 2) | Retrouvés | Variance non expliquée | Latents morts | Écart de perte comblé |
|---|---|---|---|---|---|
| SAE | 0.800 · 0.804 · 0.802 | 63.0% | 3.5% | 202 | 97.5% |
| Transcodeur | 0.627 · 0.624 · 0.624 | 34.9% | 11.1% | 703 | 92.7% |

« Retrouvés » est la moyenne de trois graines ; les autres colonnes sont celles de
la graine 0. « Écart de perte comblé » met la sortie du dictionnaire à la place de
celle du MLP : 0% est la perte après ablation par la moyenne (2.838),
100% la perte intacte (2.297). Un latent mort ne s'active jamais sur les tokens mis
de côté.

**Ici le SAE gagne, à l'opposé de l'article.** Korznikov et al. rapportent un MMCS
sur les valeurs de 0.709 pour le transcodeur contre 0.464 pour le SAE (+52.6%), à
leur échelle. Nous attendions le transcodeur devant d'au moins 0.10, et il est
derrière de 0.18. Les trois graines de chacun tiennent à moins de 0.005 l'une de
l'autre : l'écart n'est donc pas du bruit, il tient à ce montage. Une cause
probable est le budget : notre transcodeur laisse encore 11% de variance
non expliquée, trois fois plus que le SAE, et un tiers de ses latents sont morts,
alors que dans l'article c'est le transcodeur qui avait l'erreur la plus basse. Une
vérification ajoutée après avoir vu cela, non prévue à l'avance : la graine 0 de
chacun à 10 000 pas au lieu de 3 000. Le transcodeur gagne plus (MMCS 0.70, 51% de
retrouvés) que le SAE (0.85, 74% de retrouvés), mais reste derrière. Donc, avec
notre recette et notre budget, l'affirmation ne se transpose pas ; avec les leurs,
c'est possible.

**Ce qu'un dictionnaire rate.** Même le meilleur des deux, au cosinus 0.9, trouve
environ deux neurones sur trois. Dans le panneau de gauche, la plupart des autres
se trouvent près du cosinus 0.3, c'est-à-dire au niveau du hasard : le dictionnaire
n'a aucun latent pour eux. Avec 2 048 latents pour 2 048 neurones, chaque latent
dépensé sur un mélange de neurones est un neurone laissé de côté.

## 3 · Le témoin à poids aléatoires

Heap et al. ([2025](https://arxiv.org/abs/2501.17727)) ont entraîné des SAE sur des
modèles Pythia à poids aléatoires, et ont trouvé que les scores
d'interprétabilité automatique ne permettaient pas de les distinguer des SAE
entraînés sur les modèles entraînés. Leur lecture : les modèles aléatoires ont quand même des
caractéristiques faciles, liées à un seul token. Nous appliquons ce témoin à notre
banc d'essai : la même architecture avec chaque poids à sa valeur aléatoire
initiale (`model.random_copy`, graine torch 1), et les mêmes six dictionnaires
(deux types, trois graines).

La copie aléatoire a elle aussi de vrais neurones, puisque sa porte est la même.
Nous pouvons donc poser les deux questions à la fois : les dictionnaires
trouvent-ils ses neurones, et les scores la distinguent-ils ?

![Détection et R² par token pour les vrais neurones, les latents du SAE et les neurones denses ; stabilité entre graines](figures/controls.png)

| Médiane sur les unités notées | Modèle entraîné | Copie aléatoire |
|---|---|---|
| MMCS, SAE (moyenne de 3 graines) | 0.802 | 0.840 |
| MMCS, transcodeur | 0.625 | 0.627 |
| Détection, vrais neurones | 0.76 | 0.61 |
| Détection, latents du SAE (graine 0) | 0.80 | 0.60 |
| Détection, latents du transcodeur | 0.84 | 0.78 |
| R² par token, latents du SAE | 0.05 | 0.00 |
| R² par token, latents du transcodeur | 0.14 | 0.02 |

Trois lectures :

- **Trouver la vérité ne demande aucun entraînement.** Les dictionnaires retrouvent
  les neurones du modèle aléatoire aussi bien que ceux du modèle entraîné ; le SAE y
  fait même un peu mieux. Un dictionnaire qui correspond aux unités d'un modèle ne
  dit rien sur le fait que le modèle ait appris quelque chose. Il dit seulement que
  la couche est parcimonieuse dans une certaine base.
- **Ici, le score de détection les distingue bel et bien**, pour les neurones et
  les latents du SAE : 0.80 contre 0.60. Nous attendions le résultat de Heap et al.,
  à moins de 0.05, et l'écart est de 0.19 (0.7963 contre 0.6045 avant arrondi). Notre montage diffère du leur sur trois
  points qui pourraient compter : notre explicateur est une règle sur les tokens,
  pas un modèle de langage ; notre copie aléatoire garde les petits poids initiaux
  au lieu de tirer à nouveau chaque matrice à son échelle entraînée ; et notre
  modèle a deux couches, pas jusqu'à 32. La section 6 essaie leur façon de rendre
  aléatoire sur GPT-2.
- **Le R² par token n'a pas fait ce que nous attendions.** Nous pensions que les
  latents du modèle aléatoire seraient de simples détecteurs de tokens, avec un R²
  par token élevé. Ce n'est pas le cas : les médianes sont proches de 0 sur les deux
  modèles. Une raison probable, non testée ici : à l'initialisation, l'attention se
  répartit également sur les tokens passés, si bien que la moyenne du contexte
  qu'elle ajoute peut rivaliser avec l'embedding du token courant, et les 8 neurones
  que la porte choisit dépendent alors de tout le contexte.

## 4 · Une deuxième graine

Paulo et Belrose ([2025](https://arxiv.org/abs/2501.16615)) ont trouvé que deux SAE
qui ne diffèrent que par leur graine peuvent ne partager que 30% de leurs latents
(131K latents sur Llama 3 8B). Ici, nous pouvons aussi demander *lesquels*
reviennent. `scores.seed_match` apparie un à un les colonnes du décodeur de deux
graines, en maximisant la somme des cosinus (la méthode hongroise,
`scipy.optimize.linear_sum_assignment`) ; un latent est **partagé** quand son
partenaire se trouve à un cosinus de 0.7 ou plus.

| | Partagés, moyenne de 3 paires | Parmi les latents sur un vrai neurone (≥ 0.9) | Parmi les latents sur aucun (< 0.5) | Les autres |
|---|---|---|---|---|
| SAE, entraîné | 79.3% | 94.5% de 1,282 | 0.0% de 56 | 42.5% de 355 |
| Transcodeur, entraîné | 70.4% | 87.7% de 770 | 0.0% de 160 | 60.3% de 325 |
| SAE, copie aléatoire | 82.3% | 91.6% de 1,571 | 10.5% de 38 | 25.2% de 214 |
| Transcodeur, copie aléatoire | 54.6% | 83.8% de 643 | 17.7% de 215 | 42.0% de 846 |

Les parts portent sur les latents vivants de la première graine : ceux qui s'activent sur au
moins 1 token mis de côté sur 100 000. Un latent qui s'active, mais plus rarement, n'est ni vivant ni mort. Les autres
colonnes comparent les graines 0 et 1.

**L'accord entre graines suit la vérité.** Sur le modèle entraîné, un latent qui
correspond à un vrai neurone revient dans l'autre graine 95 fois sur 100 (SAE) ; un
latent qui ne correspond à aucun ne revient jamais. Sans vérité connue, comme dans
un modèle réel, c'est un test peu coûteux à ta portée : entraîne deux fois et
fais confiance aux latents qui reviennent. Il ne distingue pourtant pas une unité
apprise d'une unité de modèle aléatoire : la section 3 a montré que les deux sont
trouvées.

Nous attendions que les SAE partagent moins de 80% (79.3% : prévision tenue, de justesse) et
que les transcodeurs partagent plus que les SAE ; ils partagent moins (70.4%), une
prévision manquée.

## 5 · Un graphe d'attribution, puis l'ablation

Un **graphe d'attribution** nomme les unités qui pilotent une prédiction et la
façon dont elles s'alimentent entre elles (le circuit tracing d'Anthropic en
construit un à partir de transcodeurs qui traversent les couches ;
[Dunefsky et al.](https://arxiv.org/abs/2406.11944) l'ont fait avec des
transcodeurs). Sur ce modèle, aucun remplacement n'est nécessaire : les neurones
sont les unités. `src/attribution.py` :

1. **Gèle ce qui n'est pas linéaire** : les motifs d'attention, les échelles de
   LayerNorm et le choix des 8 neurones que garde chaque porte, à leurs valeurs sur
   le prompt. La ReLU de chaque neurone gardé reste ; elle se comporte comme une
   droite, sauf si un changement pousse l'entrée de ce neurone sous zéro. Le logit
   cible est donc une fonction linéaire de l'activation de chaque neurone, pour des
   changements de cette taille.
2. **Attribution** d'un neurone actif = son activation × le gradient du logit cible
   par rapport à elle, à travers tous les chemins qui suivent. Dans le modèle gelé,
   elle égale la baisse obtenue en mettant le neurone à zéro, tant que l'entrée
   d'aucun neurone gardé ne franchit zéro (vérifié à 3 × 10⁻⁶ sur les cinq premiers
   neurones).
3. **Arêtes** d'un neurone du bloc 0 vers un neurone du bloc 1 : activation × la
   dérivée du second neurone par rapport à elle × le gradient du second neurone.
4. **Casse-le** : mets à zéro un neurone actif à la fois et relance le vrai modèle,
   sans rien geler. Compare.

Les prompts sont 20 débuts d'histoires mises de côté, de 40 tokens ; la cible est
le token suivant le plus probable selon le modèle. Prompt 0 :

> Once there was a little girl who was very restless. One day she decided to
> find something to do. She noticed something in her room that she hadn't
> noticed before, a pile of junk! She → **was** (p = 0.16)

![Prompt 0 : les six neurones de plus forte attribution par bloc, avec les arêtes](figures/graph.png)

Le premier nœud est le neurone 989 du bloc 0 sur le dernier token, " She", un
neurone dont l'explication est le seul token " She" : attribution +2.52, baisse
réelle +1.57. Lui, un deuxième neurone de " She" (1348) et un neurone de fin de
phrase (1253, sur "!") sont ceux qui alimentent le plus fortement le neurone 191 du
bloc 1 ; le 191 s'active sur les prénoms et les pronoms sujets ("Tom", " He").
L'histoire jusqu'ici, lue par le graphe : un pronom sujet vient d'être écrit, donc
un verbe suit.

![Attribution face à l'ablation réelle ; fidélité des premiers neurones](figures/attribution.png)

| Sur 20 prompts | Modèle entraîné | Copie aléatoire |
|---|---|---|
| r de Pearson, attribution face à la baisse réelle, tous les neurones actifs réunis | 0.88 (12,789 neurones) | 0.42 (12,800) |
| Médiane par prompt | 0.91 | 0.56 |
| Les 10 premiers par attribution abaissent la cible plus que 10 neurones actifs au hasard (moyenne de 100 tirages) | 20 prompts sur 20 | 4 sur 20 |
| Baisse médiane du logit cible, 10 premiers contre 10 au hasard | 4.93 contre 0.05 | −0.11 contre 0.00 |
| Ne garder que les 20 premiers neurones, mettre à zéro tous les autres actifs : P(cible) / complet, médiane | 0.96 | 0.99 |
| N'en garder aucun (tous les neurones actifs à zéro) | 0.01 | 1.22 |

Sur le modèle entraîné, le graphe tient : un calcul linéaire prédit l'effet réel
de la plupart des neurones pris un par un, les 10 premiers comptent 73 fois plus que
des neurones au hasard (rapport médian sur les 16 prompts où les 10 au hasard
abaissent un tant soit peu le logit), et 20 neurones sur environ 640 actifs portent
la prédiction. Korznikov et al. rapportent un circuit médian de 12 neurones sur leur
modèle, trouvé par une autre recherche.

La **fidélité**, ici, ce sont les deux dernières lignes du tableau : P(cible) avec
seulement les premiers neurones gardés, divisée par P(cible) avec tous.

**La copie aléatoire échoue, et le score de fidélité le cacherait.** Nous attendions
que l'attribution marche aussi sur la copie aléatoire (r ≥ 0.8), puisque la méthode
est la même arithmétique. Ce n'est pas le cas : r = 0.42. Ses effets sont minuscules
(les logits bougent de quelques centièmes), et avec des poids aléatoires, les 8e et
9e neurones de la porte sont si proches que mettre un neurone à zéro rebat les choix
en aval ; le modèle gelé ne peut pas le voir. Pourtant, « garder les 20 premiers »
obtient 0.99 sur la copie aléatoire, mieux que sur le modèle entraîné, parce que ses
neurones de MLP comptent à peine : les mettre tous à zéro laisse P(cible) à 1.22 fois
sa valeur. Un rapport de fidélité proche de 1 ne veut pas dire grand-chose, à moins
que tout retirer ne fasse déjà bouger la réponse.

## 6 · À la manière des bibliothèques : SAELens sur GPT-2

[SAELens](https://github.com/jbloomAus/SAELens) entraîne des SAE, en plus de les
charger. Son `LanguageModelSAETrainingRunner` prend un modèle que tu lui passes ; il
peut donc s'entraîner sur un modèle à poids aléatoires :

```python
cfg = LanguageModelSAERunnerConfig(
    sae=TopKTrainingSAEConfig(d_in=768, d_sae=6144, k=32),
    hook_name="blocks.8.hook_resid_pre", context_size=128, exclude_special_tokens=True,
    training_tokens=1_500_000, train_batch_size_tokens=4096, lr=3e-4, ...)
sae = LanguageModelSAETrainingRunner(cfg, override_dataset=ds, override_model=model).run()
```

Une recette, trois modèles, tous lus avant le bloc 8 (la couche du module 12), tous
sur nos histoires d'entraînement de TinyStories tokenisées par GPT-2 :

- **entraîné** : GPT-2 small, chargé comme au module 12 ;
- **aléatoire (init)** : le GPT-2 de TransformerLens construit à partir de la même
  configuration, avec des poids tirés par son initialisation GPT-2 (normale, écart
  type 0.02) ;
- **aléatoire (matched, « apparié »)** : ajouté après les premiers résultats, non
  prévu à l'avance : chaque paramètre (matrices de poids, biais, gains de LayerNorm,
  embeddings) est tiré à nouveau d'une gaussienne qui a la moyenne et l'écart type
  de ce paramètre après entraînement. C'est le schéma principal de Heap et al.

Un bug à connaître : un modèle TransformerLens construit à partir de la configuration
d'un GPT-2 chargé hérite de `init_weights=False` ; ses poids restent donc ce que la
mémoire contenait. Notre première exécution aléatoire s'est entraînée là-dessus ;
nous l'avons repéré quand le SAE a expliqué moins que rien (−714% de la variance), et
nous appelons désormais `init_weights()` explicitement.

Chaque SAE s'entraîne sur 1.5M tokens (366 pas), une exécution courte choisie pour
rester sous cinq minutes. Le SAE publié du module 12 (`gpt2-small-res-jb`, entraîné
sur 300M tokens de texte du web) est noté aussi, comme référence. Le tout sur
129 615 tokens mis de côté, sans les tokens spéciaux.

![Détection et R² par token des latents de SAE sur GPT-2](figures/library.png)

| SAE | Variance expliquée | Latents morts | Latents notés | Détection (médiane) | R² par token (médiane) |
|---|---|---|---|---|---|
| GPT-2 entraîné, le nôtre | 77.0% | 4,412 sur 6,144 | 1,441 | 0.70 | 0.62 |
| GPT-2 aléatoire (init), le nôtre | 54.0% | 5,993 | 136 | 0.52 | −0.02 |
| GPT-2 aléatoire (matched), le nôtre | 39.3% | 6,057 | 79 | 0.53 | 0.10 |
| GPT-2 entraîné, publié | 84.2% | 1,400 sur 24,576 | 11,854 | 0.69 | 0.02 |

Sur GPT-2 aussi, nos scores séparent l'entraîné de l'aléatoire : détection 0.70
contre 0.52 et 0.53. Nous attendions les aléatoires à moins de 0.05 (prévision manquée), et un
R² par token plus élevé pour l'aléatoire (manquée : plus bas). À prendre avec
prudence : les latents des SAE sur les modèles aléatoires sont morts pour la plupart en
366 pas, si bien que leurs médianes reposent sur 136 et 79 latents ; et notre SAE sur le
modèle entraîné se lit comme un détecteur de tokens (R² par token 0.62), alors que le SAE
publié, non (0.02) : une exécution courte sur des histoires pour enfants donne
donc un autre dictionnaire que 300M tokens de texte du web. Cette voie montre
l'appel à la bibliothèque ; elle ne tranche pas la question.

## Ce qui résiste

Avant les exécutions, nous avons écrit seize prévisions. En comptant comme manquée
celle qui est à moitié tenue, huit ont tenu. Les manquées : l'avantage du
transcodeur (deux fois), les scores semblables de la copie aléatoire (deux fois),
l'accord entre graines des transcodeurs, l'attribution sur la copie aléatoire, et les
deux vérifications sur le GPT-2 aléatoire. Le bilan complet est dans les
[notes de labo](#notes-de-labo).

Revenons donc à la question. **Résiste** : l'accord entre graines comme signe qu'un
latent est réel (sur ce banc d'essai, il suivait la vérité presque parfaitement) ;
l'attribution vérifiée par ablation, sur un modèle entraîné. **Ne résiste pas comme
preuve d'apprentissage** : « le dictionnaire retrouve des unités nettes », puisqu'un
modèle aléatoire donne des unités aussi nettes. **Ne s'est pas transposé** :
l'avantage publié du transcodeur, à notre échelle et avec notre budget. **Reste
ouvert ici** : les scores d'auto-interp séparent-ils l'entraîné de l'aléatoire ? Les
nôtres l'ont fait, sur les deux modèles, contre le résultat publié, mais avec une
règle sur les tokens pour juge, des SAE entraînés brièvement et de petits modèles.

Cela répond aussi à la question du parcours. Quand un outil dit qu'une unité du
modèle signifie quelque chose, tu sais que c'est vrai non pas parce que l'unité
semble nette, mais grâce à une copie à poids aléatoires, une deuxième graine, une
ablation et, là où tu peux en construire une, une vérité connue.

## Lancer

```bash
cd modules/32-is-the-explanation-real/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| `roneneldan/TinyStories`, révision `f54c09fd`, fichier `TinyStories-valid.txt` | 19.4 Mo | cache Hugging Face, à la première exécution de n'importe quel script |
| GPT-2 small (`gpt2`), tokeniseur et poids | 548 Mo | cache Hugging Face ; le module 12 l'a déjà téléchargé |
| SAE de GPT-2, couche 8 (`jbloom/GPT2-Small-SAEs-Reformatted`) | 151 Mo | cache Hugging Face ; le module 12 l'a déjà téléchargé |
| Le modèle parcimonieux entraîné | 3.5 Mo | versionné : `artifacts/sparse.pt` (float16) |
| La référence dense | 1.9 Mo | versionnée : `artifacts/dense.pt` (float16) |
| Notre vocabulaire (de notre identifiant à celui de GPT-2) | 26 Ko | versionné : `artifacts/vocab.json` |

TinyStories (Eldan et Li, 2023) contient de courtes histoires écrites par GPT-3.5 et
GPT-4 avec les mots que connaît un petit enfant. Nous en utilisons un fichier,
21 990 histoires : les premiers 90% servent à l'entraînement, les derniers 10% sont
mis de côté. Le tokeniseur de GPT-2 les découpe en 4 162 954 tokens d'entraînement
et 504 198 tokens mis de côté. Nous gardons les 4 095 tokens les plus fréquents des
histoires d'entraînement, plus un identifiant pour tout autre token, ce qui couvre
tous les tokens mis de côté sauf 1.3%. Le séparateur d'histoires reste un token ;
sur la page, il apparaît sous la forme ¶.

Le temps et le pic de mémoire de chaque morceau, tirés de `results/*_log.jsonl` :

| Script | Morceaux | Minutes au total | Morceau le plus long | Pic RSS | Pic pilote MPS |
|---|---|---|---|---|---|
| `src/train.py sparse` | 5 | 20.6 | 4.5 | 0.52 Go | 1.23 Go |
| `src/train.py dense` | 3 | 9.5 | 4.5 | 0.51 Go | 1.21 Go |
| `src/dicts.py` (12 dictionnaires) | 3 | 13.9 | 4.8 | 0.50 Go | 3.06 Go |
| `src/dicts.py --long` (2 dictionnaires) | 2 | 4.9 | 2.5 | 0.52 Go | 3.06 Go |
| `src/analyse_dicts.py` | 1 | 1.1 | 1.1 | 1.84 Go | 2.05 Go |
| `src/attribution.py` | 1 | 0.3 | 0.3 | 1.57 Go | 0 (CPU) |
| `src/library.py train` (3 SAE) | 3 | 11.0 | 4.6 | 1.87 Go | 3.02 Go |
| `src/library.py eval` | 1 | 1.6 | 1.6 | 2.75 Go | 0 |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1, pendant que d'autres tâches se
partageaient le GPU : les temps sont donc plutôt longs.

Tout à partir des résultats versionnés, sans aucun modèle :

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

Pour tout reconstruire de zéro, dans l'ordre. Chaque script en morceaux affiche
« done » quand il ne lui reste rien à faire ; relance-le jusque-là.

```bash
uv run python src/train.py sparse      # 5 chunks
```

```bash
uv run python src/train.py dense       # 3 chunks
```

```bash
uv run python src/dicts.py             # 3 chunks
```

```bash
uv run python src/dicts.py --long      # 2 chunks
```

```bash
uv run python src/analyse_dicts.py
```

```bash
uv run python src/attribution.py
```

```bash
uv run python src/library.py train trained
```

```bash
uv run python src/library.py train random
```

```bash
uv run python src/library.py train matched
```

```bash
uv run python src/library.py eval
```

L'entraînement réécrit `artifacts/sparse.pt` ; les checkpoints, les dictionnaires et
les SAE de GPT-2 vont dans `artifacts/runs/`, que git ignore.

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de
prédire avant de lancer. Tous tournent sur le CPU en quelques secondes, à partir du
modèle versionné.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_truth.py`** : écris le score du meilleur cosinus et
  l'appariement un à un entre graines. Puis mélange W_out et inverse le signe de la
  moitié de ses colonnes : le MMCS de W_out face à lui-même tombe à 0.66, et
  seulement 48% s'apparient un à un. Le cosinus a un signe ; un dictionnaire qui
  apprend −w pour le w d'un neurone est mal noté. Face à 2 048 directions
  aléatoires, le MMCS est de 0.30.
- **(b) `exercise_b_detection.py`** : écris la règle d'explication, le score de
  détection et le R² par token, et essaie deux unités inventées. Une unité qui ne
  s'active qu'une fois sur deux sur le token 7 obtient encore 0.99 en détection,
  alors que son R² par token tombe à 0.45 : la détection pardonne beaucoup.
- **(c) `exercise_c_attribution.py`** : écris activation × gradient dans le modèle
  gelé, et l'ablation d'un neurone. Sur le prompt 0, l'attribution du premier
  neurone est +2.52 et sa baisse réelle +1.57 sur le modèle entraîné ; sur la copie
  aléatoire, −0.035 contre −0.095.

## Tests

```bash
uv run pytest
```

Vingt-deux tests, environ 10 secondes, aucun entraînement. Ils comparent nos
solutions à `src/`, les journaux des morceaux au budget de 5 minutes et 4 Go, les
résultats entre eux, et l'explorable aux résultats.

## Pour aller plus loin

- Donne sa chance au transcodeur : AuxK (une perte supplémentaire qui entraîne les
  latents morts sur ce que ratent les vivants) ou une réinitialisation de ses latents
  morts, et plus de pas, jusqu'à ce que sa variance non expliquée passe sous celle du
  SAE, comme dans l'article. Dépasse-t-il alors le SAE en MMCS ?
- Refais la section 3 avec le tirage aléatoire apparié (matched) de Heap et al. sur le
  banc d'essai, et avec un modèle de langage pour juge ; lequel des deux comble
  l'écart de 0.19 ?
- Entraîne les SAE sur le GPT-2 aléatoire avec plus de pas ou avec une règle de
  réinitialisation, pour que leurs latents ne meurent pas ; puis note-les à nouveau.
- Fais varier la largeur (de 1 024 à 8 192 latents) sur le banc d'essai : un
  dictionnaire plus large que la vérité découpe-t-il les neurones en latents plus
  fins, comme Leask et al. l'ont trouvé pour des SAE de largeurs différentes sur de
  vrais modèles ?

## Bilan : tu sais maintenant…

- dire ce qu'un modèle aux unités connues te permet de tester et qu'un modèle normal ne permet pas ;
- calculer le MMCS et dire ce que 0.30, 0.6 et 0.8 veulent dire ici ;
- dire quel résultat le témoin à poids aléatoires élimine, et lequel il a laissé debout ici ;
- dire pourquoi l'accord entre graines est une vérification utile et peu coûteuse, et ce qu'il ne peut pas montrer ;
- expliquer pourquoi activation × gradient est exact dans le modèle gelé (tant que l'entrée d'aucun neurone gardé ne franchit zéro) et seulement proche dans le vrai ;
- dire pourquoi un rapport de fidélité proche de 1 peut ne rien vouloir dire.

## Suite

**Le parcours 4 en un coup d'œil.** *Quand un outil dit qu'une unité du modèle
signifie quelque chose, comment savoir si c'est vrai ?* Le module 11 lisait des
neurones avec des hooks, des sondes et du patching, et a trouvé que trois neurones ne
prouvent rien et qu'une sonde a besoin d'un témoin à poids aléatoires. Le module 12
a trouvé que « les neurones battent des directions aléatoires » a besoin d'une copie
non entraînée ou d'un témoin nul GELU avant de vouloir dire « appris ». Les deux
mesures planifiées du module 13 ont manqué leur prévision, et son témoin à poids
aléatoires a montré qu'un réseau qui n'a rien appris distingue déjà les photos des
dessins plats. Ce module a noté les outils face à une vérité connue : huit
prévisions sur seize ont tenu, et un modèle aléatoire donne des unités aussi nettes
qu'un modèle entraîné.

Le [module 14](../14-how-training-finds-a-solution/README.md) ouvre le parcours 5. Tu
as lu ce que l'entraînement laisse dans un modèle ; le parcours 5 demande comment
l'entraînement y est arrivé.

## Liens

- Korznikov, Dontsov et Tutubalina, [Sparse Transformer: a Controlled Testbed for Mechanistic Interpretability](https://arxiv.org/abs/2610.19907) (2026)
- Heap, Lawson, Farnik et Aitchison, [Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers](https://arxiv.org/abs/2501.17727) (2025)
- Paulo et Belrose, [Sparse Autoencoders Trained on the Same Data Learn Different Features](https://arxiv.org/abs/2501.16615) (2025)
- Paulo, Shabalin et Belrose, [Transcoders Beat Sparse Autoencoders for Interpretability](https://arxiv.org/abs/2501.18823) (2025)
- Dunefsky, Chlenski et Nanda, [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944) (2024)
- Karvonen et al., [SAEBench](https://arxiv.org/abs/2503.09532) (2025) : les gains sur des scores indirects ne se transposent pas de façon fiable aux tâches pratiques
- Wu et al., [AxBench](https://arxiv.org/abs/2501.17148) (2025) : des références simples battent les SAE pour le pilotage (steering) et la détection de concepts
- Leask et al., [Sparse Autoencoders Do Not Find Canonical Units of Analysis](https://arxiv.org/abs/2502.04878) (2025)
- Eldan et Li, [TinyStories](https://arxiv.org/abs/2305.07759) (2023) · [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- [SAELens](https://github.com/jbloomAus/SAELens) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce
fichier règle `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3` : le GPU Apple peut prendre au
plus 0.3 de la mémoire de travail que Metal recommande, soit 3.55 Go sur ce Mac de
16 Go ; une exécution qui dépasse le budget de 4 Go du module s'arrête donc sur une
erreur au lieu de pousser le Mac dans le swap. C'est arrivé deux fois pendant la
construction de ce module, et les deux fois le remède a été de garder moins de choses
à la fois en mémoire. Chaque longue tâche s'arrête et s'enregistre une fois
4.5 minutes passées, après avoir fini le pas ou le dictionnaire en cours (un morceau
a donc duré 4.8), et reprend où elle s'était arrêtée à l'appel suivant. Le temps et le
pic de mémoire de chaque morceau sont notés dans `results/*_log.jsonl` ; le tableau
est dans [Lancer](#lancer).

### Exécutions plantées et écartées

Le premier morceau des dictionnaires a enregistré ses quatre dictionnaires, puis s'est
arrêté au plafond MPS pendant qu'il enregistrait les activations du modèle aléatoire ;
sa ligne dans `results/dicts_log.jsonl` le dit et n'a pas de chiffre de mémoire.
`results/library_log.jsonl` garde deux exécutions écartées, chacune avec une note : un
test rapide, et un GPT-2 aléatoire construit avec des poids laissés non initialisés
(section 6).

### Le bilan des prévisions

| | Prévu avant les exécutions | Résultat |
|---|---|---|
| T1 | Modèle parcimonieux à moins de 0.10 nat du dense ; ≥ 90% des neurones vivants | **tenue** : 0.048 nat ; 1,995 et 2,013 sur 2,048 |
| T2 | Les neurones parcimonieux battent les denses en détection de ≥ 0.05 | **tenue** : 0.76 contre 0.56 |
| G1 | MMCS du transcodeur ≥ SAE + 0.10 | **manquée, inversée** : 0.625 contre 0.802 |
| G2 | Dispersion entre graines plus petite que l'écart entre méthodes | **tenue** : dispersions 0.004, écart 0.18 |
| G3 | Le transcodeur retrouve ≥ la moitié des neurones, le SAE moins | **manquée** : 34.9%, SAE 63.0% |
| R1 | Détection du SAE de la copie aléatoire à moins de 0.05 de l'entraîné | **manquée** : 0.60 contre 0.80 |
| R2 | Les dictionnaires retrouvent aussi bien les neurones de la copie aléatoire (MMCS à moins de 0.10) | **tenue** : 0.840 et 0.627 contre 0.802 et 0.625 |
| R3 | R² par token plus élevé pour la copie aléatoire de ≥ 0.10 | **manquée** : 0.00 contre 0.05 |
| S1 | Les graines du SAE partagent < 80% ; celles du transcodeur partagent plus | **à moitié tenue** : SAE 79.3% ; transcodeur 70.4%, moins |
| S2 | ≥ 90% des latents sur la vérité partagés, < 50% des latents hors de la vérité | **tenue pour le SAE** (94.5%, 0%) ; transcodeur 87.7%, 0% |
| A1 | Attribution face à l'ablation réelle, r ≥ 0.8 | **tenue** : 0.88 |
| A2 | Les 10 premiers battent 10 au hasard sur chaque prompt, médiane ≥ 5× | **tenue** : 20 sur 20, 73× |
| A3 | Les 20 premiers gardent ≥ 0.8 de P(cible) | **tenue** : 0.96 |
| A4 | Copie aléatoire : r ≥ 0.8 aussi | **manquée** : 0.42 |
| L1 | Détection du SAE du GPT-2 aléatoire à moins de 0.05 de l'entraîné | **manquée** : 0.52 contre 0.70 |
| L2 | R² par token plus élevé pour le GPT-2 aléatoire de ≥ 0.10 | **manquée** : −0.02 contre 0.62 |

En comptant S1 comme manquée et S2 comme tenue, huit prévisions sur seize ont tenu.
