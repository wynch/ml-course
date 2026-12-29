<!-- i18n: source=README.md sha256=a06ec1b8bd53 -->
# Atelier 05½ — Données et évaluation : savoir si le modèle s'est amélioré

> L'entraînement te donne un nombre. L'évaluation te dit si ce nombre veut dire
> quelque chose.

Cet atelier fait le pont entre le **module 05** (utiliser un vrai modèle) et le
**module 06** (en affiner un). Tu construis de zéro un petit banc d'évaluation,
avant qu'un entraîneur ou une bibliothèque de benchmarks ne te cache les
décisions importantes : la séparation des données, la métrique, le seuil, les
sous-groupes, et la possibilité que la réponse ait fuité dans le jeu de test.

**🕹 Interactif :** [Le bulletin honnête](../../explorables/05a-evaluation-lab.html)
— déplace un seuil de décision, examine la matrice de confusion et introduis une
fuite de données pour voir un score trop beau pour être vrai.

**✅ Quiz :** [10 questions](../../quizzes/05a.html) — teste-toi une fois que le banc d'évaluation tourne et que les tests passent.

---

## Objectifs

À la fin, tu sauras :

- distinguer un objectif d'entraînement d'une métrique d'évaluation ;
- créer des séparations entraînement/validation/test déterministes et disjointes ;
- calculer une matrice de confusion, l'exactitude, la précision, le rappel, la
  spécificité et le F1 sans bibliothèque de métriques ;
- expliquer pourquoi un seuil de décision est une décision de produit, pas une
  constante universelle ;
- mesurer la calibration au lieu de prendre une probabilité pour une promesse ;
- évaluer des sous-groupes plutôt que de te fier à un seul nombre global ;
- détecter les fuites par doublons exacts avant d'annoncer un résultat ; et
- écrire une fiche d'évaluation compacte qui rend un résultat reproductible.

## Objectif ou métrique

L'entraînement minimise un **objectif d'entraînement** : un nombre lisse que
l'optimiseur peut suivre, comme l'entropie croisée sur les probabilités prédites.
Tu rapportes une **métrique d'évaluation** : le nombre qui compte pour
l'utilisateur, comme le F1 à un seuil choisi. Les deux sont souvent en désaccord.
L'entropie croisée récompense chaque petit déplacement de probabilité ; le F1 ne
change que lorsqu'une prédiction franchit le seuil. Une exécution peut faire
baisser sa perte et laisser le F1 inchangé, voire le dégrader.

## Pourquoi cet atelier vient avant le fine-tuning

Un fine-tuning (affinage) peut faire baisser la perte tout en dégradant le
comportement qui t'importe. Avant de changer des poids, décide :

1. **À quelle population le modèle est-il destiné ?**
2. **Quelles erreurs ont des coûts différents ?**
3. **Quelles données ont le droit d'influencer les décisions d'entraînement ?**
4. **Quel résultat te convaincrait de livrer, ou d'arrêter ?**

N'utilise le jeu de test qu'une fois, pour répondre à la dernière question. Sers-toi du jeu
d'entraînement pour ajuster les paramètres, du jeu de validation pour faire des
choix, et du jeu de test pour l'estimation finale.

```mermaid
flowchart LR
    A["raw examples"] --> B["group + deduplicate"]
    B --> C["train<br/>fit weights"]
    B --> D["validation<br/>choose threshold"]
    B --> E["test<br/>final estimate"]
    D --> F["frozen decision rule"]
    F --> E
    E --> G["aggregate + slice metrics<br/>with uncertainty"]
```

## La matrice de confusion est la brique de base

Pour un classifieur binaire, un seuil transforme la probabilité `p` en
prédiction :

```text
predict positive if p >= threshold
```

Chaque exemple tombe alors dans l'une de ces quatre cases :

| | Réellement positif | Réellement négatif |
|---|---:|---:|
| Prédit positif | vrai positif (TP) | faux positif (FP) |
| Prédit négatif | faux négatif (FN) | vrai négatif (TN) |

Toutes les métriques courantes résument ces quatre nombres :

```text
accuracy  = (TP + TN) / N
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 × precision × recall / (precision + recall)
```

L'exactitude est utile quand les classes et les coûts des erreurs sont à peu près
équilibrés. Elle peut être franchement trompeuse quand les positifs sont rares :
un classifieur qui dit toujours « négatif » atteint 99% d'exactitude sur un jeu de
données qui contient 1% de positifs.

## Les seuils traduisent des coûts

`0.5` est une convention, pas une loi. Baisser le seuil attrape en général plus de
positifs (rappel plus élevé) et déclenche plus de fausses alarmes (précision plus
faible).

- Un système de dépistage peut préférer le rappel : manquer un positif coûte cher.
- Une alerte qui interrompt peut préférer la précision : les fausses alarmes font
  des dégâts.
- Un système de classement peut n'avoir besoin d'aucun seuil global.

Choisis le seuil sur le jeu de **validation**, note la règle, puis évalue cette
règle figée sur le jeu de **test**.

## Calibration : 0.8 veut-il dire huit fois sur dix ?

Un modèle peut classer les exemples dans le bon ordre tout en étant trop sûr de
lui. La calibration demande : parmi les prédictions dont la confiance est proche
de `p`, la fréquence observée est-elle proche de `p`, elle aussi ?

L'erreur de calibration attendue (ECE) est l'écart moyen entre l'assurance
qu'affiche le modèle et la fréquence à laquelle il a raison. L'atelier la calcule
en trois étapes :

1. ranger les probabilités dans des intervalles de même largeur ;
2. calculer la confiance moyenne et le taux de positifs observé dans chaque
   intervalle non vide ;
3. prendre la moyenne des écarts absolus, pondérée par le nombre d'exemples.

L'ECE est un diagnostic, pas un verdict complet. Sa valeur change avec le
découpage en intervalles et la taille de l'échantillon : indique donc ces choix.

## Les métriques globales cachent les sous-groupes

Examine toujours les sous-groupes qui pourraient échouer différemment : appareil,
langue, classe, source, période ou méthode de collecte des données. Un modèle peut
s'améliorer dans l'ensemble tout en régressant nettement sur un groupe petit mais
important.

Ne te sers pas de cette analyse pour chercher un sous-groupe flatteur. Définis les
sous-groupes importants avant de regarder les résultats finaux du test.

Les 160 exemples de l'atelier sont simulés : `make_data`, dans `evaluation_lab.py`,
tire au sort chaque étiquette et la probabilité qu'un modèle pourrait lui donner, et
classe un exemple sur quatre en faible lumière.

**Devine d'abord.** Au seuil de 0.5, ce modèle simulé obtient un F1 de 0.806 sur
120 exemples en lumière du jour et de 0.727 sur 40 exemples en faible lumière.
Écrirais-tu dans ton compte rendu qu'il fait moins bien en faible lumière ? Note oui
ou non, et ta raison.

Un sous-groupe est aussi un échantillon plus petit, donc son score est plus
bruité. Donne-lui un intervalle avant d'interpréter un écart. L'atelier
rééchantillonne 2 000 fois, avec remise, les exemples de chaque sous-groupe (un
bootstrap) et garde les 95% centraux des valeurs de F1 (`bootstrap_ci` dans
`src/metrics.py`) :

| Sous-groupe | Exemples | Positifs | F1 à 0.5 | Intervalle à 95% |
|---|---:|---:|---:|---|
| daylight (lumière du jour) | 120 | 71 | 0.806 | 0.722 – 0.872 |
| low-light (faible lumière) | 40 | 11 | 0.727 | 0.428 – 0.909 |

L'écart, 0.0785 avant arrondi, a un intervalle de −0.111 à +0.347 : il contient zéro. Quarante
exemples en faible lumière ne permettent pas de distinguer 0.73 de 0.81. Le compte
rendu honnête est « aucune preuve d'un écart pour l'instant ; il faut collecter plus
de données en faible lumière », et non « le modèle échoue en faible lumière ».
L'article de Miller, [*Adding Error Bars to Evals*](https://arxiv.org/abs/2411.00640)
(2024), donne le même conseil pour les benchmarks de modèles de langage : traite
les questions comme un échantillon, rapporte une erreur type et compare les
modèles sur des différences appariées.

![À gauche : précision, rappel et F1 en fonction du seuil. À droite : F1 par sous-groupe, avec des intervalles bootstrap à 95%.](figures/evaluation_scorecard.png)

## La fuite de données : le plus court chemin vers une fausse percée

Les doublons exacts sont le cas facile. Les quasi-doublons, les échantillons
multiples d'une même personne et les fuites temporelles sont plus difficiles.
Sépare selon l'unité qui pourrait fuiter : patient, client, document, conversation
ou fenêtre de temps, et non aveuglément par ligne.

La fonction fournie vérifie si des identifiants exacts se recoupent. Dans un vrai
projet, calcule aussi un hash du contenu normalisé et cherche les quasi-doublons.
Lee et al.,
[*Deduplicating Training Data Makes Language Models Better*](https://arxiv.org/abs/2107.06499)
(2021), les trouvent avec MinHash, une estimation peu coûteuse du nombre de
n-grammes de mots que deux textes ont en commun, et rapportent que certains jeux
de validation standard recoupaient leur jeu d'entraînement.

## Pratique

Travaille depuis le projet Python de l'atelier :

```bash
cd modules/05a-data-evaluation/python
uv sync --locked
```

Lance l'expérience déterministe :

```bash
uv run python evaluation_lab.py
```

Elle écrit `../figures/evaluation_scorecard.png` et `../results/evaluation_lab.json`.
Elle affiche trois choses : les métriques sur les 160 lignes à trois seuils, pour
montrer le compromis ; le protocole honnête, une séparation 112/24/24 où le seuil
est choisi sur la validation (0.43) et le résultat rapporté une seule fois sur le
test (F1 0.692, intervalle à 95% 0.444 – 0.867) ; et le tableau des sous-groupes
ci-dessus. Tous les nombres de ce README viennent de ce fichier JSON.

Lance les tests :

```bash
uv run pytest -q
```

## Exercices

Les squelettes sont dans [`python/exercises/`](python/exercises) ; les réponses
vérifiées sont dans [`python/solutions/`](python/solutions).
Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier
donne sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos
solutions.

1. **Choix du seuil** : choisis le seuil qui maximise le F1 sur la validation,
   puis rapporte sa performance sur un jeu de test resté intact.
2. **Détecteur de fuites** : trouve les identifiants d'exemples communs à
   plusieurs jeux et explique pourquoi les retirer peut faire baisser un score qui
   avait l'air bon.
3. **Calibration** : implémente l'ECE. Compare deux modèles qui prédisent les
   mêmes classes, d'abord sur quatre exemples, où l'ECE récompense la
   quasi-certitude, puis sur dix, où elle punit l'excès de confiance. Dis
   pourquoi.

## La fiche d'évaluation

Remplis ces sept lignes pour chaque résultat que tu rapportes. La perte du
module 06 sur les données mises de côté est le premier résultat qui en a besoin :

```text
Task:
Data and split unit:
Model/artifact revision:
Decision rule:
Primary metric and important slices:
Leakage checks:
Random seed and command:
```

Cette fiche est volontairement plus petite qu'une model card (la fiche
descriptive d'un modèle). C'est le justificatif minimal d'une expérience.

## Bilan : tu sais maintenant…

- [ ] reconstruire chaque métrique binaire à partir de TP, FP, FN et TN ;
- [ ] choisir un seuil avec les données de validation sans toucher au jeu de test ;
- [ ] expliquer la différence entre discrimination et calibration ;
- [ ] identifier la véritable unité qui doit rester d'un seul côté d'une séparation ;
- [ ] rapporter les métriques globales et celles des sous-groupes importants, avec
  des intervalles ; et
- [ ] produire une fiche d'évaluation qu'un autre apprenant peut reproduire.

## Suite

[Module 06](../06-fine-tuning/README.md) : tu sais maintenant distinguer une vraie
amélioration d'un coup de chance. Le module 06 modifie pour la première fois un
modèle pré-entraîné, avec un fine-tuning LoRA, et demande ce qui a changé et ce qui
n'a pas changé.

## Sources

- Stanford CS336 (données, évaluation et modélisation du langage de zéro) :
  <https://cs336.stanford.edu/>
- Stanford CRFM HELM (évaluation reproductible et multi-métrique des modèles de
  fondation) :
  <https://crfm.stanford.edu/helm/>
- *Hidden Technical Debt in Machine Learning Systems* :
  <https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems>
- NIST AI Risk Management Framework et Generative AI Profile :
  <https://www.nist.gov/itl/ai-risk-management-framework>
