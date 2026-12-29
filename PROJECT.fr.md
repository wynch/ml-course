<!-- i18n: source=PROJECT.md sha256=1280b6875d33 -->
# Mène ta propre expérience

Le cours t'a montré beaucoup de résultats. Cette dernière page t'en demande un à
toi : une petite question, une prédiction, une exécution et une page de notes. La
première partie suffit pour commencer : les trois premières questions ci-dessous
ne demandent rien d'autre.

## Ce qui rend une question assez petite

- **Une seule chose change** : une ligne ou une option. Tout le reste demeure.
- **Tu lis un seul nombre**, et tu le choisis avant l'exécution.
- **Elle tourne en quelques minutes** sur un ordinateur portable, donc tu peux la
  relancer.
- **Les deux réponses t'apprendraient quelque chose.** Si l'une des deux te
  laisse indifférent, pose une autre question.

## Les étapes

1. **Pose la question** en une phrase, puis choisis le nombre et les données qui y
   répondront ([atelier 05½](modules/05a-data-evaluation/README.md)).
2. **Écris ta prédiction avant l'exécution**, avec un nombre dedans, et le
   résultat qui te ferait changer d'avis.
3. **Lance le témoin** : l'exécution à laquelle tu compares la tienne. Ici, c'est
   le même code, sans rien changer ; le
   [module 32](modules/32-is-the-explanation-real/README.md#3--the-random-weight-control)
   prenait un modèle aux poids aléatoires.
4. **Mesure le bruit** : essaie d'autres graines
   ([module 32](modules/32-is-the-explanation-real/README.md#4--a-second-seed)).
   Un écart qui ne dépasse pas celui de deux graines ne te dit encore rien.
5. **Change cette seule chose, et lance.**
6. **Mets le résultat à côté de la prédiction**, et garde les ratés.
   Le [module 25](modules/25-world-models-and-planning/README.md#3--planning-by-random-shooting)
   prédisait que son planificateur JEPA atteindrait 20% à 50% des buts. Il en a
   atteint 3.7%, pas mieux que des actions aléatoires. La leçon donne les deux
   chiffres, et dit pourquoi.
7. **Dis ce qu'il ne montre pas** : d'autres tailles, d'autres données, d'autres
   graines ([module 35](modules/35-evolution-with-an-llm-mutator/README.md#what-this-shows-and-what-it-does-not)).

## Six questions pour commencer

Les scripts écrasent `results/`, `figures/` et les modèles enregistrés : travaille
donc sur une copie du dossier du module, avec un nouveau nom pour chaque question :

```bash
cp -R modules/08-vision my-experiment
```

Depuis son dossier `python/`, lance le script tel quel : c'est ton témoin, et son
nombre doit être proche de celui de la leçon. Fais ensuite le changement. Nous
avons lancé chacune de ces questions pour vérifier qu'elle marche ; les réponses
ne sont pas ici. Les durées valent pour une exécution sur un
Apple M5.

Pour l'étape 4, la graine est dans le même fichier : l'argument `seed` pour les
questions 1 et 2, `SEED` pour la 3, `INIT_SEED` pour la 4 et `TEST_SEED` pour la 6
(prends 4 ou plus : les modèles ont été entraînés avec la graine 1). La question 5
lance déjà 20 graines.

**Avec la première partie**

1. **Un CNN a-t-il besoin que les pixels voisins restent voisins pour apprendre ?**
   [Module 08](modules/08-vision/README.md), `src/cnn.py`. Dans
   `train_tiny_cnn`, juste après `load_fashion_subset`, mélange les pixels, dans
   le même ordre pour toutes les images :

   ```python
   order = torch.randperm(784, generator=torch.Generator().manual_seed(0))
   xtr, xte = (x.flatten(1)[:, order].view(-1, 1, 28, 28) for x in (xtr, xte))
   ```

   Compare l'exactitude de validation finale pour `seed` 0, 1 et 2. Environ
   15 secondes par exécution.
2. **Combien coûtent des étiquettes fausses ?**
   [Module 02](modules/02-neural-networks/README.md), `train_fashion.py`. Juste
   après `train_val_split`, donne une étiquette au hasard à 20% des images
   d'entraînement :

   ```python
   noise = np.random.default_rng(1)
   y_tr = np.where(noise.random(len(y_tr)) < 0.2, noise.integers(0, 10, len(y_tr)), y_tr)
   ```

   Compare l'exactitude de test finale. Environ 15 secondes.
3. **Quatre têtes font-elles mieux qu'une ?**
   [Module 04](modules/04-attention-transformer/README.md), `src/config.py` :
   mets `N_HEAD` à 1. Le nombre de poids reste le même. Compare la perte de
   validation finale de `scripts/train.py`. Environ 4 minutes.

**Avec la deuxième partie**

4. **Le modèle grokke-t-il encore avec moins d'exemples ?**
   [Module 14](modules/14-how-training-finds-a-solution/README.md#4--grokking),
   `src/grok.py --wd 1.0` : mets `TRAIN_FRAC` à 0.2. Compare le pas où
   l'exactitude de test atteint 95%. Environ deux minutes et demie.
5. **Un agent doit-il agir au hasard pour apprendre ?**
   [Module 24](modules/24-reinforcement-learning/README.md#2--tabular-q-learning),
   `src/qlearning.py` : mets `EPSILON` à 0. Compare combien des 20 graines
   finissent avec le plus court chemin, 36 déplacements. Quelques
   secondes.
6. **Regarder plus loin fait-il atteindre plus de buts ?**
   [Module 25](modules/25-world-models-and-planning/README.md#3--planning-by-random-shooting),
   `src/plan.py` : mets `HORIZON` à 16. Compare le taux de réussite du
   planificateur `onehot`. Environ 15 secondes.

## Une page à recopier

- **Question** : une phrase, avec un point d'interrogation.
- **Prédiction** : un nombre, et la date où tu l'as écrit.
- **Ce qui me ferait changer d'avis** : le résultat qui donnerait tort à la
  prédiction.
- **Mise en place** : le fichier, la ligne changée, la commande, la machine.
- **Témoin** : l'exécution sans changement, et son nombre pour chaque graine.
- **Résultat** : l'exécution avec le changement, et son nombre pour chaque graine.
- **Face à la prédiction** : tenue ou manquée, et de combien.
- **Ce que cela ne montre pas** : ce que tu n'as pas fait varier.
- **Ensuite** : la question que celle-ci ouvre.

## Juge-la toi-même

- As-tu écrit la prédiction, avec son nombre, avant l'exécution ?
- N'y a-t-il qu'une différence entre le témoin et l'exécution ?
- Dis-tu si l'écart est plus grand que l'écart entre les graines ?
- Quelqu'un d'autre pourrait-il la refaire avec ta seule page ?
- Dis-tu ce qu'elle ne montre pas ?

Cinq fois oui, et l'expérience est pleinement réussie. Un « ma prédiction était
fausse » bien clair vaut autant qu'une prédiction tenue.

## Pour aller plus loin

Le [programme de recherche en IA embarquée](research/agenda.html) réunit onze
questions ouvertes qu'une personne seule peut creuser avec un ordinateur
portable. Chacune vient avec une première expérience, écrite avant tout code.
