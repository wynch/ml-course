<!-- i18n: source=README.md sha256=faf1a44ffcef -->
# Module 00c — Noyaux, mémoire et le pont vers le ML moderne

> Trois idées d'avant l'apprentissage profond qui refusent de rester dans le passé.
> L'écart le plus large que tu puisses tailler entre deux classes. Une façon de
> courber l'espace pour qu'une coupe droite marche sur des données courbes. Et un
> réseau dont les souvenirs sont les fonds de vallées, et qui se révèle, quarante
> ans plus tard, être une couche d'attention.

C'est le dernier module du **parcours 0 · Origines**, et celui qui regarde le plus
loin devant. Le [module 00a](../00a-perceptron/README.md) a trouvé *une* droite
séparatrice ; ici, tu trouves la *meilleure*, et tu découvres que seule une poignée de
points avait le droit de vote. Ensuite, tu cesses de toucher directement aux données
pour ne toucher qu'à des produits scalaires : c'est toute l'astuce du noyau. Puis tu
construis un réseau de Hopfield, tu mesures exactement combien de souvenirs il peut
contenir, et tu regardes la version 2020 de sa règle de mise à jour se transformer en
`softmax(QKᵀ)V`. Enfin, tu prends la courbe biais-variance des manuels et tu la
casses : passé le point où le modèle peut coller exactement aux données
d'entraînement, l'erreur de test se remet à baisser.

**🕹 Interactif :** [Double descente et relèvement par noyau](../../explorables/00c-double-descent.html) —
fais varier le degré du polynôme et regarde l'ajustement, le pic et la seconde descente
se dessiner en direct, puis envoie les cercles dans un espace à trois dimensions.

**✅ Quiz :** [10 questions](../../quizzes/00c.html) — teste-toi une fois les figures
enregistrées sur ton disque.

## Objectifs

À la fin, tu sauras :

- énoncer la **SVM à marge dure** (machine à vecteurs de support) sous ses formes
  primale et duale, et expliquer ce que la forme duale t'apporte ;
- résoudre ce dual par **montée de gradient projetée**, avec la projection exacte sur
  {α ≥ 0, αᵀy = 0}, et vérifier toi-même les conditions KKT ;
- expliquer **pourquoi seuls les vecteurs de support comptent**, et lire `α` comme un
  nombre de voix ;
- écrire l'application de caractéristiques (feature map) qui se cache derrière un noyau
  quand elle est assez petite (φ(x) = (x₁², √2·x₁x₂, x₂²)), et dire pourquoi tu ne
  voudrais jamais le faire pour un noyau RBF ;
- stocker des motifs dans un **réseau de Hopfield**, te prouver que les mises à jour
  asynchrones n'augmentent jamais l'énergie, et réparer une entrée corrompue ;
- mesurer la **capacité de 0.138·N** au lieu de la citer, et expliquer l'écart, dû à
  la taille finie, entre ton nombre et celui de la théorie ;
- aligner `Xᵀ softmax(βXξ)` et `softmax(QKᵀ/√d)V` terme à terme ;
- situer le **seuil d'interpolation** à p = n et expliquer ce que fait la solution de
  norme minimale de chaque côté.

## Ce que tu verras

Ici, chaque concept produit une figure. Ce module en livre neuf.

**La marge, et les trois points qui la fixent.** Vingt-quatre points, une frontière, et
un `α` à côté de chaque point qui a eu une voix. Les vingt et un autres ont α = 0 :
supprime-les et la réponse ne bouge pas.

![SVM à marge dure avec ses vecteurs de support et l'objectif dual](figures/svm_margin.png)

**Le relèvement, dessiné en entier.** Des anneaux concentriques qu'aucune droite ne peut
séparer, envoyés par φ(x) = (x₁², √2·x₁x₂, x₂²) dans un espace à trois dimensions où un
simple plan fait l'affaire. Le panneau de droite est la version des livres d'images,
(x₁, x₂, ‖x‖²) : plus jolie, et c'est un *autre* noyau.

![L'application de caractéristiques quadratique et le plan séparateur](figures/kernel_lift_3d.png)

**Un solveur, trois noyaux.** Le même code de gradient projeté, les mêmes données ; seul
`K` change. Le panneau linéaire a besoin d'une marge souple pour avoir la moindre
réponse, et il n'obtient quand même que 50% : presque tous les points deviennent des vecteurs de support.

![Frontières de décision linéaire, quadratique et RBF](figures/kernel_boundaries.png)

**La mémoire comme physique.** Cinq lettres stockées dans 100 neurones par une seule
somme de produits extérieurs. Détruis 30% des bits et le réseau revient pas à pas à
l'original, un neurone à la fois.

![Un réseau de Hopfield récupère cinq lettres corrompues](figures/hopfield_retrieval.png)

**Toujours vers le bas.** Le tracé de l'énergie de ces cinq exécutions. Elle ne remonte
jamais, et chaque exécution s'arrête exactement sur la ligne pointillée qui marque
l'énergie de son motif stocké.

![Descente de l'énergie pendant le rappel asynchrone](figures/hopfield_energy.png)

**La falaise de la mémoire.** La fraction de motifs rappelés en fonction de la charge
α = P/N, pour cinq tailles de réseau. Le seuil théorique est 0.138 ; le seuil mesuré est
plus haut et s'en rapproche quand N grandit, ce que le panneau de droite trace
directement.

![Capacité mesurée du réseau de Hopfield face au seuil de 0.138](figures/hopfield_capacity.png)

**Devine d'abord.** Avec 100 neurones, ce réseau commence à flancher quelque part
entre 14 et 20 motifs. Remplace sa règle de mise à jour par un softmax, celui de
l'attention. Combien de motifs 100 neurones peuvent-ils rappeler maintenant : 30, 300
ou 10 000 ? Choisis une réponse.

**Le pont.** Un seul pas de softmax récupère une lettre détruite à 35%, et le diagramme
en barres placé dessous *est* une ligne d'attention. Plus bas : jusqu'où chaque règle
passe à l'échelle.

![La récupération de Hopfield moderne comme un pas d'attention](figures/attention_hopfield.png)

Une charge de α = 100 correspond à 10 000 motifs dans 100 neurones, et le softmax les
rappelle encore ; la partie 4 dit pourquoi.

**Devine d'abord.** Ajuste un polynôme de chaque degré, de 1 à 80, sur les mêmes 20
points bruités, et mesure son erreur par rapport à la vraie courbe. Lequel fait le
mieux : le degré 3 ; le degré 19, le premier qui peut passer par les 20 points ; ou le
degré 80 ? Choisis une réponse.

**Et la courbe qui a cassé le manuel.** Le compromis entre biais² et variance se déroule
comme annoncé, jusqu'au point où le modèle a autant de paramètres que de points
d'entraînement. Là, l'erreur explose, puis elle redescend.

![Décomposition biais-variance, et l'image du sous-apprentissage, du bon ajustement et du surapprentissage](figures/bias_variance.png)

![La courbe de double descente](figures/double_descent.png)

Le degré 3 gagne. La seconde descente est bien réelle, mais ici son plancher reste
nettement au-dessus de celui de la première ; la partie 5 dit quand elle peut
descendre plus bas.

## Partie 1 : l'écart le plus large

Un perceptron s'arrête à la première droite qui marche. Il y en a une infinité, et elles
ne se valent pas : une droite qui frôle une classe risque davantage de mal classer le
prochain point tiré de cette classe. Le principe de la **marge maximale** choisit la
droite dont la distance au point le plus proche est la plus grande. Fixe l'échelle en
exigeant `yᵢ(wᵀxᵢ + b) ≥ 1` ; les points les plus proches sont alors à la distance
`1/‖w‖` de la droite, et la bande vide entre les classes a une largeur de `2/‖w‖`. Ce
module donne la largeur de la bande ; le γ du module 00a en est la demi-largeur.
Maximiser l'une ou l'autre revient à minimiser ‖w‖, donc le problème est

```
minimise  ½‖w‖²    subject to  yᵢ(wᵀxᵢ + b) ≥ 1  for all i.
```

C'est un programme quadratique convexe à contraintes linéaires. Attache un
multiplicateur αᵢ ≥ 0 à chaque contrainte, élimine `w` et `b` par minimisation, et tu
obtiens le **dual** :

```
maximise  W(α) = Σᵢ αᵢ − ½ ΣᵢΣⱼ αᵢαⱼ yᵢyⱼ ⟨xᵢ, xⱼ⟩
subject to  αᵢ ≥ 0   and   Σᵢ αᵢyᵢ = 0,        with  w = Σᵢ αᵢyᵢxᵢ.
```

Il a deux conséquences, et ce sont elles qui font qu'on s'intéresse au dual.

**La parcimonie.** La condition de complémentarité dit que `αᵢ·[yᵢ(wᵀxᵢ+b) − 1] = 0`.
Pour un point strictement à l'extérieur de la marge, le crochet est positif, donc son αᵢ
doit être nul. Seuls les points situés *sur* la marge peuvent porter du poids. Ce sont
les **vecteurs de support**, et dans la figure ci-dessus il y en a exactement
**3 sur 24**. On pourrait supprimer les 21 autres sans que la frontière bouge d'un
flottant.

**Les données n'entrent que par des produits scalaires.** `⟨xᵢ, xⱼ⟩` est la seule
apparition de x dans tout le problème, y compris dans la prédiction
`f(z) = Σᵢ αᵢyᵢ⟨xᵢ, z⟩ + b`. Garde cette idée en tête pour la partie 2.

*Une parenthèse, à sauter en première lecture ; elle nomme des optimiseurs que
le [module 14](../14-how-training-finds-a-solution/README.md) présente.* Une troisième
raison pour laquelle la marge compte aujourd'hui : entraîne un classifieur linéaire avec
la perte logistique, par simple descente de gradient sur des données séparables, sans
jamais parler de marge, et sa direction dérive, lentement, vers celle de la marge
maximale (Soudry et al., 2018 ; leur modèle n'a pas de décalage b, ou le traite comme un
poids de plus). Pour un classifieur à plusieurs classes, dont les poids forment une
matrice, la marge que tu obtiens dépend de l'optimiseur : la marge euclidienne
habituelle pour la descente de gradient, une marge au sens de la norme spectrale pour
Muon, et une marge au sens de la norme max pour Adam (Fan, Schmidt et Thrampoulidis,
2025).

### Le résoudre en montant

`∇W(α) = 1 − Qα` avec `Q = (yyᵀ) ⊙ K`. La montée de gradient quitterait aussitôt
l'ensemble admissible ; après chaque pas, on projette donc α sur cet ensemble. Cette projection n'est pas une heuristique : les
conditions KKT du problème de projection disent que la réponse est

```
α = clip(v − μ·y, 0, C)
```

pour un seul scalaire μ, et comme y ∈ {−1,+1}, la fonction `μ ↦ α(μ)ᵀy` est
décroissante au sens large : une dichotomie trouve donc μ exactement.
[`svm.py:project_feasible`](python/src/kernelmem/svm.py) fait quinze lignes, et c'est
toute la machinerie des contraintes. La taille du pas est `1/λ_max(Q)` : un choix sûr,
qui ne va jamais trop loin dans aucune direction. Des pas allant jusqu'à `2/λ_max`
montent encore ; c'est la limite que le module 00a a mesurée.

4 000 pas sur 24 points donnent :

| quantité | valeur |
|---|---|
| vecteurs de support | **3** sur 24 |
| w | (1.294725, 0.439761) |
| b | −0.065263 |
| largeur de la bande `2/‖w‖` | **1.462661** |
| largeur de la bande `2/√(Σαᵢ)` | 1.462661 |
| plus petit `yᵢf(xᵢ)` | 1.000000 |
| `Σαᵢyᵢ` | 1.1e−16 |

L'accord des deux formules n'est pas une coïncidence : à l'optimum, `‖w‖² = Σαᵢ`, donc la
seconde mesure la bande *sans jamais former w*. C'est ce qu'il te faut dès que w vit dans
un espace que tu ne peux pas écrire.

`sklearn.svm.SVC(kernel="linear", C=1e6, tol=1e-12)` sur les mêmes données rend le même
hyperplan à **2.6e−8** près sur w et à **2.2e−8** près sur b, et choisit les trois mêmes
vecteurs de support. Cette vérification est dans
[`tests/test_svm.py`](python/tests/test_svm.py) ; `sklearn` est une dépendance de
développement et rien dans `src/` ne l'importe.

## Partie 2 : l'astuce du noyau, sans le mystère

Si les données n'apparaissent jamais que sous la forme `⟨xᵢ, xⱼ⟩`, alors n'importe quelle
fonction `K(a,b) = ⟨φ(a), φ(b)⟩` peut prendre cette place, et le solveur a ajusté, sans
le savoir, un hyperplan dans l'espace de φ. L'astuce n'a d'intérêt que parce que K est en
général bien moins coûteux que φ.

Pour le noyau quadratique homogène en 2D, l'application φ est assez petite pour être écrite :

```
φ(x₁, x₂) = (x₁²,  √2·x₁x₂,  x₂²)

⟨φ(a), φ(b)⟩ = a₁²b₁² + 2a₁a₂b₁b₂ + a₂²b₂² = (a₁b₁ + a₂b₂)² = (aᵀb)²
```

Le √2 est indispensable : enlève-le et le terme croisé est compté une fois au lieu de
deux. [`lift.py:check_identity`](python/src/kernelmem/lift.py) mesure l'identité sur de
vraies données et obtient **1.07e−14** : du bruit de flottants, comme promis.

Ajusté sur 120 points d'anneaux concentriques, le noyau quadratique les sépare
parfaitement avec **4 vecteurs de support**. Retrouve le plan dans l'espace des
caractéristiques, `w = Σ αᵢyᵢφ(xᵢ) = (−1.2030, +0.1131, −1.0677)`, `b = +2.8000`, et
ramène-le en 2D :

```
−1.2030·x₁²  +0.1599·x₁x₂  −1.0677·x₂²  +2.8000 = 0
```

C'est une ellipse de demi-axes 1.503 et 1.648. Le terme en x₁x₂ fait tourner ses axes
d'environ 25° par rapport à x₁ et x₂ (le grand axe est à 65° de x₁) ; les demi-axes ne
sont donc pas les intersections avec les axes x₁ et x₂, 1.526 et 1.619, que tu lirais en
mettant une coordonnée à zéro : ils viennent des valeurs propres de la forme quadratique. C'est
presque un cercle, mais pas exactement, parce que les anneaux échantillonnés ne sont pas
exactement symétriques ; et le plan s'incline réellement pour s'y adapter.
`scripts/kernel_lift.py` écrit ces nombres dans `python/run_kernel_lift.json`. Évaluer
l'ajustement des deux façons, par le noyau et par la φ explicite, donne le même résultat
à **7.1e−15** près.

Le troisième panneau de la figure du relèvement montre l'application que dessinent la
plupart des manuels, (x₁, x₂, ‖x‖²). C'est une application de caractéristiques légitime, elle donne une
plus jolie image, et elle appartient à un autre noyau (`aᵀb + ‖a‖²‖b‖²`). Mieux vaut
savoir laquelle tu as sous les yeux.

Le noyau RBF `exp(−γ‖a−b‖²)` a besoin de 13 vecteurs de support pour les mêmes données,
et son espace des caractéristiques est de dimension infinie : tu ne pourrais pas écrire
φ même si tu le voulais, et c'est précisément l'intérêt de ne jamais en avoir besoin.

Le panneau linéaire est le témoin. Les anneaux ne sont pas linéairement séparables, donc
le dual à marge *dure* n'a aucun optimum fini ; avec une contrainte de boîte C = 1, il
rend une réponse à marge souple de **50.0% d'exactitude, avec
118 points sur 120 comme vecteurs de support**. Quand presque tout est vecteur de support, rien
n'a été appris. Le script affiche quand même `2/√(Σαᵢ) = 0.1854` pour cette ligne, mais
ce n'est pas une marge : l'identité `‖w‖² = Σαᵢ` ne vaut qu'à un optimum à marge dure.

## Partie 3 : la mémoire comme paysage

Prends N neurones, chacun `sᵢ ∈ {−1,+1}`, et relie-les de façon symétrique, sans
connexion d'un neurone à lui-même. Pour stocker des motifs `ξ¹ … ξᴾ`, n'entraîne rien,
contente-toi de les additionner :

```
W = (1/N) Σ_μ ξ^μ (ξ^μ)ᵀ ,     W_ii = 0
```

Le rappel est une dynamique. Avec

```
E(s) = −½ sᵀWs
```

mets à jour un neurone à la fois : `sᵢ ← sign((Ws)ᵢ)`. Si cela retourne sᵢ, l'énergie
change de `ΔE = −Δsᵢ·(Ws)ᵢ`, et la règle a choisi le signe qui rend `Δsᵢ·(Ws)ᵢ` positif,
ou nul quand `(Ws)ᵢ = 0` : **E n'augmente donc jamais**. Un retournement qui laisse E
inchangée ne peut que changer un −1 en +1 (la règle envoie `(Ws)ᵢ = 0` sur +1), donc E ne
peut pas rester longtemps à plat. E est bornée inférieurement et l'espace des états est
fini : l'exécution atteint donc un état qu'un balayage complet des neurones
laisse inchangé. La plus grande hausse d'énergie mesurée pour une seule mise à
jour, sur les cinq exécutions de rappel, est **+0.000e+00**.

L'endroit où elle s'arrête est un minimum local, et les motifs stockés sont (presque)
exactement ces minimums. Une entrée corrompue roule donc jusqu'à l'original intact, au
fond de la vallée : interroge la mémoire avec un morceau du contenu et tu récupères le
tout. Cinq lettres de 10×10, 30% des bits détruits, toutes les cinq retrouvées avec un
recouvrement de **+1.000** : c'est la figure de récupération, et la figure de l'énergie montre les cinq
mêmes exécutions en fonction du nombre de mises à jour de neurones.

### Combien de motifs tiennent

Les interférences entre motifs stockés creusent des vallées parasites et, passé une
certaine charge, celles-ci engloutissent les vraies. La réponse de la mécanique
statistique (Amit, Gutfreund et Sompolinsky, 1985) est `α_c ≈ 0.138` quand N → ∞. Voici ce
que donne la mesure :

| N | α_c mesuré (50% de rappel) | motifs à cette charge |
|---|---|---|
| 100 | 0.1950 | 19.5 |
| 200 | 0.1807 | 36.1 |
| 400 | 0.1688 | 67.5 |
| 800 | 0.1585 | 126.8 |
| 1600 | **0.1528** | 244.4 |

Plus haut que 0.138, et en marche vers lui. Cet écart est la partie honnête : 0.138 est
un résultat pour N → ∞, et un réseau de 100 neurones est très loin de l'infini. Le nombre
dépend aussi de la façon de mesurer le « rappel » : ici, on retourne 5% des bits d'un
motif, on fait au plus 8 balayages, et on le compte comme rappelé si le recouvrement
final est de 0.95 ou plus. Un autre seuil donne un autre α_c. Le script écrit le tableau
dans `python/run_hopfield_capacity.json`. Le recouvrement moyen *à* α = 0.138 reste entre
0.943 et 0.972 à toutes les tailles, ce qui est l'autre moitié de la prédiction de la
théorie : à la charge critique, les états de récupération portent encore quelques
pour cent de bits faux.

Les cinq lettres de la démonstration correspondent à α = 0.05, confortablement en
dessous. Elles sont aussi **corrélées** (Z et T ont leurs deux premières lignes en
commun), alors que la règle de Hebb suppose qu'elles ne le
sont pas ; à 25% de corruption, 42 exécutions sur 50 retrouvent la lettre intacte, et non
les 50.

## Partie 4 : le pont vers l'attention

Le réseau classique cède vers 0.138·N motifs parce que son énergie est une somme de
recouvrements au carré. Krotov et Hopfield (2016) ont rendu l'énergie plus piquée, avec
une puissance plus élevée de chaque recouvrement, et la capacité est passée loin
au-delà de N : c'est la « dense associative memory » (mémoire associative dense). Pousse
cela jusqu'à une exponentielle et tu arrives à la version ci-dessous. Hopfield a partagé
le prix Nobel de physique 2024 avec Geoffrey Hinton pour cette lignée de travaux.

Remplace `sign` par `softmax` et la mise à jour de Hopfield devient
(Ramsauer et al., 2020) :

```
ξ_new = Xᵀ · softmax(β · X ξ)
```

où les motifs stockés sont les lignes de X. Maintenant, aligne les deux :

| attention | Hopfield |
|---|---|
| `softmax(QKᵀ/√d)·V` | `Xᵀ·softmax(β·Xξ)` |
| requête Q | l'entrée à compléter ξ |
| clés K | les motifs stockés X |
| valeurs V | les motifs stockés X |
| `1/√d` | β |

Avec clés = valeurs = X, c'est la même expression. Dans un transformer, les clés et les
valeurs sont deux projections apprises différentes des tokens, `XW_K` et `XW_V` ;
Ramsauer et al. les gardent, et l'identité tient toujours. **Une couche d'attention fait
de la récupération associative** : la requête de chaque token tire un mélange pondéré des
motifs présents dans sa fenêtre de contexte, une fois par token, à chaque passe avant. La
carte de chaleur d'attention du module 04 et les barres du softmax dans la figure du pont
sont le même objet.

β est l'inverse d'une température, et il décide du genre de mémoire que tu as. À `βN = 1`, le
softmax est presque plat et le motif « récupéré » est un flou des cinq
lettres : un mélange métastable. À `βN = 16`, un poids vaut **0.894** et la lettre
revient exactement, **en un seul pas**, là où le réseau classique avait besoin de
200 mises à jour de neurones (deux balayages ; `python/run_hopfield_demo.json`).

La capacité change aussi, et pas qu'un peu. À N = 100 neurones et 20% de corruption :

| P (motifs) | α = P/N | classique | moderne, 1 pas |
|---|---|---|---|
| 15 | 0.15 | 0.56 | 1.00 |
| 20 | 0.20 | 0.20 | 1.00 |
| 50 | 0.50 | 0.00 | 1.00 |
| 10,000 | 100 | — | 1.00 |
| 20,000 | 200 | — | 0.88 |
| 40,000 | 400 | — | 0.00 |

La règle classique meurt juste après sa falaise. La règle softmax tient 10 000 motifs
dans 100 neurones, et c'est la propriété dont un transformer a besoin, parce que ses
« motifs stockés » sont les tokens qui se trouvent dans le contexte, quel que soit leur
nombre.

## Partie 5 : biais, variance, et la courbe qui les a cassés

Ajuste un polynôme de degré d à n = 20 points bruités de `f(x) = sin(3x) + 0.35x`.
Moyennée sur 300 nouveaux jeux de données, l'erreur de test se décompose proprement :

- **biais²** : à quel point l'ajustement *moyen* se trompe. Il baisse quand d grandit.
- **variance** : à quel point l'ajustement bouge quand on tire de nouvelles données. Elle monte.

Leur somme est minimale au **degré 3**, avec biais² 0.0032 + variance 0.0088 = 0.0120.
C'est l'histoire classique, et elle dit clairement : passé le point optimal, plus de
paramètres, c'est pire.

Maintenant, continue. Passé le degré 19, il y a plus de coefficients que de points, et
une infinité de polynômes interpolent exactement le jeu d'entraînement. `np.linalg.pinv` choisit celui qui a le plus petit ‖β‖₂ :
l'interpolant de **norme minimale**. Ce choix compte vraiment. La descente de gradient
sur la même perte des moindres carrés, partie de β = 0, arrive exactement à cette
solution : elle ne quitte jamais l'espace engendré par les données, et l'interpolant de
norme minimale est le seul qui s'y trouve.

| degré | p = d+1 | MSE (erreur quadratique moyenne) de test (un seul jeu de données) |
|---|---|---|
| 3 | 4 | **0.0183** ← meilleur score classique |
| 10 | 11 | 0.3309 |
| 18 | 19 | 4.38e+06 |
| **19** | **20 = n** | **1.11e+12** ← le pic |
| 20 | 21 | 5.57e+07 |
| 25 | 26 | 37.95 |
| 30 | 31 | 3.019 |
| 47 | 48 | 0.4825 ← plancher de la seconde descente |
| 80 | 81 | 0.5991 |

Le pic tombe au **degré 19, exactement p = n**, pour l'unique jeu de données fixe comme
pour la médiane de 200 nouveaux. À ce point, il existe un interpolant et un seul, donc
« prends le plus petit » n'a rien à choisir : ‖β‖ atteint **1.26e+06**,
contre 2.45 au degré 30 et 0.70 au degré 80. Ce n'est pas l'erreur qui est fondamentale, c'est la norme.

L'erreur d'entraînement ne te dit rien de tout cela. Elle glisse vers le bas tout au long
du U, atteint **2.07e−18** au seuil, et reste ensuite pour toujours au zéro de la machine.

### La note honnête

Relis la dernière colonne. La seconde descente est réelle et elle est énorme (douze
ordres de grandeur depuis le pic), mais elle touche le fond au degré 47, à 0.48, ce qui
est **pire** que les 0.0183 du degré 3. Avec des ajustements polynomiaux de norme
minimale sur n = 20 points, l'autre versant ne bat jamais le point optimal classique.

La double descente qui passe *sous* le premier minimum apparaît dans des cadres plus
riches : modèles à caractéristiques aléatoires, réseaux de neurones larges, modèles où la
capacité supplémentaire apporte des interpolants vraiment meilleurs, et pas seulement des
oscillations plus douces. La forme vue ici est réelle ; la promesse « il suffit de faire
plus gros » n'a rien d'automatique. La forme dépend aussi de la base : la norme minimale est
un énoncé sur des *coordonnées*, donc passer des polynômes de Legendre aux monômes bruts
change à la fois le conditionnement et la réponse.

## Pas-à-pas pratique

Tout se trouve dans `python/`, un projet `uv`. Commence par t'y placer :

```bash
cd modules/00c-kernels-hopfield/python
```

Résous le dual à marge dure, et trace la marge, les vecteurs de support et la montée :

```bash
uv run scripts/svm_margin.py
```

Vérifie l'identité quadratique, relève les cercles en 3D, et compare trois noyaux avec un
seul solveur :

```bash
uv run scripts/kernel_lift.py
```

Stocke cinq lettres, abîme-les, et regarde l'énergie descendre :

```bash
uv run scripts/hopfield_demo.py
```

Mesure la falaise de capacité pour cinq tailles de réseau (~45 s) :

```bash
uv run scripts/hopfield_capacity.py
```

Récupère avec softmax au lieu de sign, et vois jusqu'où chaque règle passe à l'échelle :

```bash
uv run scripts/attention_bridge.py
```

Balaie les degrés et trace la courbe de double descente :

```bash
uv run scripts/double_descent.py
```

Régénère les nombres inclus dans l'explorable, et lance la suite de tests :

```bash
uv run scripts/export_explorable.py
uv run pytest
```

Le code est court et mérite d'être lu de haut en bas :

- `python/src/kernelmem/svm.py` — les noyaux, la projection exacte sur l'ensemble admissible, `DualSVM`
- `python/src/kernelmem/lift.py` — l'application de caractéristiques quadratique, écrite en entier
- `python/src/kernelmem/hopfield.py` — stockage, rappel, énergie, capacité, mise à jour softmax
- `python/src/kernelmem/polyreg.py` — caractéristiques de Legendre et ajustements de norme minimale

## Exercices

Les squelettes sont dans `exercises/` (cherche `# TODO(you):`), les réponses complètes
dans `solutions/`. Chaque fichier est autonome et se vérifie lui-même. Lance-les depuis le
dossier `python/`, par exemple `uv run ../exercises/ex1_dual_solver.py`.

1. **`ex1_dual_solver.py`** — écris `dual_gradient` et `project_feasible`, les deux
   fonctions sur lesquelles repose toute la SVM. Le vérificateur contrôle les conditions
   KKT : des vecteurs de support exactement sur la marge, rien à l'intérieur, et
   `‖w‖² = Σαᵢ`. Si c'est juste, tu reproduis la largeur de la bande, 1.4627, donnée plus haut.
2. **`ex2_hopfield.py`** — écris la règle de Hebb, la mise à jour asynchrone et le
   balayage de capacité. Répare trois lettres corrompues, puis mesure α_c à N = 100, 400
   et 1600 et regarde-le dériver vers 0.138.
3. **`ex3_double_descent.py`** — écris l'ajustement de norme minimale et trouve le pic.
   Puis fais passer `N_TRAIN` de 20 à 30 et confirme que le seuil suit n au lieu de
   rester en place.

## Bilan : tu sais maintenant…

- [ ] écrire le dual de la SVM à partir du primal et dire ce que la condition de
      complémentarité implique pour les points à l'extérieur de la marge ;
- [ ] projeter un vecteur sur {α ≥ 0, αᵀy = 0} et expliquer pourquoi une dichotomie sur
      un seul scalaire suffit ;
- [ ] calculer la largeur de la bande de deux façons, `2/‖w‖` et `2/√(Σαᵢ)`, et dire
      laquelle survit au passage aux noyaux ;
- [ ] développer `(aᵀb)²` en une application de caractéristiques explicite et montrer du doigt
      le √2 ;
- [ ] montrer que les mises à jour asynchrones de Hopfield se terminent, à partir du
      signe de ΔE ;
- [ ] énoncer la capacité de 0.138, et expliquer pourquoi ta propre mesure est plus
      haute ;
- [ ] faire correspondre chaque symbole de `softmax(QKᵀ/√d)V` à `Xᵀsoftmax(βXξ)` ;
- [ ] situer le seuil d'interpolation à partir de n seul, et prédire ce qu'y fait ‖β‖.

## Où tu retrouveras tout cela

**Les noyaux mesurent une similarité, et l'attention est une fonction de similarité.** Le
`f(z) = Σᵢ αᵢyᵢ K(xᵢ, z) + b` du dual pondère chaque exemple stocké selon sa similarité
avec la requête, puis additionne. C'est ce que fait une ligne du `softmax(QKᵀ)V` du
[module 04](../04-attention-transformer/README.md), avec une similarité apprise à la
place d'un noyau fixe et des poids softmax à la place de α. La matrice de Gram que tu as
construite ici est `QKᵀ` sans les étiquettes.

**Hopfield est l'autre parent de l'attention.** L'équivalence de la partie 4 est exacte
(avec des projections apprises pour les clés et les valeurs), et c'est pourquoi la carte
d'attention du module 04 se lit comme une récupération plutôt que comme de
l'arithmétique. Chaque fois qu'un token du module 05 va chercher une information dans un
token 300 positions plus tôt, c'est une entrée à compléter qui trouve une vallée.

**Les vecteurs de support sont l'intuition de la parcimonie** derrière tout ce qui
élague : la plupart des données, la plupart des poids, la plus grande partie du rang ne
comptent pas. Le LoRA du [module 06](../06-fine-tuning/README.md) est le même pari dans un
autre système de coordonnées : la partie utile d'une mise à jour des poids vit dans
quelques directions, comme la partie utile d'un jeu de données vit dans quelques points.

**La double descente explique un fait :** passé le seuil d'interpolation, plus de
paramètres ne nuit pas forcément, parce que le solveur choisit un interpolant de petite
norme. C'est pourquoi « réduis la capacité pour réduire le surapprentissage » n'est plus
un conseil fiable pour les réseaux, à partir du
[module 02](../02-neural-networks/README.md). La double descente n'explique pas à elle
seule pourquoi un modèle de 3 milliards de paramètres affiné sur quelques milliers d'exemples au
[module 06](../06-fine-tuning/README.md) marche ; le pré-entraînement en fait la plus
grande part. Et la forme dépend de ce que tu comptes comme un paramètre : mesurées en
paramètres effectifs, les courbes classiques se replient en un U (Curth, Jeffares et
van der Schaar, 2023). La solution de `pinv` est exactement l'endroit où la descente de
gradient partie de zéro arrive pour les moindres carrés ; pour les réseaux profonds, le
biais implicite est du même genre, mais ce n'est pas une norme ℓ₂ (voir la note de la partie 1 sur la marge).

## Suite

Le parcours 0 se termine ici. Continue avec le
[module 04](../04-attention-transformer/README.md), qui reprend directement la partie 4.

## Sources

- **Boser, B., Guyon, I. & Vapnik, V. (1992), *A Training Algorithm for Optimal
  Margin Classifiers***, COLT '92 : la première apparition de l'astuce du noyau dans un
  classifieur à marge : <https://doi.org/10.1145/130385.130401>
- **Cortes, C. & Vapnik, V. (1995), *Support-Vector Networks***, Machine Learning
  20(3), 273–297 : la marge souple et la contrainte de boîte C :
  <https://doi.org/10.1007/BF00994018>
- **Mercer, J. (1909), *Functions of Positive and Negative Type***,
  Philosophical Transactions of the Royal Society A 209 : la condition pour qu'un noyau
  ait une application de caractéristiques.
- **Hopfield, J. J. (1982), *Neural Networks and Physical Systems with Emergent
  Collective Computational Abilities***, PNAS 79(8), 2554–2558 : la fonction d'énergie et
  la règle de stockage : <https://doi.org/10.1073/pnas.79.8.2554>
- **Amit, D., Gutfreund, H. & Sompolinsky, H. (1985), *Storing Infinite Numbers
  of Patterns in a Spin-Glass Model of Neural Networks***, Physical Review
  Letters 55(14), 1530–1533 : l'origine de α_c ≈ 0.138 :
  <https://doi.org/10.1103/PhysRevLett.55.1530>
- **Ramsauer, H. et al. (2020), *Hopfield Networks is All You Need***,
  arXiv:2008.02217 : la mise à jour continue de la partie 4 et son identité avec
  l'attention des transformers : <https://arxiv.org/abs/2008.02217>
- **Krotov, D. & Hopfield, J. J. (2016), *Dense Associative Memory for Pattern
  Recognition***, NIPS 2016, arXiv:1606.01164 : des énergies plus piquées, une capacité
  bien au-delà de N : <https://arxiv.org/abs/1606.01164>
- **Krotov, D., Hoover, B., Ram, P. & Pham, B. (2025), *Modern Methods in
  Associative Memory***, tutoriel ICML 2025, arXiv:2507.06211 : la mémoire associative
  reliée aux transformers et aux modèles de diffusion, avec des notebooks :
  <https://arxiv.org/abs/2507.06211>
- **Soudry, D., Hoffer, E., Nacson, M. S., Gunasekar, S. & Srebro, N. (2018),
  *The Implicit Bias of Gradient Descent on Separable Data***, arXiv:1710.10345 : la
  descente de gradient sur la perte logistique dérive vers la SVM à marge dure :
  <https://arxiv.org/abs/1710.10345>
- **Fan, C., Schmidt, M. & Thrampoulidis, C. (2025), *Implicit Bias of Spectral
  Descent and Muon on Multiclass Separable Data***, NeurIPS 2025, arXiv:2502.04664 : Muon
  atteint la marge maximale au sens de la norme spectrale, Adam celle au sens de la norme
  max : <https://arxiv.org/abs/2502.04664>
- **Belkin, M., Hsu, D., Ma, S. & Mandal, S. (2019), *Reconciling Modern
  Machine-Learning Practice and the Classical Bias–Variance Trade-off***,
  PNAS 116(32), 15849–15854 : la double descente reçoit son nom :
  <https://doi.org/10.1073/pnas.1903070116>
- **Nakkiran, P. et al. (2019), *Deep Double Descent: Where Bigger Models and
  More Data Hurt***, arXiv:1912.02292 : la même forme dans les réseaux profonds, plus la
  double descente au fil des époques : <https://arxiv.org/abs/1912.02292>
- **Curth, A., Jeffares, A. & van der Schaar, M. (2023), *A U-turn on Double
  Descent: Rethinking Parameter Counting in Statistical Learning***, NeurIPS
  2023, arXiv:2310.18988 : comptées en paramètres effectifs, les courbes classiques se
  replient en un U : <https://arxiv.org/abs/2310.18988>
- Lecture recommandée : Anil Ananthaswamy, *Why Machines Learn: The Elegant Math
  Behind Modern AI* (Dutton, 2024) : les chapitres sur les machines à vecteurs de support
  et l'astuce du noyau, sur les réseaux de Hopfield et la mémoire associative, et la
  discussion finale sur la double descente racontent, sous forme de récit, l'histoire
  qu'il y a derrière ce module.
