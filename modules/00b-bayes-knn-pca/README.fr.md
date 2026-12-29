<!-- i18n: source=README.md sha256=2c17a49396a3 -->
# Module 00b — Probabilités, voisins, vecteurs propres et clusters

> Quatre idées plus vieilles que tous les réseaux de neurones de ce cours, et
> toutes les quatre y tournent encore. **Bayes** transforme des indices en
> croyance. **Les plus proches voisins** transforment une mémoire en
> classifieur, avec une garantie que personne n'attendait. **Les vecteurs
> propres** trouvent les directions dans lesquelles tes données varient vraiment :
> c'est ce que tous les embeddings (plongements) essaient de faire depuis. **k-means**
> résume un nuage de points par quelques centres ; une prépublication de 2026 affirme le
> faire en dix fois moins de passes, et tu testes ici sa règle centrale.

Tu vas implémenter les quatre avec numpy, sans scikit-learn nulle part dans les
algorithmes eux-mêmes. En chemin, tu obtiens une chose rare : un jeu de données dont
**l'erreur de Bayes est connue exactement**. L'erreur d'un classifieur peut donc se
comparer à la meilleure erreur qu'un classifieur puisse jamais atteindre, et non à un
tableau des scores. Plusieurs expériences tournent aussi sur FashionMNIST, les images
sur lesquelles le réseau du module 02 a appris.

**🕹 Interactif :** [Bac à sable de la PCA](../../explorables/00b-pca.html) — déplace
un nuage de points et regarde la méthode de la puissance itérée chercher son axe
principal.

**✅ Quiz :** [10 questions](../../quizzes/00b.html) — une fois que tu as lancé les expériences.

## Objectifs

À la fin, tu sauras :

- mettre la règle de Bayes sous la forme **cote × rapport de vraisemblance**, et
  expliquer pourquoi, après un test de sensibilité 96%, tu peux avoir encore 95% de
  chances d'être en bonne santé ;
- ajuster un **Bayes naïf gaussien** en forme close, et dire précisément quelle
  hypothèse le mot « naïf » désigne, et ce qu'elle coûte ;
- écrire les **k plus proches voisins (k-NN)** en quatre lignes de numpy, et lire la
  courbe de l'exactitude en fonction de k comme un compromis biais/variance ;
- énoncer la borne de **Cover-Hart** et la *mesurer* : l'erreur du 1-NN prise entre
  l'erreur de Bayes et son double ;
- trouver des vecteurs propres par **la méthode de la puissance itérée avec
  déflation**, et les comparer à `numpy.linalg.eigh` : quatorze chiffres
  significatifs pour les valeurs propres, environ huit pour les directions ;
- lire un **diagramme des éboulis**, et relier l'erreur de reconstruction
  à la variance abandonnée ;
- lancer **k-means** de deux façons depuis les mêmes départs, la passe complète de
  Lloyd et une moyenne glissante sur des mini-lots, et dire quand le bruit des lots (batches)
  sort un centre d'une mauvaise solution et quand il ne le peut pas.

## Ce que tu verras

Treize figures, toutes produites par les scripts de `python/scripts/`.

### 1 · Bayes : le taux de base fait l'essentiel du travail

Une maladie fictive de prévalence **0.4%**, un test de **sensibilité 96%** et de
**spécificité 92%**. Tous les nombres ci-dessous sortent de
`scripts/bayes_screening.py`.

![Probabilité a posteriori après chaque test positif, en probabilité et en log-odds](figures/bayes_posterior.png)

### 2 · Bayes naïf : ce que coûte « naïf »

Mêmes données, deux modèles. Le modèle naïf ne peut tracer que des ellipses alignées
sur les axes ; le modèle à covariance complète peut les incliner. Sur des classes
inclinées exprès, cela vaut six points d'exactitude.

![Régions de décision, modèle naïf contre covariance complète, et carte de chaleur de la probabilité a posteriori](figures/naive_bayes_regions.png)

Puis le même estimateur sur 784 pixels bruts : pas d'optimiseur, pas d'époques,
seulement des moyennes et des variances par classe.

![Bayes naïf sur deux paires de FashionMNIST : moyennes des classes, différence des moyennes, confusion](figures/naive_bayes_fashion.png)

### 3 · k-NN : la frontière quand k grandit

À k = 1, la frontière est toute déchiquetée et mémorise chaque point d'entraînement ;
à k = 101, elle a presque entièrement convergé vers la vraie frontière verticale.

![Régions de décision du k-NN à k = 1, 5, 25, 101, face à la frontière optimale de Bayes](figures/knn_regions.png)

![Erreur d'entraînement et de test du k-NN en fonction de k](figures/knn_accuracy_vs_k.png)

### 4 · Cover-Hart, mesuré plutôt que cité

La bande ombrée est tout ce que le théorème autorise. La courbe du 1-NN y entre et y
reste.

![Erreur mesurée du 1-NN en fonction de la taille du jeu d'entraînement, face au plafond de Cover-Hart](figures/cover_hart.png)

### 5 · PCA (analyse en composantes principales) : la puissance itérée, et ce qu'elle trouve

![La puissance itérée converge vers PC1, l'ellipse de variance et la vitesse de convergence](figures/pca_power_iteration.png)

![Diagramme des éboulis et variance cumulée pour FashionMNIST](figures/pca_scree.png)

![Les 15 premiers vecteurs propres dessinés comme des images 28x28](figures/pca_eigenimages.png)

![FashionMNIST projeté sur ses deux premières composantes principales](figures/pca_projection.png)

![Les six mêmes images de test reconstruites à partir de k composantes](figures/pca_reconstruction.png)

![Erreur de reconstruction en fonction du nombre de composantes gardées](figures/pca_recon_error.png)

### 6 · k-means : Lloyd contre une moyenne glissante

Mêmes départs, même étape d'affectation, deux façons de déplacer les centres. Le
panneau (c) donne la part des 300 départs que chaque règle laisse dans une moins bonne
solution.

![Lloyd et la règle de la moyenne glissante : un départ, l'erreur par passe, les départs bloqués selon l'écart, FashionMNIST](figures/kmeans_lloyd_vs_ema.png)

---

## Partie 1 : la règle de Bayes, et le nombre sur lequel tout le monde se trompe

La règle de Bayes est une définition réarrangée :

```
P(H | E) = P(E | H) · P(H) / P(E)
```

*Probabilité a posteriori = vraisemblance × probabilité a priori / évidence.* On ne
suppose rien : c'est juste le sens d'une probabilité conditionnelle. Ce qui est
intéressant, c'est ce que cette règle fait à ton intuition.

### L'exemple chiffré

Des nombres inventés, choisis pour que le calcul reste simple :

| quantité | symbole | valeur |
|---|---|---|
| prévalence | `P(D)` | 0.004 (4 sur 1 000) |
| sensibilité | `P(+ \| D)` | 0.96 |
| spécificité | `P(− \| ¬D)` | 0.92 |
| taux de faux positifs | `P(+ \| ¬D)` | 0.08 |

Ton test est positif. À quel point faut-il t'inquiéter ?

```
P(+)     = 0.004 · 0.96  +  0.996 · 0.08  =  0.00384 + 0.07968 = 0.08352
P(D | +) = 0.00384 / 0.08352 = 0.045977  ≈  4.6%
```

**4.6%.** Après un test qui a raison 96% du temps sur les malades, tu as encore 95.4%
de chances de ne rien avoir. La raison est arithmétique, ce n'est pas un paradoxe : sur
1 000 personnes, il y a 4 malades (dont 3.84 ont un test positif) et 996 personnes
saines (dont 79.68 ont un test positif). Les faux positifs sont vingt fois plus
nombreux que les vrais, parce qu'ils viennent d'un groupe de personnes saines 249 fois
plus grand.

### La même chose en cotes, où il suffit d'une multiplication

La **cote** d'un événement est sa probabilité divisée par celle de son contraire.
Divise la règle de Bayes du cas positif par celle du cas négatif, et le terme
d'évidence `P(+)` s'annule :

```
posterior odds  =  prior odds  ×  LR+ ,      LR+ = sensitivity / (1 − specificity)
```

LR+ est le **rapport de vraisemblance** d'un test positif. Ici,
`LR+ = 0.96 / 0.08 = 12` exactement. La cote a priori est `0.004 / 0.996 = 1 : 249`.
La cote a posteriori est donc `12 : 249`, soit `p = 12/261 = 0.045977` : la même
réponse, sans terme d'évidence à calculer. Chaque nouveau test positif indépendant
multiplie simplement encore par 12 :

| tests positifs | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| P(maladie) | 0.400% | **4.598%** | 36.641% | 87.405% | 98.813% |

C'est le panneau (a) de la figure des probabilités a posteriori. Le panneau (b) est le
même tableau en log-odds (le logarithme de la cote), où la mise à jour est une droite
de pente `log₁₀ 12 = 1.079`.

**La réserve honnête.** Multiplier quatre fois par 12 suppose que les quatre résultats
sont *conditionnellement indépendants, une fois ton vrai état connu*. De vrais tests
répétés ne le sont pas : si c'est la chimie de ton corps qui produit le faux positif,
elle le produira encore. Le test **1** est le nombre fiable de ce tableau ; prends le
reste comme une illustration du mécanisme, pas de la pratique clinique.

## Partie 2 : Bayes naïf gaussien

Sers-toi maintenant de la même règle comme classifieur. Choisis la classe qui a le plus
grand `P(class) · P(x | class)`. Tout dépend de la façon dont tu modélises
`P(x | class)`, et le choix le moins cher possible est :

> **l'hypothèse naïve** : une fois la classe connue, les caractéristiques
> (features) sont indépendantes.

Alors `P(x | c) = Π_d P(x_d | c)`, et si chaque facteur est une gaussienne 1-D, tout le
modèle tient en une moyenne et une variance par caractéristique et par classe.
L'ajuster demande une seule passe de `.mean()` et `.var()` : pas de fonction de perte,
pas de gradient, pas d'époque. L'implémentation est dans
`python/src/origins/bayes.py`, et en logarithmes elle s'écrit :

```python
z = ((X - self.theta_[i]) ** 2 / self.var_[i]).sum(axis=1)
norm = np.log(2.0 * np.pi * self.var_[i]).sum()
out[:, i] = self.log_prior_[i] - 0.5 * (norm + z)
```

Ce `.sum(axis=1)` **est** l'hypothèse naïve. Un produit de densités est devenu une somme
de log-densités, et rien ne relie les caractéristiques entre elles.

### Ce qu'elle coûte, en 2D

`scripts/naive_bayes.py` construit deux classes gaussiennes *corrélées* exprès
(`corr = +0.85` et `+0.62` dans l'échantillon), puis ajuste le modèle naïf et le même
modèle avec une covariance complète par classe :

| modèle | paramètres (2 caractéristiques, 2 classes) | exactitude de test (2 000 points) |
|---|---|---|
| Bayes naïf, diagonal | 8 | **0.8320** |
| covariance complète | 10 | **0.8930** |

Six points d'exactitude pour deux nombres de plus, une covariance par classe (une
matrice de covariance 2×2 est symétrique : elle contient trois nombres libres, pas
quatre). Le modèle naïf n'est pas cassé, il est *mal spécifié*, et le panneau du milieu de la figure montre exactement comment : la
frontière alignée sur les axes ne peut pas suivre l'inclinaison des nuages.

### Ce qu'elle rapporte, en 784D

La covariance complète coûte `D(D+1)/2` paramètres par classe. Avec `D = 784`, cela
fait **307 720 par classe**, estimés à partir d'environ 3 000 images chacune. Cela ne
marche qu'avec du shrinkage (rétrécissement) : ajouter un petit multiple de l'identité
avant d'inverser. Bayes naïf coûte `2D = 1,568` par classe et n'a pas besoin de cette
précaution. Sur FashionMNIST (chargé depuis le cache local de Hugging Face, 6 012
images d'entraînement / 2 000 de test par paire, `var_smoothing = 1e-2`) :

| paire | exactitude de test | confusion `[[TN FP],[FN TP]]` |
|---|---|---|
| Trouser contre Sneaker | **1.0000** | `[[1000, 0], [0, 1000]]` |
| Pullover contre Coat | **0.7225** | `[[624, 376], [179, 821]]` |

Même modèle, mêmes 3 136 paramètres, même quantité d'entraînement. Les pantalons
(Trouser) et les baskets (Sneaker) occupent des pixels différents : les moyennes par
pixel suffisent donc. Les pulls (Pullover) et les manteaux (Coat) occupent les *mêmes*
pixels et diffèrent par la texture et la place des contours. C'est exactement
l'information qui se trouve dans les *corrélations* de pixel à pixel, et exactement ce
que Bayes naïf jette. Regarde les panneaux de la différence des moyennes : celle de la
paire facile saute aux yeux, celle de la paire difficile est un contour à peine visible.

Avec le même lissage (`1e-2`), le `GaussianBayes` à covariance complète du même fichier
obtient **0.8590** sur Pullover contre Coat, face aux 0.7225 de Bayes naïf. Les
corrélations que Bayes naïf jette valent 13.7 points, et avec le shrinkage l'ajustement
prend quelques secondes sur un ordinateur portable. `scripts/naive_bayes.py` écrit les
deux nombres dans `python/naive_bayes_results.json`.

## Partie 3 : les k plus proches voisins, et une garantie

Le k-NN n'ajuste rien. Il stocke le jeu d'entraînement et, à chaque requête, prend
l'étiquette majoritaire des k points les plus proches. Dans `origins/knn.py`, les
distances sont un seul produit matriciel, grâce à `||a−b||² = ||a||² − 2a·b + ||b||²` ;
le reste est un `argpartition`.

### Des données dont on connaît la réponse

Deux gaussiennes sphériques, a priori égaux, moyennes `(−1, 0)` et `(+1, 0)`,
covariance `I`. Comme les covariances sont égales, la frontière optimale est la droite
verticale `x₀ = 0`, et son taux d'erreur existe en forme close :

```
R* = Φ(−sep / 2σ) = Φ(−1) = 0.158655
```

Rien ne peut faire mieux que 15.87% sur ces données. Ce n'est pas un benchmark, c'est un
plancher inscrit dans la distribution : les deux classes se recouvrent réellement.

La probabilité a posteriori est une logistique (tous les termes quadratiques s'annulent
quand les covariances sont égales) : `η(x) = P(y=1 | x) = σ(2x₀)`. Une estimation de
Monte-Carlo de `E[min(η, 1−η)]` sur 2 millions de points donne
0.158622, en accord avec la forme close à 3.3e-05 près. C'est la vérification de
`scripts/knn_lab.py` sur laquelle repose tout ce qui suit.

### L'erreur en fonction de k

1 000 points d'entraînement, 20 000 points de test :

| k | 1 | 3 | 5 | 9 | 15 | 25 | 65 | 101 | **151** | 201 | 301 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| erreur d'entraînement | 0.0000 | 0.1170 | 0.1280 | 0.1420 | 0.1520 | 0.1510 | 0.1590 | 0.1540 | 0.1570 | 0.1620 | 0.1540 |
| erreur de test | 0.2274 | 0.1900 | 0.1821 | 0.1760 | 0.1662 | 0.1615 | 0.1599 | 0.1596 | **0.1593** | 0.1605 | 0.1598 |

Lis deux fois la première colonne. **L'erreur d'entraînement à k = 1 vaut exactement
zéro**, puisque chaque point est son propre plus proche voisin, alors que l'erreur de
test est la pire de la ligne. C'est l'exemple le plus pur de surapprentissage de ce
cours : un modèle à l'exactitude d'entraînement parfaite et à la variance maximale.
Augmenter k fait la moyenne de plus d'étiquettes, la variance baisse, et à k = 151
l'erreur de test vaut **1.004 × R\*** : à une erreur d'arrondi du mieux que puisse faire
un classifieur.

### Cover et Hart (1967)

Voici la surprise. Prends la version la plus bête, k = 1, sans aucune moyenne, et laisse
grandir le jeu d'entraînement. Son erreur ne va *pas* vers R\*, mais elle ne peut pas
non plus s'envoler :

```
R*  ≤  lim R_1NN  ≤  R* (2 − M/(M−1) · R*)     ( = 2R*(1 − R*) for two classes )
```

L'intuition : quand n grandit, le plus proche voisin d'un point de requête converge vers
ce point lui-même, donc son étiquette est un tirage indépendant selon `η(x)`. La requête
et son voisin sont alors en désaccord avec la probabilité `2η(1−η)`, et la moyenne de
cette valeur sur les données donne la limite. Pour notre distribution :

| quantité | valeur | × R\* |
|---|---|---|
| erreur de Bayes R\* | 0.158655 | 1.000 |
| erreur asymptotique du 1-NN `E[2η(1−η)]` | 0.224758 | 1.417 |
| plafond de Cover-Hart `2R*(1−R*)` | 0.266968 | 1.683 |

Et la mesure (20 000 points de test fixes, moyenne sur 3 tirages d'entraînement) :

| n | 50 | 100 | 200 | 500 | 1,000 | 2,000 | 5,000 | 10,000 | 20,000 | 50,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| erreur du 1-NN | 0.2052 | 0.2188 | 0.2247 | 0.2333 | 0.2231 | 0.2216 | 0.2225 | 0.2226 | 0.2218 | **0.2245** |
| erreur à k≈√n | 0.1723 | 0.1791 | 0.1643 | 0.1652 | 0.1617 | 0.1613 | 0.1606 | 0.1589 | 0.1591 | **0.1591** |

La ligne du 1-NN se stabilise à ≈ 0.222–0.225, pour une limite prédite de 0.224758, et
ne dépasse pas une seule fois le plafond de 0.266968. Cover et Hart le disent ainsi : la
moitié de l'information de classification d'un échantillon infini se trouve dans le plus
proche voisin. Lis-le comme un énoncé sur l'erreur : **l'erreur du 1-NN vaut au plus
environ deux fois l'erreur de Bayes.**

La seconde ligne est l'autre moitié de l'histoire : laisse k grandir avec n (ici
k ≈ √n) et le k-NN devient *consistant* : 0.1591 à
n = 50 000, soit 1.003 × R\*. La condition est `k → ∞` avec `k/n → 0` : assez de voisins
pour que la moyenne efface le bruit, assez proches pour rester locaux.

Deux remarques honnêtes sur le tableau. Les valeurs à n = 50 et n = 100 sont *sous* la
limite asymptotique. Cela paraît faux, jusqu'à ce qu'on se rappelle que le théorème
parle de la limite : avec très peu de points, les cellules du 1-NN sont énormes et
agissent comme un lissage grossier, ce qui se trouve aider sur une distribution aussi
simple. Et la ligne est bruitée : 0.2333 à n = 500 est une moyenne sur 3 tirages, pas un
nombre qui a convergé.

## Partie 4 : la PCA par la méthode de la puissance itérée

Centre les données, forme la covariance `C = XᵀX/(n−1)`, et prends ses
vecteurs propres. Le premier vecteur propre est la direction de plus grande variance ;
sa valeur propre *est* cette variance.

### Pourquoi multiplier encore et encore marche

Écris un vecteur de départ quelconque dans la base des vecteurs propres :
`v = Σ cᵢ uᵢ`. Alors `Cᵏv = Σ cᵢ λᵢᵏ uᵢ`. Chaque composante est amplifiée, mais celle
du plus grand `λ` l'est le plus vite. Une fois le vecteur renormalisé, tout sauf `u₁` a
donc rétréci d'un facteur `(λᵢ/λ₁)ᵏ`. C'est tout l'algorithme, et cela donne aussi la
vitesse de convergence : **le rapport `λ₂/λ₁` est le facteur par lequel l'erreur du
vecteur (la tangente de son angle avec `u₁`) rétrécit à chaque itération.** L'erreur de
la valeur propre rétrécit plus vite, d'un facteur `(λ₂/λ₁)²`.

Sur le nuage de démonstration en 2-D (400 points, construits par un étirement de
`(3.0, 0.8)` et une rotation de 30°) :

- covariance `[[5.9978, 3.2276], [3.2276, 2.4977]]`
- `λ₁ = 7.9192411088` par la puissance itérée, `7.9192411088` par `eigh` : différence
  relative **0.0e+00**, angle entre les vecteurs propres **0.0e+00°**
- **13 itérations** jusqu'à `tol = 1e-12`, avec `λ₂/λ₁ = 0.0728` ; le panneau (c) de la
  figure de la puissance itérée montre l'erreur mesurée qui suit exactement `0.0728ᵏ`
  jusqu'à atteindre le bruit des flottants
- direction de PC1 retrouvée : **30.77°**, contre les 30° avec lesquels les données ont
  été construites

### La déflation, et la vérification en 784 dimensions

Pour la composante suivante, soustrais celle que tu as trouvée : `C ← C − λ₁u₁u₁ᵀ`.
Toutes les autres paires propres restent intactes, car elles sont orthogonales à `u₁` ; celle-ci tombe à zéro.
Recommence.

On fait cela pour 40 composantes sur la covariance de FashionMNIST (10 000 images,
784×784), et on compare chaque paire à `numpy.linalg.eigh` :

| vérification | résultat |
|---|---|
| itérations par composante | min 22, médiane 431, max 3,390 |
| erreur relative de la valeur propre face à `eigh` | max **4.98e-15**, moyenne 9.81e-16 |
| angle du vecteur propre face à `eigh` | max **2.7e-06°**, moyenne 8.2e-07° |

Quatorze chiffres significatifs pour les valeurs propres, avec un algorithme qui est une
boucle `for` autour d'un produit matrice-vecteur. Les directions sont bonnes à environ
huit chiffres (2.7e-06°, c'est 4.7e-08 radian). Cet écart est attendu : la valeur propre
est un quotient de Rayleigh, dont l'erreur est à peu près le carré de celle du vecteur,
(4.7e-08)² ≈ 2e-15. Le plus intéressant est le nombre d'itérations : les composantes aux
valeurs propres bien séparées convergent en quelques dizaines d'itérations, celles qui
sont presque à égalité en demandent des milliers. C'est encore `(λ₂/λ₁)ᵏ`. Pour une
décomposition complète, `eigh` appelle LAPACK, qui réduit d'abord la matrice à une forme
tridiagonale. Pour les k premières composantes d'une grande matrice, l'outil habituel
est la SVD aléatoire : la puissance itérée sur un bloc de vecteurs à la
fois (Halko, Martinsson et Tropp) ; `PCA(svd_solver="randomized")` de scikit-learn
l'utilise.

### Ce que sont les composantes

| variance visée | composantes nécessaires (sur 784) |
|---|---|
| 50% | **3** |
| 90% | **83** |
| 95% | **183** |
| 99% | **447** |

PC1 porte à elle seule **28.68%** de la variance totale des pixels, PC2 en porte encore
17.82%. Dessinées comme des images (la grille des images propres), elles sont
reconnaissables : PC1 est « combien il y a de choses claires dans la zone du haut du
corps », PC2 sépare les choses hautes et étroites des choses larges et courtes. Personne
n'a parlé de vêtements à l'algorithme : ce sont simplement les directions dans
lesquelles les pixels varient.

Projette sur les deux premières et les classes se séparent à l'œil nu (le nuage de
points de la projection), **sans avoir utilisé une seule étiquette pour trouver les
axes**. Pantalons, sacs et chaussures tombent dans des régions distinctes ; les quatre
vêtements du haut du corps s'empilent les uns sur les autres. C'est ce même fait qui
rendait Pullover contre Coat difficile pour Bayes naïf.

### Reconstruction : tu perds exactement la variance que tu as jetée

Projette sur k dimensions, puis reviens. MSE (erreur quadratique moyenne) par pixel, sur
les images de test mises de côté :

| k | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 400 | 784 |
|---|---|---|---|---|---|---|---|---|---|---|
| MSE de test | 0.0614 | 0.0461 | 0.0333 | 0.0244 | 0.0187 | 0.0121 | 0.0078 | 0.0042 | 0.0014 | 6.7e-31 |

La ligne en tirets de la figure de l'erreur en fonction de k est la somme des valeurs
propres *abandonnées*, divisée par 784. Elle tombe exactement sur la courbe
*d'entraînement*, parce que cette identité est ce que la PCA optimise. Sur les images
mises de côté, elle est proche, pas exacte : la courbe de test passe un peu en dessous
pour les petits k et un peu au-dessus pour les grands (0.00142 en test contre 0.00119 en
entraînement à k = 400 ; les deux sont dans `python/pca_results.json`). À k = 50 (6.4%
des dimensions), on reconnaît déjà sans hésiter les images de la grille de
reconstruction ; à k = 100, la texture fine commence à revenir.

## Partie 5 : k-means, Lloyd contre une moyenne glissante

k-means (les k-moyennes) place k centres et cherche ceux qui rendent aussi petite que
possible la distance au carré moyenne de chaque point à son centre le plus proche :

```
error(C) = (1/n) Σᵢ ‖xᵢ − c_a(i)‖²,      a(i) = the centre nearest xᵢ
```

### La règle de Lloyd, et où elle se bloque

La règle de Lloyd (une note interne des Bell Labs de 1957, publiée en 1982) répète deux
étapes :

1. **affecter** : envoyer chaque point à son centre le plus proche ;
2. **déplacer** : mettre chaque centre à la moyenne de ses points.

La première étape est la requête au plus proche voisin de la partie 3, avec les k
centres comme points stockés et leurs numéros comme étiquettes. `origins/kmeans.py` la
calcule avec le même produit matriciel `‖a‖² − 2a·b + ‖b‖²`, et un test vérifie qu'elle
donne la même chose que `KNN(k=1)`. La seconde étape s'appuie sur un fait : la moyenne
est le point dont la distance au carré à un ensemble est la plus petite. Aucune des deux
étapes ne peut augmenter l'erreur : elle baisse donc jusqu'à ce que plus rien ne bouge.

L'endroit où elle s'arrête dépend du départ. Prends les deux gaussiennes de la partie 3,
écarte leurs moyennes de 5 (σ = 1) et demande k = 4. La meilleure réponse met deux
centres sur chaque nuage. Pars avec trois centres sur un nuage et Lloyd les y laisse :
chaque point de l'autre nuage est plus proche de son unique centre que de n'importe
lequel des trois, donc aucun point ne change de camp. Le panneau (a) de la figure de
k-means montre un tel départ.

### La règle de la moyenne glissante

e-means (Bessa et al., 2026) travaille sur des mini-lots. Il garde deux nombres glissants
par centre j, un décompte `N_j` et une somme `S_j`, et ne stocke jamais le centre
lui-même :

```
for each batch of B points:
    assign each batch point to its nearest centre      # Lloyd's first step
    n_j, s_j = count and sum of the batch points at centre j
    N_j ← (1 − α) N_j + α n_j
    S_j ← (1 − α) S_j + α s_j
    c_j = S_j / N_j
```

`c_j` est donc une moyenne de points récents, où les plus récents pèsent le plus :
chaque nouveau lot réduit le poids d'un ancien lot d'un facteur `1 − α`. Les règles par
mini-lots plus anciennes (MacQueen 1967 ; Sculley 2010) gardent la moyenne de tous les
points qu'un centre a reçus, mauvaises affectations du début comprises ; celle-ci les
oublie au rythme α. Avec `B = n` et `α = 1`, une mise à jour est une passe de Lloyd, et
les tests vérifient que les deux s'accordent à 12 chiffres.

Deux autres éléments de la recette sont dans `moving_average_kmeans` :

- **un pas qui décroît en cosinus** : α descend de α₀ à la première mise à jour jusqu'à
  α₀/10 à la dernière, le long d'une moitié de cosinus (l'éq. 5 du papier).
- **une passe exacte finale** : affecter chaque point aux centres finaux et déplacer
  chaque centre à la moyenne de ses points. C'est une étape de Lloyd, donc elle ne peut
  pas augmenter l'erreur ; le code le vérifie par une assertion à chaque exécution. Le
  papier, lui, réutilise les étiquettes de la dernière passe, ce qui économise la passe.

### Ce qui s'est passé

Les deux règles partent des mêmes centres, sur les deux gaussiennes de la partie 3 avec
des moyennes écartées de 3 à 6, et sur FashionMNIST. Après une passe, la moyenne
glissante est devant à tous les écarts et sur FashionMNIST. À l'écart 5, elle finit
bloquée sur 32.7% des départs, là où Lloyd finit bloqué sur 55.3%. À l'écart 6, les deux
finissent bloqués à peu près aussi souvent, 58.7% et 59.0% ; avec des lots de 32 au lieu
de 256, la part de la moyenne glissante tombe à 11.3%. Sur FashionMNIST, elle finit plus
bas que les 25 passes de Lloyd, d'environ un demi pour cent, mais il lui faut une médiane
de 6 passes pour atteindre l'erreur de Lloyd à 25 passes, là où le papier rapporte 1.4 à
2.6. Le papier rapporte des gains bien plus grands à une échelle bien plus grande ; des
exécutions aussi petites ne les confirment ni ne les réfutent. La prédiction écrite avant
les exécutions, tous les chiffres et les affirmations du papier lui-même sont dans les
[notes de labo](#notes-de-labo).

Pourquoi l'écart compte, selon notre lecture : la moyenne glissante ne sort du piège que
grâce au bruit. Un lot qui contient plus de points d'un côté que la moyenne pousse un
peu un centre hors de sa place. À l'écart 5, les queues des deux nuages se touchent : un
centre poussé peut donc commencer à ramasser des points de l'autre nuage, et traverser.
À l'écart 6, il y a moins de points entre les nuages, et le bruit d'un lot de 256 points
est trop faible pour faire traverser un centre. Lloyd n'a aucun bruit : il ne sort que
quand le piège est peu profond.

## Pratique

Tout se trouve dans `python/`, un projet `uv` fixé à Python 3.12.

```bash
cd modules/00b-bayes-knn-pca/python
```

L'exemple du dépistage et sa figure à trois panneaux (instantané) :

```bash
uv run scripts/bayes_screening.py
```

Bayes naïf en 2D et sur FashionMNIST (~30 s ; lit le cache local de `datasets`, et se
rabat sur des données synthétiques s'il n'est pas là) :

```bash
uv run scripts/naive_bayes.py
```

Le k-NN, le balayage de l'exactitude en fonction de k et la mesure de Cover-Hart (~70 s ;
ce sont les exécutions à n = 50 000 qui coûtent) :

```bash
uv run scripts/knn_lab.py
```

La PCA de bout en bout : puissance itérée, vérification croisée avec `eigh`, éboulis,
projection, reconstruction (~45 s) :

```bash
uv run scripts/pca_lab.py
```

k-means, Lloyd contre la règle de la moyenne glissante, en 2-D et sur FashionMNIST
(environ 75 s ; 1 200 départs en 2-D et 50 sur FashionMNIST, chacun lancé des deux
façons, puis 600 exécutions de la moyenne glissante à l'écart 6 avec des lots plus
petits) :

```bash
uv run scripts/kmeans_lab.py
```

La suite de vérifications croisées : notre numpy face à scikit-learn, à
`numpy.linalg.eigh` et aux probabilités en forme close, plus les solutions des quatre
exercices :

```bash
uv run pytest
```

Le code qui vaut une lecture de haut en bas :

- `python/src/origins/bayes.py` — mise à jour des cotes, `GaussianNaiveBayes`, `GaussianBayes`
- `python/src/origins/knn.py` — `KNN`, et les quantités de Cover-Hart
- `python/src/origins/pca.py` — `power_iteration`, `top_eigenpairs`, `PCA`
- `python/src/origins/kmeans.py` — `assign`, `lloyd`, `moving_average_kmeans`
- `python/src/origins/data.py` — les générateurs à graine fixe et le chargeur de FashionMNIST

Quatre fichiers JSON, `python/knn_results.json`, `python/pca_results.json`,
`python/kmeans_results.json` et `python/naive_bayes_results.json`, contiennent les nombres mesurés ; l'explorable intègre
directement les données des éboulis du deuxième.

## Exercices

Les squelettes sont dans `exercises/` (cherche `# TODO(you):`), les réponses complètes
dans `solutions/`. Lance-les depuis `python/`, par exemple
`uv run ../exercises/ex1_naive_bayes.py`.

1. **`ex1_naive_bayes.py`** — `fit` est déjà écrit ; écris `joint_log_likelihood`. La
   vérification compare tes log-vraisemblances à celles de l'implémentation du module,
   élément par élément, et à un nombre que tu peux vérifier à la main (le score de la
   classe 0 à sa propre moyenne, `−3.026002`).
2. **`ex2_knn_weighted.py`** — implémente le décompte des votes, uniforme et pondéré par
   `1/distance`. Puis explique le tableau affiché : la pondération par la distance est
   *moins bonne* ici pour tout k > 1 (0.1611 contre 0.1596 à k = 101), et identique à
   k = 1. Pourquoi ?
3. **`ex3_power_iteration.py`** — écris la puissance itérée et la déflation, puis laisse
   la vérification les comparer à `numpy.linalg.eigh` sur une matrice 6×6, sur une
   covariance 784×784 construite à partir de données aléatoires à graine fixe, et sur
   `diag(−5, 1, 0.5)`. Si tu oublies l'étape d'alignement du signe, la dernière
   vérification ne converge jamais : elle va jusqu'à la limite de 20 000 itérations et
   échoue.
4. **`ex4_moving_average.py`** — écris le pas en cosinus et les deux lignes qui mettent à
   jour le décompte et la somme glissants. La vérification compare tes centres à ceux du
   module, puis lance quatre réglages sur 100 départs à l'écart 5 : lots de 256 avec la
   décroissance, lots de 256 avec un pas constant, lots de 64, lots de 2 048, tous avec
   α₀ = 0.8. Avant de lancer, devine la part de départs bloqués de chaque ligne ; celle
   de Lloyd est 55%. La solution affiche le tableau et explique pourquoi il donne cela.

## Bilan : tu sais maintenant…

- [ ] calculer une probabilité a posteriori à partir d'un a priori et d'un rapport de
      vraisemblance, sans écrire le terme d'évidence ;
- [ ] expliquer pourquoi un test de sensibilité 96% donne une probabilité a posteriori de
      4.6% à une prévalence de 0.4% ;
- [ ] énoncer l'hypothèse naïve, montrer la ligne de code qui est cette hypothèse, et donner un
      cas où elle te coûte et un cas où elle te sauve ;
- [ ] implémenter le k-NN en numpy et expliquer pourquoi l'erreur d'entraînement à k = 1
      est nulle ;
- [ ] énoncer la borne de Cover-Hart et décrire une expérience qui la mesure ;
- [ ] dérouler la puissance itérée à la main sur une matrice 2×2, et dire ce que
      `λ₂/λ₁` contrôle ;
- [ ] expliquer la déflation, pourquoi 40 déflations empilées s'accordent encore avec
      LAPACK à 1e-15 près sur les valeurs propres, et pourquoi les directions
      s'accordent sur moins de chiffres ;
- [ ] lire un diagramme des éboulis et en prédire l'erreur de reconstruction ;
- [ ] écrire les deux étapes de Lloyd et dire pourquoi aucune ne peut augmenter
      l'erreur ;
- [ ] écrire la mise à jour en moyenne glissante d'un centre, et dire ce qu'elle devient
      avec `B = n`, `α = 1` ;
- [ ] dire pourquoi la moyenne glissante finit bloquée moins souvent que Lloyd à l'écart 5
      mais aussi souvent à l'écart 6 avec des lots de 256, et ce qu'un lot plus petit y
      change.

## Où cela revient plus tard

**Bayes** est la forme de toutes les pertes probabilistes que tu rencontreras : minimiser
l'entropie croisée dans le [module 02](../02-neural-networks/README.md), c'est maximiser
une log-vraisemblance, et la somme `log_prior + log_likelihood` que tu as écrite ici est
le même objet qu'un modèle de langage calcule sur un vocabulaire dans le
[module 05](../05-transformers-library/README.md). Le `log-sum-exp` utilisé dans
`predict_log_proba` est littéralement le dénominateur du softmax du
[module 04](../04-attention-transformer/README.md).

**Les plus proches voisins**, c'est la récupération. L'attention du
[module 04](../04-attention-transformer/README.md) est un k-NN *souple* : une requête
note chaque clé par similarité et prend une moyenne pondérée des valeurs. C'est le même
calcul, avec un softmax au lieu d'une majorité parmi les k premiers. L'astuce
`||a−b||² = ||a||² − 2a·b + ||b||²` que tu as utilisée pour la matrice des distances est
le même produit matriciel `QKᵀ`, et la classification zero-shot (sans exemple) de CLIP
dans le [module 08](../08-vision/README.md) est un 1-NN dans l'espace des embeddings,
face à un prototype par classe (l'embedding du texte de chaque nom de classe).

**Les vecteurs propres** sont l'idée de rang faible que le
[module 06](../06-fine-tuning/README.md) transforme en argent : LoRA gèle une matrice de
poids et apprend une mise à jour de rang r, en pariant que le changement utile tient dans
quelques directions. C'est le même pari que garder ici 83 composantes sur 784. La
projection en 2-D ci-dessus est ce que fait chaque visualisation d'embeddings que tu
verras dans le [module 08](../08-vision/README.md), et le diagramme des éboulis est ce qui
te servirait à choisir r.

**k-means** revient à trois endroits. Son décompte et sa somme glissants sont la même
moyenne glissante que le momentum (inertie) et les estimations de moments d'Adam dans le
[module 14](../14-how-training-finds-a-solution/README.md), dont la section 2 fait aussi
décroître le pas selon un cosinus et dont la section 3 oppose petits et grands lots ; le
`ema_update` du [module 16](../16-self-supervised-and-jepa/README.md) maintient son
encodeur cible comme une moyenne glissante de l'encodeur en ligne ; et la recherche
vectorielle du [module 21](../21-retrieval-and-memory/README.md) parcourt tous les
vecteurs, là où les grandes bases les découpent d'abord en cellules k-means et n'en
parcourent que quelques-unes (les index IVF de Faiss).

## Suite

Continue avec le **[module 00c — Noyaux, mémoire et le pont vers le ML moderne](../00c-kernels-hopfield/README.md)**,
qui mène l'idée de marge vers les noyaux et l'idée de récupération vers les réseaux de
Hopfield. Si tu veux revenir à la ligne principale, le
[module 04](../04-attention-transformer/README.md) la reprend.

## Sources

- **Cover, T. M. & Hart, P. E. (1967), *Nearest Neighbor Pattern Classification***,
  IEEE Transactions on Information Theory 13(1), 21–27 : le théorème mesuré dans la
  partie 3 : <https://ieeexplore.ieee.org/document/1053964>
- **Pearson, K. (1901), *On Lines and Planes of Closest Fit to Systems of Points
  in Space***, Philosophical Magazine 2(11), 559–572 : la première apparition de la PCA,
  posée comme un problème de moindres carrés plutôt que de valeurs propres.
- **Hotelling, H. (1933), *Analysis of a Complex of Statistical Variables into
  Principal Components***, Journal of Educational Psychology 24 : l'origine du nom et de
  la formulation par les vecteurs propres de la covariance.
- **von Mises, R. & Pollaczek-Geiringer, H. (1929), *Praktische Verfahren der
  Gleichungsauflösung*** : la méthode de la puissance.
- **Halko, N., Martinsson, P.-G. & Tropp, J. A. (2011), *Finding Structure with
  Randomness: Probabilistic Algorithms for Constructing Approximate Matrix
  Decompositions***, SIAM Review 53(2), arXiv:0909.4061 : la SVD aléatoire, la puissance
  itérée sur un bloc : <https://arxiv.org/abs/0909.4061>
- **Lloyd, S. P. (1982), *Least Squares Quantization in PCM***, IEEE
  Transactions on Information Theory 28(2), 129–137 : la règle de k-means de la
  partie 5, d'abord une note interne des Bell Labs de 1957.
- **MacQueen, J. (1967), *Some Methods for Classification and Analysis of
  Multivariate Observations***, Proc. 5th Berkeley Symposium 1, 281–297, et
  **Sculley, D. (2010), *Web-Scale K-Means Clustering***, WWW 2010 : les mises à jour par
  moyenne cumulée que la moyenne glissante remplace.
- **van den Oord, A., Vinyals, O. & Kavukcuoglu, K. (2017), *Neural Discrete
  Representation Learning***, arXiv:1711.00937 : la mise à jour du dictionnaire
  (codebook) du VQ-VAE, que e-means emprunte : <https://arxiv.org/abs/1711.00937>
- **Bessa, S., Mazaré, P.-E., Szilvasy, G., Touvron, H., Picard, D., Douze, M.
  & Jégou, H. (2026), *e-means: outperforming k-means (in one-tenth the
  epochs)***, arXiv:2611.09501v1, 2026-11-06, une prépublication (FAIR chez Meta, avec
  l'ENPC) : la règle et les chiffres cités dans la partie 5 et les notes de labo :
  <https://arxiv.org/abs/2611.09501>. Page du projet, avec un bac à sable dans le
  navigateur sur des données 2-D : <https://e-means.github.io/>,
  <https://e-means.github.io/playground.html>. Code :
  [`faiss/contrib/e_means` sur GitHub](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).
- **Anil Ananthaswamy, *Why Machines Learn: The Elegant Math Behind Modern AI*
  (Dutton, 2024)** : lecture conseillée en parallèle de ce parcours. Ses chapitres sur le
  raisonnement bayésien, sur les plus proches voisins et le fléau de la dimension, et sur
  les vecteurs propres et la PCA couvrent le terrain des parties 1–4 sous forme de récit,
  avec les figures historiques derrière chaque résultat.
- **FashionMNIST** : Xiao, Rasul & Vollgraf (2017),
  <https://huggingface.co/datasets/zalando-datasets/fashion_mnist>. Chargé ici depuis le
  cache local de Hugging Face, partagé avec les modules 02 et 09.
- Implémentations de référence, utilisées seulement comme vérifications croisées dans
  `python/tests/` : `GaussianNB`, `KNeighborsClassifier`, `PCA` et
  `QuadraticDiscriminantAnalysis` de scikit-learn.

## Notes de labo

### Ce que le papier ajoute

Ce que le papier ajoute et que ce module laisse de côté :

| dans le papier | ici |
|---|---|
| deux lois de puissance, ajustées sur un seul jeu de données (DEEP), fixent le lot B et le pas α₀ à partir de n, de k et du nombre de passes | B fixé à la main à 256 (le code des auteurs choisirait 128 pour les exécutions 2-D et 1 024 pour FashionMNIST) ; α₀ est le nombre que la loi du pas donne pour B = 256 et 10 passes, recopié comme une constante (0.80 pour k = 4, 0.31 pour k = 32) |
| la réanimation des clusters morts : un centre dont le décompte tombe sous un dixième de la moyenne est reconstruit en coupant en deux un grand cluster | désactivée. Le code Faiss des auteurs la désactive lui-même pour d ≤ 2, où ils ont trouvé qu'elle nuit, et leur bac à sable dans le navigateur tourne sans elle ; à d = 50, sur FashionMNIST, leur code la laisserait active |
| une deuxième moyenne glissante, plus lente, pour une erreur de test plus basse ; des kernels GPU | pas construits |

### L'exécution, et ce que nous attendions

Pour chaque départ, les deux règles tirent les mêmes k centres parmi les données. Lloyd
fait 25 passes ; la moyenne glissante fait 10 passes plus sa passe exacte, 11 en tout.

- **2-D** : 10 000 points de `two_gaussians`, avec un écart entre les moyennes de 3, 4, 5
  et 6 ; k = 4 ; 300 départs par écart.
- **FashionMNIST** : 10 000 images d'entraînement projetées sur leurs 50 premières
  composantes principales (partie 4) ; k = 32 ; 50 départs ; 5 000 images de test
  évaluées avec les mêmes centres.

Une exécution compte comme **bloquée** quand son erreur finale dépasse de plus de 2% la
meilleure erreur finale atteinte par une exécution sur ces données. Nous avons fixé ce
seuil après avoir regardé la dispersion : aux écarts 5 et 6, les erreurs finales forment
deux groupes, à moins de 1.3% au-dessus de la meilleure et à plus de 5.2%. Un seuil à 1%
ou à 5% n'y déplace aucune part de plus de 3 points. Aux écarts 3 et 4, les erreurs de
Lloyd s'étalent sans une telle coupure, donc sa part dépend du seuil (écart 4 : 28.3% à
1%, 10.3% à 2%, 3.7% à 5%) ; celle de la moyenne glissante reste à 0 pour les trois.

La prédiction, écrite avant la première exécution :

> Sur des données 2-D avec un grand écart, Lloyd finit bloqué sur 40–60% des départs, et
> la moyenne glissante sur environ moitié moins. Après une passe, c'est la moyenne
> glissante qui a l'erreur la plus basse. Sur FashionMNIST, elle atteint l'erreur de Lloyd
> à 25 passes en moins de 5 passes et finit légèrement plus bas.

Ce qui s'est passé (`scripts/kmeans_lab.py`, environ 75 s sur le CPU d'un ordinateur portable) :

| écart | Lloyd bloqué, 25 passes | moyenne glissante bloquée, 10 + 1 | erreur finale médiane, Lloyd / moyenne glissante | médiane après une passe |
|---|---|---|---|---|
| 3 | 2.3% | 0.0% | 1.1615 / 1.1605 | 1.2827 / 1.1682 |
| 4 | 10.3% | 0.0% | 1.2853 / 1.2750 | 1.4009 / 1.2906 |
| 5 | **55.3%** | **32.7%** | 1.4083 / 1.3401 | 1.4668 / 1.4122 |
| 6 | 59.0% | 58.7% | 1.4419 / 1.4411 | 1.4934 / 1.4489 |

| FashionMNIST, 50 départs | Lloyd, 25 passes | moyenne glissante, 10 + 1 |
|---|---|---|
| erreur d'entraînement après une passe (médiane) | 17.553 | **15.758** |
| erreur d'entraînement finale (médiane) | 15.377 | **15.295** |
| erreur de test finale (médiane) | 15.362 | **15.286** |
| départs où la moyenne glissante finit plus bas, entraînement et test | | 84%, 84% |
| passes pour atteindre l'erreur d'entraînement de Lloyd@25 du même départ | 25 | médiane 6, sur 42 des 50 départs (l'un seulement à la passe exacte, comptée comme passe 11) ; 8 n'y arrivent jamais |

Trois des cinq parties ont tenu et deux étaient fausses. La part de Lloyd aux écarts 5 et
6 se trouve dans l'intervalle que nous avions deviné, et après une passe la moyenne
glissante est devant à tous les écarts et sur FashionMNIST. « Environ moitié moins » était
faux dans les deux sens : la moyenne glissante ne finit bloquée sur aucun départ aux
écarts 3 et 4, sur 0.59 fois la part de Lloyd à l'écart 5, et sur la même part à
l'écart 6. Sur FashionMNIST, elle a été plus lente que nous ne l'avions dit, une médiane
de 6 passes au lieu de moins de 5, mais elle finit en effet plus bas, d'environ un demi
pour cent, à l'entraînement comme au test.

Le script teste un élément de la lecture donnée dans
[Ce qui s'est passé](#ce-qui-sest-passé). À l'écart 6, avec les mêmes départs et le même
α₀, la moyenne glissante finit bloquée sur 57.3% des départs avec des lots de 64 et sur
11.3% avec des lots de 32. L'écart 6 n'est donc pas hors de portée ; il demande plus de
bruit que n'en donnent des lots de 256. L'exercice 4 fait varier le lot et le pas à
l'écart 5. Le code des auteurs va dans le même sens : pour d ≤ 16, il utilise par défaut
un lot environ huit fois plus petit, ce qui, ont-ils trouvé, aide le plus en basse
dimension.

### Ce que le papier rapporte, à son échelle

Toutes les mesures ci-dessous sont celles du papier (arXiv 2611.09501v1, section 4 et
annexe D), sur l'erreur de test (données mises de côté), sauf indication
contraire.

| affirmation | données | chiffre |
|---|---|---|
| époques pour atteindre l'erreur de test de Lloyd après 25 itérations (exécuté par Flash-KMeans) | DEEP, DINO10B, SPACEV, SimSearchNet++ ; de 1 million à 1 milliard de points, k = 16 384 à 1 048 576 (tableau 4) | 1.4 à 2.6 |
| accélération en temps écoulé sur GPU à ce point, face à Flash-KMeans | les 16 mêmes exécutions ; un H100 jusqu'à 100 millions, huit à 1 milliard | 9.5× à 45.5× |
| accélération en temps écoulé sur CPU jusqu'à Lloyd@25, face à Faiss | onze jeux de données VIBE, 64 cœurs (tableau 11) | 9.0× à 15.0× |
| erreur de test finale, 3 époques contre 25 itérations de Lloyd, les deux depuis des départs aléatoires | 8 configurations (tableau 5) | plus basse sur les 8 |
| la même, 5 époques contre Lloyd initialisé par k-means++ | les 8 mêmes | plus basse sur les 8, de 0.06% à 0.33% |

Limites :

- C'est une prépublication (v1, 2026-11-06) d'un seul labo, FAIR chez Meta avec l'ENPC,
  pas encore vérifiée par d'autres.
- Les deux lois ont été ajustées sur un seul jeu de données, DEEP. Le papier dit qu'elles
  ont été réglées pour des données de grande dimension et ne sont pas optimales sur de
  tout petits jeux de très basse dimension.
- Nos exécutions sont en 2-D et en 50-D avec 10 000 points ; celles du papier portent sur
  des embeddings, avec des millions à un milliard de points. Ce que nous avons mesuré ne
  confirme ni ne réfute ses chiffres. Cela va dans le même sens : devant après une passe,
  plus bas à la fin, et moins de départs bloqués aux écarts 3 à 5. C'est bien plus
  faible : une médiane de 6 passes pour atteindre l'erreur de Lloyd à 25 passes, là où le
  papier rapporte 1.4 à 2.6, et aucun gain à l'écart 6 avec notre lot.

Le code des auteurs se trouve dans Faiss, dans `faiss/contrib/e_means` (`NumpyEmeans` sur
CPU, `Emeans` pour les tenseurs PyTorch) ; ce module ne l'utilise pas.
