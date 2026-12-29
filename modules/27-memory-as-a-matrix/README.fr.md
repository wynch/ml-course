<!-- i18n: source=README.md sha256=6a9ce9a53400 -->
# Module 27 : La mémoire comme matrice : la règle delta

Le module 18 a construit des modèles récurrents qui transportent un état de taille
fixe au lieu d'un cache KV. Ce module pose une seule question sur cet état :

> **Combien un état de taille fixe peut-il retenir, et pourquoi le domaine est-il
> passé de la décroissance à la règle delta ?**

Ici, l'état est une matrice S qui range des valeurs sous des clés. Écris la valeur v
sous la clé k ; plus tard, `S k` la rend. Chaque couche de ce module lit de cette
façon. Elles diffèrent par une seule ligne : leur façon d'écrire. Le module a cinq
sections, chacune avec une figure et ses chiffres à côté :

1. **Écrire dans une seule matrice, sans entraînement** : quatre règles d'écriture, combien de paires chacune garde, et lesquelles.
2. **Deux façons de calculer la même couche** : une boucle sur les tokens, et des morceaux de 64 tokens à la fois ; elles concordent, et les morceaux sont 7 à 28 fois plus rapides.
3. **Des modèles entraînés sur une tâche de rappel** : cinq mélangeurs, trois tailles d'état, deux graines chacun.
4. **Une couche d'attention sur quatre** : un hybride sur la même tâche.
5. **À la manière des bibliothèques** : Qwen3.5-0.8B, un hybride à base de Gated DeltaNet, face à Qwen3-0.6B, un transformer, sur MLX.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré. La prévision de chaque expérience a été écrite
avant son exécution ; le README donne chacune d'elles et dit où elle a été manquée.

C'est le troisième module du parcours 6, **Signal et mémoire**. Lis-le après le
[module 18](../18-beyond-attention/README.md), dont la récurrence sélective revient
ici : c'est la règle « decay » (décroissance). Ensuite, le
[module 19](../19-scaling-laws/README.md) ouvre le parcours 7.

**🕹 Interactif :** [La mémoire comme matrice](../../explorables/27-memory-as-a-matrix.html) :
écris des paires dans un état de deux nombres et regarde lesquelles survivent sous
chaque règle ; puis 32 nombres ; puis les modèles entraînés et les deux vrais modèles.

**✅ Quiz :** [10 questions](../../quizzes/27.html) : teste-toi une fois les cinq sections lues.

## Objectifs

À la fin, tu sauras :

- écrire l'attention linéaire, la décroissance, la règle delta et la règle delta à porte, en une ligne chacune ;
- montrer que l'écriture de la règle delta est un pas de descente de gradient ;
- dire quelles paires chaque règle garde quand l'état est plein, et pourquoi ;
- calculer la règle delta un morceau à la fois avec une seule résolution triangulaire, et la comparer à la boucle ;
- entraîner de petits modèles au rappel associatif à requêtes multiples et lire le rappel en fonction de la taille de l'état ;
- compter, à partir de sa configuration, ce qu'un modèle hybride garde d'un token à l'autre, et le comparer à une mesure.

## 1 · Écrire dans une seule matrice, sans entraînement

Un état S de taille d_v × d_k range des valeurs sous des clés : écris v sous k, lis
`S q` pour une requête q. Quatre façons d'écrire, une ligne chacune
([`src/memory.py`](python/src/memory.py)) :

```
linear attention   S ← S + β v kᵀ
decay              S ← α S + β v kᵀ
delta rule         S ← S + β (v − S k) kᵀ
gated delta rule   S ← α S + β (v − α S k) kᵀ
```

Dans l'ordre : attention linéaire, décroissance, règle delta, règle delta à porte.
β dans (0, 1] est la force d'écriture, α dans (0, 1] une décroissance. L'attention
linéaire ajoute la nouvelle paire par-dessus tout le reste (Katharopoulos et al.,
2020). La décroissance commence par tout réduire, si bien que les vieilles paires
s'effacent ; avec un α par tête et par pas, choisi à partir de l'entrée, c'est la
récurrence sélective du module 18, la forme de Mamba-2, écrite avec q, k et v (la
section 2 vérifie que les deux donnent les mêmes nombres). La règle delta demande
d'abord ce que S rend déjà pour k, `S k`, et n'écrit que la différence. Si k a déjà
été écrite avec une autre valeur, l'ancienne valeur est remplacée, au lieu que la
nouvelle s'y ajoute (Schlag et al., 2021, l'ont apportée à l'attention linéaire ; la
règle elle-même est celle de Widrow et Hoff, de 1960). Une couche qui écrit ainsi
s'appelle DeltaNet. La règle delta à porte fait les deux ; sa couche est Gated
DeltaNet (Yang, Kautz et Hatamizadeh, 2024).

**La règle delta est un pas de gradient.** Prends la perte ½‖S k − v‖² : à quelle
distance de v se trouve la réponse de l'état pour k. Son gradient par rapport à S est
(S k − v) kᵀ. Un pas de descente de gradient au taux β donne `S − β (S k − v) kᵀ`,
la règle delta. L'état apprend, un token à la fois, à associer des clés à des valeurs.
[`src/capacity.py`](python/src/capacity.py) le vérifie avec autograd sur 100 cas
aléatoires ; la plus grande différence est 0 : les deux sont identiques, en float64. L'exercice (a)
te le fait écrire.

**Combien de paires tiennent.** `capacity.py` écrit n paires de vecteurs unitaires
aléatoires dans un état 32 × 32 (d_k = d_v = 32), avec β = 1, puis relit chaque clé.
Une lecture compte comme juste quand elle est plus proche de sa propre valeur que de
toute autre des n valeurs. Chaque point est la moyenne de 20 tirages. Les mêmes
exécutions avec des clés qui partagent une direction, de sorte que deux clés
quelconques ont un cosinus proche de 0.5, montrent ce qui se passe quand les clés se
ressemblent, comme c'est souvent le cas des clés apprises.

![Paires relues correctement selon le nombre de paires écrites, clés aléatoires et corrélées ; rappel selon l'âge à 64 paires](figures/capacity.png)

| Paires écrites | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| linéaire | 1.00 | 1.00 | 0.99 | 0.83 | 0.46 |
| décroissance, α = 0.95 | 1.00 | 1.00 | 0.75 | 0.40 | 0.20 |
| delta | 0.99 | 0.98 | 0.81 | 0.47 | 0.22 |
| delta à porte, α = 0.95 | 0.99 | 0.91 | 0.56 | 0.28 | 0.14 |
| delta, 10 passages sur les paires | 1.00 | 1.00 | 0.99 | 0.54 | 0.23 |
| *clés corrélées :* linéaire | 0.74 | 0.33 | 0.13 | 0.06 | 0.03 |
| *clés corrélées :* delta | 0.62 | 0.37 | 0.31 | 0.19 | 0.10 |
| *clés corrélées :* delta, 10 passages | 1.00 | 1.00 | 0.93 | 0.41 | 0.13 |

**Écrit avant la première exécution** : la règle linéaire tombe sous 0.5 vers
64 paires ; la règle delta lit au moins autant de paires justes que la linéaire à
chaque n ; la décroissance ne garde que les 20 dernières environ ; la règle delta avec
10 passages est exacte jusqu'à 32 paires ; quand on écrase une valeur, la règle delta
rend la nouvelle valeur et la linéaire un mélange.

Ce que montrent les exécutions :

- **Avec des clés aléatoires, l'attention linéaire bat la règle delta à un seul
  passage.** À 64 paires, la linéaire en lit correctement 0.83, la règle delta 0.47. La
  prévision est manquée. Des clés aléatoires en 32 dimensions sont presque à angle
  droit : une simple somme ne mélange donc que peu les paires. L'étape d'effacement de
  la règle delta, avec β = 1, enlève aussi une partie de chaque paire plus ancienne
  dont la clé penche vers la nouvelle.
- **Les deux gardent des paires différentes.** À 64 paires (panneau de droite), la
  linéaire garde toutes les paires à peu près également, 0.83 des 16 plus anciennes et
  0.82 des 16 plus récentes. La règle delta garde 0.96 des plus récentes et 0.07 des
  plus anciennes ; la décroissance est encore plus tranchée (0.98 contre 0.02). Un état
  écrit par la règle delta reste exact pour ce qu'il a vu en dernier et laisse partir
  le reste.
- **Écrasement.** Écris k₁ avec une valeur, huit autres paires, puis k₁ avec une
  nouvelle valeur. La lecture de la règle delta a un cosinus de 1.00 avec la nouvelle
  valeur et de -0.03 avec l'ancienne : remplacée. La lecture de l'attention linéaire
  est un mélange, cosinus 0.66 avec la nouvelle et 0.66 avec l'ancienne.
- **Les clés corrélées pénalisent toutes les règles à un seul passage.** La linéaire
  tombe sous la moitié à 12 paires, la règle delta à 16. À partir de 12 paires, la
  règle delta en garde plus que la linéaire (0.31 contre 0.13 à 32).
- **Plus de passages font de la règle delta un ajustement aux moindres carrés.** Répète
  les écritures dix fois et l'état converge vers la matrice S qui associe le mieux
  toutes les clés à toutes les valeurs : exact jusqu'à 32 paires aléatoires (0.99),
  puisque 32 clés en 32 dimensions s'ajustent exactement, et 1.00 à 16 paires
  corrélées. L'écart entre un passage et dix, c'est ce qu'une clé apprise et un β
  appris peuvent regagner.

**Face aux prévisions** : l'attention linéaire a tenu bien plus longtemps que prévu
(au-dessus de la moitié jusqu'à 128 paires, pas 64), et la règle delta ne l'a pas
égalée à chaque n : deux prévisions manquées. La décroissance a gardé environ les
24 paires les plus récentes au-dessus de la moitié, près des 20 prévues ; dix passages
étaient exacts jusqu'à 32 paires, et le test d'écrasement a donné ce qui était prévu.

## 2 · Deux façons de calculer la même couche

La génération suit la boucle : une écriture et une lecture par token. L'entraînement
veut toutes les positions à la fois. Pour l'attention linéaire et la décroissance,
dérouler la boucle donne une matrice (T × T) appliquée aux valeurs, la même forme
matricielle que la récurrence sélective du module 18. La règle delta est plus
difficile : chaque écriture dépend de ce que S rend pour k, qui dépend de toutes les
écritures précédentes.

La solution est de traiter un morceau de C tokens à la fois (Yang et al., 2024,
[arXiv 2406.06484](https://arxiv.org/abs/2406.06484)). Dans un morceau qui part de
l'état S₀, écris le changement de chaque pas sous la forme `u_t k_tᵀ`, où u_t est
l'erreur mise à l'échelle au pas t. Chaque u_t dépend des précédents par un seul
système triangulaire inférieur :

```
(I + A) U = diag(β) (V − diag(g) K S₀ᵀ)      A[t, i] = β_t (g_t / g_i) k_t · k_i  for i < t
O = diag(g) Q S₀ᵀ + (tril(Q Kᵀ) ⊙ Γ) U        Γ[t, i] = g_t / g_i, the decay from i to t
```

g_t est le produit des décroissances depuis le début du morceau (toutes à 1 sans
porte). Une seule résolution triangulaire donne tous les u_t, puis chaque sortie est un
produit matriciel. Le morceau passe son dernier état au suivant. `memory.chunked` fait
cela pour les quatre règles ; pour les deux règles sans delta, A vaut 0 et U est
simplement diag(β) V. L'exercice (b) résout le système par substitution avant, une
ligne à la fois. `memory.py` fait la même substitution par blocs : inverser des blocs
1 × 1, les réunir par paires en 2 × 2, puis 4 × 4, jusqu'à 64 × 64, soit six tours de
produits matriciels. La résolution triangulaire de torch donne la même réponse mais
tourne lentement sur le GPU d'Apple.

Notre première formule par morceaux était exacte sur le papier, mais elle cassait en
float32 sur des clés qui se ressemblent, et celles d'un modèle entraîné se
ressemblent. La résolution par blocs ci-dessus l'a remplacée, et chaque exécution qui
utilise une règle d'écriture a été refaite ([notes de labo](#notes-de-labo)).

[`src/forms.py`](python/src/forms.py) fait tourner les deux formes sur les mêmes
entrées aléatoires (lot (batch) de 8, 4 têtes, d_k = 32, T = 512, morceaux de 64) :

| Règle | Plus grand écart, boucle contre morceaux | Plus grande sortie |
|---|---|---|
| linéaire | 5.2 × 10⁻⁶ | 9.8 |
| décroissance | 7.2 × 10⁻⁷ | 2.1 |
| delta | 1.5 × 10⁻⁶ | 4.2 |
| delta à porte | 7.2 × 10⁻⁷ | 1.9 |

L'arrondi de float32, rien de plus. La récurrence sélective du module 18, copiée dans
[`src/m18_selective.py`](python/src/m18_selective.py), face à la règle de décroissance
avec q = C, k = B, v = x, β = Δ : 1.4 × 10⁻¹³ en float64. Les deux sont une seule et
même couche.

![Temps des passes avant et arrière de la règle delta à porte, boucle contre morceaux, quand la séquence s'allonge](figures/forms.png)

| ms, passe avant + passe arrière | T = 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| boucle, CPU | 80.9 | 189.8 | 468.9 | 1,450.4 |
| morceaux de 64, CPU | 10.9 | 21.7 | 49.6 | 112.2 |
| boucle, MPS | 79.9 | 123.1 | 315.2 | 1,197.8 |
| morceaux de 64, MPS | 7.9 | 12.0 | 27.9 | 43.3 |

Sur MPS, les morceaux vont 10 à 28 fois plus vite que la boucle ; sur le CPU, 7 à
13 fois. Le temps de la boucle croît plus vite que T : il est multiplié par 18 sur le
CPU pour une longueur multipliée par 8. D'autres tâches partageaient le Mac : lis
donc les rapports, pas les millisecondes. Chaque entraînement de la section 3 utilise
la forme par morceaux ; à la fin de chaque exécution, la sortie par morceaux du modèle
entraîné a été comparée à celle de sa boucle sur deux séquences : le plus grand écart,
toutes exécutions confondues, est de 2.2 × 10⁻⁴ dans les logits.

## 3 · Des modèles entraînés sur une tâche de rappel

**La tâche.** Le rappel associatif à requêtes multiples, MQAR (multi-query associative
recall ; Arora et al., 2023, [arXiv 2312.04927](https://arxiv.org/abs/2312.04927)) :
une séquence énumère des paires clé-valeur, puis redemande des clés ; à chaque requête,
le modèle doit nommer la valeur qui allait avec. Zoology, l'article qui a construit
cette tâche, a constaté que 82% de l'écart de perplexité entre l'attention et les
modèles à convolutions à porte de l'époque venait de ce type de rappel. Ici
([`src/models.py`](python/src/models.py)) : un vocabulaire de 512 tokens (les clés
dans la première moitié, les valeurs dans la seconde), des séquences de 128 tokens avec
4 à 48 paires, puis des requêtes à toutes les positions restantes. Seules les requêtes
sont notées.

**Les modèles.** Une même enveloppe pour tous : embedding, deux blocs, normalisation,
tête ; largeur 64 ; environ 134 000 paramètres. Un bloc est un mélangeur (mixer) puis
un petit MLP, chacun résiduel et pre-norm. Le mélangeur projette q, k et v, les passe
dans une courte convolution causale (noyau de 4, pour que le token de la clé puisse
influencer ce qui est écrit à la position de la valeur), puis applique soit l'une des
quatre règles d'écriture sur des têtes de taille d_k, soit l'attention softmax. Les
clés et les requêtes sont ramenées à une longueur de 1, comme le fait DeltaNet. Seul
le mélangeur diffère.

**La taille de l'état.** Un mélangeur à mémoire garde H × d_k × d_k nombres par couche,
avec H = 64 / d_k têtes : 64 × d_k. Des têtes de 8, 16 et 32 donnent 4 096, 8 192 et
16 384 octets sur deux couches, en float32. L'attention softmax garde chaque clé et
chaque valeur : 131 072 octets après 128 tokens, et cela continue de grandir.

**L'entraînement** ([`src/mqar.py`](python/src/mqar.py)) : AdamW, taux maximal
3 × 10⁻³, 100 pas de warmup, décroissance cosinus jusqu'à 10%, weight decay
(décroissance des poids) 0.1, lots de 32, 4 000 pas. Les 1 000 premiers pas n'utilisent que 4 et 8 paires, puis chaque lot
prend le nombre suivant parmi 4, 8, 16, 32 et 48. Exactitude sur 512 séquences mises de
côté par nombre de paires, les mêmes pour chaque exécution. La graine 0 a tourné sur
MPS et la graine 1 sur le CPU, pour utiliser les deux à la fois.

**Trois changements après des essais pilotes, avant la grille.** Dans des essais
pilotes avec tous les nombres de paires dès le départ, les modèles à règle delta
restaient au niveau du hasard pendant des milliers de pas alors que l'attention
linéaire apprenait en quelques centaines ; un essai pilote mené après la correction de
la section 2 les y laissait encore. Trois changements, faits pour tous les mélangeurs : le
curriculum de 1 000 pas (peu de paires d'abord) ; la force d'écriture β qui part de près de 0.12 au lieu de
0.5, pour qu'un état neuf à règle delta se comporte comme l'attention linéaire ; et la
grille réduite de largeur 128 et 256 tokens à largeur 64 et 128 tokens, pour tenir dans
le temps.

![Exactitude selon le nombre de paires avec des têtes de 16 ; exactitude à 48 paires selon les octets gardés](figures/mqar.png)

| Exactitude à 48 paires, moyenne de 2 graines | Têtes de 8 (4,096 octets) | Têtes de 16 (8,192 octets) | Têtes de 32 (16,384 octets) |
|---|---|---|---|
| attention linéaire | 0.429 (±0.050) | 0.862 (±0.052) | 0.985 (±0.000) |
| décroissance | 0.368 (±0.031) | 0.866 (±0.036) | 0.985 (±0.000) |
| règle delta | 0.363 (±0.070) | 0.884 (±0.020) | 0.982 (±0.001) |
| règle delta à porte | 0.220 (±0.031) | 0.863 (±0.013) | 0.986 (±0.003) |
| attention softmax, têtes de 16 (cache 131,072 octets) | 1.000 | | |

| Exactitude à 16 paires | Têtes de 8 | Têtes de 16 | Têtes de 32 |
|---|---|---|---|
| attention linéaire | 0.941 (±0.021) | 0.997 (±0.002) | 1.000 (±0.000) |
| décroissance | 0.912 (±0.014) | 0.998 (±0.001) | 1.000 (±0.000) |
| règle delta | 0.898 (±0.049) | 0.999 (±0.000) | 1.000 (±0.000) |
| règle delta à porte | 0.774 (±0.055) | 0.999 (±0.000) | 1.000 (±0.000) |

± est la moitié de l'écart entre les deux graines. Les valeurs par graine de chaque
exécution sont dans `results/mqar.json` (`grid.*.seeds`). Chaque graine de chaque
modèle à deux couches a appris : elle lisait correctement au moins la moitié des requêtes avec
4 paires.

**Écrit avant la grille** : l'attention à 0.95 au moins partout ; avec des têtes de 32,
les règles delta au moins aussi bonnes que l'attention linéaire à 48 paires ; une
exactitude qui monte avec la taille de tête pour chaque règle ; delta et delta à porte
à moins de 0.1 de la linéaire avec des têtes de 16 ; la décroissance la plus basse à
48 paires. Ce qui nous ferait changer d'avis : l'attention linéaire devant la règle
delta à chaque taille de tête, d'un écart supérieur à la dispersion entre graines.

Ce que montrent les exécutions :

- **C'est la taille de l'état qui décide ; la règle d'écriture, à peine.** À 48 paires,
  chaque règle passe d'environ 0.2 à 0.4 avec des têtes de 8, à environ 0.86 à 0.88
  avec des têtes de 16, puis à 0.98 ou 0.99 avec des têtes de 32. À taille de tête
  égale, les quatre règles restent dans la dispersion entre graines les unes des
  autres, à deux exceptions près : la règle delta à porte est à la traîne avec des têtes
  de 8 (0.220 contre 0.429 pour l'attention linéaire), et la règle delta l'est avec des
  têtes de 32, mais de moins de 0.005 (0.982 contre 0.985).
- **L'attention softmax lit correctement toutes les requêtes** (1.000 à 48 paires) avec un
  cache de 131 072 octets, 8 fois le plus grand état récurrent. Son cache continuerait
  de grandir avec une séquence plus longue ; les états, non.
- **Aucune règle n'est clairement meilleure à cette échelle.** Le test de l'avantage de
  la règle delta, fixé d'avance (l'attention linéaire devant, d'un écart supérieur à
  la dispersion entre graines, à chaque taille de tête), ne s'est pas déclenché, mais le
  contraire non plus : avec des têtes de 8, l'attention linéaire devance la règle delta
  de 0.066, dans l'écart entre les graines. La section 1 le prédit pour des clés qu'un
  modèle peut écarter les unes des autres ; l'avantage de la règle delta, écraser une
  clé, n'intervient jamais ici, puisque MQAR écrit chaque clé une seule fois.
- **Toutes les exécutions à couches de mémoire de la grille progressaient encore à la
  fin.** Sur les 1 000 derniers pas, l'exactitude à 48 paires a monté de 0.045 au plus
  (surtout avec des têtes de 8). Un entraînement plus long relèverait les chiffres des
  petits états ; séparerait-il les règles ? Cette grille ne peut pas le dire.

Face aux prévisions : l'attention à 0.95 au moins, tenue ; les règles delta à égalité
avec l'attention linéaire avec des têtes de 32, tenue (toutes à 0.005 près) ;
l'exactitude qui monte avec la taille de tête pour chaque règle, tenue ; delta et delta
à porte à moins de 0.1 de la linéaire avec des têtes de 16, tenue ; la décroissance la plus
basse à 48 paires, manquée (avec des têtes de 8, la plus basse est la règle delta à
porte ; ailleurs, la décroissance est en milieu de peloton).

Les deux règles à porte font partir leur décroissance α de 0.99. À 0.95, une paire
écrite 90 tokens plus tôt garde 1% de sa taille, et dans une première grille les
modèles delta à porte avec des têtes de 8 n'ont pas appris
([notes de labo](#notes-de-labo)).

## 4 · Une couche d'attention sur quatre

Les hybrides en production gardent quelques couches d'attention parmi de nombreuses
couches récurrentes ; Qwen3.5 en garde une sur quatre (section 5).
[Jelassi et al.](https://arxiv.org/abs/2402.01032) en prouvent la raison dans le cas de la copie :
un état fixe ne peut pas copier des chaînes plus longues que ce qu'il peut contenir,
alors que deux couches d'attention le peuvent. La section 4 entraîne des modèles à
quatre couches sur la même tâche : tout en delta à porte, l'attention en deuxième ou en
dernière couche, et tout en attention. Des têtes de 8, là où les états de la section 3
sont les plus petits, deux graines chacun, la même recette. Une couche de mémoire garde
ici 2 048 octets, une couche d'attention 65 536 après 128 tokens.

![Exactitude selon le nombre de paires pour les quatre dispositions](figures/hybrid.png)

| Quatre couches, têtes de 8 | 16 paires | 32 paires | 48 paires | Graines qui ont appris | Octets gardés après 128 tokens |
|---|---|---|---|---|---|
| 4 × delta à porte | 0.004 (±0.001) | 0.004 (±0.001) | 0.004 (±0.000) | 0 sur 2 | 8,192 |
| attention en deuxième | 0.467 (±0.300) | 0.217 (±0.158) | 0.127 (±0.092) | 2 sur 2 | 71,680 |
| attention en dernier | 0.156 (±0.145) | 0.054 (±0.047) | 0.033 (±0.027) | 1 sur 2 | 71,680 |
| 4 × attention | 1.000 (±0.000) | 1.000 (±0.000) | 1.000 (±0.000) | 2 sur 2 | 262,144 |

**Écrit avant les exécutions** : une couche d'attention récupère plus de 80% de l'écart
entre tout en delta à porte et tout en attention à 48 paires ; sa place compte moins
que la dispersion entre graines.

Ce que montrent les exécutions :

- **Quatre couches delta à porte n'ont jamais appris.** Les deux graines sont restées au
  niveau du hasard (0.004 à 48 paires, 0.005 à 4) pendant les 4 000 pas, avec la recette
  qui a entraîné tous les modèles à deux couches de la section 3. Quatre couches
  d'attention ont appris sur les deux graines (1.000).
- **Une couche d'attention a permis aux hybrides d'apprendre, en partie.** Avec
  l'attention en deuxième, les deux graines ont appris, mais n'ont atteint que 0.127 à
  48 paires, moins que le modèle delta à porte à deux couches avec la même taille de
  tête (0.220). Avec l'attention en dernier, une graine a appris et l'autre non (0.033
  en moyenne).
- **Cette section mesure donc l'entraînement, pas la mémoire.** Avec le modèle récurrent
  pur au niveau du hasard, il n'y a pas d'écart à récupérer. Le test écrit avant les
  exécutions, plus de 80% de l'écart récupéré, est manqué de loin (12%), et l'effet de
  la place de la couche d'attention ne peut pas se lire sur deux graines dont la
  dispersion est aussi grande (0.183 à 48 paires pour l'attention en deuxième).

La cause probable est la recette, pas les couches : un seul taux d'apprentissage et
4 000 pas pour toutes les profondeurs. Les modèles à deux couches de la section 3 ont
quitté le niveau du hasard (la moitié des requêtes justes avec 4 paires) après 500 à
1 250 pas ; les hybrides à quatre couches qui ont appris en ont demandé 2 000 à 3 000.
Quatre couches de mémoire empilées ont peut-être besoin de plus de pas ou d'un taux plus
bas. Ce module n'a testé ni l'un ni l'autre. Les hybrides de Zoology
([arXiv 2312.04927](https://arxiv.org/abs/2312.04927)) et ceux de Gated DeltaNet ont été
entraînés avec des taux réglés et bien plus de données.

## 5 · À la manière des bibliothèques : un hybride Gated DeltaNet face à un transformer

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) empile 24 couches : trois
couches Gated DeltaNet, puis une couche d'attention, six fois de suite. Chaque couche
Gated DeltaNet garde 16 matrices de 128 × 128 en float32, plus les trois dernières
entrées de sa courte convolution. Ses six couches d'attention gardent 2 têtes
clé-valeur de 256 par token. [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
est un simple transformer : 28 couches d'attention, 8 têtes clé-valeur de 128. Les deux
tournent ici avec des poids en 4 bits, via `mlx-lm` :

```python
model, tok = load("mlx-community/Qwen3.5-0.8B-4bit")
cache = make_prompt_cache(model)          # one ArraysCache per Gated DeltaNet layer, one KVCache per attention layer
```

[`src/library.py`](python/src/library.py) donne à chaque modèle un texte tiré de
tiny-shakespeare d'exactement 512, 4 096 ou 16 384 tokens, avec "Remember this: the
pass code is 4817." (« Retiens ceci : le code d'accès est 4817. ») après les premiers
5%, et "What was the pass code? The pass code is" (« Quel était le code d'accès ?
Le code d'accès est ») à la fin. Il lit le texte par pas de 512 tokens, puis écrit
24 tokens en décodage glouton (greedy). Trois codes d'accès par longueur. Les deux
modèles ont des tokeniseurs différents : la même longueur en tokens est donc un texte
légèrement différent.

![Octets du cache, temps de lecture du contexte et nouveaux tokens par seconde, à trois longueurs](figures/library.png)

| | 512 tokens | 4,096 | 16,384 |
|---|---|---|---|
| Qwen3-0.6B, cache | 58,720,256 octets | 469,762,048 octets | 1,879,048,192 octets |
| Qwen3.5-0.8B, cache | 25,829,376 octets | 69,869,568 octets | 220,864,512 octets |
| Qwen3-0.6B, secondes pour lire le contexte | 0.12 | 1.26 | 9.54 |
| Qwen3.5-0.8B, secondes pour lire le contexte | 0.20 | 1.67 | 7.16 |
| Qwen3-0.6B, nouveaux tokens par seconde | 62.7 | 44.4 | 20.6 |
| Qwen3.5-0.8B, nouveaux tokens par seconde | 59.8 | 56.4 | 65.6 |
| Qwen3-0.6B, codes d'accès trouvés | 3 sur 3 | 3 sur 3 | 3 sur 3 |
| Qwen3.5-0.8B, codes d'accès trouvés | 3 sur 3 | 3 sur 3 | 3 sur 3 |

Les octets du cache sont comptés sur les tableaux du cache lui-même, après le contexte.
Qwen3-0.6B ajoute 114 688 octets par token. Qwen3.5-0.8B en ajoute 12 288, pour ses six
couches d'attention, en plus d'un montant fixe de 19 537 920 octets (18.6 Mo) pour ses
18 couches Gated DeltaNet. Son cache est le plus petit des deux à partir de 191 tokens ;
à 16 384 tokens, il occupe 211 Mo contre 1.75 Go. L'exercice (c) prédit chacun de ces
comptes à partir des seules configurations.

Les vitesses sont des médianes de trois essais (le premier essai de chaque couple
modèle-longueur est plus lent, car MLX compile alors ses kernels), avec d'autres tâches sur
le Mac. Lire le contexte va plus vite avec Qwen3-0.6B jusqu'à 4 096 tokens, et avec
Qwen3.5-0.8B à 16 384. L'écriture diffère :
Qwen3-0.6B ralentit de 62.7 à 20.6 nouveaux tokens par seconde à mesure que son cache
grandit, puisque chaque nouveau token le lit en entier, tandis que Qwen3.5-0.8B reste
entre 56.4 et 65.6. Les deux modèles ont trouvé tous les codes d'accès, à toutes les
longueurs : le code était bien en vue, près du début, et un seul fait est bien en dessous de ce
que MQAR demande à un état.

**Écrit avant l'exécution** : le cache de Qwen3.5 plus petit à partir d'environ
200 tokens ; Qwen3-0.6B plus rapide au décodage à 512 tokens et Qwen3.5 plus rapide à
16k ; les deux trouvent le code d'accès à 512 et 4 096 tokens. Toutes tenues :
191 tokens ; 62.7 contre 59.8 à 512 (une marge inférieure au bruit), 65.6 contre 20.6 à
16k.

**Où cela se situe.** Les auteurs de Gated DeltaNet rapportent qu'il bat Mamba-2 et
DeltaNet, et que des hybrides avec attention font encore mieux
([arXiv 2412.06464](https://arxiv.org/abs/2412.06464)). RWKV-7 écrit avec une règle delta
généralisée, avec des portes par canal et des taux d'écriture appris
([arXiv 2503.14456](https://arxiv.org/abs/2503.14456)). Kimi Linear mêle une règle delta
à portes plus fines et l'attention, couche par couche, et rapporte jusqu'à 75% de cache
KV en moins et jusqu'à 6× la vitesse de décodage à 1 million de tokens
([arXiv 2510.26692](https://arxiv.org/abs/2510.26692)). Mamba-3 garde les décroissances
mais donne à l'état des valeurs complexes, et rapporte +0.6 point sur
Gated DeltaNet à 1.5 milliard de paramètres
([arXiv 2603.15569](https://arxiv.org/abs/2603.15569)). DeltaProduct fait plusieurs pas
delta par token pour un meilleur suivi d'état
([arXiv 2502.10297](https://arxiv.org/abs/2502.10297)). LFM2 prend un autre chemin, pour
les téléphones : de courtes convolutions à porte avec quelques couches d'attention
([arXiv 2511.23404](https://arxiv.org/abs/2511.23404)). Une lecture fait débat : les
couches qui apprennent au moment du test mémorisent-elles vraiment des associations de
clés à valeurs, ou agissent-elles comme une attention linéaire apprise ? Liu et al.
défendent la seconde hypothèse ([arXiv 2602.21204](https://arxiv.org/abs/2602.21204)). La
section 1 de ce module montre le point de vue « pas de gradient » ; elle ne tranche pas
la question de ce que font les couches entraînées.

## Alors, pourquoi le domaine a-t-il changé ?

Les exécutions de ce module donnent une raison, tirée de la section 1. La décroissance ne
fait qu'effacer peu à peu les vieilles paires. La règle delta remplace la valeur sous une
clé écrite deux fois (cosinus 1.00 avec la nouvelle valeur, là où l'attention linéaire
rend un mélange), et avec des clés corrélées elle garde plus de paires que la linéaire à
partir de 12 paires. La tâche de rappel de la section 3 n'en a jamais besoin : MQAR écrit
chaque clé une seule fois, et aucune règle n'y était clairement meilleure à cette
échelle. L'argument pour ce changement repose donc sur l'écrasement, que ce module
montre dans une matrice nue, pas dans un modèle entraîné.

## Mise en place

```bash
cd modules/27-memory-as-a-matrix/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| Le corpus du module 04, tiny-shakespeare | 1.1 Mo | versionné : `../04-attention-transformer/corpus/`, texte de remplissage pour la section 5 |
| `mlx-community/Qwen3-0.6B-4bit`, révision `73e3e38d` | 351 Mo | cache Hugging Face, à la première exécution de `library.py qwen3` |
| `mlx-community/Qwen3.5-0.8B-4bit`, révision `da28692b` | 652 Mo | cache Hugging Face, à la première exécution de `library.py qwen3.5` |

Les sections 1 à 4 ne demandent aucun téléchargement. Les deux modèles Qwen sont sous
licence Apache-2.0. Le fichier de Qwen3.5 contient aussi un encodeur de vision, que
`mlx-lm` écarte au chargement.

Chaque script plafonne sa propre mémoire ; la méthode est dans les
[notes de labo](#notes-de-labo). Le budget propre à ce module est plus serré : chaque
script et chaque morceau doit rester sous un pic de 4 Go et finir en moins de cinq
minutes, et `tests/test_results.py` compare chaque pic enregistré à cette limite. Les
entraînements des sections 3 et 4 prennent plus de cinq minutes au total ; ils tournent
donc en morceaux d'au plus 4.5 minutes, chacun repartant d'un checkpoint.

| Script | Minutes | Pic de RSS | Pic de mémoire GPU |
|---|---|---|---|
| `src/capacity.py` | 0.04 | 0.22 Go | 0 (CPU) |
| `src/forms.py` | 0.29 | 0.51 Go | 0.11 Go (pilote MPS) |
| `src/mqar.py`, 44 morceaux | 185 min en tout, morceau le plus long 4.52 | 1.00 Go | 1.71 Go (pilote MPS) |
| `src/library.py qwen3` | 0.69 | 0.89 Go | 2.62 Go (pic MLX) |
| `src/library.py qwen3.5` | 0.57 | 1.22 Go | 1.41 Go (pic MLX) |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1, MLX 0.32.4, mlx-lm 0.32.2, pendant que
d'autres tâches partageaient le Mac. Les temps portent ce bruit ; les comptes
d'octets, non.

## Lancer

Sections 1 et 2, chacune bien en dessous d'une minute :

```bash
uv run python src/capacity.py --figures
```

```bash
uv run python src/forms.py --figures
```

Sections 3 et 4 : relance jusqu'à ce que le script affiche `pending: 0` (environ
3 heures d'entraînement sur un seul appareil), puis fais le résumé :

```bash
uv run python src/mqar.py run
```

```bash
uv run python src/mqar.py summarize --figures
```

`--only grid,_s0` ou `--device cpu` répartissent les exécutions, par exemple sur deux
terminaux, l'un sur MPS et l'autre sur le CPU.

Section 5, un modèle par appel, puis la fusion :

```bash
uv run python src/library.py qwen3
```

```bash
uv run python src/library.py qwen3.5
```

```bash
uv run python src/library.py merge --figures
```

Redessine toutes les figures, ou réécris le bloc de données de l'explorable, à partir des
JSON versionnés :

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer. Les trois tournent sur le CPU en une seconde.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_delta_step.py`** : code l'écriture de l'attention linéaire et celle
  de la règle delta, puis un pas de gradient avec autograd ; vérifie que la règle delta
  est ce pas. Puis écris une clé deux fois et prédis ce que rend chaque règle.
- **(b) `exercise_b_chunk.py`** : résous (I + A) U = diag(β) V par substitution avant et
  calcule un morceau de la règle delta d'un seul coup ; le test le compare à la boucle et
  à `memory.unit_lower_inverse`.
- **(c) `exercise_c_cache.py`** : à partir de la configuration de chaque modèle, les
  octets que contient son cache après T tokens ; le test compare ton compte aux six
  mesures de la section 5.

## Tests

```bash
uv run pytest
```

78 tests, quelques secondes, aucun modèle chargé. Ils comparent nos solutions à `src/`,
la boucle aux morceaux pour chaque règle (avec et sans état reçu au départ), la règle de
décroissance à la forme du module 18 ; ils vérifient la formule en produit de l'inverse
triangulaire, que chaque modèle est causal, les lots de MQAR, chaque pic enregistré face
au budget de 4 Go et de cinq minutes, les résultats entre eux, et l'explorable face aux
résultats.

## Bilan : tu sais maintenant…

- écrire les quatre règles et dire ce que chacune fait à une clé écrite deux fois ;
- établir la règle delta à partir de la perte ½‖S k − v‖² ;
- dire quelles paires survivent dans un état plein sous chaque règle ;
- expliquer pourquoi la forme par morceaux demande une résolution triangulaire, et la comparer à la boucle ;
- lire un résultat de rappel en fonction de la taille de l'état, avec ses graines, et dire ce qu'il ne montre pas ;
- compter le cache d'un hybride à partir de sa configuration, et dire à partir de quelle longueur il est rentable.

## Suite

**Le parcours 6 en un coup d'œil.** *Que peut-on changer à part les données : le signal
dont un modèle apprend, et la mémoire qu'il transporte ?* Le module 17 a appris de choix
entre deux réponses, et a constaté que sa tête de récompense avait raison trois fois sur
quatre quand la réponse préférée était la plus longue, et était au niveau du hasard
quand elle était la plus courte. Le module 18 transportait un état de taille fixe ; le
cache du GPT dépassait l'état du SSM après 35 tokens, et dans une exécution de
60 secondes le SSM a fini avec la perte la plus basse. Ce module a constaté que la règle delta écrase
une clé là où l'attention linéaire mélange, et que sur la tâche de rappel
entraînée aucune règle n'était clairement meilleure.
Les deux peuvent donc changer, et chaque changement a son revers. Le signal peut passer
de réponses montrées à des choix, et les choix portent un biais de longueur qu'il te faut
vérifier. La mémoire peut passer d'un cache qui grandit à un état qui ne grandit pas, et
cet état retient à peu près ce que sa taille permet, quelle que soit la règle qui
l'écrit.

Le [module 19](../19-scaling-laws/README.md) ouvre le parcours 7. Les recettes d'ici
changeaient ce dont un modèle apprend et ce qu'il garde ; le parcours 7 demande ce qu'il
gagne avec plus de taille et de données, et avec des exemples dans son prompt.

## Liens

- Widrow et Hoff, "Adaptive switching circuits" (1960), la règle delta
- Katharopoulos et al., [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) (2020)
- Schlag, Irie et Schmidhuber, [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174) (2021)
- Arora et al., [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927) (2023), MQAR
- Jelassi et al., [Repeat After Me: Transformers are Better than State Space Models at Copying](https://arxiv.org/abs/2402.01032) (2024)
- Dao et Gu, [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (2024), Mamba-2
- Yang et al., [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484) (2024), la forme par morceaux de DeltaNet
- Yang, Kautz et Hatamizadeh, [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) (2024)
- Siems et al., [DeltaProduct](https://arxiv.org/abs/2502.10297) (2025)
- Peng et al., [RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456) (2025)
- Qwen Team, [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (2025)
- Kimi Team, [Kimi Linear](https://arxiv.org/abs/2510.26692) (2025)
- Amini et al., [LFM2 Technical Report](https://arxiv.org/abs/2511.23404) (2025)
- Liu et al., [Test-Time Training with KV Binding Is Secretly Linear Attention](https://arxiv.org/abs/2602.21204) (2026)
- Lahoti et al., [Mamba-3](https://arxiv.org/abs/2603.15569) (2026)
- [mlx-community/Qwen3.5-0.8B-4bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit) · [mlx-community/Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notes de labo

### Un bug présent dans la première grille

La première version utilisait une formule plus
courte, (I + A)⁻¹ = (I − A)(I + A²)(I + A⁴)…, exacte en arithmétique exacte puisque
A^64 = 0. En float32, elle est inutilisable quand les clés se ressemblent : les puissances
de A croissent comme des coefficients binomiaux et se compensent, et sur des clés presque
égales l'erreur du résultat allait jusqu'à 4.3 × 10¹⁰. Des clés de test aléatoires ne le
montraient pas. Les clés d'un modèle entraîné, elles, penchent les unes vers les autres,
et à la fin de la première grille la sortie par morceaux d'un modèle différait de celle de
sa propre boucle de 0.40 dans les logits. Nous avons remplacé la formule, ajouté un test
avec des clés presque égales, et relancé chaque exécution qui utilise une règle
d'écriture. Le résumé de la première grille est conservé dans
`results/mqar_superseded/mqar.json` ; aucun chiffre de la leçon n'en vient, sauf mention
contraire.

### Une porte partie trop bas

Dans la première grille (celle qui avait le bug ci-dessus),
la décroissance α de la règle delta à porte partait de 0.95 pour chaque tête. Avec des
têtes de 8, aucune des deux graines n'a appris (0.010 à 48 paires), pas plus qu'un modèle
à quatre couches delta à porte. À 0.95, une paire écrite 90 tokens plus tôt garde
0.95⁹⁰ = 1% de sa taille : au début de l'entraînement, aucun signal de rappel n'atteint
donc le gradient. Deux exécutions supplémentaires avec α partant de 0.99 ont appris (0.245
à 48 paires). La nouvelle grille fait partir chaque porte, dans les deux règles à porte,
de 0.99. Nous n'avons pas retesté 0.95 une fois le bug corrigé.

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce
fichier fixe `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5`, comme dans chaque module. MLX n'a pas
de plafond de ce genre : `library.py` limite donc le cache de tampons de MLX à 256 Mo et
le vide après chaque essai ; une première exécution sans cette limite laissait au
processus environ 10 Go de tampons libérés.
