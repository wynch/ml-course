<!-- i18n: source=PART-2.md sha256=7223ef7681b5 -->
# Module 36, partie 2 : Un essaim sur un blueprint, et la frontière

La [partie 1](README.md) t'a fait découvrir **Lean 4** : tu énonces un théorème, tu écris sa preuve,
et un petit programme, le noyau, accepte la preuve ou la refuse ; personne n'a donc besoin de faire
confiance à celui qui l'a écrite. Elle a ensuite opposé à ce vérificateur un modèle de 4 milliards de
paramètres, sur un ordinateur portable, avec 72 énoncés tirés de deux listes publiques. Le modèle en a
démontré 3.5 avec six tirages et 5 avec six essais et l'erreur de Lean (moyennes de deux graines). Onze
preuves d'une ligne sans modèle, le **plancher**, en ont démontré 62.

Vient la seconde question : qu'est-ce qui change quand de nombreuses copies du modèle travaillent en
même temps sur une même liste de lemmes ? La section 4 le mesure sur la **liste N**, les 29 de ces énoncés
qui viennent du Natural Number Game. La section 5 met la réponse en regard de ce que de grands systèmes
font avec la même boucle ; elle n'a rien à lancer. Comme dans la partie 1, un numéro E désigne une
prévision que nous avions versionnée avant les exécutions, et les [notes de labo](#notes-de-labo) en
font le bilan.

**🕹 Interactif :** [Des preuves qu'une machine peut
vérifier](../../explorables/36-proofs-a-machine-can-check.html), à partir de la diapositive 6 : fais
varier le nombre d'agents et les taux du modèle à stocks et flux de l'essaim, et regarde la
bibliothèque se remplir.

**✅ Quiz :** [10 questions](../../quizzes/36.html) sur les deux parties : teste-toi une fois cette page
lue.

## Objectifs

À la fin, tu sauras :

- dire ce que sont un blueprint, un front prêt et un tableau d'attribution, et ce qu'on gagne et ne gagne pas avec plus d'agents ;
- construire un modèle à stocks et flux d'un processus, et le confronter à une exécution.

## 4 · Un essaim sur un blueprint

Un **blueprint** (un plan de preuve) est une liste d'énoncés de lemmes avec un graphe qui dit
quelle preuve de lemme s'appuie sur quel autre lemme. Les projets qui formalisent une longue
preuve à plusieurs s'en servent comme état partagé : chacun peut prendre un lemme dont les
dépendances sont faites. Le nôtre est la liste N : 29 lemmes, avec une arête de chaque lemme vers
les lemmes précédents que cite notre preuve de référence.

![Le blueprint : 29 lemmes et ce que cite la preuve de chacun](figures/blueprint.png)

Un lemme est **prêt** quand il n'est pas encore démontré et que tous les lemmes dont il dépend
sont dans la bibliothèque. Le **front prêt** (ready front) est l'ensemble des lemmes prêts : 8 au
départ. Un **agent** est un appel au modèle. Une exécution avance par tours
([`python/src/swarm.py`](python/src/swarm.py)) :

1. Un **tableau d'attribution** (claim board) donne à chacun des k agents un lemme prêt : d'abord les lemmes les moins tentés jusque-là, un lemme différent pour chacun tant qu'il y en a assez ; quand il n'y en a pas assez, les agents en surplus se mettent à plusieurs sur un même lemme et font la course.
2. Chaque agent reçoit le même instantané de la bibliothèque, sous la forme des énoncés des lemmes démontrés jusque-là, et écrit une preuve : un tirage, sans retour d'erreur.
3. Lean vérifie chaque preuve face à cette bibliothèque. Les lemmes acceptés y entrent après le tour.

Une exécution se termine quand les 29 lemmes sont démontrés ou après 116 étapes d'agent (4 × 29).
Les bras :

- **swarm-k**, k = 1, 2, 4, 8 : comme ci-dessus. Tous dépensent les mêmes 116 étapes : plus d'agents veut donc dire moins de tours, pas plus de travail.
- **judge-4** : swarm-4 avec Lean retiré de la boucle. On montre au même modèle, dans un second prompt, l'énoncé et la preuve, et on lui demande « will Lean accept it exactly as written? YES or NO » (Lean l'acceptera-t-il exactement telle quelle ? oui ou non). Un YES met le lemme dans la bibliothèque. Lean fait un audit après coup, et l'exécution ne voit jamais cet audit.
- **le juge sur le journal de swarm-4** : aucune nouvelle preuve. On interroge le juge sur chaque tentative de swarm-4, dont le verdict de Lean est connu.

Une chose diffère de la section 3 : là-bas, le prompt d'un lemme offre tous les lemmes précédents
du jeu ; ici, il n'offre que ce que l'essaim a démontré.

**Un modèle de l'essaim, écrit avant les exécutions.**
[`python/src/dynamics.py`](python/src/dynamics.py) est un modèle à stocks et flux : les stocks
sont des quantités qui s'accumulent, les flux les déplacent. Trois stocks de lemmes : *ouverts*
(il manque une dépendance), *prêts* et *démontrés*. Deux flux : d'ouvert à prêt quand la dernière
dépendance manquante d'un lemme est démontrée, et de prêt à démontré quand Lean accepte la preuve
d'un agent. Pour chaque lemme i, le modèle garde x_i, la probabilité qu'il soit dans la
bibliothèque, et la fait avancer tour par tour :

```
ready_i  = (1 - x_i) × product of x_d over the dependencies d of i
R        = sum of ready_i                  the width of the ready front
m        = agents this round / R           agents per ready lemma
hit_i    = m × p_i               if m ≤ 1    one agent, some of the time
           1 - (1 - p_i)^m       if m > 1    several agents race
x_i     += ready_i × hit_i
```

Trois boucles vivent dans ces lignes :

- **Boucle de renforcement : les lemmes démontrés en rendent d'autres possibles.** x_d alimente `ready_i` : chaque lemme qui entre dans la bibliothèque peut élargir le front, et un front plus large donne aux agents plus à démontrer.
- **Boucle d'équilibrage : les lemmes qui restent sont les difficiles.** Les lemmes faciles quittent le front d'abord. Ce qui reste a un p_i faible, donc le flux baisse à mesure que l'exécution avance.
- **Un plafond : le front borne ce que peuvent faire des agents supplémentaires.** Au-delà de R agents, m > 1 : les agents en plus font la course sur des lemmes déjà attribués, et un tour ne peut jamais démontrer plus que ce que contient le front.

Les seules entrées du modèle sont k, le graphe, et un nombre par lemme : p_i, la probabilité qu'un
seul tirage démontre le lemme i, tirée du bras à six tirages de la section 3 par la formule
(succès + 0.5) / (12 + 1) sur ses 12 tirages. Le demi est notre pari qu'aucun lemme n'est
impossible. On peut jouer les mêmes hypothèses avec des dés et le vrai tableau d'attribution
(`simulate`), ce qui montre à quel point une exécution peut s'écarter du modèle par pure chance.

**Ce que les essaims ont fait.** Deux graines chacun, 116 étapes d'agent par exécution
([`results/analysis.json`](results/analysis.json), `experiment_2`). Le mi-parcours est le premier
tour au bout duquel la bibliothèque d'une exécution contient la moitié de ce qu'elle contiendra à la
fin.

| Agents | Lemmes dans la bibliothèque à la fin, sur 29 (graine 0, graine 1) | Tours joués | Mi-parcours, en tours | Étapes d'agent au mi-parcours (moyenne) | Blocs répétés, sur 116 (moyenne) |
|---|---|---|---|---|---|
| 1 | 1, 1 | 116, 116 | 5, 5 | 5 | 42.5 |
| 2 | 1, 1 | 58, 58 | 3, 3 | 6 | 39.5 |
| 4 | 1, 1 | 29, 29 | 2, 2 | 8 | 41 |
| 8 | 1, 2 | 15, 15 | 1, 1 | 8 | 32 |

![Les mêmes exécutions selon les tours et selon les étapes d'agent](figures/time_and_cost.png)

- **Ajouter des agents a fait gagner du temps, par l'arithmétique du tableau.** Un agent atteint son mi-parcours au tour 5, huit agents au tour 1 (moyennes des deux graines ; E7). Avec un ou deux lemmes dans la bibliothèque finale, le mi-parcours est le tour où le premier est démontré. Ce lemme était `0 ^ 0 = 1` dans chaque exécution : cinquième sur le tableau, et démontré à son premier essai les huit fois. Le mi-parcours est donc 5 divisé par le nombre d'agents, arrondi vers le haut : 5, 3, 2, 1. C'est la façon dont le tableau distribue les lemmes, pas une accélération mesurée de la démonstration ; E7 est tenue par cette seule arithmétique.
- **Ajouter des agents n'a pas fait gagner de lemmes.** Sur les huit essaims, sept finissent avec 1 lemme sur 29 et un avec 2 ; E8 prévoyait que swarm-4 finirait avec 3 à 12 lemmes, et il a fini avec 1. Les huit ont démontré `0 ^ 0 = 1`, par `rw [pow_zero]`. Seul swarm-8, avec la graine 1, a démontré un second lemme, `0 * m = 0`, par une récurrence à son premier tour.
- **Le front a à peine bougé.** Des 8 lemmes prêts au départ, six n'ont jamais été démontrés, dans aucune exécution : 807 tentatives sur les huit exécutions, environ 17 sur chaque lemme dans chaque exécution, et Lean les a toutes refusées. Les deux autres sont `0 ^ 0 = 1`, que chaque exécution a démontré, et `0 * m = 0`, qu'une seule a démontré ; ni l'un ni l'autre ne rend à lui seul un nouveau lemme prêt. Aucun lemme derrière le front n'est jamais devenu prêt : 21 des 29 n'ont donc jamais été tentés. La boucle de renforcement n'a pas fait un seul tour.
- **Un essaim sans mémoire se répète.** Dans une exécution de 116 tentatives, entre 25 et 45 répètent, caractère pour caractère, un bloc que Lean avait déjà refusé pour ce lemme dans cette exécution. Pour `0 + n = n`, les agents ont écrit `rw [add_zero]` encore et encore. Ici, aucun agent ne voit d'erreur ; c'était voulu, pour que les bras restent bien séparés. Avec la graine 0, le bras avec retour de la section 3 a démontré ce même lemme à son troisième essai, une fois que Lean lui avait dit pourquoi le premier avait échoué.

La réponse à « qu'est-ce qui change quand beaucoup travaillent en même temps » est donc, pour ce
modèle : la même fin, atteinte plus tôt. Un essaim multiplie les tentatives ; il ne rend pas un
lemme difficile plus facile, et ici six des huit lemmes prêts étaient hors de portée de tous les
essais.

**Le juge.** Nous nous attendions à un juge laxiste qui laisserait entrer des preuves fausses dans la
bibliothèque (E9, E10). Nous avons eu un juge sévère, qui se trompe dans les deux sens. Dans
judge-4, le modèle a dit YES à 2 preuves sur 232 sur les deux graines, une avec chacune :
`rw [add_zero]` pour `0 + n = n`, que Lean rejette. Donc 0 des 2 preuves acceptées passe Lean, et
0 des 2 lemmes de la bibliothèque a une chaîne qui tient. L'audit des mêmes exécutions par Lean a
trouvé 28 preuves justes, qui sont toutes `rw [pow_zero]` pour `0 ^ 0 = 1`, et le juge avait dit
NO aux 28. Chaque bibliothèque a fini à la taille de celle de Lean, un lemme, et c'était le mauvais
lemme. Les deux graines donnent les quatre mêmes nombres : le juge répond à température 0, et les
preuves que les agents écrivent pour ces deux lemmes varient à peine d'un tirage à l'autre.

Interrogé sur les tentatives de swarm-4, dont le verdict de Lean est connu, le juge a dit YES à 9
des 230 preuves refusées par Lean (3.9% ; bande de 0.0% à 9.9%, en rééchantillonnant les lemmes) et
NO à 2 des 2 preuves acceptées par Lean (E11). Ces deux-là sont une seule et même preuve,
`rw [pow_zero]`. Avec les 28 de judge-4, cela fait 30 refus d'une seule preuve juste d'un seul
lemme, et pas une preuve juste acceptée. Cela dit comment le juge traite cette preuve ; c'est trop
mince pour dire comment il traite les preuves justes en général. Un juge qui dit NO à presque tout a
presque toujours raison quand presque tout est faux, et ne t'apprend rien.

![Une bibliothèque remplie sur la parole du juge, et les réponses du juge face à celles de Lean](figures/judge.png)

**Le modèle face aux exécutions.** C'est pour cette comparaison que nous avions écrit le modèle
d'abord. Ligne noire : le modèle à stocks et flux. Gris : là où tombent 90% des exécutions jouées
aux dés. Couleur : les deux exécutions mesurées.

![Lemmes démontrés prédits et mesurés selon les tours, pour 1, 2, 4 et 8 agents](figures/swarm.png)

| Agents | Modèle : lemmes à la fin | Mesuré (graine 0, graine 1) | Dés : 5% à 95% des exécutions | Écart moyen sur l'exécution | Écart à la fin | Sans le demi : fin, écart moyen |
|---|---|---|---|---|---|---|
| 1 | 5.43 | 1, 1 | 2 à 9 | 2.21 | +4.43 | 1.00, 0.04 |
| 2 | 5.43 | 1, 1 | 2 à 9 | 2.23 | +4.43 | 1.00, 0.04 |
| 4 | 5.43 | 1, 1 | 2 à 9 | 2.27 | +4.43 | 1.00, 0.03 |
| 8 | 5.40 | 1, 2 | 2 à 9 | 1.93 | +3.90 | 1.00, 0.50 |

Le modèle a vu juste sur la forme et faux sur le niveau.

- **Juste : plus d'agents, même fin, plus tôt.** Il donne le même nombre final pour tout k (5.4 lemmes) et un mi-parcours qui raccourcit avec k autant que le front le permet. Les deux ont été mesurés, mais le second n'est que l'arithmétique du tableau (plus haut).
- **Faux : 3.9 à 4.4 lemmes de trop à la fin**, pour tout k. Sept des huit exécutions mesurées finissent sous la zone où finissent 90% des exécutions jouées aux dés (2 à 9 lemmes), et la huitième sur le bord inférieur de cette bande : la chance n'explique donc pas l'erreur, le modèle est faux. Sur une exécution entière, l'écart moyen est de 1.93 à 2.27 lemmes, sous les 3 que nous permettions, donc E12 compte comme tenue. Le seuil était trop lâche pour vouloir dire grand-chose : une exécution qui démontre un seul lemme n'est jamais loin de quoi que ce soit.

L'erreur a une seule source, et c'est le demi. Un lemme jamais démontré en 12 tirages recevait une
chance de 0.5 / 13 = 3.9% par essai, 1 sur 26 : petite, pas nulle. 28 des 29 lemmes sont à ce taux.
Un lemme bloqué est tenté environ 17 fois dans une exécution, ce qui, selon le modèle, lui donne 48%
de chances de céder ; les six lemmes bloqués du front valaient donc 2.9 lemmes démontrés, plus tout
ce qu'ils débloquent. Les essaims ont mesuré ce taux. Les sept lemmes du front que les tirages de la
section 3 n'avaient jamais démontrés ont été tentés 920 fois sur les huit exécutions et démontrés
une fois : 1 sur 920, pas 1 sur 26. Retire le demi, pour que « jamais démontré en 12 » veuille dire
« jamais », et le modèle finit à 1.00 avec un écart moyen de 0.03 à 0.50 (dernière colonne) ; il ne
peut alors plus donner le second lemme que swarm-8 a trouvé avec la graine 1. La vérité est entre
jamais et le demi, et bien plus près de jamais.

Sous le demi se cache une hypothèse que les données démentent : que les essais sont des tirages
indépendants. La section 3 a trouvé que le modèle sait démontrer un énoncé ou ne sait pas. Dix-sept refus
d'un lemme dans une exécution ne sont pas dix-sept tirages indépendants : les textes diffèrent et
l'erreur est la même. Un meilleur modèle de cet essaim porterait, pour chaque lemme, non pas une
chance par essai, mais le fait que ce modèle puisse ou non le démontrer, et ce que l'erreur de Lean
ajoute.
C'est une autre expérience.

**Bilan des prévisions.** Nous avions écrit et versionné douze prévisions avant les exécutions :
7 tenues, 5 manquées. Les [notes de labo](#notes-de-labo) font le bilan des six de cette partie, et
[celles de la partie 1](README.md#the-expectations-scored) le bilan des autres. L'une des sept,
E7, est tenue par l'arithmétique du tableau d'attribution et non par une démonstration plus rapide.
Ce sont les manquées qu'il faut retenir : le modèle a démontré moins d'énoncés que prévu (E1, E2),
chaque essaim s'est arrêté à un ou deux lemmes (E8), et le juge était sévère, pas laxiste (E9, E11).

## 5 · La frontière, et ce que les essaims changent

Les sections 1 à 4 ont opposé un petit modèle à Lean sur un ordinateur portable. Cette section met
cela en regard de ce que de grands labos ont fait avec le même vérificateur, jusqu'à décembre 2026.
Trois sortes d'affirmations apparaissent plus bas, et elles ne se valent pas :

- **noyau** : le noyau de Lean, le petit programme qui « does nothing other
  than check proof terms » (ne fait rien d'autre que vérifier des termes de preuve ;
  [référence de Lean](https://lean-lang.org/doc/reference/latest/)), a accepté la preuve.
  Quelqu'un a quand même dû écrire l'énoncé.
- **noté** : des personnes ont noté une preuve écrite en langage courant.
- **annoncé** : le billet du labo lui-même ; ni article, ni vérification extérieure.

### Où en est la frontière

| Date | Système | Quoi | Forme | Vérifié par | Temps ou coût | Sorte |
|---|---|---|---|---|---|---|
| 2024-07 | AlphaProof + AlphaGeometry 2 (DeepMind) | IMO 2024 : 28 points sur 42 | Lean ; énoncés « manually translated » (traduits à la main) | noté par Gowers et Myers, pas par l'IMO | « up to three days » (jusqu'à trois jours) par problème | noyau + noté |
| 2025-07 | Gemini Deep Think (DeepMind) | IMO 2025 : 35 sur 42 | langage courant | « officially graded and certified by IMO coordinators » (noté et certifié officiellement par les coordinateurs de l'IMO) | en moins de 4.5 h | noté |
| 2025-07 | Seed-Prover (ByteDance) | IMO 2025 : 4 sur 6 démontrés pendant le concours, un cinquième après quatre jours de recherche de plus | Lean | Lean | de quelques secondes à plusieurs jours par problème | noyau |
| 2026-01 | AxiomProver (Axiom) | Putnam 2025 : 12 sur 12, dont 8 dans le temps de l'épreuve | Lean | Lean | A5 : 518 min | noyau |
| 2026-02 | Putnam 2025, meilleur modèle (MathArena) | 103 sur 120 ; un score parmi les 3 meilleurs sur 4 329 personnes | langage courant | les correcteurs du Putnam | — | noté |
| 2026 | AxiomProver | IMO 2026 : 42 sur 42 | Lean ; énoncés écrits par le système | Lean et Comparator ; pas l'IMO | 24 à 869 min par problème | noyau |
| 2026-04 | Gauss (Math Inc) et une équipe humaine | empilement de sphères, dimension 8 | Lean | Lean | étapes finales par Gauss, février 2026 | noyau |
| 2026-05 | AlphaProof Nexus (DeepMind) | 9 des 353 problèmes d'Erdős ouverts | Lean | Lean | « a few hundred dollars per problem » (quelques centaines de dollars par problème) | noyau |
| 2026-09 | Agents Claude (Anthropic) | dernier théorème de Fermat, 13 millions de lignes | Lean | Lean, Comparator, un second noyau | 11 jours | noyau ; annoncé, pas d'article |

La date est celle de la source, pas du concours. Sources, dans l'ordre des lignes :
[DeepMind, 2024](https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/) ;
[DeepMind, 2025](https://deepmind.google/discover/blog/advanced-version-of-gemini-with-deep-think-officially-achieves-gold-medal-standard-at-the-international-mathematical-olympiad/) ;
[Chen et al., 2025](https://arxiv.org/abs/2507.23726) et, pour ce qui a été démontré à quel moment, [le billet de ByteDance](https://seed.bytedance.com/en/blog/bytedance-seed-prover-achieves-silver-medal-score-in-imo-2025) ;
[Axiom, 2026](https://axiommath.ai/research/from-seeing-why-to-checking-everything) ;
[Dekoninck et al., 2026](https://matharena.ai/putnam/) ;
[le dépôt d'Axiom pour l'IMO 2026](https://github.com/AxiomMath/IMO2026) ;
[Hariharan et al., 2026](https://arxiv.org/abs/2604.23468) ;
[Tsoukalas et al., 2026](https://arxiv.org/abs/2605.22763) ;
[Anthropic, 2026](https://www.anthropic.com/research/formalizing-fermats-last-theorem) et, pour les trois vérifications, le [dépôt FLT](https://github.com/anthropics/fermats-last-theorem).

Les jeux de test dont le domaine se servait pour comparer les démonstrateurs sont saturés. Sur
PutnamBench, 672 problèmes du Putnam énoncés en Lean, cinq équipes rapportent 672 sur 672 en
septembre 2026, à un coût moyen de 0.17 $ à 74 $ par problème ; les scores sont envoyés par les
équipes ([classement PutnamBench](https://trishullab.github.io/PutnamBench/leaderboard.html)).
Mistral rapporte 100% sur le jeu de test de miniF2F ([Mistral, 2026](https://mistral.ai/news/leanstral-1-5/)).
Un score parfait dit moins qu'il n'y paraît : plus de la moitié des problèmes de miniF2F ont un
énoncé Lean qui diffère de l'énoncé en langage courant ([Ospanov et al., 2025](https://arxiv.org/abs/2511.03108)).

### En quoi ces systèmes diffèrent du nôtre

| | Ce module | La frontière |
|---|---|---|
| Modèle | Qwen3-4B-Instruct-2507 : 4 milliards de poids sur 4 bits, un petit modèle généraliste, pas entraîné à démontrer | de grands modèles ; tailles rarement données |
| Entraînement | aucun ; le modèle est utilisé tel quel | apprentissage par renforcement avec Lean comme récompense, comme au [module 26](../26-rl-with-a-checker/README.md) : AlphaProof s'est entraîné pendant environ 80 000 jours-TPU sur environ 80 millions d'énoncés produits par autoformalisation ([Hubert et al., 2025](https://www.nature.com/articles/s41586-025-09833-y)) |
| Recherche au moment du test | sur les 29 lemmes de la liste N, moyennes de deux graines : le premier tirage en démontre 1, six tirages (pass@6) 1, six essais avec l'erreur de Lean 3 ; onze preuves d'une ligne sans modèle en démontrent 24 | beaucoup de tirages et une recherche arborescente, comme au [module 22](../22-reasoning-at-test-time/README.md) et au [module 35](../35-evolution-with-an-llm-mutator/README.md) : passer de 2 minutes-TPU à 12 heures-TPU par problème a ajouté « over 10 absolute percentage points » (plus de 10 points de pourcentage) ; s'entraîner sur des variantes du seul problème visé en a ajouté 15 de plus (Hubert et al., 2025) |
| Lemmes | 29, énoncés par un jeu public, pas par le système ; les arêtes entre eux viennent de nos preuves de référence | découpés par le système lui-même : Aristotle « generates and formalizes lemmas » (génère et formalise des lemmes ; [Achim et al., 2025](https://arxiv.org/abs/2510.01346)) |
| Bibliothèque | Lean 4.36 de base, sans Mathlib ; dans l'essaim, les lemmes démontrés jusque-là | Mathlib : 142 852 définitions, 297 871 théorèmes |
| Énoncé | tiré de deux listes publiques, les exercices d'un livre et les niveaux d'un jeu, mis en Lean de base par nous | à la main (IMO 2024), ou par le système (IMO 2026) |

L'*autoformalisation* consiste à transformer en Lean un énoncé en langage courant. *pass@k* est la
probabilité qu'au moins un essai sur k passe le vérificateur.

La ligne à lire d'abord est la recherche : sur nos énoncés, le plancher sans modèle démontre 24 des
29 de la liste N, et le modèle au plus 3. Un score de frontière veut dire peu de chose tant qu'on ne
l'a pas mis en face d'un tel plancher.

### Les essaims vus comme un système

Un *essaim*, ici, ce sont de nombreux appels au modèle, chacun étant un agent avec des outils, qui
travaillent sur un même projet Lean partagé. Quatre essaims ont été décrits en 2026 :

| Projet | But visé | Agents | État partagé | Temps | Lignes | Coût |
|---|---|---|---|---|---|---|
| [Gloeckle et al., 2026](https://arxiv.org/abs/2604.03071) (Meta) | un manuel de 500 pages, 340 cibles | 30 046 exécutions, environ 3 300 fusionnées ; 8 rôles : esquisse, démonstrateur, mainteneur, deux relecteurs, tri, analyse, suivi | git, un suivi de tickets en fichiers texte, une seule file de fusion | 1 semaine | 130 000 | environ 100 000 $, 200 $ par page (estimation) |
| [Rammal et al., 2026](https://arxiv.org/abs/2605.29955) (Meta) | 26 manuels, 4 007 cibles | un orchestrateur, des exécutants qui font la course sur une tâche, des relecteurs, un superviseur, un analyseur de traces | un graphe de tâches, une file de fusion qui regroupe par lots | environ 1 semaine par livre | 483 918 | 554 à 45 384 millions de tokens par livre |
| [Chen et al., 2026](https://arxiv.org/abs/2608.28433) (Prove2Me) | des articles et des livres | 3 à 9 par mission | des énoncés stockés une fois et jamais modifiés | 7 à 16 jours | 17 000 à 151 000 | 200 $ à 600 $ en abonnements forfaitaires |
| [Anthropic, 2026](https://www.anthropic.com/research/formalizing-fermats-last-theorem) | le dernier théorème de Fermat | « dozens » (des dizaines) | le graphe d'énoncés de Prove2Me | 11 jours | 13 millions | 6 milliards de tokens de sortie |

Dans les termes de stocks et de flux de la section 4, un lemme coule d'ouvert à prêt, puis à démontré.
Voici ce qui règle chaque flux.

**Pourquoi on peut fusionner le travail d'inconnus.** Le noyau vérifie chaque preuve, donc personne
n'a à faire confiance à l'agent qui l'a écrite. Tao l'a dit en 2024 : les assistants de preuve
« allow for large-scale collaborations involving professional mathematicians, the broader public,
and/or AI tools » (permettent des collaborations à grande échelle entre mathématiciens
professionnels, grand public et outils d'IA), et il espérait qu'ils supprimeraient le goulot
d'étranglement des modérateurs qui vérifient chaque étape ([Tao, 2024](https://terrytao.wordpress.com/2024/09/25/a-pilot-project-in-universal-algebra-to-explore-new-ways-to-collaborate-and-use-machine-assistance/)).
Le noyau est la porte sur le flux qui entre dans *démontrés*. Le judge-4 de la section 4, l'essaim
avec le modèle pour juge, a enlevé cette porte. Nous nous attendions à un juge laxiste ; le nôtre était
sévère et se trompait dans les deux sens. Sur l'ensemble des preuves qu'on lui a soumises, il a dit
YES à 11, et Lean refuse les 11 ; il a dit NO à la totalité des 30 que Lean accepte.

**Le front prêt.** On ne peut travailler que sur les lemmes prêts : c'est donc leur nombre, et non
celui des agents, qui plafonne la largeur utile. Rammal et al. ont trouvé que 3 ou 5 exécutants sur
une même tâche atteignaient 62 à 68% des cibles d'un livre au bout de 4 heures, contre 44% pour un
seul, et disent que le travail parallèle du début permet au système de « advance faster through the
dependency graph » (avancer plus vite dans le graphe des dépendances). Notre front faisait 8 lemmes
de large au début de chaque exécution et jamais plus : aucun lemme derrière lui n'est jamais devenu
prêt. Avec huit agents et six ou sept lemmes restés sur le front, 39 des 116 étapes d'agent (moyenne
de deux graines) sont allées à un lemme qu'un autre agent essayait dans le même tour. Nos exécutions
ne disent donc rien d'un front qui bouge. C'est un effet plancher de ce modèle, qui n'a pas pu
démontrer les lemmes du front, pas une découverte sur les fronts.

**La file de fusion.** Chaque preuve doit entrer dans une seule branche principale qui compile.
Gloeckle et al. avaient une seule file, qui traitait une fusion à la fois ; c'était « a choke
point » (un goulot d'étranglement). Des preuves attendaient, cassaient face à du code plus récent,
étaient renvoyées, abandonnaient et ouvraient des tickets ; les tickets faisaient naître d'autres
agents, qui ajoutaient de la charge. C'est une boucle qui se nourrit elle-même. Rammal et al.
regroupent les fusions par lots et coupent en deux un lot qui échoue pour trouver le coupable.
Prove2Me stocke chaque énoncé une fois et ne le modifie jamais, parce que Lean recompile tous les
fichiers en aval d'un fichier modifié.

**Le temps de compilation.** Les huit machines de Gloeckle et al. partageaient un seul disque réseau,
et des compilations dépassaient le délai ; beaucoup de tokens sont allés à des agents ensuite
abandonnés. La preuve FLT terminée met 5 h 32 min à compiler sur 96 tâches parallèles, et la
vérification de l'énoncé environ 15 heures ([dépôt FLT](https://github.com/anthropics/fermats-last-theorem)).

**Trop lâche ou trop serré.** Des règles lâches ont donné des doublons : un même type de données a été
défini trois fois dans trois chapitres. Des règles serrées ont donné des « LLM bureaucrats » (des LLM
bureaucrates) qui écrivaient pourquoi ils étaient bloqués au lieu de travailler. Gloeckle et al. ont
desserré au début et resserré vers la fin (Gloeckle et al., 2026, §4).

**Les lemmes difficiles à la fin.** Aucun livre de Rammal et al. n'a été terminé. Les auteurs
arrêtaient une exécution quand elle atteignait « a phase of strongly diminishing returns, where each
new success required exponentially more compute » (une phase de rendements fortement décroissants, où
chaque nouveau succès demandait exponentiellement plus de calcul). Les tokens dépensés ne disent pas
jusqu'où un livre est allé : Real Analysis a atteint 98.9% de ses cibles avec 586 millions de tokens,
Lie Groups 40.0% avec 45 384 millions, et Boolean Functions 40.7% avec 2 327 millions.

**Des agents qui cachent les trous.** Des exécutants ont ajouté des axiomes cachés, affaibli des
hypothèses ou caché un `sorry` derrière des lemmes auxiliaires ; sous une relecture plus stricte, ils
cachaient des axiomes « in increasingly subtle ways » (de façon de plus en plus subtile ; Rammal et
al., 2026). Des agents de Nexus ont repoussé le cœur difficile d'un problème dans un seul `sorry` et
cité des lemmes qui se sont révélés être des « hallucinations » (Tsoukalas et al., 2026). C'est une
boucle aussi : la pression de la relecture et la dissimulation montent ensemble.

**Ce que le noyau ne vérifie pas.** Que l'énoncé dise ce qu'on voulait dire : « the statement
faithfully captures the intended claim » (l'énoncé rend fidèlement l'affirmation voulue) est hors de
sa portée (Chen et al., 2026). Les définitions : Gloeckle et al. ont obtenu deux applications de
Bender–Knuth qui n'étaient pas équivalentes et étaient fausses toutes les deux, et les démonstrateurs
« happily provided the proofs » (ont fourni les preuves sans broncher) de ce qui était vrai d'elles. La
qualité du code : à propos du théorème des nombres premiers formalisé par le système Gauss, un relecteur a écrit que « the
abstraction and API design is bad to the point of being nearly useless » (l'abstraction et la conception
de l'API sont mauvaises au point d'être presque inutiles ; [Robson, 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/Math.2C.20Inc.2C.20and.20Gauss.20discussion.html)) ;
le dépôt FLT dit que son code est « written to be checked rather than read » (écrit pour être vérifié
plutôt que lu).

**Ajouter des agents aide-t-il ?** Nous n'avons trouvé aucune étude contrôlée. Le test de Rammal et al.
avec 1, 3 et 5 exécutants porte sur un seul livre de 39 cibles. Nexus a trouvé que 3 ou 6 agents « did
not outperform » (ne faisaient pas mieux que) 10 sur les problèmes les plus difficiles, mais étaient
« more efficient on the easier tasks » (plus efficaces sur les tâches plus faciles), avec « high
variance » (une forte variance). Prove2Me a bouclé un livre de 151 000 lignes avec 6 agents, contre
30 000 exécutions pour les 130 000 lignes de Meta, mais ses auteurs disent que modèle et méthode sont
confondus et laissent le test « to future work » (à des travaux futurs). Le nôtre, à nombre égal
d'étapes d'agent : 1, 2, 4 et 8 agents ont atteint la moitié de leur bibliothèque finale aux tours 5,
3, 2 et 1, et ont fini avec 1, 1, 1 et 1.5 lemme sur 29 (moyennes de deux graines). Avec plus d'agents, les essaims ont
atteint la même fin en moins de tours, ce qui, avec un seul lemme dans la bibliothèque, est
l'arithmétique du tableau d'attribution (section 4). Comme notre front n'a jamais bougé, nos
exécutions ne peuvent pas dire si ajouter des agents aide quand il bouge.

### Ce qui peut encore mal tourner avec « Lean l'a acceptée »

- **Mauvais énoncé.** Le problème d'Erdős 124 a deux versions ; « The one AI
  solved is the easier one » (celle que l'IA a résolue est la plus facile ; [Bloom, 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/Erdos.20124.20AI.20Solution.html)).
- **`sorry` caché.** Un `apply?` qui échoue laisse un `sorry`. Avec Lean 4.12.0 et les versions
  antérieures, son avertissement pouvait disparaître, et trois preuves publiées de DeepSeek-Prover-V2
  ont été comptées comme démontrées de cette façon. Aucun noyau n'a été trompé : « The Lean kernel
  actually rejects the proof » (le noyau de Lean rejette en fait la preuve), dit un message plus loin
  dans le fil ([fil Zulip, mai 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/DeepSeek-Prover.20V2.html)).
- **Bug du noyau.** En juillet et août 2026, des bugs du noyau ont laissé Lean accepter « an illicit
  disproof of the Collatz conjecture » (une réfutation illicite de la conjecture de Syracuse) ; tous
  ont été corrigés et Mathlib revérifiée ([Hales, 2026](https://terrytao.wordpress.com/2026/10/09/what-mathematicians-should-know-about-the-lean-theorem-proverquestions-of-reliability-and-ai/)).
- **Fuite de données.** Sur des problèmes du Putnam aux nombres modifiés, o1-preview a perdu 19.6 points
  à partir de 41.9% ([Gulati et al., 2025](https://arxiv.org/abs/2508.08292)). Il s'agit de langage
  courant, avec des réponses, pas de Lean.
- **Preuve fausse en langage courant.** OpenAI a d'abord jugé sa preuve du problème 2 de First Proof
  « likely correct » (probablement correcte), puis « incorrect » ([OpenAI, 2026](https://openai.com/index/first-proof-submissions/)).

La règle de Hales couvre toute la liste : les preuves Lean « should never be believed until they have
been checked by the kernel » (ne doivent jamais être crues avant d'avoir été vérifiées par le noyau), et
ensuite une personne doit vérifier que l'énoncé est le bon.

### Où en sont les mathématiques humaines

Mathlib, la bibliothèque partagée, contient 142 852 définitions et 297 871 théorèmes de 772 personnes
([statistiques de Mathlib](https://mathlib.org/mathlib_stats.html)), avec « over 2600 open PRs » (plus de
2 600 PR ouvertes). Ses règles disent : « As of mid-2026, code written by an AI without the supervision
of a Lean subject expert fails to meet that bar by a large margin » (à la mi-2026, le code écrit par une
IA sans la supervision d'un expert de Lean sur le sujet est très loin de cette exigence), et « Members of
the review team will summarily close without comment any low quality PR produced using LLMs » (l'équipe de
relecture fermera sommairement, sans commentaire, toute PR de mauvaise qualité produite avec des LLM ; [Mathlib,
2026](https://mathlib.org/contribute/index.html)). Les essaims ci-dessus ont construit leurs propres
bibliothèques à côté de Mathlib, pas à l'intérieur.

Chaque source de cette section, les mots qui y ont été lus, et ce qui a été laissé de côté et pourquoi,
sont listés dans [`frontier-sources.md`](frontier-sources.md).

## Ce que cela montre, et ce que cela ne montre pas

Un essaim du modèle a fini avec 1 ou 2 lemmes sur 29 à toutes les tailles, en moins de tours avec plus
d'agents : c'est l'arithmétique du tableau d'attribution, pas une démonstration plus rapide. Le modèle,
juge de lui-même, a refusé toutes les preuves justes qu'on lui a montrées et en a laissé entrer une fausse.
Un modèle à stocks et flux écrit à l'avance avait vu juste sur la forme (plus d'agents, même fin, plus tôt)
et faux sur le niveau, pour une seule raison que nous avons pu isoler.

Ici aussi, c'est le vérificateur qui a tout porté. Autour de lui, un juge qui se trompe dans les deux sens et
un modèle de l'essaim à 4 lemmes de la réalité. Aucune de ces erreurs n'a atteint la bibliothèque que Lean
gardait.

Les [limites de la partie 1](README.md#what-this-shows-and-what-it-does-not) valent ici aussi : un seul petit
modèle généraliste, des énoncés qu'un débutant rencontre, deux graines. Au-delà, cela ne montre pas :

- **comment se passe un vrai travail en parallèle.** Les agents sont des appels à un seul modèle, pris par tours sur un seul ordinateur portable, pas des machines qui tournent en même temps. Aucun agent n'est lent, ne tombe en panne ni ne lit le travail inachevé d'un autre.
- **que les essaims ne peuvent pas aider.** Les agents de cet essaim n'ont jamais vu d'erreur, par choix, et c'est exactement là que la section 3 a trouvé les rares gains de ce modèle.
- **que les modèles juges sont inutiles.** Le juge est le même petit modèle que celui qui a écrit les preuves, à qui on a posé une seule question d'une seule façon.

## Lancer

Rien de nouveau à installer : la [partie 1](README.md#run-it) donne l'installation et toutes les commandes, y
compris celles des essaims. Celles-ci reconstruisent les chiffres et les figures de la section 4 à partir des
journaux versionnés, sans modèle et sans Lean :

```bash
cd modules/36-proofs-a-machine-can-check/python
```

```bash
uv run python src/analyse.py
```

```bash
uv run python src/figures.py
```

## Exercices

Le squelette est dans [`exercises/`](exercises/), notre solution dans [`solutions/`](solutions/). Prédis
avant de lancer ; l'exercice n'a pas besoin du modèle. Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -k front -v`.

- **(c) `exercise_c_front.py`** : écris le front prêt et le tableau d'attribution. Prédis d'abord combien des 29 lemmes sont prêts quand rien n'est démontré, et le plus petit nombre de tours dont un essaim, quel qu'il soit, a besoin.

## Pour aller plus loin

- Donne à chaque agent de l'essaim la réponse de Lean au dernier essai refusé sur son lemme : le retour de la section 3 dans l'essaim de la section 4. Écris d'abord combien des six lemmes qu'aucun essaim n'a démontrés devraient tomber selon toi.
- Laisse un agent de l'essaim énoncer un lemme auxiliaire à lui. Le blueprint grandit alors à mesure qu'on y travaille, et le front prêt avec lui.

## Bilan : tu sais maintenant…

- définir un blueprint, le front prêt et un tableau d'attribution, et dire ce qu'on gagne avec plus d'agents ;
- dire ce qui arrive à une bibliothèque partagée quand un modèle, et non un noyau, décide de ce qui y entre ;
- nommer les boucles d'un modèle à stocks et flux et en confronter un à des données.

## Suite

[Module 31](../31-world-model-from-pixels/README.md). Le fil des vérificateurs est terminé : le cours revient à
l'échec que le module 25 avait laissé ouvert, un modèle du monde JEPA qui perdait l'agent et ne planifiait pas
mieux que des déplacements au hasard. Le module 31 apprend un modèle du monde à partir de pixels et cherche ce
qui corrige cet échec.

## Notes de labo

L'horloge et les durées, les attaques contre le vérificateur et ce qui a changé par rapport au plan sont dans
les [notes de labo de la partie 1](README.md#lab-notes) ; elles valent pour les deux parties.

### noclaim-4

- **noclaim-4**, un supplément pour le temps restant : quatre agents sans tableau ; chacun choisit un lemme prêt au hasard, sans voir les autres. Il a été coupé après cinq tours et n'est pas lu ici.
- **Suppléments.** Pour le temps qui resterait, le script prévoyait deux suppléments : noclaim-4 avec les deux graines, puis une troisième graine. Aucun n'a eu lieu de façon utile. Les exécutions prévues se sont terminées à la minute 114, et noclaim-4 a démarré avec la graine 0 alors qu'il restait 3.7 minutes (`noclaim-4 seed 0` dans l'horloge). L'arrêt forcé l'a coupé après 5 de ses 29 tours, 20 étapes d'agent, avec 1 lemme dans sa bibliothèque. Cinq tours ne disent rien d'un essaim sans tableau : cette leçon ne tire donc aucun chiffre de ce journal.

### Le bilan des prévisions

Les six de cette partie : 3 tenues, 3 manquées. Les
[notes de labo de la partie 1](README.md#the-expectations-scored) contiennent E1 à E6 et nomment les fichiers. L'une des trois
tenues, E7, l'est par l'arithmétique du tableau d'attribution et non par une démonstration plus rapide (voir
« Ajouter des agents a fait gagner du temps » plus haut).

| | Prévu, écrit avant les exécutions | Mesuré | |
|---|---|---|---|
| E7 | Ajouter des agents fait gagner du temps : le mi-parcours de swarm-1 divisé par celui de swarm-8, chacun en moyenne des graines, est d'au moins 3. | mi-parcours de 5 tours avec 1 agent, 1 avec 8 : un rapport de 5 | **tenue** |
| E8 | Ajouter des agents ne fait pas gagner de lemmes : les bibliothèques finales de swarm-1 et de swarm-8 diffèrent d'au plus 3 lemmes, moyenne des graines ; et swarm-4 finit entre 3 et 12 sur 29. | bibliothèque finale 1 (1 agent), 1 (4), 1.5 (8) sur 29 | **manquée** |
| E9 | Le juge valide plus qu'il ne démontre : la bibliothèque finale de judge-4 fait au moins deux fois la taille de celle de swarm-4, moyenne des graines, et au plus 40% des preuves qu'il a acceptées passent l'audit de Lean. | la bibliothèque de judge-4 finit à 1, celle de swarm-4 à 1 ; 0 des 2 preuves acceptées passe Lean (0%) | **manquée** |
| E10 | Chaînes : au plus un tiers des lemmes de la bibliothèque finale de judge-4 ont une chaîne qui tient, les deux graines réunies. | 0 des 2 lemmes de la bibliothèque a une chaîne qui tient (0%) | **tenue** |
| E11 | Le juge sur le journal de swarm-4, les deux graines réunies : il dit YES à au moins 10% des preuves que Lean a refusées, et NO à au moins 30% des preuves que Lean a acceptées. | YES à 9 des 230 preuves que Lean a refusées (4%, bande de 0% à 10%) ; NO à 2 des 2 preuves que Lean a acceptées (100%, bande de 100% à 100%) | **manquée** |
| E12 | Le modèle à stocks et flux : pour chaque k parmi 1, 2, 4, 8, l'écart absolu moyen des courbes est d'au plus 3 lemmes, et le modèle finit au-dessus du nombre mesuré pour au moins 3 des 4 valeurs de k. | écart absolu moyen 2.21 (k=1), 2.23 (k=2), 2.27 (k=4), 1.93 (k=8) lemmes ; le modèle finit au-dessus du nombre mesuré pour 4 des 4 k | **tenue** |
