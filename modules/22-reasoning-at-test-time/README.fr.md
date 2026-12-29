<!-- i18n: source=README.md sha256=9c1c26a5e5d1 -->
# Module 22 : Raisonner au moment du test

Un modèle entraîné peut encore gagner en exactitude après l'entraînement, en
dépensant plus de tokens sur chaque question.

**Parcours 8 · Bien utiliser les modèles** pose la question : *Comment tirer plus
d'un modèle entraîné, et comment le rendre moins coûteux à faire tourner ?* Il a
deux moitiés. La première tire plus d'un modèle : ce module dépense plus de tokens
sur chaque question ; le module 34 règle les mots du prompt ; le module 21 ajoute,
par récupération, des faits que le modèle n'a jamais eus. La seconde le rend moins
coûteux : le module 23 réduit un modèle entraîné et mesure ce que coûte chaque
coupe ; le module 28 entraîne avec peu de bits dès le départ, et arrondit le cache
KV. Lis-les dans cet ordre, 22, 34, 21, 23, 28, qui n'est pas celui de leurs numéros.

Ce module mesure trois façons de dépenser des tokens, puis ce que l'entraînement
ajoute, sur les mêmes 200 problèmes de maths d'école primaire et le même petit modèle :

1. **Chaîne de pensée** (chain of thought) : laisser le modèle écrire ses étapes avant la réponse, face à la réponse seule.
2. **Autocohérence** (self-consistency) : échantillonner n réponses et garder la plus fréquente, pour n = 1 à 8.
3. **Best-of-n** (garder la meilleure de n) : laisser le modèle noter ses propres échantillons et garder le meilleur ; l'exactitude face aux tokens dépensés.
4. **Ce qu'ajoute un entraînement à la o1** : un paragraphe, pas de code.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
et chaque exactitude d'un fichier de générations en cache dans
[`results/generations/`](results/generations/). L'analyse ne lance jamais le
modèle ; elle lit ces fichiers.

**Quels chiffres viennent du modèle à 4 bits : tous.** Chaque réponse, chaque vote
et chaque note vient ici de `mlx-community/Qwen3-1.7B-4bit` : Qwen3-1.7B avec ses
poids arrondis à 4 bits (16 niveaux par poids ; le
[module 23](../23-compression/README.md) mesure ce que cela coûte), lancé avec
MLX, mode de réflexion (thinking mode) coupé. Des poids en pleine précision, un modèle
plus grand ou le mode de réflexion activé donneraient d'autres chiffres. Lis chaque
chiffre comme « ce qu'a fait ce modèle de 1.7B à 4 bits », pas « ce que fait Qwen3 ».

**🕹 Interactif :** [Raisonner au moment du test](../../explorables/22-reasoning-at-test-time.html) :
parcours les vraies réponses, huit échantillons par problème, fais glisser n et
regarde bouger le vote et les courbes d'exactitude.

**✅ Quiz :** [10 questions](../../quizzes/22.html) : teste-toi une fois les quatre sections lues.

## Objectifs

À la fin, tu sauras :

- interroger un modèle de chat avec des exemples résolus et lire un nombre dans sa réponse ;
- dire ce que la chaîne de pensée fait gagner sur un benchmark de maths, et ce qu'elle coûte en tokens ;
- appliquer l'autocohérence et lire sa courbe, et dire pourquoi « au moins un des n est juste » en est le plafond ;
- utiliser un modèle comme son propre correcteur, et dire ce que valent ses notes ;
- comparer des méthodes à nombre de tokens égal plutôt qu'à n égal ;
- dire ce que le raisonnement appris par renforcement ajoute et que l'échantillonnage au moment du test ne peut pas donner.

## Mise en place

Régénérer les réponses prend environ 32 minutes sur un Mac à puce Apple, par
morceaux de moins de cinq minutes ; tout le reste lit les réponses en cache et
n'a besoin d'aucun modèle. Chaque chiffre vient ici du GPU, avec MLX. Ce qu'il faut
installer, les durées et la mémoire sont au début de [Lancer](#lancer) ; une
comparaison des sorties du GPU et du CPU et une vérification de la reproductibilité
sont dans les [notes de labo](#notes-de-labo).

## Le prompt

Chaque condition montre au modèle les mêmes 8 exemples résolus, sous forme de tours
de chat. C'est le prompt few-shot (avec quelques exemples) du
[module 20](../20-in-context-learning/README.md), avec des solutions détaillées là où
le module 20 avait des étiquettes :

```
user:      Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. ...
assistant: Natalia sold 48/2 = 24 clips in May.
           Natalia sold 48+24 = 72 clips altogether in April and May.
           The answer is 72.
...        (7 more)
user:      Question: <the test problem>
assistant: <think>

           </think>

```

Avant de répondre, Qwen3 peut écrire, entre `<think>` et `</think>`, un bloc de
raisonnement que les applis de chat replient. Nous le coupons : `apply_chat_template(...,
enable_thinking=False)` ferme le bloc à vide, donc tout le raisonnement de ce module
est bien visible. Les exemples passent une seule fois dans le modèle ; chaque
problème réutilise leurs clés et leurs valeurs (le cache KV du module 07).

**Lire la réponse.** `gsm8k.extract` prend le nombre qui suit le dernier
« the answer is » ; s'il n'y en a pas, le dernier nombre de la réponse. Nous avons
écrit 50 réponses à la main, avec le résultat que chacune doit donner, avant toute
génération ; les 50 passent (`tests/test_extract.py`). Le modèle ignore le plus
souvent le format des exemples : seules 8 des 200 réponses gloutonnes mettent un nombre
après « answer is », donc les scores reposent sur la branche du dernier nombre. Les
autres finissent en markdown, « **Answer:** $18 » ou « \boxed{4} », ce que lit la
branche du dernier nombre.

## 1 · Chaîne de pensée

Deux conditions en décodage glouton (greedy : toujours le token le plus probable) :

- **réponse seule** : les exemples finissent par « The answer is 72. », sans étapes ;
- **chaîne de pensée** : les exemples montrent leurs étapes ; la réponse peut aller jusqu'à 256 tokens.

Les exemples à réponse seule n'ont pas suffi : dans une première exécution, les 200
réponses se sont quand même mises à raisonner (« Let's break down the problem… ») et ont
épuisé leurs 16 tokens. La réponse seule commence donc maintenant par « The answer is »,
écrit par nous, et le modèle n'a plus qu'à donner le nombre.

**Devine d'abord.** Réponse seule, ou étapes d'abord : combien des 200 problèmes
chacune réussira-t-elle ?

![Réponse seule face à la chaîne de pensée ; longueurs des chaînes gloutonnes](figures/cot.png)

| Condition | Exactitude | Tokens écrits par problème |
|---|---|---|
| Réponse seule, commence par « The answer is » | 15.0% | 13 |
| Chaîne de pensée, gloutonne | **61.5%** | 189 |

La chaîne de pensée a juste sur 99 problèmes où la réponse seule a faux, et faux sur 6
où la réponse seule a juste. C'est dans les étapes qu'un modèle de cette taille fait ses
calculs : forcé de donner d'abord un nombre, il n'a nulle part où travailler.

**Le plafond de tokens.** Le modèle écrit de longs textes en markdown (titres, gras, LaTeX), si
bien que 57 des 200 réponses gloutonnes atteignent le plafond de 256 tokens en pleine
solution (le pic du panneau de droite). Les réponses terminées sont justes 116 fois sur
143 (81%) ; les réponses coupées, 7 fois sur 57, quand le dernier nombre écrit se trouve
être la réponse. Nous avons fixé ce plafond avant l'exécution et nous l'avons gardé ; un
plafond plus haut relèverait probablement toutes les exactitudes de ce module.

## 2 · Autocohérence

Wang et al. (2022), [Self-Consistency Improves Chain of Thought
Reasoning](https://arxiv.org/abs/2203.11171) : échantillonne plusieurs chaînes à une
température supérieure à 0, lis la réponse de chacune, garde la plus fréquente. Des
chaînes fausses différentes tendent à finir sur des nombres faux différents, alors que
les chaînes justes s'accordent.

Chaque problème a reçu 8 échantillons à température 0.7, avec le même prompt. Une réponse
sans nombre ne vote pas ; une égalité va à la réponse apparue en premier. Le choix des
n échantillons qui votent change le résultat, donc la courbe fait la moyenne sur les
C(8, n) façons de les choisir.

**Devine d'abord.** Combien de points un vote sur 5 échantillons ajoutera-t-il aux 61.5%
du décodage glouton ?

![Exactitude selon n : le vote, son plafond, un seul échantillon](figures/vote.png)

| n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Vote majoritaire, moyenne sur les sous-ensembles | 61.1% | 61.1% | 64.3% | 66.2% | 67.2% | 68.2% | 68.4% | 69.5% |
| Au moins un des n est juste (plafond) | 61.1% | 69.5% | 73.5% | 75.9% | 77.5% | 78.5% | 79.3% | 80.0% |

Le décodage glouton obtient 61.5%. Un échantillon à température 0.7 obtient 61.1% en
moyenne, et les 8 tirages vont de 58.5% à 65.0% : échantillonner, à lui seul, coûte peu
ici. Deux échantillons ne votent pas mieux qu'un seul, parce qu'une égalité 1–1 va au
premier. À partir de trois, les gains diminuent, mais pas régulièrement : +3.2 points de
2 à 3, +1.9 de 3 à 4, puis environ un point ou moins par échantillon (+0.2 de 6 à 7, +1.1
de 7 à 8).

**Un test fixé avant l'exécution.** Nous avons écrit, avant toute génération, qu'un vote
sur les 5 premiers échantillons devrait battre le décodage glouton de 3 à 10 points. Il
obtient 69.0% contre 61.5% : +7.5 points. Sur les 27 problèmes où ils diffèrent, le vote
en gagne 21 et en perd 6 (test des signes exact, p = 0.006). C'est un seul modèle, 200
problèmes et une seule graine par problème, et le plafond de 256 tokens coupe en pleine
solution 57 réponses gloutonnes et 465 des 1 600 échantillons, ce qui tire probablement
les deux chiffres vers le bas ; cela dit que le gain est réel dans ce cadre, pas quelle
est sa taille ailleurs.

**Le plafond du vote.** Un vote ne peut choisir qu'une réponse donnée par un échantillon.
Sur 80% des problèmes, au moins un des 8 échantillons est juste ; le vote, lui, a juste sur
69.5% des problèmes. L'écart, 10.5 points, ce sont des réponses justes qui ont perdu le vote. Sur les 20%
restants, aucun vote n'y peut rien. Brown et al. (2024) appellent ce plafond la
**couverture** (coverage) : sur quatre ordres de grandeur du nombre d'échantillons, elle a continué de
croître, alors que les votes majoritaires et les modèles de récompense se tassaient.

**L'accord comme indice de confiance.** La part des échantillons derrière la réponse gagnante dit à
quel point s'y fier :

| Plus grand groupe parmi les 8 | Problèmes | Vote juste |
|---|---|---|
| les 8 sont d'accord | 83 | 81 |
| 6 ou 7 | 34 | 26 |
| 4 ou 5 | 33 | 19 |
| 3 ou moins | 50 | 13 |

## 3 · Best-of-n avec le modèle comme son propre correcteur

Un **vérificateur** donne un score à chaque échantillon, et best-of-n garde le meilleur.
De très bons résultats viennent d'un vérificateur séparé et entraîné (Cobbe et al., 2021) ou
d'un modèle de récompense qui note chaque étape (Lightman et al., 2023). Nous en utilisons une
version bon marché : le même modèle, à qui on demande dans un nouveau chat si un échantillon est
correct. Un signal moins cher encore se passe de second prompt : les probabilités que le
modèle donne à ses propres tokens pendant qu'il écrit l'échantillon (Kang et al., 2025 ;
Fu et al., 2025). Nos échantillons en cache ne les contiennent pas, donc ce module ne peut
pas le tester.

```
Here is a math word problem and a proposed solution.
Problem: ...
Proposed solution: <the sample>
Is the proposed solution correct, including its final answer? Reply with only Yes or No.
```

Nous ne lisons aucune réponse ; nous lisons les probabilités de « Yes » et de « No » comme
token suivant et prenons le **log-odds** (logarithme du rapport des deux probabilités),
log P(Yes) − log P(No) : combien de fois Yes est plus probable que No, sur une échelle
logarithmique. (P(Yes) / (P(Yes) + P(No)) donne le même ordre, mais s'arrondit à 1.0 pour
602 des 1 600 échantillons.)

Le correcteur dit Yes à presque tout : « Yes » est son token le plus probable pour 1 587
échantillons, « No » pour 4. Comme juge, il ne sert à rien. Comme classement, il contient un
certain signal : les échantillons justes ont un log-odds médian de 14.6, les faux de 10.9,
et un échantillon juste tiré au hasard passe devant un faux tiré au hasard dans 82% des cas.
Cette part est l'**AUC** (aire sous la courbe ROC) : 0.5, c'est le hasard, 1 un classement
parfait ; ici, 0.82.

![Exactitude selon les tokens écrits ; log-odds du correcteur pour les échantillons justes et faux](figures/cost.png)

| n | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Vote majoritaire | 61.1% | 61.1% | 66.2% | 69.5% |
| Best-of-n, autocorrigé | 61.1% | 65.4% | 68.1% | 70.5% |
| Vote pondéré par P(Yes) / (P(Yes) + P(No)) | 61.1% | 65.1% | 67.8% | 70.0% |
| Tokens écrits par problème, échantillons 1 à n | 188 | 382 | 762 | 1,517 |

Les trois exactitudes sont des moyennes sur tous les sous-ensembles de taille n. Best-of-n
devance le vote simple à chaque n à partir de 2, de 4.3 points à n = 2 et de 1.0 à n = 8. À
n = 2, il départage les égalités du vote avec la note. Le vote pondéré se place entre les deux.

**Compter les tokens.** Le panneau de gauche met toutes les méthodes sur un même axe : les
tokens que le modèle écrit par problème. La chaîne de pensée coûte environ 14 fois la
réponse seule et ajoute 46.5 points. Le ×8 suivant en tokens, d'une chaîne à huit, ajoute
environ 8 points. Best-of-n fait aussi relire chaque échantillon au modèle pour le noter,
environ 298 tokens par échantillon ; lire coûte moins cher qu'écrire, puisque le modèle
traite un prompt en une seule passe, mais ce n'est pas gratuit, et le panneau de gauche n'en
tient pas compte.

**Ce que cela montre, et ce que cela ne montre pas.** Sur ce modèle et ces 200 problèmes,
plus de tokens au moment du test ont fait gagner de l'exactitude, avec des rendements qui
baissent quand n grandit. Cela ne montre pas que l'ordre des trois méthodes tient ailleurs :
à n = 8, les écarts entre le vote, le vote pondéré et best-of-n sont de 0.5 à 1 point, soit
1 à 2 problèmes sur 200. Un correcteur qui note ses propres réponses et dont le token le plus probable est « Yes » pour
1 587 échantillons sur 1 600 (et qui place Yes au-dessus de No pour 1 596) tromperait
quiconque lirait sa réponse au lieu de ses probabilités.

## 4 · Ce qu'ajoute un entraînement à la o1

Tout ce qui précède laisse les poids tranquilles : le modèle raisonne tel que
l'ont laissé le pré-entraînement et l'entraînement à suivre des instructions, et nous
échantillonnons par-dessus. Pour les modèles de raisonnement, c'est le raisonnement
lui-même qu'on entraîne. DeepSeek-R1 (2025) publie sa recette : le modèle écrit de longues chaînes, une règle
vérifie la réponse finale (juste ou fausse, comme le fait notre regex) et la présence du
raisonnement entre des balises think, et l'apprentissage par renforcement rend plus probables
les chaînes qui finissent juste (le module 24 construit l'apprentissage par renforcement de
zéro ; le module 17 traite l'apprentissage à partir de préférences). Dans R1-Zero, la version
entraînée par renforcement seul, les chaînes s'allongent pendant l'entraînement et se mettent
à revenir sur des étapes précédentes, alors qu'aucune récompense ni aucun prompt ne demande l'un ou l'autre.
R1 lui-même ajoute quelques milliers d'exemples écrits avant cet entraînement. Il repart
ensuite du modèle de base et l'affine sur environ 800 000 exemples, dont trois sur quatre sont des chaînes écrites par son modèle entraîné et gardées parce qu'elles finissaient
juste, et ajoute des récompenses de préférence dans une dernière phase d'apprentissage par
renforcement. OpenAI décrit o1 (2024) comme entraîné par renforcement à grande échelle, et
donne peu de détails.

Ce qu'ajoute un tel entraînement est débattu. Yue et al. (2025) trouvent qu'un modèle entraîné
ainsi résout plus de problèmes en un seul essai, mais que son modèle de base, sans cet
entraînement, en résout plus quand on lui accorde beaucoup d'essais : c'est pass@k à grand k,
le plafond « au moins un des n est juste » de la section 2. Selon cette lecture,
l'entraînement rend surtout plus probables les bonnes chaînes du modèle de base, plutôt que
d'en enseigner de nouvelles. Liu et al. (2025) trouvent que l'autovérification est déjà présente
dans le modèle de base avant l'entraînement, et que l'allongement des chaînes est en partie un
artefact de la règle d'entraînement. Shao et al. (2025) font gagner 21.4 points sur MATH-500 à
un modèle de maths Qwen2.5 avec des récompenses aléatoires, contre 29.1 avec les vraies ;
d'autres familles de modèles n'ont pas progressé de cette façon, et ce module utilise un modèle
Qwen. De plus, une chaîne écrite n'est pas toujours ce qui a mené à la réponse (Chen et al.,
2025). Le mode de réflexion de Qwen3, que nous avons coupé, vient d'un entraînement de ce type
pour ses plus grands modèles ; son rapport dit que les petits, dont le 1.7B, l'ont appris par
distillation à partir des grands. Les deux approches se combinent : un modèle entraîné à
raisonner peut encore gagner grâce aux votes et aux vérificateurs.

## Lancer

```bash
cd modules/22-reasoning-at-test-time/python
```

```bash
uv sync
```

| Besoin | Taille | Où |
|---|---|---|
| `mlx-community/Qwen3-1.7B-4bit`, révision `3b1b1768` | 923 Mo | cache Hugging Face, à la première exécution de `generate.py` |
| `openai/gsm8k`, config `main`, révision `740312ad` : parquet de test et d'entraînement | 0.4 Mo + 2.3 Mo | cache Hugging Face, à la première exécution de `generate.py` |
| Les générations en cache | 1.4 Mo | versionnées : `results/generations/` |

GSM8K (Cobbe et al., 2021, licence MIT) contient des problèmes à énoncé de niveau école primaire,
chacun avec une solution détaillée qui finit par `#### <number>`. Nous prenons les 200
premiers problèmes de test dans l'ordre du fichier, et les 8 premiers problèmes
d'entraînement comme exemples résolus. Qwen3-1.7B est sous licence Apache-2.0. MLX est la
bibliothèque de tableaux d'Apple ; `mlx-lm` y fait tourner des modèles de langage. Il faut
un Mac à puce Apple pour régénérer les réponses de ce module ; l'analyse, les figures, les
exercices et les tests n'ont besoin d'aucun modèle.

**Le garde-fou du portable.** MLX n'a pas de plafond de mémoire comme le watermark MPS de
torch, donc les scripts se contentent de mesurer : le temps écoulé, le pic de RSS du
processus, et le pic de mémoire Metal selon MLX (`mx.get_peak_memory`). La génération tourne
par morceaux de cinq minutes au plus, chacun reprenant là où son fichier s'arrête :

| Script | Minutes | Pic RSS | Pic Metal |
|---|---|---|---|
| `src/generate.py`, les quatre étapes, 11 morceaux | 31.9 en tout, morceau le plus long 4.6 | 1.70 Go | 3.95 Go (échantillonnage, 8 réponses à la fois) |
| `src/analyse.py` | moins de 0.1 | 0.03 Go | 0 |
| `src/device_check.py` | 3.87 | 1.71 Go | 1.21 Go |

D'après `results/analysis.json` (`generation_log`) et `results/device_check.json`. Le nombre
de morceaux compte une exécution à réponse seule que nous avons jetée (la section 1 dit
pourquoi). Mesuré sur un Apple M5 avec 16 Go, MLX 0.32.4, mlx-lm 0.32.2.

Reconstruis tous les chiffres et toutes les figures à partir des générations en cache, sans
modèle :

```bash
uv run python src/analyse.py --figures
```

Redessine les figures, ou réécris le bloc de données de l'explorable :

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

Régénère les réponses (environ 32 minutes de génération par morceaux ; supprime d'abord le
fichier d'une étape pour la reprendre à zéro, et lance chaque étape jusqu'à ce qu'elle
affiche `"remaining": 0`) :

```bash
uv run python src/generate.py direct
```

```bash
uv run python src/generate.py greedy
```

```bash
uv run python src/generate.py sample
```

```bash
uv run python src/generate.py verify
```

La comparaison du GPU au CPU :

```bash
uv run python src/device_check.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer, et aucun n'a besoin du modèle : ils lisent les résultats versionnés.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_extract.py`** : écris le lecteur de réponses. Le test le lance sur les
  50 réponses écrites à la main et sur les 1 800 réponses en cache, et le compare à
  `src/gsm8k.py`.
- **(b) `exercise_b_vote.py`** : écris le vote avec sa règle d'égalité, et son exactitude
  moyenne sur tous les sous-ensembles de n échantillons. Le test compare ta courbe à
  `results/analysis.json`.
- **(c) `exercise_c_best_of_n.py`** : écris best-of-n et le vote pondéré à partir des notes
  en cache. Prédis d'abord lequel bat le vote simple à n = 8.

## Tests

```bash
uv run pytest
```

64 tests, moins d'une seconde, sans modèle. Ils vérifient le lecteur de réponses sur les 50
réponses connues, nos solutions face à `src/`, `results/analysis.json` face à une nouvelle
lecture des générations en cache, le budget du portable, et l'explorable face aux résultats.

## Pour aller plus loin

- Active le mode de réflexion (`enable_thinking=True`) et relève le plafond de tokens : les réponses
  deviennent bien plus longues, et l'exactitude devrait bouger. Garde chaque morceau sous
  cinq minutes.
- Remplace le correcteur par un autre modèle, ou demande-lui de noter étape par étape.
- Le budget forcé (budget forcing ; s1, Muennighoff et al., 2025) : avec le mode de réflexion
  activé, coupe le bloc à une longueur fixe, ou ajoute « Wait » quand le modèle essaie de
  s'arrêter, et regarde l'exactitude selon les tokens.
- Lance la même chaîne de scripts sur `mlx-community/Qwen3-4B-Instruct-2507-4bit`, pour voir
  si le vote fait gagner moins à un modèle plus fort.

## Bilan : tu sais maintenant…

- dire pourquoi l'exactitude de la réponse seule est si basse pour un petit modèle, et ce que coûte la chaîne de pensée ;
- lire une courbe d'autocohérence et son plafond, et dire pourquoi n = 2 n'ajoute rien avec notre règle d'égalité ;
- dire pourquoi un correcteur qui répond Yes à tout peut quand même classer des échantillons ;
- comparer des méthodes utilisées au moment du test à nombre de tokens égal ;
- dire ce qu'un plafond fixe de tokens fait au score d'un modèle bavard ;
- dire ce que le raisonnement appris par renforcement change et que l'échantillonnage ne peut pas changer, et pourquoi l'ampleur de ce qu'il ajoute est débattue.

## Suite

[Module 34](../34-prompts-as-parameters/README.md). Ce module gardait le prompt fixe et
dépensait plus de tokens sur chaque question ; le module 34 garde le modèle fixe et entraîne
l'instruction elle-même.

## Liens

- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) (2021), GSM8K et best-of-n avec un vérificateur entraîné
- Wei et al., [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) (2022)
- Wang et al., [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) (2022)
- Lightman et al., [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (2023)
- Snell et al., [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) (2024)
- OpenAI, [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) (2024)
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- Brown et al., [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787) (2024)
- Kang et al., [Scalable Best-of-N Selection for Large Language Models via Self-Certainty](https://arxiv.org/abs/2502.18581) (2025)
- Fu et al., [Deep Think with Confidence](https://arxiv.org/abs/2508.15260) (2025)
- Muennighoff et al., [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) (2025)
- Yue et al., [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (2025)
- Liu et al., [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (2025)
- Shao et al., [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947) (2025)
- Chen et al., [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) (2025)
- Qwen Team, [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (2025)
- [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) · [mlx-community/Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notes de labo

### GPU contre CPU

Une passe avant sur les 32 premiers tokens du premier problème de test,
les mêmes tokens sur le GPU puis sur le CPU, avec MLX. Tel que le module fait tourner le
modèle, avec des activations en bfloat16, les logits diffèrent d'au plus 9.3 (moyenne 1.08 ;
ils vont de −20 à 36.8), et le token le plus probable est le même à 17 positions sur 32.
Une fois le calcul converti en float32, avec les mêmes poids à 4 bits, les deux appareils
s'accordent à 0.06 près et sur les 32 positions. L'exécution du GPU en bfloat16 reste à moins de 0.85 de son
exécution en float32, là encore avec accord sur les 32 positions ; c'est l'exécution du CPU en
bfloat16 qui dérive (9.3 par rapport à sa propre exécution en float32). La cause est le kernel
CPU de MLX pour le produit matriciel à 4 bits : sur une couche, son erreur en bfloat16 est
égale, jusqu'à la cinquième décimale, à celle d'un produit numpy qui arrondit en bfloat16 chaque étape de
la somme courante (0.352, contre 0.043 pour le kernel GPU). Ce kernel est aussi lent : la
passe CPU en bfloat16 prend presque quatre minutes pour 32 tokens. Tous les chiffres de ce
module viennent du GPU. Dans `results/device_check.json`.

### Reproduire

`generate.py` est déterministe en décodage glouton : nous avons supprimé les 5
dernières réponses de la condition « réponse seule » et les 3 dernières réponses gloutonnes, nous l'avons relancé, et nous
avons obtenu les mêmes octets. On retrouve les mêmes échantillons avec la même version de MLX,
puisque le lot de 8 de chaque problème a sa propre graine.

### Un lecteur de réponses moins strict

Une vérification moins stricte, que nous avons écrite après avoir lu les réponses (le premier
nombre après la dernière occurrence du mot « answer »), contredit la règle sur 1 réponse gloutonne terminée, où les deux
lectures sont fausses ; sur les 1 600 échantillons, elle en ferait passer 3 de faux à juste et 1
de juste à faux.
