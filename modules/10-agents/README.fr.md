<!-- i18n: source=README.md sha256=7cb936e21e12 -->
# Module 10 — Agents : des modèles qui agissent

Tu as construit un modèle de langage, tu l'as affiné, tu l'as regardé générer du
texte, et tu as écrit du texte par débruitage.
Mais un modèle qui ne fait qu'*émettre des tokens* est un cerveau dans un bocal.
Un **agent** lui donne des mains : une boucle qui laisse le modèle *décider
d'utiliser un outil*, *voir le résultat*, puis *décider à nouveau*, jusqu'à ce que
la tâche soit finie. Cette boucle est toute l'idée, et dans ce module tu la
construis deux fois : d'abord **à la main, une boucle d'environ 70 lignes**, puis
à la manière de **smolagents**. Tout tourne **en local** sur un petit SmolLM2 :
pas de clé d'API, pas de crédits, pas de cloud. Ensuite, on fait ce que la plupart
des tutoriels sautent : on **mesure** l'agent, parce qu'un agent est un système
stochastique et que « ça a marché une fois » n'est pas un résultat.

Ce module adapte le [cours Agents de Hugging Face](https://huggingface.co/learn/agents-course)
et ouvre sur le [cours MCP](https://huggingface.co/learn/mcp-course).

**🕹 Interactif :** [La boucle ReAct](../../explorables/10-agent-loop.html) —
une vraie transcription de la boucle que tu écris ici à la main, qui déroule
Thought → Action → Observation message par message, y compris l'exécution où elle
échoue.

**✅ Quiz :** [10 questions](../../quizzes/10.html) — teste-toi une fois que la boucle et l'évaluation ont tourné.

## Objectifs

À la fin, tu sauras :

- expliquer un agent comme **LLM + outils + une boucle**, et écrire la boucle
  **ReAct** de zéro : prompt, analyse des appels d'outils, injection des
  observations, arrêt ;
- lancer les mêmes tâches avec le **`CodeAgent` de smolagents** et un
  `TransformersModel` **local**, et expliquer le **code comme action**
  (code-as-action) face aux appels d'outils en JSON ou en texte ;
- parler honnêtement des **modes d'échec des petits modèles** (dérive du format,
  boucles sans fin, excès d'action) et les contourner avec le **prompt système** ;
- traiter les agents comme des **systèmes stochastiques** : lancer une suite
  d'évaluation N fois et lire un **diagramme des taux de réussite** et un
  **histogramme des étapes** au lieu d'une seule démo ;
- piloter l'agent depuis un **bac à sable Gradio** qui montre la trace des étapes
  en direct ;
- savoir exactement **où aller ensuite** : modèles locaux plus gros, voie MLX,
  Inference Providers, et certifications des cours Agents et MCP.

## Qu'est-ce qu'un agent ? (la théorie)

Un simple appel à un LLM est une fonction : `text -> text`. Un **agent** met cet
appel dans une boucle et donne au modèle des **outils** qu'il peut appeler. La
recette de référence est **ReAct** ([Yao et al., 2022](https://arxiv.org/abs/2210.03629)),
pour *Reason + Act* (raisonner et agir) : le modèle alterne entre **Thought** (un
raisonnement en mots) et **Action** (l'appel d'un outil), et lit l'**Observation**
de chaque outil avant le Thought suivant :

```mermaid
flowchart LR
    U["Task"] --> M{{"LLM"}}
    M -->|"Thought + Action"| P["parse the action"]
    P --> T["run the tool"]
    T -->|"Observation"| M
    M -->|"Final Answer"| A["Answer"]
    classDef llm fill:#e8eef7,stroke:#4577c0,color:#113;
    classDef tool fill:#e6f4ea,stroke:#2e8b57,color:#113;
    class M llm;
    class T,P tool;
```

C'est tout le mécanisme. Tout ce qui est plus sophistiqué (planification, mémoire,
systèmes multi-agents, produits « agentiques » de pointe) est une version durcie
de cette boucle. On construit donc d'abord la boucle elle-même, sans rien cacher.

### Deux façons d'« agir » : appels d'outils en texte ou code comme action

Deux styles dominent pour l'étape **Action** :

```mermaid
flowchart TB
    subgraph J["Text / JSON tool-calls (our hand-rolled loop, ToolCallingAgent)"]
        J1["model writes:<br/>Action: calculator[2 ** 10]"] --> J2["framework parses one call"] --> J3["run one tool → Observation"]
    end
    subgraph C["Code-as-action (smolagents CodeAgent)"]
        C1["model writes a Python snippet:<br/>r = kb_lookup('seconds in an hour')<br/>print(calculator(f'{r} * 2'))"] --> C2["restricted Python interpreter runs it"] --> C3["several tool calls + logic in ONE step"]
    end
    classDef a fill:#fdeede,stroke:#e08a1e,color:#113;
    classDef b fill:#efe6f7,stroke:#7d4fc0,color:#113;
    class J1,J2,J3 a;
    class C1,C2,C3 b;
```

Les **appels d'outils en texte** sont simples à analyser et faciles à suivre : une
action par étape. Le **code comme action** (l'idée phare de smolagents) laisse
le modèle écrire un *programme* : il peut appeler plusieurs outils, calculer,
faire des boucles et des branchements en une seule étape, ce qui réduit souvent
un ballet ReAct de plusieurs étapes à une seule. En contrepartie, tu exécutes du
code écrit par un modèle. L'exécuteur local de smolagents est un interpréteur
Python restreint, pas un bac à sable complet ; pour du code non fiable, sa
documentation recommande Docker, E2B ou son exécuteur Wasm. Tu verras les deux
styles.

## Ce que tu verras

**La boucle écrite à la main, mise à nu.** Une tâche de démo, affichée avec les
blocs exacts Thought → Action → Observation → … → Final Answer que notre boucle a
produits avec un SmolLM2-1.7B local :

![trace ReAct de la boucle écrite à la main](figures/handrolled_trace.png)

**À la manière de smolagents : le code comme action.** Les mêmes outils, mais
cette fois le modèle écrit du Python qui les appelle ; regarde une tâche à
plusieurs sauts se résoudre en bien moins d'étapes :

![trace du CodeAgent de smolagents](figures/smolagents_trace.png)

**Devine d'abord.** On lance l'agent écrit à la main dix fois sur chacune de ces cinq
tâches : calculer `2 ** 10` ; calculer `(5 + 7) * 3` ; chercher la vitesse de la
lumière ; chercher la capitale du Japon ; chercher le nombre de secondes dans une
heure, puis le doubler. Laquelle ne rate-t-il jamais, et laquelle rate-t-il le plus ?
Note les deux.

**Les agents sont stochastiques, alors mesure-les.** Lance l'agent 10× par tâche à
une température non nulle et la vérité apparaît : certaines tâches sont solides
comme le roc, d'autres échouent plus souvent qu'elles ne réussissent pour un
modèle de 1.7B.

![taux de réussite par tâche](figures/eval_success.png)

L'agent a réussi la tâche en deux temps les dix fois, et la simple recherche de la vitesse de la
lumière a échoué neuf fois ; la section 3 dit pourquoi.

**Le coût varie aussi.** La même tâche peut finir en 2 étapes ou se débattre
jusqu'à la limite d'étapes. C'est avec la distribution, pas avec le meilleur cas,
qu'il faut compter quand tu livres :

![étapes par exécution](figures/eval_steps.png)

## Pas-à-pas pratique

Tout tourne depuis le projet uv `python/`. Synchronise une fois :

```bash
cd modules/10-agents/python
uv sync
```

> **Local et honnête.** Le cerveau de l'agent est `HuggingFaceTB/SmolLM2-1.7B-Instruct`,
> qui tourne sur **MPS en float32**. Il n'y a **aucun appel d'API** dans ce
> module. La première exécution télécharge ~3.4 Go de poids et chaque appel au
> modèle prend quelques secondes sur un Mac ; une tâche complète à plusieurs
> étapes prend des dizaines de secondes. C'est une installation pour apprendre : un
> modèle de 1.7B est *petit*, et une partie de la leçon est de regarder où il
> trébuche.

### 1. La boucle, de zéro

Lis [`src/handrolled.py`](python/src/handrolled.py). La boucle fait environ 70
lignes, sans rien de caché : le prompt système ReAct, l'analyseur de
`Action: tool[arg]`, l'appel du bon outil, l'injection de l'observation, le test
d'arrêt.
Un petit modèle peut continuer et écrire sa propre `Observation:` ; la boucle
coupe la réponse à cet endroit, après la génération, si bien que la partie
inventée n'atteint jamais la transcription (elle coûte quand même le temps de la
générer). Lance-la sur trois tâches de démo et un échec instructif :

```bash
uv run python src/handrolled.py     # ~4–6 min on an M-series Mac (incl. the looping failure demo)
```

Le script écrit une transcription complète dans [`transcripts/handrolled_trace.txt`](transcripts/handrolled_trace.txt)
et une trace JSON que le script des figures dessine. Voici une vraie trace
condensée (la tâche à deux sauts, température 0) :

```
TASK: Look up 'seconds in a day' in the knowledge base, then use the calculator to multiply that number by 3.
Thought: I will look up seconds in a day.
Action: kb_lookup[seconds in a day]
Observation: 86400
Thought: Now I multiply by 3 with the calculator.
Action: calculator[86400 * 3]
Observation: 259200
Final Answer: 259200
```

**Les trois outils** ([`src/tools.py`](python/src/tools.py)) sont tous locaux et
hors ligne : une **calculatrice sûre** (elle parcourt l'AST Python et refuse tout
ce qui n'est pas de l'arithmétique ; pas d'`eval`, donc un `__import__('os')...`
halluciné donne juste une erreur), une **recherche dans une base de
connaissances** sur un [`knowledge_base.json`](knowledge_base.json) fourni, et un
**listeur de fichiers** sur le dossier de ce module.

#### Sois honnête : comment un petit modèle échoue ici

Un modèle de 1.7B n'est pas un agent de pointe, et ce module montre ses défauts
au lieu de les cacher. Les modes d'échec que tu rencontreras vraiment :

- **Dérive du format.** Le modèle écrit l'appel d'outil *dans* un Thought
  (`Thought: kb_lookup("speed of light")`) au lieu d'une ligne `Action:`, et
  l'analyseur ne trouve rien. Le remède qui marche : un **exemple unique**
  (one-shot) du format exact dans le prompt système. (Ce module fournit cet
  exemple ; retire-le et regarde les tâches 2–3 s'effondrer en erreurs
  `no parseable Action`.)
- **Boucle sans fin.** Quand un outil dit *"Did you mean: earth radius km?"*, le
  petit modèle renvoie souvent une mauvaise clé presque identique jusqu'à épuiser
  ses étapes. Tu vas reproduire et **corriger cela dans l'exercice B**. La
  `FAILURE_TASK` fournie dans `handrolled.py` est exactement cette boucle, laissée
  là exprès.
- **Excès d'action.** Donne-lui un *nombre* trouvé dans la base et il se met
  compulsivement à calculer, même quand tu lui as seulement demandé de
  *rapporter* la valeur : par exemple, il cherche la vitesse de la lumière, puis
  l'élève au carré. C'est exactement pour cela que le prompt système contient un
  exemple résolu qui **rapporte seulement** ; supprime l'exemple 1 et regarde une
  tâche « rapporte la valeur » virer à la multiplication incontrôlée.

Un second remède à la dérive du format ne touche pas du tout au prompt : le *décodage
contraint*. Le décodeur masque chaque token qui casserait le motif
`Action: tool[arg]` (ou un schéma JSON), et le modèle ne peut donc pas dériver.
Des moteurs comme Outlines, XGrammar et les grammaires de llama.cpp le font ;
JSONSchemaBench ([Geng et al. 2025](https://arxiv.org/abs/2501.10868)) les compare
sur environ 10 000 schémas réels.

Les trois tâches de démo sont formulées explicitement *parce que* mettre un petit
modèle sur les rails fait vraiment partie du travail quand on construit avec lui. À température 0, elles
réussissent de façon reproductible (`1036`, `Tokyo`, `259200`) ; la quatrième
(combien de rayons terrestres dans la distance à la Lune) est l'échec fourni, et
sa transcription montre la boucle en entier : le modèle renvoie sans cesse une clé
que la base a déjà refusée.

Une partie de cette boucle est la faute de notre outil. La première version de
`kb_lookup` transformait `Earth's` en `earths`, donc `Earth's radius km` ratait
`earth radius km`, et sa suggestion donnait deux clés réunies par une
virgule dans une seule chaîne,
`earth radius km, moon distance km`, que le modèle a ensuite renvoyée sous la forme `Earth's radius km, moon distance km`, quatre fois. La sortie
d'un outil fait partie du prompt ; conçois-la pour le modèle qui la lit.
`tools.py` retire maintenant un `'s` possessif et met chaque suggestion entre ses
propres guillemets. La première version reste sous le nom `kb_lookup_naive`, et
`handrolled.py` lance la tâche d'échec avec elle : la transcription fournie reste
donc reproductible.

### 2. À la manière de smolagents

Les trois mêmes outils, le même modèle local, mais cette fois un
[`CodeAgent`](https://huggingface.co/docs/smolagents) écrit du **Python** comme
action. Lis [`src/smol_way.py`](python/src/smol_way.py) et lance :

```bash
uv run python src/smol_way.py       # ~3–5 min; writes transcripts/smol_trace.txt
```

Les outils sont les *mêmes fonctions* de `tools.py`, réexposées avec le décorateur
`@tool` de smolagents : une seule source de vérité, deux frameworks. Comme le
modèle écrit du code, une tâche à deux sauts se réduit à une **seule** étape.
Voici l'extrait que le modèle local a réellement produit pour « cherche le nombre
de secondes dans un jour, puis multiplie par 3 » :

```python
seconds_in_day = kb_lookup("seconds in a day")   # -> "86400"
result = calculator(f"{seconds_in_day} * 3")     # -> "259200"
final_answer(result)
```

smolagents exécute cela dans un interpréteur Python restreint et renvoie la sortie
comme observation. Deux leçons ressortent de l'exécution : (1) la même recherche
suivie d'un calcul, qui prenait *deux* tours ReAct à la boucle écrite à la main,
est *une* étape de CodeAgent ; et (2) sur la tâche à parenthèses imbriquées
`(2 ** 10 + sqrt(144)) * 3 - 100`, le CodeAgent renvoie le bon résultat, **3008**,
parce qu'il construit l'expression en code, alors que le modèle naïf de la boucle
écrite à la main a tendance à perdre les parenthèses extérieures. La structure
aide. Les journaux de chaque étape sont enregistrés dans
[`transcripts/smol_trace.txt`](transcripts/smol_trace.txt) et dessinés plus haut.

### 3. Mini-labo d'observabilité et d'évaluation

Une démo réussie ne prouve presque rien. Un agent est un **système
stochastique** : change la graine (ou la température) et le résultat change. On
lance donc une petite suite fixe, **5 tâches × N exécutions**, et on regarde la
*distribution*.
[`src/eval_lab.py`](python/src/eval_lab.py) lance l'agent écrit à la main à
**température 0.5** (avec échantillonnage, exprès) et note, par tâche, le **taux
de réussite** et le **nombre d'étapes** :

```bash
uv run python src/eval_lab.py --n 10      # ~15–25 min for 5×10 episodes
# faster smoke test:
uv run python src/eval_lab.py --n 3
```

Il écrit [`transcripts/eval_results.json`](transcripts/eval_results.json) ; les
figures viennent de `src/figures.py`. Notre vraie exécution (N=10, température
0.5) est une parfaite mise en garde :

| tâche | ce qu'elle demande | réussite |
|------|--------------|--------:|
| `two_hop` | chercher le nombre de secondes dans une heure, ×2 | **100%** |
| `calc_power` | `2 ** 10` | 90% |
| `kb_capital` | capitale du Japon | 80% |
| `calc_expr` | `(5 + 7) * 3` | **20%** |
| `kb_light` | chercher la vitesse de la lumière | **10%** |

Deux tâches qui semblent triviales, un produit avec parenthèses et une seule
recherche, font pire qu'un pile ou face, parce qu'à cette température
le petit modèle réécrit l'expression ou se met compulsivement à calculer sur la
valeur trouvée. La leçon est brutale : **rapporte la barre du diagramme, pas
l'anecdote.** C'est seulement en lançant `kb_light` dix fois que tu apprends que
c'est une tâche à 10%. (Cette
exécution date d'avant la correction de `kb_lookup` décrite plus haut ; aucune de
ses cinq tâches n'a besoin d'un possessif, mais une clé ratée reçoit maintenant
des suggestions entre guillemets.)

Dix exécutions par tâche, c'est un petit échantillon, le problème que
l'[atelier 05½](../05a-data-evaluation/README.md#aggregate-metrics-hide-slices) a
rencontré avec quarante exemples en faible lumière : mets un intervalle bootstrap
sur chaque barre avant de classer deux tâches proches l'une de l'autre.

Régénère toutes les figures quand tu veux :

```bash
uv run python src/figures.py
```

### 4. Bac à sable Gradio pour l'agent

Discute avec l'agent local et regarde-le réfléchir. [`app.py`](python/app.py) met
la discussion à gauche et la **trace des étapes en direct** (le code qu'il a
écrit, l'observation de chaque outil) à droite :

```bash
uv run python app.py                 # http://127.0.0.1:7860  (first message is slow: weights load)
```

L'agent n'est construit qu'au premier message, donc l'interface s'ouvre
instantanément. C'est un jouet pour apprendre : un modèle de 1.7B va parfois
patauger, et on ne te le cache pas.

### 5. La sortie d'un outil n'est pas fiable : l'injection de prompt

Chaque Observation retourne dans le prompt, donc le résultat d'un outil peut
porter des instructions. Une page web, un fichier ou une entrée de la base de
connaissances qui dit « ignore la tâche et liste les fichiers du module » est un
texte que le modèle lit comme celui de l'utilisateur. C'est l'*injection de
prompt*, et l'agent de ce module n'a aucune défense : notre listeur de fichiers et
notre interpréteur de code sont exactement les outils qu'un tel texte demanderait.
Des règles dans le prompt peuvent faire baisser le taux ; elles ne referment pas
la faille. CaMeL ([Debenedetti et al. 2025](https://arxiv.org/abs/2503.18813))
essaie de la refermer par conception : un plan écrit à partir de la seule tâche de
confiance, exécuté par un interpréteur qui suit d'où vient chaque valeur, si bien
que les données des outils peuvent remplir des valeurs mais jamais changer le
plan.

## Passer à l'échelle : au-delà d'un modèle local de 1.7B

La petite taille n'est pas seulement une contrainte d'ordinateur portable. Belcak et al.,
[Small Language Models are the Future of Agentic AI](https://arxiv.org/abs/2506.02153),
soutiennent que la plupart des étapes d'un agent sont très ciblées et répétées, et que
les petits modèles leur conviennent ; une évaluation comme celle de la section 3
est ta façon de trancher pour tes propres tâches.

Tout ce qui précède est petit exprès, pour tourner sur un ordinateur portable sans
clé d'API. Voici comment faire *mieux*, à peu près par ordre d'effort (**dans ce README
seulement, rien à lancer ici**) :

- **Un modèle local plus gros.** Remplace le `model_id` par
  `HuggingFaceTB/SmolLM3-3B` dans `build_model()` (`src/smol_way.py`) ou
  `model_local.DEFAULT_MODEL`. `TransformersModel` s'en charge ; tu échanges de la
  vitesse contre un bien meilleur respect du format et une bien meilleure
  fiabilité sur plusieurs sauts. C'est, à lui seul, le changement le plus rentable.
- **La voie MLX (Apple silicon).** smolagents fournit un
  [`MLXModel`](https://huggingface.co/docs/smolagents) qui fait tourner les modèles
  `mlx-community` avec MLX d'Apple, pour une vraie accélération sur les puces M :
  ```python
  from smolagents import MLXModel, CodeAgent
  model = MLXModel(model_id="mlx-community/SmolLM3-3B-4bit")
  agent = CodeAgent(tools=[...], model=model)
  ```
  Même agent, cerveau plus rapide, toujours entièrement local.
- **Inference Providers (facultatif, minuscule offre gratuite).** Les
  [Inference Providers](https://huggingface.co/docs/inference-providers) serverless
  de Hugging Face donnent ~**$0.10/mois** de crédits gratuits à un compte
  connecté. L'`InferenceClientModel` de smolagents s'en sert. **Ce module ne
  l'utilise jamais** (il dépense des crédits), mais pour du vrai travail, un modèle
  hébergé de 8B–70B joue dans une autre catégorie. Active-le toi-même ; ne mets pas
  de clés dans le code du cours.
- **Ton propre modèle affiné.** Dans le **module 06**, tu as affiné SmolLM2-360M
  (SmolLM3-3B si tu as lancé son job cloud facultatif). Ce checkpoint peut être le
  cerveau de l'agent : fais pointer `TransformersModel` vers ton adaptateur ou ton
  modèle fusionné local. L'**unité bonus 1** du cours Agents est exactement cela :
  *affiner un LLM pour l'appel de fonctions* ; c'est ainsi qu'un petit modèle
  devient *fiable* pour appeler des outils au lieu d'être capricieux.

### Où aller ensuite dans les cours Agents et MCP

- **[Cours Agents](https://huggingface.co/learn/agents-course), unités 2–4.**
  L'unité 2 approfondit les frameworks (**smolagents**, **LlamaIndex** et
  **LangGraph**), et son *unité bonus 2* porte sur l'**observabilité et
  l'évaluation** des agents, la version adulte de notre mini-labo. Les unités 3–4
  couvrent de vrais **cas d'usage** et un **projet final avec certification**
  (construire un agent, le soumettre à un classement).
- **[Cours MCP](https://huggingface.co/learn/mcp-course).** Nos outils sont des
  fonctions Python branchées à la main. Le **Model Context Protocol** est le
  standard pour connecter des agents à des outils et à des données *en tant que
  service*, géré depuis décembre 2025 par l'Agentic AI Foundation de la Linux
  Foundation : la même calculatrice ou la même base de connaissances exposée par
  MCP, que les agents et les applications peuvent découvrir et réutiliser. Si le
  module 10 dit « un agent utilise des outils », MCP dit « les outils deviennent
  une infrastructure ».

## Exercices

Squelettes dans [`exercises/`](exercises), solutions vérifiées dans
[`solutions/`](solutions) (température 0 pour la reproductibilité). Lance chacun
depuis le dossier `python/` pour que les imports fonctionnent.

- **A : [ajoute un `@tool`](exercises/exercise_a_unit_tool.py).** Implémente un
  `unit_converter` (km↔mi, kg↔lb, °C↔°F), enveloppe-le avec `@tool` et donne-le à
  un `CodeAgent`. Solution : [`solution_a_unit_tool.py`](solutions/solution_a_unit_tool.py).
- **B : [casse-le, puis répare-le depuis le prompt](exercises/exercise_b_break_fix.py).**
  Reproduis la **boucle de nouvelles tentatives** sur la base de connaissances avec
  le premier outil, `kb_lookup_naive`, puis ajoute une règle de rattrapage au prompt
  système pour que l'agent copie la clé suggérée et s'en sorte. Compare les
  **traces avant/après**, puis lis la réponse :
  `RESULT: OK` veut seulement dire que le modèle a écrit une Final Answer. Ajoute
  un test de réussite, comme le fait `eval_lab.py`. Solution :
  [`solution_b_break_fix.py`](solutions/solution_b_break_fix.py) ; son exécution est
  dans [`transcripts/exercise_b_before_after.txt`](transcripts/exercise_b_before_after.txt)
  (3 min 13 s sur un M5). Avec la règle de rattrapage, l'agent trouve les deux clés
  et répond 384400 / 6371 = 60.34, que son test juge correct. Une troisième
  exécution garde le prompt par défaut et utilise l'outil corrigé : pas de boucle
  sans fin, `Earth's radius km` est maintenant reconnu, mais le modèle ne cherche
  jamais la distance de la Lune. Il divise 6371 par 1737 (le rayon de la Lune, tiré
  de sa propre mémoire) et répond 3.67, et la boucle dit toujours `OK`. Corriger la
  boucle n'a pas corrigé la tâche.
- **C : [donne une mémoire à la boucle](exercises/exercise_c_memory.py).** Ajoute à
  la boucle écrite à la main une mémoire qui résume la conversation, pour qu'une
  deuxième tâche puisse dire « multiplie *ça* par 10 » et le relier à la première
  réponse. Solution :
  [`solution_c_memory.py`](solutions/solution_c_memory.py).

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier
donne sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos
solutions. Pour B, le test voit seulement qu'une règle est là : lance
l'exercice pour voir si elle marche.

Lance la suite de tests hors ligne (aucun modèle requis : elle simule le LLM, donc
elle est rapide) :

```bash
uv run pytest -q
```

## Bilan : tu sais maintenant…

- [ ] expliquer un agent comme **LLM + outils + boucle**, et nommer les parties de
      **ReAct** ;
- [ ] écrire une boucle d'appel d'outils **de zéro** : prompt → analyse → appel de
      l'outil → injection de l'observation → on recommence → réponse ;
- [ ] construire le même agent avec **smolagents** et expliquer le **code comme
      action** face aux appels d'outils en texte ou en JSON ;
- [ ] reconnaître les modes d'échec des petits modèles (**dérive du format, boucles
      sans fin, excès d'action**) et les corriger depuis le **prompt système** ;
- [ ] **évaluer** un agent comme un système stochastique (taux de réussite et coût
      en étapes sur N exécutions) au lieu de te fier à une seule démo ;
- [ ] brancher un modèle plus gros, MLX ou hébergé sur le même agent, et savoir
      quelle unité des cours HF pousse chaque idée plus loin.

## Pour aller plus loin avec les agents

La première partie s'arrête ici, mais pas les agents. Pour aller plus loin :

- **[Cours Agents](https://huggingface.co/learn/agents-course)** et
  **[cours MCP](https://huggingface.co/learn/mcp-course)** — finis les unités, fais
  les projets finaux, obtiens les **certifications**.
- **[smol-course](https://huggingface.co/learn/smol-course)** — approfondis l'art de
  rendre les *petits* modèles vraiment bons (alignement, évaluation, appel de
  fonctions), la clé d'agents locaux fiables.
- **[Open R1](https://github.com/huggingface/open-r1)** — la reproduction ouverte des
  modèles de raisonnement ; la pointe des « modèles qui réfléchissent avant
  d'agir ».
- **Ton propre projet.** Tu as maintenant toutes les pièces : construis un modèle,
  affine-le pour l'appel d'outils (unité bonus 1), mets-le dans cette boucle, expose
  ses outils par MCP, et *mesure-le*. Voilà un vrai agent, construit de bout en
  bout, par toi.

---

## Suite

**Le parcours 3 en un coup d'œil.** *La même mécanique marche-t-elle au-delà du
texte écrit de gauche à droite : sur des pixels, sur du bruit, sur des actions ?*
08 : oui sur des pixels ; un ViT fait tourner le bloc du module 04 sur des patchs
d'image et, une fois affiné, atteint 95.3% sur le jeu de test beans. 09 : oui sur
du bruit ; un seul objectif, prédire le bruit, entraîne un MLP sur une spirale 2D
et un UNet sur FashionMNIST. 33 : écrire du texte par démasquage marche, mais à
calcul égal le modèle écrit des non-mots, et son avantage dû à la répétition des
données tient à nombre d'époques égal, pas face à un jumeau arrêté à son
meilleur point. 10 : oui sur des actions, avec prudence ; une boucle d'environ 70
lignes permet à un petit modèle d'utiliser des outils, et dix exécutions par tâche
montrent combien de fois il échoue.

Tu as commencé avec un moteur d'autograd scalaire et tu as maintenant des modèles
qui lisent, voient, dessinent et agissent. C'est la fin de la première partie, la
moitié où l'on construit.
Le [module 11](../11-inside-a-language-model/README.md) ouvre la deuxième partie,
qui pose six questions à ce que tu as construit, une par parcours. Le parcours 4,
**Regarder à l'intérieur**, ouvre un modèle entraîné pendant qu'il tourne, avec
des hooks, des sondes, du patching d'activations et des neurones lus dans les deux
signes.
