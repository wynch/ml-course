<!-- i18n: source=README.md sha256=8ebc5910f132 -->
# Module 05 — La bibliothèque transformers : anatomie d'un vrai LLM

Dans le module 04, tu as construit un transformer **à la main** : l'attention,
le flux résiduel, un bloc de décodeur, une boucle d'échantillonnage. ~300 lignes
pour qu'un minuscule char-GPT marmonne du Shakespeare. Ça a marché, et tu sais
maintenant exactement ce que fait chaque ligne.

Ce module est le **pivot**. L'agencement des blocs reste le même, mais tu
arrêtes de l'écrire et tu commences à *t'en servir*. Tu charges un vrai modèle
instruct pré-entraîné de 360 millions de paramètres,
**SmolLM2-360M-Instruct**, en trois lignes de code Hugging Face, puis tu le
démontes : où se trouvent ses paramètres, comment il transforme un vecteur de
960 dimensions en choix du token suivant, comment la température et le top-p (ne
garder que les tokens les plus probables qui couvrent une part `p` de la
probabilité) infléchissent ce choix, à quelle couche il « décide » de sa réponse
(le *logit lens* lit ce que devine chaque couche à travers la tête de sortie ;
la *couche de décision* est celle où la réponse finale prend la première place
et la garde), et comment son espace d'embedding (plongement) sait déjà que July
est un mois et que `def` est du code. Tout est en images, et chaque image vient
du vrai modèle qui tourne sur ton Mac.

**🕹 Interactif :** [Anatomie d'un transformer](../../explorables/05-transformer-anatomy.html) —
regarde une impulsion faire monter un token dans la pile du décodeur, survole
n'importe quel composant pour voir les vraies formes de ses tenseurs, et lis le
logit lens de SmolLM2 couche par couche.

**🧬 Vraies architectures :** [Explorateur d'architectures de LLM](../../explorables/05b-architecture-explorer.html) —
le même bloc dans de vrais modèles, de GPT-2 à 2026, dessiné d'après leurs
configs, avec une source pour chaque nombre.

**✅ Quiz :** [10 questions](../../quizzes/05.html) — teste-toi une fois que tu as démonté SmolLM2.

## Objectifs

À la fin, tu sauras :

- utiliser `pipeline()` pour la génération de texte, l'analyse de sentiment et
  la classification zero-shot (sans exemple), en trois lignes chacune, et
  expliquer ce qu'il cache ;
- charger n'importe quel modèle de langage causal avec `AutoTokenizer` /
  `AutoModelForCausalLM`, parcourir son arbre de modules et dire **où se trouve
  chaque paramètre** ;
- relier le géant au jouet : SmolLM2 garde l'agencement de ton bloc du
  module 04, avec des pièces plus récentes et des nombres plus grands, et
  SmolLM3-3B suit la même recette, en encore plus grand ;
- lire une distribution du token suivant et prédire comment la
  **température**, le **top-k**, le **top-p** et le **min-p** vont la
  remodeler ;
- utiliser le **logit lens** pour regarder une réponse converger couche par
  couche, et trouver la « couche de décision » ;
- disséquer un **template de chat** jusqu'aux tokens spéciaux, et voir l'espace
  d'embedding regrouper les nombres, les mois, les pays et le code ;
- faire tourner tout cela sur **MPS**, et savoir quand MPS n'est *pas* la voie
  rapide.

## Le pivot : trois lignes contre trois cents

Voici maintenant tout ce qu'il faut pour « générer du texte » :

```python
from transformers import pipeline
gen = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M-Instruct")
print(gen([{"role": "user", "content": "One surprising fact about octopuses?"}],
          max_new_tokens=64)[0]["generated_text"][-1]["content"])
```

C'est le même calcul que celui que tu as écrit dans le module 04 : tokeniser,
passer aux embeddings, exécuter N blocs de décodeur, projeter vers les logits,
échantillonner, recommencer. Mais le tokeniseur, les poids, le cache KV (les
clés et les valeurs déjà calculées des tokens passés, gardées en mémoire : chaque
nouveau token demande une seule nouvelle ligne au lieu de recalculer tout le
prompt ; le module 07 en construit un) et la boucle d'échantillonnage sont tous
repliés derrière un seul appel. Le reste de ce module rouvre cet appel, mais avec
un *vrai* modèle à l'intérieur.

## Ce que tu verras

**Devine d'abord.** Les paramètres de SmolLM2 se trouvent dans sa table d'embeddings,
ses couches d'attention et ses MLP. Classe les trois, du plus gros au plus petit, et
note la part du premier.

**Où se trouvent les 361.8M paramètres.** Charge le modèle, parcours ses modules et
fais le total des tenseurs par rôle. Les deux tiers de SmolLM2 sont du **MLP** ;
l'attention n'en fait que ~22% ; la table d'embeddings (partagée avec la tête de
sortie), ~13% (`results/anatomy.json`).
Dans chaque couche, le MLP a trois matrices de 960 × 2 560, alors que la plus grande
des quatre de l'attention fait 960 × 960.

L'agencement est celui de ton bloc du module 04 : normalisation, attention,
addition, normalisation, MLP, addition. Les pièces sont plus récentes :
RMSNorm au lieu de LayerNorm, un MLP SwiGLU à porte au lieu de GELU, des positions rotatives (RoPE)
au lieu d'une table apprise, une attention à requêtes groupées (GQA : 15 têtes de
requête partagent 5 têtes clé/valeur, ce qui réduit le cache KV), et aucun
biais. SmolLM3-3B garde cette recette et retire RoPE d'une couche sur quatre.
Le tableau « Ce qui a changé depuis GPT-2 » du module 04 explique
chaque remplacement. La figure met les trois modèles côte à côte ; la colonne du minuscule char-GPT est le checkpoint versionné du
module 04, 619 776 paramètres.

![budget de paramètres et comparaison des modèles](figures/param_budget.png)

**Un token suivant sans hésitation.** Une passe avant donne des logits sur les
49 152 tokens. Après `"The capital of France is"`, le modèle met **91%** sur
`␣Paris` (`results/sampling.json`). Les ateliers sur l'échantillonnage et sur le
logit lens donnent au modèle du texte brut sans template de chat, comme on le
ferait avec un modèle de base, pour lire la complétion simple du modèle
Instruct ; le template de chat vient plus loin.

![distribution du token suivant](figures/next_token_dist.png)

**La température remodèle les mêmes logits.** Divise les logits par `T` avant le
softmax : un `T` bas resserre la distribution vers le choix glouton (greedy), un
`T` élevé l'aplatit vers le chaos. Rien n'a changé dans le modèle, seulement
notre façon de lire ses scores.

![balayage de la température](figures/temperature_sweep.png)

**Le top-k est un nombre, le top-p un budget, le min-p un rapport.** Pour un
prompt ouvert (`"My favorite color is"`), la distribution est *plate* : une
douzaine de couleurs sont toutes plausibles. `top-k=5` garde toujours exactement
5 tokens ; `top-p=0.8` en garde autant qu'il en faut pour couvrir 80% de la masse
(ici 14). Le top-p **s'adapte** à la confiance du modèle ; le top-k, non. Le
**min-p** (`min_p=0.1`) garde chaque token qui a au moins un dixième de la
probabilité du premier : `␣blue` a 40% ici, donc la barre est à 4% et 5 tokens
passent. Quand le premier token est sûr, la barre monte et presque rien ne
passe ; quand il ne l'est pas, plus de tokens passent. L'échantillonneur par
défaut de llama.cpp l'utilise, et transformers accepte `min_p=`
([Nguyen et al., 2407.01082](https://arxiv.org/abs/2407.01082)).

![top-k face à top-p](figures/topk_topp.png)

**Devine d'abord.** SmolLM2 a 32 couches. Lis chacune comme si elle était la dernière,
sur `"The Eiffel Tower is located in the city of"`. À quelle couche `␣Paris`
arrive-t-il en tête pour la première fois ? Note un nombre.

**Le logit lens : regarde une réponse apparaître.** Prends l'état caché de
chaque couche, fais-le passer par la normalisation *finale* et la tête de sortie, et
regarde quel token il prédirait. Pour
`"The Eiffel Tower is located in the city of"`, les couches du début et du milieu
prédisent n'importe quoi ; la bonne réponse, `␣Paris`, ne saute au rang 1 qu'à la
**couche 27 sur 32** (71%), puis y reste et finit à 98.5%, la sortie même du
modèle (`results/logit_lens.json`). Dans cette lecture, le modèle ne donne aucune
réponse utilisable avant la couche 27. Ne tire pas trop de conclusions de ces
prédictions absurdes : le logit lens lit chaque couche dans les termes de la dernière,
que les premières couches n'utilisent pas. Le tuned lens entraîne une petite
transformation affine par couche et les lit plus fidèlement
([Belrose et al., 2303.08112](https://arxiv.org/abs/2303.08112)).

Un détail du code : dans transformers 5.x, `hidden_states[-1]` est déjà passé
par la normalisation finale, donc `logit_lens.py` l'applique à toutes les lignes
sauf la dernière. Normaliser deux fois la dernière ligne donne 79% là où le
modèle dit 98.5%, et sur `"The capital of France is"`, la réponse bascule vers
`␣located`.

![logit lens](figures/logit_lens.png)

**Un template de chat est exact.** Un modèle instruct a été entraîné avec une
enveloppe précise. `apply_chat_template` la construit ; ici, chaque token est une
case, et les tokens spéciaux de structure (`<|im_start|>`, `<|im_end|>`) sont en
orange. Remarque que `system` / `user` / `assistant` sont des tokens
*ordinaires* : seuls les délimiteurs sont spéciaux.

Les templates ajoutent aussi du texte que tu n'as jamais écrit. Envoie à SmolLM2
un seul message utilisateur, sans message système, et son template insère quand
même un tour système : "You are a helpful AI assistant named SmolLM, trained by
Hugging Face". `build_chat_prompt` et l'application Gradio envoient donc un tour
système que tu n'as jamais tapé. Affiche
`apply_chat_template(..., tokenize=False)` avant de faire confiance à un prompt.

![dissection du template de chat](figures/chat_template.png)

**Le sens est une géométrie.** La matrice d'embedding d'entrée est une carte
apprise. Projette en 2D, avec une PCA, quelques tokens choisis à la main, et les
familles se séparent (nombres, mois, pays, mots-clés de code, couleurs) *avant
qu'une seule couche ne tourne*. Une recherche des plus proches voisins le
confirme : les tokens les plus proches de `July` sont `June`, puis `July` sans
son espace initial, puis `August` et `September`. Un même mot peut correspondre
à deux tokens.

![PCA des embeddings](figures/embedding_pca.png)

## Récupérer le modèle

SmolLM2-360M-Instruct pèse ~700 Mo et se trouve dans ton **cache Hugging Face**
(`~/.cache/huggingface`), jamais dans ce dépôt. Tu peux le télécharger d'avance
avec la commande `hf` :

```bash
hf download HuggingFaceTB/SmolLM2-360M-Instruct
```

…ou laisser le code le récupérer à la première utilisation : l'appel `AutoModel`
ci-dessous le télécharge et le met en cache la première fois, puis le charge
instantanément à chaque fois :

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
```

Son grand frère est
[SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) : ~3.08 milliards
de paramètres, un vocabulaire de 128 256 tokens, entraîné avec un
contexte de 64k, étendu à 128k avec YaRN, et RoPE retiré d'une couche sur quatre
([blog de SmolLM3](https://huggingface.co/blog/smollm3)). Les scripts d'anatomie
et de logit lens tournent dessus si tu changes l'identifiant du modèle. Le
template de chat, lui, ne se transpose pas : il ajoute au tour système un bloc de
métadonnées (date limite des connaissances, date du jour) et un interrupteur de
raisonnement `/think`. (On lit le `config.json` de SmolLM3 pour le tableau
comparatif, mais on ne télécharge **pas** ses poids.)

## Pas-à-pas pratique

Tout se lance depuis le projet uv `python/`. Synchronise une fois :

```bash
cd modules/05-transformers-library/python
```

```bash
uv sync
```

**Premier contact** : génération de texte, sentiment et zero-shot, en appels de
trois lignes. La première exécution télécharge deux modèles spécialisés, dont la
version est fixée dans `pipelines.py` : un modèle de sentiment DistilBERT
(~256 Mo) et `facebook/bart-large-mnli` pour le zero-shot (~1.5 Go) :

```bash
uv run python src/pipelines.py
```

**Anatomie** : parcours l'arbre de modules, affiche le budget de paramètres et
(avec `--figure`) dessine la treemap et la comparaison tiny-GPT/SmolLM2/SmolLM3 :

```bash
uv run python src/anatomy.py --figure
```

**Atelier d'échantillonnage** : distribution du token suivant, balayage de la température, top-k face à top-p et min-p :

```bash
uv run python src/sampling_lab.py --figures
```

**Logit lens** : le tableau de convergence couche par couche et la carte de
chaleur (essaie ton propre `--prompt`) :

```bash
uv run python src/logit_lens.py --figure
```

**Template de chat + embeddings** : dissèque le template, puis projette les
embeddings :

```bash
uv run python src/chat_template.py --figure
```

```bash
uv run python src/embeddings.py --figure
```

**Régénère toutes les figures de ce README** d'un seul coup (~1–2 min sur MPS) :

```bash
uv run python src/figures.py
```

## Le bac à sable Gradio

Discute avec SmolLM2 pendant qu'un panneau de barres montre la distribution du
**premier token de sa réponse** à ton dernier message, après application de la
température, du top-k et du top-p. Bouge un curseur et le panneau se redessine pour le même message : tu
peux donc voir la distribution se resserrer, s'aplatir ou perdre sa traîne :

```bash
uv run python app.py
```

La construction de l'application et un lancement/arrêt sans interface sont testés
dans `tests/test_app.py`, donc les tests ne laissent jamais de serveur tourner.

## Une remarque sur le matériel : MPS n'est pas toujours la voie rapide

Chaque script choisit **MPS** (le GPU d'Apple) automatiquement avec
`get_device()`. Mais l'exercice (c) mesure une surprise : pour ce modèle de 360M
en **décodage glouton, un token à la fois**, le simple **CPU est plus rapide que
MPS** sur cette machine (29.4–32.5 contre 15.7–20.7 tokens/s, passe du prompt comprise ;
`results/tokens_per_sec.json`). Le décodage autorégressif fait un minuscule
produit matriciel par pas, et le surcoût de lancement de kernel à chaque pas sur
MPS (le coût fixe que paie le CPU pour confier chaque petite tâche au GPU) pèse
plus que son avantage de débit avec un lot (batch) de taille 1. MPS gagne sur les
gros travaux *parallèles* (longs prompts, grands lots, entraînement), pas sur les
maigres boucles séquentielles. Mesure, ne suppose pas.

![tokens par seconde](figures/tokens_per_sec.png)

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ;
des solutions de référence vérifiées sont dans [`solutions/`](solutions/). Lance
un exercice depuis `python/` avec `uv run python ../exercises/<file>.py`. Par
défaut, les tests vérifient les solutions de référence. Pour vérifier les
tiennes :

```bash
CHECK=exercises uv run pytest tests/test_solutions.py -v
```

- **(a) `exercise_a_greedy.py`** — implémente le **décodage glouton à la main** à
  partir des logits bruts (argmax, ajouter, recommencer, sans `.generate`), puis
  la variante avec échantillonnage, et confirme que le décodage glouton est
  déterministe et que l'échantillonnage dépend d'une graine.
- **(b) `exercise_b_decision_layer.py`** — utilise les outils du logit lens pour
  trouver la **couche de décision** de trois prompts. Tu verras qu'elle change :
  `"…city of"` → Paris se décide à la couche 27, `"…symbol for gold is"` → Au
  seulement à la toute dernière couche, `"Two plus two equals"` → four à la
  couche 26 (`results/logit_lens.json`).
- **(c) `exercise_c_tokens_per_sec.py`** — implémente le cœur du chronométrage et
  mesure les **tokens/s sur MPS et sur CPU** pour trois longueurs de prompt, ce
  qui produit la figure ci-dessus.

## Lancer tous les tests

```bash
uv run pytest
```

Cette commande charge le vrai modèle et lance de vraies générations, donc elle
prend deux ou trois minutes la première fois.

## Bilan : tu sais maintenant…

- utiliser `pipeline()` pour plusieurs tâches et dire précisément ce qu'il te
  cache par rapport à ton code du module 04 ;
- charger un modèle avec `AutoModelForCausalLM`, parcourir `named_parameters()`
  et dire où se trouvent les paramètres (MLP ≫ attention > embeddings ≫ normalisations) ;
- placer le minuscule char-GPT, SmolLM2-360M et SmolLM3-3B sur un même
  continuum : même agencement, pièces plus récentes, nombres plus grands ;
- partir de logits bruts et raisonner sur la température, le top-k, le top-p et
  le min-p avant de lancer quoi que ce soit ;
- lancer le logit lens et interpréter une couche de décision ;
- lire un template de chat token par token et expliquer pourquoi l'enveloppe
  compte ;
- raisonner sur MPS ou CPU pour une charge de travail donnée au lieu de supposer
  que le GPU gagne.

## Suite

[Atelier 05½](../05a-data-evaluation/README.md) : le module 06 va affiner ce
modèle. Avant de le changer, apprends à dire si un changement l'a rendu
meilleur : séparations des données, métriques, seuils et fuite de données,
construits à la main.

## Liens

- Hugging Face **LLM Course**, chapitre 1 : [Transformer models](https://huggingface.co/learn/llm-course/chapter1)
- Hugging Face **LLM Course**, chapitre 2 : [Using Transformers](https://huggingface.co/learn/llm-course/chapter2)
- Hugging Face **LLM Course**, chapitre 3 : [Fine-tuning a model](https://huggingface.co/learn/llm-course/chapter3)
- Hugging Face **LLM Course**, chapitre 4 : [Sharing models and tokenizers](https://huggingface.co/learn/llm-course/chapter4)
- [Documentation de `transformers`](https://huggingface.co/docs/transformers)
- [Model card de SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- [Model card de SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) — la version « même recette, en plus grand »
