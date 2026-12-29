<!-- i18n: source=README.md sha256=1a37a5dfb51c -->
# Module 06 — Fine-tuning : approprie-toi le modèle

*Dans le module 05, tu as démonté un transformer pré-entraîné et tu l'as regardé
générer. Ici, tu changes son comportement.* Tu fais le **fine-tuning
supervisé (SFT)** d'un petit modèle instruct (un modèle de base déjà passé par un
fine-tuning, ou affinage, pour suivre des instructions dans une conversation) avec
un adaptateur **LoRA**, en entraînant moins de **3% des poids** ; tu regardes une
vraie courbe de perte descendre sur le GPU de ton Mac ; et tu produis des preuves
**avant/après** que la voix du modèle a vraiment bougé. Puis deux autres voies :
**MLX**, la pile native d'Apple, qui entraîne le même modèle ~7× plus vite, et une
voie **cloud**, pour louer un GPU quand ton Mac ne suffit plus.

Ce module adapte le [smol-course](https://huggingface.co/learn/smol-course) de
Hugging Face et le [chapitre 11 du cours LLM](https://huggingface.co/learn/llm-course/chapter11).

**🕹 Interactif :** [Rang faible : ce que LoRA entraîne vraiment](../../explorables/06-lora-rank.html) —
déplace le curseur du rang et regarde le vrai ΔW entraîné de ce module se
reconstruire à partir de 7 directions singulières, alors que le poids gelé auquel
il s'ajoute en demande 15.

**✅ Quiz :** [10 questions](../../quizzes/06.html) — teste-toi une fois l'adaptateur entraîné.

## Objectifs

À la fin, tu sauras :

- Expliquer l'**objectif du SFT** (l'entropie croisée du token suivant sur des
  paires instruction/réponse choisies avec soin) et ce qui le distingue du
  pré-entraînement.
- Expliquer **pourquoi LoRA marche** (le *faible rang intrinsèque* de la mise à
  jour) et où il cesse de marcher ; lire sur un graphique le budget de
  paramètres « tu entraînes X% ».
- Lancer un **vrai SFT avec LoRA** de SmolLM2-360M-Instruct à l'aide du `SFTTrainer`
  de TRL + `peft` sur ton Mac, le suivre avec **trackio** en mode local, et
  tracer la perte.
- Produire des générations **avant/après** et juger honnêtement *ce qui a changé
  et ce qui n'a pas changé* : les limites du SFT à petite échelle.
- Affiner le même modèle **en natif sur Mac avec MLX** et raisonner sur l'écart
  de vitesse.
- Écrire (sans le lancer) un **Job cloud** qui passe la recette à l'échelle, et
  éviter le piège du délai de 30 minutes.
- Savoir où aller ensuite : **DPO** (alignement sur les préférences) et **GRPO**
  (raisonnement / RL).

## Ce que tu verras

**Tu entraînes une mince tranche du modèle.** Un fine-tuning complet met à jour
chacun des 362M paramètres ; LoRA au rang 16 en entraîne **8.7M, soit 2.3%**. Les
nombres de paramètres de l'adaptateur sont réels (on enveloppe le vrai modèle et
on compte) :

![nombre de paramètres : complet et LoRA](./figures/param_count_bars.png)

**Où se place l'adaptateur.** LoRA gèle chaque projection `W₀` de l'attention et
du MLP, et apprend à côté un petit détour de rang faible, `B(A·x)`. `A` part de
valeurs aléatoires, `B` part de **zéro** : au pas 0, l'adaptateur ne fait donc
rien et le modèle *est* le modèle de base :

![LoRA dans le bloc d'attention](./figures/lora_in_attention.png)

**La perte descend vraiment.** 200 pas de SFT avec LoRA sur ~512 exemples de
conversations du quotidien, sur le backend MPS du M5 : début **1.25 → fin 0.60** :

![courbe de perte du SFT](./figures/loss_curve.png)

C'est la perte d'*entraînement*, au fil d'environ trois passages (200 pas × 8 exemples
= 1 600 tirages parmi 512) sur les mêmes exemples : à elle seule, elle ne peut
pas distinguer apprendre de mémoriser.

**Devine d'abord.** Évalue 119 conversations qu'aucun entraînement n'utilise, en ne
comptant que les réponses de l'assistant. La perte y baisse-t-elle à peu près autant,
moitié moins, ou presque pas ? Choisis une réponse.

`eval_heldout.py` note les 119 conversations de test, qu'aucun entraînement
n'utilise : la perte y passe de **1.29 (base) à 0.67**, donc le gain est réel, pas mémorisé.
Mais regarde quels tokens le portent. Sur les seules réponses de l'assistant, la perte
ne passe que de **0.83 à 0.79** ; l'essentiel de la baisse est sur les autres tokens :
le prompt système fixe, les marqueurs de conversation et les tours des utilisateurs
(voir [L'objectif du SFT](#lobjectif-du-sft)). Les chiffres sont dans
[`python/results/heldout.json`](./python/results/heldout.json).

C'est pour ce genre de résultat que la fiche d'évaluation de
l'[atelier 05½](../05a-data-evaluation/README.md#the-evaluation-card) a été
conçue. Tu peux en remplir la plus grande partie : la tâche, la séparation (119
conversations de test qu'aucun entraînement n'utilise),
l'adaptateur, et la métrique avec son sous-groupe, les réponses. La ligne sur
la fuite de données reste vide, car ce README ne consigne aucune vérification de
fuite, et celle de la graine à moitié vide : `sft_train.py` mélange les données
avec la graine 0 et n'en nomme aucune pour l'entraînement. Remplis-les avant de te fier au chiffre.

**Le livrable phare : avant et après.** Même décodage glouton (greedy), mêmes
prompts, modèle de base contre base+adaptateur. Le modèle affiné commence ses
réponses dans le registre plus chaleureux des données d'entraînement ; la
longueur, le format des listes et les faits bougent à peine, et les deux modèles
inventent encore des choses (texte complet et commentaires dans
[`sample_generations.md`](./sample_generations.md)) :

![générations avant/après](./figures/before_after_panel.png)

## Théorie : le SFT, et pourquoi LoRA marche

### L'objectif du SFT

Le pré-entraînement apprend à un modèle à continuer un texte *quelconque*. Le
**fine-tuning supervisé** resserre cela sur un *comportement* : à partir de paires
`(instruction, response)` choisies avec soin, minimiser l'entropie croisée du
token suivant. C'est tout : la même perte qu'au pré-entraînement, sur des
conversations triées sur le volet.

Beaucoup de recettes *masquent* aussi le prompt : la perte ne compte alors que
les tokens de l'assistant, et le modèle apprend à *produire* des réponses, pas à
prédire les questions :

```
   dataset:  [user turn]  →  [assistant turn]
   loss:      (masked)         cross-entropy on these tokens
```

**Cet atelier ne le fait pas.** Le `SFTTrainer` de TRL calcule la perte sur tous
les tokens d'un jeu de données `messages`, sauf si tu mets
`assistant_only_loss=True` (qui demande un template de chat marquant les tours de
l'assistant). Notre modèle apprend donc aussi à prédire les tours des
utilisateurs et le prompt système que le template de SmolLM2 ajoute à chaque
conversation. Les chiffres sur les données mises de côté montrent ce que ça
coûte : la perte sur tous les tokens passe de 1.29 à 0.67, sur les réponses
seulement de 0.83 à 0.79. La voie MLX fait pareil (`mask_prompt: false`).

Comme le modèle de base est *déjà* entraîné à suivre des instructions, quelques
centaines d'exemples déplacent surtout **le registre, la longueur et le format**,
pas les connaissances brutes. Garde-le en tête quand tu lis l'avant/après.

### Pourquoi LoRA marche : un faible rang intrinsèque

Le fine-tuning transforme une matrice de poids `W₀` en `W₀ + ΔW`. Le *rang
intrinsèque* d'une matrice est le nombre de directions indépendantes qu'elle
utilise vraiment : compte ses grandes valeurs singulières. Le pari de LoRA : pour
de petits changements de comportement, **`ΔW` a un faible rang intrinsèque**, la
mise à jour utile vit dans un petit sous-espace. Au lieu de stocker une mise à
jour complète `d_out×d_in`, LoRA la factorise donc en deux matrices étroites
`ΔW = (α/r)·B·A` avec `A ∈ ℝ^{r×d_in}`, `B ∈ ℝ^{d_out×r}` et
`r ≪ d_in, d_out` (ici r = 4/16/32 ; d_in et d_out vont de 320 à 2 560 dans
SmolLM2-360M). `α` (`lora_alpha`) est une constante qui fixe avec quelle force la
sortie de l'adaptateur est ajoutée : la mise à jour est multipliée par `α/r`. Tu
n'entraînes que `A` et `B` ; `W₀` reste gelé. Moins de paramètres, moins de
mémoire, et l'adaptateur pèse quelques Mo que tu peux brancher et débrancher.

Le pari a ses limites. *LoRA Learns Less and Forgets Less*
([arXiv 2405.09673](https://arxiv.org/abs/2405.09673)) constate qu'un fine-tuning
complet sur du code et des maths apprend des mises à jour d'un rang 10 à 100×
plus élevé que les réglages habituels de LoRA, et que LoRA y est à la traîne ; en
échange, il oublie moins ce que le modèle de base savait. Un rang faible suffit
pour le style et le format, pas pour de nouvelles compétences. Le facteur `α/r` a
aussi un défaut connu : il réduit la mise à jour quand `r` grandit, si bien qu'un
rang plus grand apprend plus lentement. rsLoRA
([arXiv 2312.03732](https://arxiv.org/abs/2312.03732)) multiplie plutôt par `α/√r`
(`use_rslora=True` dans `peft`), et DoRA
([arXiv 2402.09353](https://arxiv.org/abs/2402.09353)) entraîne séparément la
longueur et la direction d'un poids. L'exercice (a) se heurte à ce défaut
d'échelle.

### Le trajet des données d'entraînement

```mermaid
flowchart LR
    A[smoltalk<br/>everyday-conversations] --> B[apply chat template]
    B --> C[SFTTrainer batches]
    C --> D[Frozen SmolLM2-360M<br/>+ LoRA adapters A,B]
    D --> E[next-token loss<br/>on all tokens]
    E -->|backprop| F[update ONLY A,B<br/>~2.3% of params]
    F --> C
    D --> G[report_to=trackio<br/>+ save loss_history.json]
    G --> H[loss_curve.png]
```

Le code de [`python/sft_train.py`](./python/sft_train.py) suit ce schéma étape par
étape.

## Pratique (PyTorch + MPS, la voie principale)

Mise en place, une seule fois :

```bash
cd modules/06-fine-tuning/python
uv sync                       # ~2 min: transformers, trl, peft, torch, trackio
```

**Figures de concept** (sans entraînement : enveloppe le modèle et compte les
paramètres, ~30 s) :

```bash
uv run python figures_concept.py
```

**Lance l'atelier SFT** : SFT avec LoRA de SmolLM2-360M sur ~512 exemples, 200
pas. *Durée honnête sur M5 : ~12 minutes.* Le script entraîne l'adaptateur,
enregistre l'historique de la perte et écrit `figures/loss_curve.png` :

```bash
uv run python sft_train.py --steps 200
```

Les réglages du trainer dans `sft_train.py`, en une ligne chacun :

| Réglage | Signification |
|---|---|
| `per_device_train_batch_size=2`, `gradient_accumulation_steps=4` | additionne les gradients de 4 lots (batch) de 2 avant chaque mise à jour : un lot effectif de 8 pour le coût mémoire de 2 |
| `lr_scheduler_type="cosine"`, `warmup_steps=10` | le taux d'apprentissage monte depuis 0 pendant 10 pas, puis descend le long d'un demi-cosinus jusqu'à 0 au dernier pas |
| `packing=False` | une conversation par ligne, complétée par du padding (remplissage) ; `True` mettrait bout à bout les conversations courtes en lignes pleines pour gaspiller moins de calcul |
| `bf16=False`, `fp16=False` | entraîne en fp32 : la demi-précision sur le backend GPU d'Apple n'est pas encore fiable, et 360M tient en mémoire |

> Trop lent ? `export MLCOURSE_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct` avant de
> lancer pour passer au modèle 135M, ou ajoute `--steps 100`.

**Regarde-le dans trackio**, l'outil de suivi d'expériences de Hugging Face (un
fichier SQLite local et un tableau de bord web). L'entraînement a été enregistré
dans une base trackio **locale** (pas de Space, aucun envoi). Ouvre le tableau de
bord dans ton navigateur :

```bash
uv run trackio show           # then visit the printed http://localhost:7860 URL
```

L'exécution se trouve dans le projet par défaut, **`huggingface`**. On enregistre
*aussi* l'historique brut de la perte dans `outputs/sft-lab/loss_history.json` et
on trace notre propre PNG : ne compte jamais sur une capture d'écran de tableau de
bord pour un livrable.

**Preuves avant/après** : génère les réponses à la série fixe de prompts avec le
modèle de base puis avec l'adaptateur, et écris `sample_generations.md` et la
figure comparative. *~2 min :*

```bash
uv run python generate_compare.py
```

**Perte sur les données mises de côté** : note les 119 conversations de test avec
le modèle de base et chaque adaptateur enregistré (il faut les adaptateurs de
l'atelier et de l'exercice (a)), *~2 min* :

```bash
uv run python eval_heldout.py
```

Les adaptateurs et les journaux arrivent dans `python/outputs/` (ignoré par git).
Ce qui est versionné : les figures, `sample_generations.md` et `python/results/`
(les pertes sur les données mises de côté, une copie de l'historique de perte de
chaque exécution et le résumé du débit de l'atelier).

## La voie MLX : native sur Mac, ~7× plus rapide

Le framework de tableaux d'Apple bat PyTorch sur MPS (Metal Performance Shaders,
le backend de PyTorch pour les GPU Apple) sur ce matériel. Même modèle, mêmes
données, mesuré ici : **~479 tok/s (PyTorch/MPS) contre ~3 500 tok/s (MLX)**.
Pas-à-pas complet et réserves honnêtes dans [`mlx/README.md`](./mlx/README.md) :

```bash
cd ../mlx
uv sync
uv run python convert_dataset.py --n 512
uv run python -m mlx_lm lora \
    --model mlx-community/SmolLM2-360M-Instruct \
    --train --data data --iters 100 --batch-size 4 \
    --num-layers 16 --learning-rate 2e-4 --adapter-path adapters
```

## La voie cloud : louer un GPU (facultatif, payant)

Quand tu veux affiner un modèle plus gros (SmolLM3-3B) sur plus de données que MPS
ne peut en avaler, lance la **même recette** sur un GPU loué avec Hugging Face
Jobs. [`cloud/sft_job.py`](./cloud/sft_job.py) est un script uv autonome (PEP 723) ;
[`cloud/README.md`](./cloud/README.md) contient le guide complet. La seule
commande :

```bash
hf jobs uv run --name sft-smollm --flavor a10g-small --timeout 2h \
    --secrets HF_TOKEN ../cloud/sft_job.py
```

- **~1 $/h** sur `a10g-small` (24 Go, bf16). Un T4 (`t4-small`, ~0.40 $/h) n'a pas
  de bf16 et seulement 16 Go : garde-le pour le test rapide avec le modèle 360M.
- On n'a pas lancé ce job. Avant l'exécution complète, chronomètre une
  exécution de 10 pas sur le type de machine que tu as choisi, multiplie les secondes par pas par
  `MAX_STEPS`, et règle `--timeout` au double ; le coût est ce temps multiplié par
  le tarif.
- Gère-le avec `hf jobs ls` / `wait` / `logs` / `cancel`.
- ⚠️ **Le piège des 30 minutes :** sans `--timeout`, Jobs tue ton exécution au bout
  de 30 min.
- Courbes de perte en direct avec **trackio sur un Space gratuit** (`trackio_space_id`).
- Demande des **crédits prépayés** et reste entièrement **facultatif** : ce cours ne
  le lance jamais. Documentation : <https://huggingface.co/docs/trl/main/en/jobs_training>.

## Exercices

Dans [`exercises/`](./python/exercises), avec des marqueurs `# TODO(you):` ; des
réponses vérifiées dans [`solutions/`](./python/solutions).

- **(a) Le rang compte-t-il ?** Affine avec r=4 puis r=32, superpose les courbes de
  perte, compare le nombre de paramètres entraînables. *Vérifié de bout en bout
  (~8 min) ; produit `figures/ex_a_rank_comparison.png`.* Résultat : la même perte
  d'entraînement finale (0.6549 contre 0.6553) et la même perte sur les données
  mises de côté (0.6661 contre 0.6662) pour 8× plus de paramètres. Deux réserves.
  Les deux exécutions gardent α = 32, donc r = 32 fait des pas effectifs 8× plus
  petits (α/r = 1 contre 8). Et la perte d'entraînement sur des données vues environ
  deux fois (120 pas × 8 = 960 tirages parmi 512) est un test faible. Essaie
  `use_rslora=True` ou α = 2r pour rendre la comparaison équitable.
- **(b) Où va l'adaptateur ?** `q_proj`+`v_proj` seulement, ou toutes les couches
  linéaires. Compare la perte et le nombre de paramètres. *Dure ~8 min.*
- **(c) Apprends ta voix au modèle.** Écris 20 paires d'instructions à toi, affine,
  et regarde le modèle adopter ton style sur des prompts mis de côté. *Dure
  ~4 min.* La solution utilise un personnage de pirate pour que le transfert saute
  aux yeux.

```bash
cd ../python
uv run python solutions/ex_a_rank.py      # ~8 min
uv run python solutions/ex_c_your_style.py # ~4 min, prints held-out generations
```

## Et ensuite : au-delà du SFT

Le SFT apprend au modèle à *imiter* de bonnes réponses. Deux familles vont plus
loin :

- **DPO / alignement sur les préférences** ([smol-course](https://huggingface.co/learn/smol-course), module 3 ;
  construit de zéro plus tard, dans le [module 17](../17-learning-from-preferences/README.md)).
  Au lieu d'une seule réponse cible, tu montres au modèle des *paires*, une réponse
  préférée et une réponse rejetée, et **Direct Preference Optimization** déplace la
  masse de probabilité vers la préférée *sans* modèle de récompense séparé. C'est
  ainsi que tu passes de « des réponses au bon format » à « des réponses que les
  gens préfèrent vraiment ».
- **GRPO / raisonner avec le RL** ([cours LLM, chapitre 12 : Open R1](https://huggingface.co/learn/llm-course/chapter12)).
  **Group Relative Policy Optimization** est la recette d'apprentissage par
  renforcement derrière les modèles de raisonnement comme DeepSeek-R1 :
  échantillonner plusieurs réponses par prompt, les noter avec une récompense
  vérifiable (le calcul est-il juste ?), et pousser la politique vers les
  échantillons les mieux notés. C'est ainsi que les modèles apprennent à
  *raisonner*, pas seulement à imiter. DeepSeek-R1
  ([arXiv 2501.12948](https://arxiv.org/abs/2501.12948)) l'a rendue célèbre ;
  Dr. GRPO ([arXiv 2503.20783](https://arxiv.org/abs/2503.20783)) retire un biais de
  GRPO en faveur des longues réponses fausses. Pas d'implémentation ici : plus tard,
  le [module 24](../24-reinforcement-learning/README.md) construit les gradients de
  politique de zéro.

## Bilan : tu sais maintenant…

- [ ] Énoncer l'objectif du SFT et dire pourquoi il déplace le comportement, pas les
      connaissances.
- [ ] Expliquer la factorisation de rang faible de LoRA et pourquoi `B` part de zéro.
- [ ] Lire un budget « tu entraînes X% » sur le graphique des paramètres.
- [ ] Lancer un SFT avec LoRA à l'aide de `SFTTrainer` + `peft`, le suivre dans trackio en
      local, et tracer la perte à partir de l'historique enregistré.
- [ ] Produire et *interpréter honnêtement* des générations avant/après.
- [ ] Affiner en natif sur Mac avec MLX et expliquer l'écart de vitesse avec
      PyTorch/MPS.
- [ ] Écrire un Job cloud, estimer son coût et éviter le piège du délai.
- [ ] Dire ce que DPO et GRPO ajoutent au SFT.

## Suite

[Module 07](../07-inference-internals/README.md) : tu as construit un modèle, tu en
as ouvert un, mesuré un et adapté un. Il reste à en faire tourner un : le module 07
charge le char-GPT du module 04 en Zig, sans framework, et rend visibles le cache KV
et la quantification.

## Liens

- **smol-course** de Hugging Face — <https://huggingface.co/learn/smol-course>
- **Cours LLM, ch. 11** (fine-tuning) — <https://huggingface.co/learn/llm-course/chapter11>
- **Cours LLM, ch. 12** (Open R1 / GRPO) — <https://huggingface.co/learn/llm-course/chapter12>
- Documentation de **TRL** — <https://huggingface.co/docs/trl>
- Documentation de **PEFT** — <https://huggingface.co/docs/peft>
- Documentation de **trackio** — <https://huggingface.co/docs/trackio>
- TRL sur Jobs — <https://huggingface.co/docs/trl/main/en/jobs_training>
