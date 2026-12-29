<!-- i18n: source=README.md sha256=83c947b2d53a -->
# Construire le ML de zéro — puis à la manière de Hugging Face

Apprends à **construire** des modèles d'apprentissage automatique, pas seulement
à les appeler : d'un moteur d'autograd scalaire jusqu'au fine-tuning (affinage) d'un LLM et
à sa mise en service. Le principe de ce cours : tu construis **tout deux fois**.
D'abord de zéro, pour comprendre chaque rouage ; puis à la manière de Hugging
Face, pour avancer vite et livrer du vrai travail. Tu **vois chaque concept en
image** (surfaces de perte, cartes de chaleur d'attention, cartes de
caractéristiques, trajectoires de débruitage), parce que l'intuition vient des
images, pas des seules équations. Et tu écris les algorithmes centraux dans
**deux langages** : **Python** pour sa portée et son écosystème, et **Zig** pour
comprendre. En Zig, rien n'est caché, la mémoire est explicite, et tu vois enfin
ce que la bibliothèque de tenseurs faisait depuis le début.

C'est un cours pratique. Pas de « regarde-moi coder ». Chaque module est un
pas-à-pas que tu lances sur ta propre machine, un Mac Apple silicon, avec une
accélération dans le cloud en option quand tu en as envie.

---

## Avant de commencer

- **Pour qui :** tu sais programmer, et tu veux voir comment un modèle marche à l'intérieur. Aucune notion d'apprentissage automatique requise.
- **Maths :** les dérivées et la règle de la chaîne, les produits de matrices, les logarithmes, un peu de probabilités.
  Les modules 14 et 16 se servent aussi des valeurs propres ; le module facultatif 00b les calcule de zéro.
- **Code :** Python avec des fonctions et des classes, et un terminal. Tu écris du numpy dès le
  module 02 et du PyTorch dès le module 04, sans présentation de l'un ni de l'autre. Zig est expliqué à côté du
  Python : tu n'as pas besoin de le connaître avant.
- **Machine :** un Mac Apple silicon ; les leçons ont tourné sur un M5 avec 16 Go. Sans lui, tu peux quand même
  lire toutes les leçons, jouer avec tous les explorables et faire tous les quiz dans le [lecteur](https://wynch.github.io/ml-course/reader/).
- **Temps :** environ 74 heures, dont 31 pour la première partie. Ce sont des estimations : aucun apprenant ne les a vérifiées.
- **Chemin court :** la première partie seule (modules 01–10 et 33) est un cours complet.

---

## Commence ici

1. Passe par [SETUP.md](SETUP.md) pour vérifier tes outils.
2. Ouvre le [module 01](modules/01-autograd/README.md) et avance parcours par parcours :
   01 02 03 | 04 05 05½ 06 07 | 08 09 33 10 | 11 12 13 32 |
   14 15 16 29 30 | 17 18 27 | 19 20 | 22 34 21 23 28 |
   24 25 26 35 36 31.
3. Après le module 03, si tu veux les maths classiques derrière tout ça, fais
   le parcours Origines, facultatif et à part : 00a, 00b, 00c. Rien de ce qui
   suit n'en dépend.

Chaque leçon se termine par une section **Suite** qui te dit où aller.

---

## L'histoire

Le cours a deux moitiés.

**Première partie : construire** (modules 01–10 et 33). Tu pars d'un seul nombre
et de son gradient. Tu finis avec un modèle qui lit, voit, dessine et agit. Tu
construis chaque pièce deux fois : à la main, pour que rien ne reste caché, puis
avec la bibliothèque qu'utilise le domaine.

**Deuxième partie : questionner** (modules 11–36). Tu as maintenant un modèle à
toi, et six questions à son sujet ont chacune leur parcours. La méthode change
aussi. Chaque leçon est une petite expérience qui tourne sur un ordinateur
portable. Quand elle le peut, elle écrit d'abord ce qu'elle attend, se compare
à un témoin et garde les ratés. Le compte rendu de chaque expérience (ce qu'on attendait,
chaque exécution, ce qui a mal tourné) t'attend dans une section `Lab notes`
(notes de labo) à la fin de la leçon : la leçon elle-même se lit d'une traite.
La voie Zig reste dans la première partie.

| Parcours | Sa question |
|---|---|
| 1 · Fondations | Comment une machine apprend-elle à partir d'exemples, et comment un texte devient-il des nombres dont elle peut apprendre ? |
| 2 · Transformers et LLM | Qu'y a-t-il dans un modèle de langage, et comment le mesurer, l'adapter et le faire tourner ? |
| 3 · Tour d'horizon | La même mécanique marche-t-elle au-delà du texte écrit de gauche à droite : sur des pixels, sur du bruit, sur des actions ? |
| 4 · Regarder à l'intérieur | Quand un outil dit qu'une unité du modèle signifie quelque chose, comment savoir si c'est vrai ? |
| 5 · Comment l'apprentissage fonctionne | Que fait l'entraînement à un réseau, et que coûte-t-il ? |
| 6 · Signal et mémoire | Que peut-on changer à part les données : le signal dont un modèle apprend, et la mémoire qu'il transporte ? |
| 7 · Échelle et contexte | Que gagne un modèle avec plus de taille et de données, et avec des exemples dans son prompt ? |
| 8 · Bien utiliser les modèles | Comment tirer plus d'un modèle entraîné, et comment le rendre moins coûteux à faire tourner ? |
| 9 · Agir et planifier | Comment un apprenant progresse-t-il sans étiquettes : par la récompense, par un modèle de son monde, ou par un programme qui vérifie son travail ? |

La première leçon de chaque parcours pose sa question, et la dernière y répond.
Chaque leçon se termine par une ligne **Suite** : tu sais toujours où aller.

**Les personnages.** Quelques modèles et jeux de données reviennent encore et
encore, pour qu'une idée nouvelle se pose sur quelque chose que tu connais déjà :

- le **char-GPT** que tu entraînes au module 04 (repris en 07, 11, 12, 18, 19, 23, 26, 28, 29, 33) ;
- **SmolLM2-360M**, ouvert au module 05 (repris en 06, 11, 12, 17, 20, 21, 23, 26, 28, 29, 30) ;
- le **réseau FashionMNIST** du module 02 (repris en 14, 15, 29, 30) ;
- la **spirale** du module 09 (reprise en 33) ;
- un **JEPA**, un nouveau à chaque fois : sondé en 13, entraîné en 16, 25 et 31.

---

## Après le dernier module

Après la première partie, tu sais construire un modèle à la main et avec la
bibliothèque : un modèle qui lit, voit, dessine et agit. Après la deuxième, tu
sais en questionner un : l'ouvrir, l'entraîner, changer sa recette, et dire ce
qu'il gagne et ce qu'il coûte. Ce qui reste, c'est l'habitude : deviner d'abord,
comparer à un témoin, garder les ratés.
Le dernier parcours en ajoute une : là où un programme peut vérifier le travail,
laisse-le décider de ce qui compte, et plus besoin de faire confiance à celui
qui devine.

Mets cette habitude en pratique par toi-même :
**[mène ta propre expérience](PROJECT.md)**. Une page te conduit d'une petite
question à un résultat, avec six questions pour commencer. La première partie
suffit pour les trois premières.

Et ensuite ? Le **[programme de recherche en IA embarquée](research/agenda.html)**
réunit des questions ouvertes qu'une personne seule peut creuser avec un
ordinateur portable ; **[RESOURCES.md](RESOURCES.md)** liste les meilleurs cours
gratuits pour aller plus loin ; **[Cent coups](moves/index.html)** récapitule le
domaine en un seul défilement ; et **[la maison du modèle](palace/index.html)**
ancre le cours dans ta mémoire.

---

## Le chemin d'apprentissage

```mermaid
flowchart TD
    subgraph F["Foundations · 01–03"]
        M01["01 · autograd"] --> M02["02 · neural networks"] --> M03["03 · tokenization"]
    end
    subgraph O["Origins · 00a–00c (optional)"]
        M00A["00a · perceptron"] --> M00B["00b · Bayes, k-NN, PCA & k-means"] --> M00C["00c · kernels & Hopfield"]
    end
    subgraph T["Transformers & LLMs · 04–07"]
        M04["04 · attention & transformer"] --> M05["05 · transformers library"] --> M05A["05½ · data & evaluation"] --> M06["06 · fine-tuning"] --> M07["07 · inference internals"]
    end
    subgraph B["Breadth · 08–10, 33"]
        M08["08 · vision"]
        M09["09 · diffusion"]
        M10["10 · agents"]
        M33["33 · text by denoising"]
    end
    subgraph L["Looking inside · 11–13, 32"]
        M11["11 · inside a language model"]
        M12["12 · features and dictionaries"]
        M13["13 · inside vision and JEPA models"]
        M32["32 · is the explanation real?"]
    end
    subgraph H["How learning works · 14–16, 29–30"]
        M14["14 · how training finds a solution"]
        M15["15 · geometry of representations"]
        M16["16 · self-supervised learning and JEPA"]
        M29["29 · learning new, keeping old"]
        M30["30 · without a backward pass"]
    end
    subgraph R["Signal and memory · 17–18, 27"]
        M17["17 · learning from preferences"]
        M18["18 · beyond attention"]
        M27["27 · memory as a matrix"]
    end
    subgraph W["Scale and context · 19–20"]
        M19["19 · scaling laws"]
        M20["20 · in-context learning"]
    end
    subgraph U["Using models well · 21–23, 28, 34"]
        M22["22 · reasoning at test time"]
        M34["34 · prompts as parameters"]
        M21["21 · retrieval and memory"]
        M23["23 · compression"]
        M28["28 · fewer bits, trained in"]
    end
    subgraph A["Acting and planning · 24–26, 31, 35–36"]
        M24["24 · reinforcement learning"]
        M25["25 · world models and planning"]
        M26["26 · RL with a checker"]
        M35["35 · evolution with an LLM"]
        M36["36 · proofs a machine can check"]
        M31["31 · a world model from pixels"]
    end
    F -.-> O -.-> T
    F --> T --> B
    T --> L
    F --> H
    T --> R
    T --> W
    T --> U
    F --> A
    M08 -.-> M09 -.-> M33 -.-> M10
    M11 --> M12 --> M13 -.-> M32
    M14 --> M15 --> M16 -.-> M29 --> M30
    M17 -.-> M18 --> M27
    M19 --> M20
    M22 --> M34 -.-> M21 -.-> M23 --> M28
    M24 --> M25 --> M26 --> M35 --> M36 -.-> M31

    classDef track fill:#eef,stroke:#88a,color:#113;
    classDef origins fill:#fdf2df,stroke:#a86b0e,color:#4a2f05;
    class F,T,B,L,H,R,W,U,A track;
    class O origins;
```

- **Origines** (00a–00c) est facultatif : fais-le après le module 03, ou
  pioches-y quand une idée plus loin te donne envie de savoir d'où elle vient.
  Rien de ce qui suit n'en dépend, et il te ramène au fil principal au module 04.
- Les parcours 1 à 3 s'appuient les uns sur les autres. **Tour d'horizon** se
  lit dans l'ordre 08, 09, 33, puis 10 : vision et diffusion, texte par
  débruitage, puis un modèle qui agit.
- **Regarder à l'intérieur** suppose le parcours 2, pas le 3.
- **Comment l'apprentissage fonctionne** suppose le parcours 1 ; le module 29
  utilise aussi le char-GPT du module 04 et la LoRA du module 06.
- **Signal et mémoire**, **Échelle et contexte** et **Bien utiliser les
  modèles** supposent le parcours 2. Lis **Bien utiliser les modèles** dans
  l'ordre 22, puis 34, puis 21, puis 23, puis 28.
- **Agir et planifier** suppose le parcours 1 ; le module 25 utilise aussi le
  JEPA du module 16, le module 26 les modules 17 et 22, le module 35 les
  modules 22 et 26, et le module 36 les modules 22 et 35.

L'ordre conseillé suit les parcours un par un : après le module 09 vient le 33,
puis le 10 ; après le 13, le 32 ; après le 16, le 29 et le 30 ; après le 18, le
27 ; puis 19, 20, 22, 34, 21, 23, 28, 24, 25, 26, 35, 36, 31. Origines, si tu le
fais, se place après le 03.

---

## Modules

### Parcours 1–9 : le fil principal

| # | Module | Ce que tu construis |
|---|--------|----------------|
| 01 | [Autograd de zéro](modules/01-autograd) | Un moteur d'autograd scalaire, en **Python et en Zig** : la rétropropagation en mode inverse, en partant des principes de base. |
| 02 | [Réseaux de neurones et boucle d'entraînement](modules/02-neural-networks) | Un MLP en numpy entraîné sur **FashionMNIST**, chargé avec `datasets` de Hugging Face. |
| 03 | [Tokenisation : des octets aux tokens](modules/03-tokenization) | Le **BPE de zéro** en Python et en Zig, puis le vrai tokeniseur de **SmolLM3**, avec un bac à sable **Gradio**. |
| 04 | [Attention et transformer](modules/04-attention-transformer) | L'attention de zéro → un minuscule **char-GPT**, avec des **cartes de chaleur d'attention**. |
| 05 | [La bibliothèque transformers](modules/05-transformers-library) | `pipeline`, `AutoModel`, l'**anatomie de SmolLM2-360M** et les stratégies d'échantillonnage. |
| 05½ | [Données et évaluation](modules/05a-data-evaluation) | Séparations des données, matrices de confusion, seuils, calibration, sous-groupes et vérifications de fuite de données, **de zéro**. |
| 06 | [Fine-tuning](modules/06-fine-tuning) | **TRL SFT + LoRA** sur SmolLM2-360M (SmolLM3-3B dans la tâche cloud), une voie Mac **MLX**, et le suivi avec **trackio**. |
| 07 | [Les rouages de l'inférence](modules/07-inference-internals) | **Cache KV**, quantification, et un **projet final d'inférence en Zig**. |
| 08 | [Vision](modules/08-vision) | Affiner un **ViT** et visualiser ses **cartes de caractéristiques**. |
| 09 | [Diffusion](modules/09-diffusion) | Un débruiteur jouet de zéro → la bibliothèque **`diffusers`**. |
| 10 | [Agents](modules/10-agents) | Construire des agents avec **smolagents** et le **Model Context Protocol (MCP)**. |
| 11 | [À l'intérieur d'un modèle de langage](modules/11-inside-a-language-model) | **Hooks**, une **sonde** par couche, **patching d'activations**, **pôles de neurones** et le **câblage** d'un neurone sur SmolLM2-360M, avec **nnsight**. |
| 12 | [Caractéristiques et dictionnaires](modules/12-features-and-dictionaries) | **Superposition jouet**, un **auto-encodeur parcimonieux** de zéro, le SAE publié de GPT-2 via **SAELens**, une démo de **pilotage**, et des **neurones face à des directions aléatoires**, avec une copie non entraînée et un témoin nul GELU. |
| 13 | [À l'intérieur des modèles de vision et JEPA](modules/13-inside-vision-and-jepa) | **Un canal d'InceptionV1** testé sur des images dessinées et réelles, la **visualisation de caractéristiques** avec Lucent, une **sonde** par bloc et trois neurones dans **CLIP**, et des **sondes sur un encodeur JEPA**. |
| 14 | [Comment l'entraînement trouve une solution](modules/14-how-training-finds-a-solution) | **SGD**, **momentum** et **Adam** sur des pertes jouets et un MLP, **planifications du taux d'apprentissage**, **coupes de la perte** et sharpness (acuité), et le **grokking** avec et sans weight decay. |
| 15 | [Géométrie des représentations](modules/15-geometry-of-representations) | Les **régions linéaires** d'un réseau ReLU découpées exactement, la **dimension intrinsèque** des données, et la **CKA linéaire** entre deux réseaux entraînés. |
| 16 | [Apprentissage auto-supervisé et JEPA](modules/16-self-supervised-and-jepa) | **SimCLR**, la **reconstruction masquée** et un objectif style **I-JEPA** sur un même petit CNN ; l'**effondrement** montré puis bloqué (stop-grad, EMA, variance VICReg, **SIGReg**) ; une sonde **DINOv2**. |
| 17 | [Apprendre des préférences](modules/17-learning-from-preferences) | **Bradley-Terry** à la main, une **tête de récompense** sur un modèle gelé, **DPO** établi puis vérifié contre **TRL**, puis entraîné avec **LoRA**, et le **biais de longueur** dans tout cela. |
| 18 | [Au-delà de l'attention](modules/18-beyond-attention) | Un **GRU**, une récurrence diagonale fixe et un **scan sélectif (style Mamba)** face au petit GPT ; la mémoire par token généré ; **Mamba-130M** face à GPT-2 ; l'**attention à fenêtre glissante** avec des couches locales et globales. |
| 19 | [Lois d'échelle](modules/19-scaling-laws) | Six **char-GPT** de 51k à 3.2M paramètres sur les mêmes données, **L(N)** et **L(D)** ajustées, et pourquoi une grille jouet fausse la taille **optimale à calcul donné** ; puis un **mélange d'experts** face à des modèles denses, à paramètres actifs égaux puis à paramètres totaux égaux. |
| 20 | [Apprentissage en contexte](modules/20-in-context-learning) | Un transformer à 2 blocs qui **fait une régression en contexte**, comparé aux **moindres carrés**, à la régression ridge, aux k-NN et à un pas de gradient ; puis SST-2 en **few-shot** sur SmolLM2-360M. |
| 21 | [Récupération et mémoire](modules/21-retrieval-and-memory) | Des **embeddings** (plongements) par moyenne (mean pooling), **BM25** sur un **index inversé** construit à la main, et une boucle **RAG** sur SQuAD avec le paragraphe de référence comme plafond. |
| 22 | [Raisonner au moment du test](modules/22-reasoning-at-test-time) | **Chaîne de pensée**, **autocohérence** et **best-of-n** sur 200 problèmes GSM8K avec Qwen3-1.7B sur **MLX** : l'exactitude face aux tokens dépensés. |
| 23 | [Compression](modules/23-compression) | **Distillation** dans un élève deux fois plus petit, **élagage par magnitude**, **quantification int8 et 4 bits** à la main, puis la copie 4 bits que fait MLX lui-même. |
| 24 | [Apprentissage par renforcement](modules/24-reinforcement-learning) | **Bandits**, **Q-learning** tabulaire, puis **REINFORCE** et **PPO** sur un CartPole écrit à la main à partir de ses équations. |
| 25 | [Modèles du monde et planification](modules/25-world-models-and-planning) | Un **monde en grille** 8 × 8, un modèle one-hot et un **JEPA** de ce monde, et la **planification par tirs aléatoires** dans chacun. |
| 26 | [RL avec un vérificateur](modules/26-rl-with-a-checker) | **GRPO**, **Dr. GRPO** et **RLOO** à la main sur un char-GPT qui additionne des nombres, noté par un programme ; puis le **GRPOTrainer** de TRL avec LoRA sur SmolLM2-360M. |
| 27 | [La mémoire comme matrice](modules/27-memory-as-a-matrix) | L'attention linéaire, la décroissance, la **règle delta** et la **règle delta à porte** comme écritures dans une matrice ; le rappel face à la taille de l'état ; un hybride **Gated DeltaNet** sur MLX. |
| 28 | [Moins de bits, dès l'entraînement](modules/28-fewer-bits-trained-in) | Le char-GPT entraîné avec des **poids ternaires** face à des modèles flottants arrondis à 4 et 2 bits, à taille de fichier égale ; puis un **cache KV** arrondi à 8–2 bits. |
| 29 | [Apprendre du neuf sans perdre l'ancien](modules/29-learning-new-keeping-old) | L'**oubli** sous fine-tuning complet, LoRA, **replay** et auto-distillation ; la **perte de plasticité** et la continual backprop ; une sonde d'oubli sur SmolLM2-360M. |
| 30 | [Apprendre sans passe arrière](modules/30-learning-without-a-backward-pass) | Un même MLP entraîné par rétropropagation, checkpointing, **MeZO**, **forward-forward**, **Mono-Forward** et **codage prédictif** : la mémoire et l'exactitude de chacun. |
| 31 | [Un modèle du monde à partir de pixels](modules/31-world-model-from-pixels) | Un petit **modèle du monde JEPA** entraîné de bout en bout sur des images avec **SIGReg** ; la planification par tirs aléatoires et **CEM** ; les termes de PLDM sur la grille du module 25. |
| 32 | [L'explication est-elle réelle ?](modules/32-is-the-explanation-real) | Des **SAE** et des **transcodeurs** sur un modèle dont on connaît les vrais neurones, face à une **copie aux poids aléatoires** et à une deuxième graine ; un **graphe d'attribution** vérifié par ablation. |
| 33 | [Du texte par débruitage](modules/33-text-by-denoising) | Le char-GPT sans son masque causal, entraîné comme modèle de **diffusion masquée** à côté d'un jumeau autorégressif ; la **diffusion par blocs** avec un cache KV ; le **flow matching** sur la spirale. |
| 34 | [Les prompts comme paramètres](modules/34-prompts-as-parameters) | L'instruction d'un Qwen3-1.7B gelé, réglée comme un poids : **APE**, **OPRO**, un pas style **TextGrad** et une boucle style **GEPA** à la main, un seul budget, des graines et un jeu mis de côté ; puis le GEPA de **DSPy**. |
| 35 | [Évolution avec un LLM comme mutateur](modules/35-evolution-with-an-llm-mutator) | Une **boucle style FunSearch** sur le rangement en boîtes (bin packing) en ligne : des îles, des parents choisis selon leur score, un **Qwen3-4B** local comme mutateur, un vérificateur isolé avec dédoublonnage ; face à la recherche aléatoire, à l'échantillonnage sans sélection, à une boucle **sans vérificateur**, et à **OpenEvolve**. |
| 36 | [Des preuves qu'une machine peut vérifier](modules/36-proofs-a-machine-can-check) | Un **noyau de preuve** en Python, **Lean 4** à la main, puis un **Qwen3-4B** local face au vérificateur sur 72 énoncés tirés de deux listes publiques : un essai, six essais, six essais avec l'erreur de Lean, face à onze preuves d'une ligne **sans modèle**. Un **essaim** de 1 à 8 agents sur un **blueprint** de 29 lemmes, avec Lean ou le modèle comme juge, et un **modèle à stocks et flux** confronté aux exécutions. |

### Parcours 0 : Origines (facultatif, après le module 03)

Les maths classiques derrière le ML moderne, d'après *Why Machines Learn*
d'Anil Ananthaswamy : les mêmes idées, reconstruites ici avec un code et des
figures originaux. Trois modules au niveau de numpy, sans aucun apprentissage
profond : une règle d'apprentissage avec sa preuve, quatre algorithmes plus
anciens que tous les réseaux de ce cours et qui tournent encore en eux, et
la courbe qui a contredit les manuels. **Facultatif** : rien de ce qui suit n'en
dépend. Fais-le après le module 03, là où finit le parcours 1, ou pioches-y
quand tu veux savoir d'où vient une idée ; il te ramène au fil principal au
module 04.

| # | Module | Ce que tu construis |
|---|--------|----------------|
| 00a | [Perceptron](modules/00a-perceptron) | Le **perceptron de Rosenblatt** avec sa borne d'erreurs, et les moindres carrés de deux façons, **en Python et en Zig**. |
| 00b | [Bayes, k-NN et PCA](modules/00b-bayes-knn-pca) | **Bayes naïf**, les **k-NN** face au plafond de Cover-Hart, la **PCA par la méthode de la puissance itérée**, et les **k-means**, Lloyd face à la moyenne glissante e-means, le tout de zéro. |
| 00c | [Noyaux et Hopfield](modules/00c-kernels-hopfield) | Une **SVM** duale, l'**astuce du noyau**, une mémoire de **Hopfield**, et une courbe de **double descente** mesurée. |

---

## Comment suivre ce cours

Chaque **module** est un dossier autonome sous `modules/` et suit la même
forme :

- **Le pas-à-pas du README** : le récit. Lis-le de haut en bas ; il explique le
  concept, les maths dont tu as vraiment besoin, et ce que tu vas construire.
- **Des scripts à lancer** : chaque bloc de code est un vrai script que tu lances
  avec [uv](https://docs.astral.sh/uv/). Aucune préparation cachée : `uv run script.py`
  marche, tout simplement.
- **Des exercices avec leurs solutions** : tu écris le code ; une solution de
  référence se trouve dans `solutions/` pour que tu puisses te corriger (ne
  regarde qu'après avoir essayé).
- **Des figures** : graphiques et diagrammes générés dans `figures/`. Régénère-les
  toi-même ; voir l'image, c'est tout l'intérêt.
- **Un bilan** : vers la fin, chaque module a une courte liste « tu sais
  maintenant… ». Ne passe pas à la suite tant que tu ne peux pas tout cocher.

**Suis les modules dans l'ordre que donne [Commence ici](#commence-ici).** Les modules suivants supposent les outils, le
vocabulaire et le code que tu as construits avant. Les Fondations (01–03)
portent tout ce qui suit. Origines (00a–00c) est le seul parcours facultatif ;
fais-le après le module 03, ou pioches-y quand une idée plus loin te donne envie
de savoir d'où elle vient.

Si ton Mac te semble un jour trop petit (un gros fine-tuning, une tâche
gourmande en GPU), **[CLOUD.md](CLOUD.md)** présente la voie cloud facultative.

Tu préfères un lecteur unifié, avec recherche, progression locale, questions de
contrôle et un mode hors ligne installable ? Il est en ligne à
**<https://wynch.github.io/ml-course/reader/>** : installe-le une fois, et tout le
cours, figures et explorables compris, marche sans réseau. La CI le reconstruit
à partir des modules à chaque push, il ne s'écarte donc jamais de ce dépôt. Pour
le construire toi-même, ou pour préparer un pack reader/core/full, consulte
**[OFFLINE.md](OFFLINE.md)**.

---

## Outils

Le cours vise un **Mac Apple silicon** et un petit ensemble d'outils modernes :

- **[uv](https://docs.astral.sh/uv/)** — environnement Python et lanceur de scripts (un par module).
- **[Zig](https://ziglang.org/)** — la voie système, écrite de zéro.
- **[CLI `hf`](https://huggingface.co/docs/huggingface_hub/guides/cli)** — connexion au Hub, téléchargements et Jobs dans le cloud.
- Compléments facultatifs selon le module : **PyTorch**, **mlx-lm**, **Gradio**, **graphviz**.

Les étapes de vérification complètes et la mise en place de chaque module sont
dans **[SETUP.md](SETUP.md)**. La voie cloud facultative (HF Jobs, trackio,
Spaces, ZeroGPU) est dans **[CLOUD.md](CLOUD.md)**.

Le choix des deux langages a sa propre page : **[docs/algorithm-cards.md](docs/algorithm-cards.md)**
explique le format « fiche d'algorithme » (le même algorithme côte à côte en
Python et en Zig) et liste les fiches fournies avec ce cours.

---

## Au-delà des leçons

### Explorables

Les quarante modules (les trois modules Origines, les trente-six modules
numérotés et l'atelier passerelle sur l'évaluation) ont chacun une **explication
interactive dans le navigateur** : un seul fichier HTML, sans dépendance, sans
étape de build et sans appel réseau. Quand un module a produit de vrais artefacts
(poids entraînés, listes de fusions, matrices d'attention, temps mesurés), son
explorable les intègre : ce que tu fais glisser et défiler, ce sont les mêmes
données que celles de tes propres exécutions.

Les modules 34, 35 et 36 construisent les leurs, et leurs quiz, avec **learnkit**,
un petit kit de composants web copié dans `learnkit/` (son fichier `VERSION`
donne le commit) : des diapositives (`<lk-deck>`), une estimation avant la réponse
(`<lk-predict>`), la relecture d'une exécution enregistrée (`<lk-stepper>`) et un
quiz lu depuis du JSON (`<lk-quiz>`), dont les questions ratées reviennent les
jours suivants. Ils ne font toujours aucun appel réseau.

Lance un serveur à la racine du dépôt et ouvre la galerie :

```bash
python3 -m http.server        # then browse to
# http://localhost:8000/explorables/
```

| Explorable | Module | Ce que tu fais |
|---|---|---|
| [Le perceptron, une erreur à la fois](explorables/00a-perceptron.html) | 00a | Fais glisser la marge, regarde la droite sauter à chaque erreur, rejoue la vraie exécution du module, puis passe à XOR. |
| [Composantes principales, à la main](explorables/00b-pca.html) | 00b | Fais glisser un nuage de points et regarde la méthode de la puissance itérée traquer l'axe principal, avec à côté les vraies données d'éboulis du module. |
| [Double descente et relèvement par noyau](explorables/00c-double-descent.html) | 00c | Fais varier le degré du polynôme jusqu'à ce que l'erreur grimpe puis retombe, puis envoie des cercles dans une troisième dimension. |
| [Descente de gradient et rétropropagation](explorables/01-gradient-descent.html) | 01 | Fais rouler une bille sur une surface de perte non convexe, puis fais avancer pas à pas un vrai graphe de calcul, en passe avant et en passe arrière. |
| [Bac à sable des réseaux de neurones](explorables/02-nn-playground.html) | 02 | Entraîne le réseau écrit de zéro **dans ton navigateur** sur deux lunes et regarde la frontière de décision se courber. |
| [BPE, une fusion à la fois](explorables/03-bpe-stepper.html) | 03 | Parcours pas à pas les 60 premières vraies fusions, puis applique-les à un texte que tu tapes. |
| [L'attention, une requête à la fois](explorables/04-attention.html) | 04 | Pilote une carte de chaleur Q·Kᵀ avec masque causal et température : vecteurs jouets ou vraies têtes du tiny-GPT. |
| [Anatomie d'un transformer](explorables/05-transformer-anatomy.html) | 05 | Envoie une impulsion le long de la pile du décodeur, survole les composants pour voir leurs vraies formes, lis un **logit lens**. |
| [Explorateur d'architectures de LLM](explorables/05b-architecture-explorer.html) | 05 | Choisis un vrai modèle, vois son bloc dessiné d'après sa config, compares-en deux côte à côte, suis une famille du parent à l'enfant. |
| [Le bulletin honnête](explorables/05a-evaluation-lab.html) | 05½ | Déplace un seuil, examine chaque erreur, compare des sous-groupes, et introduis une fuite de données pour fabriquer un faux progrès. |
| [Rang faible : ce que LoRA entraîne vraiment](explorables/06-lora-rank.html) | 06 | Fais glisser le curseur du rang et regarde un vrai **ΔW** entraîné se reconstruire à partir de 7 directions singulières. |
| [Cache KV et int8](explorables/07-kv-cache.html) | 07 | Lance la boucle de décodage avec et sans cache, chaque case d'attention comptée, puis quantifie. |
| [Convolution contre patchs](explorables/08-conv-vs-patches.html) | 08 | Fais glisser de vrais noyaux sur une vraie image, puis regarde-la devenir une séquence de patchs **ViT**. |
| [Diffusion sur une spirale](explorables/09-diffusion.html) | 09 | Noie pas à pas une spirale dans du bruit pur, puis lance en direct le débruiteur entraîné pour l'en ressortir. |
| [La boucle ReAct](explorables/10-agent-loop.html) | 10 | Rejoue message par message la transcription d'un vrai agent, y compris l'exécution où il échoue. |
| [À l'intérieur d'un modèle de langage](explorables/11-inside-a-language-model.html) | 11 | Parcours trois neurones de SmolLM2 pôle par pôle, puis survole une courbe de sonde et une carte de chaleur de patching. |
| [Caractéristiques et dictionnaires](explorables/12-features-and-dictionaries.html) | 12 | Change la parcimonie du modèle jouet, puis parcours les latents du SAE, les neurones bruts et les caractéristiques de GPT-2 d'après leurs contextes les plus forts. |
| [À l'intérieur des modèles de vision et JEPA](explorables/13-inside-vision-and-jepa.html) | 13 | Fais défiler les canaux 45–65 de la couche 4e d'InceptionV1 sur six jeux d'images, vois les rendus de Lucent, parcours trois neurones de CLIP, compare les sondes JEPA. |
| [Comment l'entraînement trouve une solution](explorables/14-how-training-finds-a-solution.html) | 14 | Fais courir trois optimiseurs sur une perte en 2-D depuis le départ et le taux de ton choix, parcours la grille des taux d'apprentissage, rejoue les courbes de grokking. |
| [Géométrie des représentations](explorables/15-geometry-of-representations.html) | 15 | Fais glisser un segment à travers les régions d'un petit réseau ReLU, change la largeur, regarde le décompte ; dimension intrinsèque et CKA à côté. |
| [Apprentissage auto-supervisé et JEPA](explorables/16-self-supervised-and-jepa.html) | 16 | Entraîne un JEPA en 2-D en direct, active ou coupe le stop-grad, la cible EMA et le terme de variance ; rejoue les exécutions d'effondrement sur CIFAR-10 et les sondes. |
| [Apprendre des préférences](explorables/17-learning-from-preferences.html) | 17 | Fais glisser les scores des objets et regarde les probabilités des paires, bouge β et regarde la perte DPO d'une paire, lis des réponses avant et après l'entraînement. |
| [Au-delà de l'attention](explorables/18-beyond-attention.html) | 18 | Fais avancer un cache KV et deux états récurrents token par token, et pilote une récurrence à deux états par ses décroissances et sa porte. |
| [Lois d'échelle](explorables/19-scaling-laws.html) | 19 | Parcours les six vraies courbes, fais glisser N et D sur une surface ajustée et lis la perte et le coût, vois quelle taille gagne à chaque budget. |
| [Apprentissage en contexte](explorables/20-in-context-learning.html) | 20 | Place des points et regarde la prédiction d'un réseau entraîné et la droite des moindres carrés bouger ensemble ; parcours les courbes d'erreur et les prompts few-shot. |
| [Récupération et mémoire](explorables/21-retrieval-and-memory.html) | 21 | Tape une question et vois BM25 et le cosinus classer 200 paragraphes côte à côte, avec la part de chaque mot dans le score BM25. |
| [Raisonner au moment du test](explorables/22-reasoning-at-test-time.html) | 22 | Parcours les vraies réponses, huit échantillons par problème, fais glisser n et regarde le vote et les courbes d'exactitude bouger. |
| [Compression](explorables/23-compression.html) | 23 | Quantifie un bloc de vrais poids avec le nombre de bits et la taille de groupe que tu choisis, et regarde l'histogramme d'erreur ; vois ce que l'élagage retire. |
| [Apprentissage par renforcement](explorables/24-reinforcement-learning.html) | 24 | Joue au bandit à la main contre les trois règles, rejoue un épisode de CartPole après entraînement, parcours les courbes et l'écrêtage (clip) de PPO. |
| [Modèles du monde et planification](explorables/25-world-models-and-planning.html) | 25 | Dessine des murs, place l'agent et le but, et regarde les deux planificateurs choisir leurs déplacements, avec le chemin que chacun imagine. |
| [RL avec un vérificateur](explorables/26-rl-with-a-checker.html) | 26 | Inverse les récompenses dans un groupe et regarde les avantages de GRPO, de Dr. GRPO et de RLOO ; rejoue l'entraînement ; fais glisser k et compare le pass@k avant et après. |
| [La mémoire comme matrice](explorables/27-memory-as-a-matrix.html) | 27 | Écris des paires clé-valeur dans un état que tu vois et relis-les sous chaque règle ; vois quelles paires survivent, le rappel face à la taille de l'état, et la mémoire de deux vrais modèles quand le contexte grandit. |
| [Moins de bits, dès l'entraînement](explorables/28-fewer-bits-trained-in.html) | 28 | Compare des poids ternaires appris dès l'entraînement à des poids flottants arrondis après coup, à taille de fichier égale ; arrondis les clés qu'un vrai modèle a mises en cache et vois ce que garde le cache quantifié de mlx-lm. |
| [Apprendre du neuf sans perdre l'ancien](explorables/29-learning-new-keeping-old.html) | 29 | Toutes les exécutions sur un seul nuage de points : l'oubli face au gain sur le nouveau texte ou à la KL par rapport au modèle de départ ; la rétropropagation ordinaire qui perd la capacité d'apprendre ; où part la mémoire d'un pas LoRA. |
| [Apprendre sans passe arrière](explorables/30-learning-without-a-backward-pass.html) | 30 | Entraîne cinq petits réseaux en direct, une règle chacun, côte à côte ; lis ce que chacun ajoute en mémoire quand le réseau s'approfondit, et comment l'erreur du codage prédictif s'estompe couche après couche. |
| [Un modèle du monde à partir de pixels](explorables/31-world-model-from-pixels.html) | 31 | Place l'agent et le but, vois le coût du planificateur à travers les pièces, et regarde les chemins imaginés par CEM se resserrer tour après tour ; active les termes de PLDM sur la grille du module 25. |
| [L'explication est-elle réelle ?](explorables/32-is-the-explanation-real.html) | 32 | Parcours les latents des SAE et des transcodeurs avec le vrai neurone à côté de chacun, sur un modèle entraîné et sur un modèle aléatoire ; clique à travers un graphe d'attribution et compare-le à de vraies ablations. |
| [Du texte par débruitage](explorables/33-text-by-denoising.html) | 33 | Regarde une ligne de Shakespeare se démasquer pas à pas, fais glisser de 1 à 128 pas, joue une ligne en diffusion par blocs, et vois quand des données répétées permettent à la diffusion de dépasser un modèle de gauche à droite. |
| [Les prompts comme paramètres](explorables/34-prompts-as-parameters.html) | 34 | Parcours les diapositives, prédis le score de test du meilleur optimiseur, rejoue n'importe laquelle des douze exécutions événement par événement, et lis chaque instruction choisie avec son score par étiquette. |
| [Évolution avec un LLM comme mutateur](explorables/35-evolution-with-an-llm-mutator.html) | 35 | Parcours les diapositives, prédis combien de boîtes la meilleure règle évoluée utilise sur les instances mises de côté, rejoue une exécution prompt par prompt, et range une instance mise de côté avec quatre règles côte à côte. |
| [Des preuves qu'une machine peut vérifier](explorables/36-proofs-a-machine-can-check.html) | 36 | Avance dans une preuve en Lean tactique par tactique, prédis ce que démontrent le modèle et les preuves d'une ligne, puis bouge les agents et les taux du modèle à stocks et flux de l'essaim et regarde la bibliothèque se remplir. |

### Quiz

Chacun des trente-six modules numérotés, plus les trois modules Origines et
l'atelier passerelle 05½, a son **quiz de 10 questions**. Chaque question
s'appuie sur le code, les figures et les nombres mesurés du module, avec une
explication qui s'affiche dès que tu réponds. Commence par
[`quizzes/index.html`](quizzes/index.html), qui liste les quarante et affiche ton
score pour chacun. Rien n'est envoyé : réponses et scores restent dans le
`localStorage` de ton navigateur, et chaque quiz a un bouton de remise à zéro.
Une question manquée dans l'un d'eux revient dans une seule liste,
[À revoir aujourd'hui](quizzes/review.html).

### Carte du cours

La **carte du cours** est un tableau de bord visuel de tout le cours sur une
seule page : une fiche par module avec sa figure emblématique, les résultats
mesurés que ce module a vraiment produits, et des liens directs vers son
explorable et son quiz. Des cases à cocher te laissent marquer les modules au
fur et à mesure que tu les finis ; comme les quiz, elles restent dans ton
navigateur et ne sont envoyées nulle part.

Lis-la en ligne sur **<https://wynch.github.io/ml-course/map.html>**, ou ouvre
`map.html` quand tu sers la racine du dépôt en local.

Régénère-la après avoir changé une figure ou un nombre :

```bash
uv run tools/coursemap/build_map.py
```

La source de vérité est `tools/coursemap/template.html` : modifie celle-là,
jamais le `map.html` généré, qui est ce modèle avec chaque figure de module
intégrée en URI data:. La carte a d'abord vécu comme un artefact claude.ai
ponctuel ; la copie publiée ici sur GitHub Pages est désormais celle qu'on
maintient.

### Compagnon de recherche

[`research/`](research/) contient quatre pages qui relient le cours à la
recherche actuelle, toutes construites autour d'une question : *pourquoi*
est-ce que ça marche ?

- **Hidden Patch** ([`research/index.html`](research/index.html)) : dix-huit
  chapitres sur l'apprentissage prédictif et JEPA, l'effondrement, le biais
  implicite, la généralisation, l'interprétabilité, le raisonnement, les modèles
  du monde, l'efficacité de l'IA embarquée et la vie artificielle, chacun avec des
  ateliers interactifs, trois points à retenir et un quiz.
- **The Why Atlas** ([`research/why-atlas.html`](research/why-atlas.html)) :
  environ 85 personnes et articles reliés à quatorze questions « pourquoi ».
- **Carte du domaine JEPA** ([`research/jepa-field-map.html`](research/jepa-field-map.html)) :
  la littérature sur JEPA, filtrable par thème.
- **Programme de recherche en IA embarquée** ([`research/agenda.html`](research/agenda.html)) :
  onze questions ouvertes qu'une personne seule peut creuser avec un ordinateur
  portable ou un téléphone, chacune avec une première expérience écrite avant
  tout code et les articles sur lesquels elle s'appuie.

Ce sont de simples pages HTML, avec des polices auto-hébergées et aucun appel
réseau à l'exécution ; le lecteur les embarque, elles marchent donc hors ligne
dans `reader/research/`.

### Cent coups

[`moves/index.html`](moves/index.html) résume le domaine en un seul défilement :
un nuage de 420 points se remodèle au fil de cent coups, avec une courte fiche pour
chacun ; la page est pensée d'abord pour le téléphone. C'est un seul fichier HTML sans appel
réseau ; il emprunte les polices des pages de recherche, et le lecteur l'embarque
dans `reader/moves/`.

### La maison du modèle

[`palace/index.html`](palace/index.html) est un palais de mémoire du cours : une
maison que tu parcours, une pièce par module et un objet par idée clé. Chaque
étage dit ce qui arrive aux poids, du vieux jardin jusqu'à la tour. Elle ne fait
aucun appel réseau, et le lecteur l'embarque dans `reader/palace/`.

### Jeux

Neuf petits jeux dans `games/`, chacun bâti sur une idée de ML. Tu joues
d'abord ; chaque niveau se termine par une courte fiche qui nomme l'idée que tu
viens d'utiliser. Comme les explorables, chacun tient dans un seul fichier HTML,
sans dépendance ni appel réseau. Ta progression reste dans ton navigateur. Ouvre
la liste dans [`games/index.html`](games/index.html).

| Jeu | Idée | Ce que tu fais |
|---|---|---|
| [Fog Golf](games/fog-golf.html) | Descente de gradient | Joue au golf dans le brouillard avec pour seul repère la pente sous la balle ; choisis la force, puis ajoute du momentum. |
| [Neuron Factory](games/neuron-factory.html) | Réseaux et paramètres | Construis un trieur avec des neurones et des molettes, avec le moins de molettes possible, puis laisse le mode « blâme » le régler. |
| [Creature Trainer](games/creature-trainer.html) | Surapprentissage et double descente | Choisis la taille d'une créature qui ajuste des courbes à la salle de sport, puis teste-la sur des points nouveaux dans la nature. |
| [Border Desk](games/border-desk.html) | Classification et calibration | Tamponne des passeports selon une règle cachée, dis à quel point tu es sûr, lis le rapport de fin de journée. |
| [Reward Hacker](games/reward-hacker.html) | Apprentissage par renforcement | Écris la récompense d'un agent de Q-learning et corrige chaque faille qu'il trouve. |
| [Spotlight Heist](games/spotlight-heist.html) | Attention | Répartis la lumière du projecteur du dernier mot vers les mots précédents pour casser le code. |
| [Expert Metro](games/expert-metro.html) | Mélange d'experts | Envoie chaque passager vers deux stations sur quatre, garde une charge équilibrée, puis entraîne un routeur. |
| [Neuron Detective](games/neuron-detective.html) | Interprétabilité | Étiquette huit neurones d'après ce qui les active, puis prédis leurs activations sur un nouveau texte. |
| [Lab Tycoon](games/lab-tycoon.html) | Lois d'échelle | Partage chaque budget de calcul entre la taille du modèle et les données, et bats les labos rivaux. |

---

## Bâti sur

Ce cours s'appuie sur la
[plateforme d'apprentissage de Hugging Face](https://huggingface.co/learn),
gratuite et ouverte. Chaque parcours puise directement dans un ou plusieurs de
ces cours : va plus loin là-bas quand tu veux. Pour le catalogue complet, une
correspondance module par module, les certifications et des suites conseillées,
ainsi qu'une seconde partie sur les meilleures ressources gratuites vérifiées
*au-delà* de Hugging Face, des explications interactives aux cours
universitaires et aux implémentations annotées, consulte **[RESOURCES.md](RESOURCES.md)**.

- **[LLM Course](https://huggingface.co/learn/llm-course)** — transformers, tokeniseurs, `datasets` et fine-tuning.
- **[smol-course](https://huggingface.co/learn/smol-course)** — SmolLM3, TRL, LoRA et fine-tuning de petits modèles.
- **[Agents Course](https://huggingface.co/learn/agents-course)** — smolagents et motifs agentiques.
- **[MCP Course](https://huggingface.co/learn/mcp-course)** — le Model Context Protocol.
- **[Community Computer Vision Course](https://huggingface.co/learn/computer-vision-course)** — ViT et apprentissage par transfert en vision.
- **[Diffusion Course](https://huggingface.co/learn/diffusion-course)** — diffusion par débruitage et `diffusers`.
- **[Deep RL Course](https://huggingface.co/learn/deep-rl-course)** — les bases de l'apprentissage par renforcement.
- **[Open-Source AI Cookbook](https://huggingface.co/learn/cookbook)** — des recettes pratiques, centrées sur une tâche.
