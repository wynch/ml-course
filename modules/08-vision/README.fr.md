<!-- i18n: source=README.md sha256=02d4df1e439e -->
# Module 08 — Vision : des convolutions aux ViT

Tu as passé cinq modules à apprendre à lire à un transformer. On pointe
maintenant la même mécanique sur des pixels. La surprise de ces dernières années,
c'est que la vision n'avait *pas* besoin d'une architecture fondamentalement
nouvelle : le **Vision Transformer (ViT)** découpe une image en patchs, appelle
chaque patch un « token » et fait tourner le bloc que tu as construit au
module 04, sans le masque causal. Ce module parcourt tout le chemin : tu pars de
la modeste **convolution** (le biais inductif qui a régné sur la vision pendant
dix ans), tu regardes un tout petit CNN *inventer ses propres détecteurs de
contours*, puis tu passes aux ViT, tu regardes où va leur attention, tu en affines
un sur un vrai jeu de données, et tu finis avec **CLIP**, qui classe des images
qu'on ne l'a jamais entraîné à classer.

**Parcours 3 · Tour d'horizon** pose la question : *La même mécanique marche-t-elle au-delà du texte écrit de gauche à droite : sur des pixels, sur du bruit, sur des actions ?*
Ce module essaie les pixels, avec le bloc du module 04 qui lit des patchs
d'image ; le [module 09](../09-diffusion/README.md) entraîne un réseau à
retransformer du bruit en données ; le [module 33](../33-text-by-denoising/README.md)
applique le débruitage au texte, écrit dans n'importe quel ordre au lieu de
gauche à droite ; et le [module 10](../10-agents/README.md) met un modèle de
langage dans une boucle où ses sorties sont des actions.

On suit le [Community Computer Vision Course de Hugging Face](https://huggingface.co/learn/computer-vision-course)
(unités 1–3), et tout reste pratique et visuel.

**🕹 Interactif :** [Convolution contre patchs](../../explorables/08-conv-vs-patches.html) —
fais glisser les vrais noyaux de ce module sur une vraie image et regarde la carte
de caractéristiques se peindre, puis regarde la même image devenir la suite de
patchs d'un ViT.

**✅ Quiz :** [10 questions](../../quizzes/08.html) — teste-toi après le CNN et le ViT.

## Objectifs

À la fin, tu sauras :

- implémenter la **convolution 2D de zéro** et expliquer les noyaux classiques
  (contours / flou / netteté) comme des sommes pondérées glissantes ;
- formuler le **biais inductif de la convolution** (localité + partage des poids)
  et *voir* un CNN apprendre des détecteurs de contours et de taches sans aucune
  supervision des filtres ;
- expliquer comment un ViT **découpe une image en patchs, ses tokens**, et relier
  chaque composant du ViT au transformer de texte que tu connais déjà ;
- lire des **cartes d'attention** sur des images (« où le modèle regarde-t-il ? »)
  avec l'attention du [CLS] à la dernière couche et l'attention rollout
  (l'attention cumulée de couche en couche) ;
- **affiner un ViT pré-entraîné** sur un vrai jeu de données avec le `Trainer` de
  Hugging Face, et lire des courbes d'entraînement, une matrice de confusion et
  des prédictions par classe ;
- lancer une classification **zero-shot avec CLIP** (sans exemple) à partir de
  prompts textuels, et raisonner sur le compromis entre *échelle du
  pré-entraînement* et *fine-tuning (affinage) propre à la tâche*.

## Le pont théorique : deux biais inductifs

Une **convolution** contient des hypothèses fortes : les caractéristiques
(features) sont *locales* (un pixel s'explique par ses voisins) et *équivariantes par
translation* : décaler l'entrée décale la sortie d'autant, parce que le même noyau
glisse partout, donc un contour est un contour où qu'il apparaisse. C'est grâce à
ce biais que les CNN apprennent avec une quantité modeste de données, mais il *limite* aussi ce
qu'ils peuvent exprimer.

Un **Vision Transformer** jette presque tout cela. Il découpe l'image en patchs,
transforme chacun en vecteur par une projection linéaire, ajoute un embedding
(plongement) de position, et laisse l'**auto-attention** décider quels patchs parlent à quels
autres, globalement, dès la première couche. Un a priori plus faible, plus de
souplesse ; il lui faut plus de données (ou un gros pré-entraînement) pour que ça
paie. C'est le même bloc que pour le texte, sans le masque causal, avec une autre
façon de transformer l'entrée en tokens :

```mermaid
flowchart TB
    subgraph CNN["CNN — strong, local prior"]
        A["image (H×W×3)"] --> B["conv: sliding kernels<br/>locality + weight sharing"]
        B --> C["pool / more convs"]
        C --> D["class head"]
    end
    subgraph ViT["ViT — weak prior, global attention"]
        E["image (224×224×3)"] --> F["cut into 16×16 patches"]
        F --> G["flatten + linear projection<br/>= patch tokens"]
        G --> H["+ position emb, prepend [CLS]"]
        H --> I["transformer encoder<br/>(module 04's block, no causal mask)"]
        I --> J["[CLS] → class head"]
    end
```

Tout le module sert à te faire toucher du doigt les deux côtés de ce compromis.

## Ce que tu verras

**1a : la convolution, une somme pondérée glissante.** Un noyau conçu à la main
n'est qu'une petite grille de poids. Fais-le glisser sur l'image : des poids
différents font ressortir des structures différentes, contours verticaux, contours
horizontaux, tous les contours, flou, netteté.

![noyaux conçus à la main](figures/conv_kernels.png)

**1b : le réseau invente ses propres détecteurs de contours.** En pratique,
personne ne choisit les noyaux à la main. Entraîne un CNN à deux couches sur
FashionMNIST, les images de vêtements que le MLP du module 02 a appris à trier, et
les filtres 5×5 de sa première couche s'organisent en détecteurs de contours
orientés et de taches ; les cartes de caractéristiques en dessous s'allument
exactement sur ces structures. C'est de l'extraction de caractéristiques
*apprise*, et c'est la raison pour laquelle l'apprentissage profond a supplanté la
vision conçue à la main.

![filtres appris](figures/learned_filters.png)

**2 : un ViT découpe une image en patchs, ses tokens.** Le pont vers les
modules 03–05, au sens propre : une image 224×224 devient une grille 14×14 de
patchs 16×16, chacun aplati puis projeté linéairement en un token. 196 tokens de
patch + 1 `[CLS]`, puis le bloc de transformer que tu connais pour le texte, sans
masque causal.

![grille de patchs](figures/patch_grid.png)

| aspect | transformer de texte (modules 04/05) | Vision Transformer |
| --- | --- | --- |
| unité d'entrée | token de sous-mot BPE | patch de 16×16 pixels |
| longueur de la séquence | jusqu'à la longueur de contexte | 196 patchs + 1 `[CLS]` |
| embedding | table de tokens apprise | projection linéaire du patch aplati |
| information de position | table apprise (module 04) ou RoPE (SmolLM2, module 05) | embedding de position appris |
| bloc de l'encodeur | MHSA (auto-attention multi-têtes) + MLP + normalisation, **masque causal** | mêmes pièces, **aucun masque** : chaque patch voit tous les patchs |
| couches / taille cachée / têtes | ~30 / 512–4096 / 8–32 | 12 / 768 / 12 (ViT-base) |
| lecture du résultat | tête qui prédit le token suivant | `[CLS]` → tête de classification |

**3 : où regarde le ViT ?** Les poids d'attention, superposés à la photo.
L'attention du `[CLS]` à la dernière couche est faite de pics isolés ;
l'**attention rollout** donne une carte plus propre. Elle multiplie les matrices
d'attention des 12 couches, chacune d'abord mélangée en 0.5·A + 0.5·I pour que
l'identité tienne lieu de connexion directe (skip). Remarque l'échec honnête sur
la feuille de haricot : ViT-base ne connaît que les classes d'ImageNet, donc il
propose « leaf beetle » (chrysomèle, un insecte), mais son *attention va quand
même à la feuille*.

![cartes d'attention](figures/attention_maps.png)

Lis ces cartes avec prudence. Les grands ViT développent quelques tokens
*artefacts* : des patchs d'arrière-plan de très grande norme, qui absorbent
l'attention et portent une information globale, si bien qu'une carte peut s'allumer
là où rien ne compte dans l'image.
*Vision Transformers Need Registers* ([arXiv 2309.16588](https://arxiv.org/abs/2309.16588))
les a découverts et a ajouté quelques tokens « registres » pour que cette
information puisse loger ailleurs ; DINOv3 ([arXiv 2508.10104](https://arxiv.org/abs/2508.10104))
garde propres ses caractéristiques de patch grâce à un terme d'entraînement
supplémentaire. L'attention montre où l'information circule, pas ce que le modèle
utilise.

**4 : le fine-tuning d'un ViT sur `beans`.** On prend un **ViT-tiny** pré-entraîné
sur ImageNet (5.7M paramètres), on remplace sa tête à 1000 classes (la dernière
couche linéaire, qui transforme les caractéristiques en scores de classe) par une
tête neuve à 3 classes, et on affine l'ensemble des 5.5M poids sur
[`beans`](https://huggingface.co/datasets/AI-Lab-Makerere/beans), un jeu de
données de maladies des feuilles (1034 images d'entraînement). L'autre option,
moins coûteuse, est la *sonde linéaire* : elle gèle le backbone (le corps
pré-entraîné du réseau) et n'entraîne que la nouvelle tête.

![échantillons de beans](figures/beans_samples.png)

Quatre époques, environ une minute sur un M5, et la perte s'effondre pendant que
l'exactitude de validation monte à ~98% :

![courbes d'entraînement](figures/training_curves.png)

Sur le jeu de test, mis de côté, il atteint **95.3%** (122 sur 128 ; les chiffres
sont dans [`results/finetune.json`](results/finetune.json)). Les jeux
d'entraînement, de validation et de test et la matrice de confusion sont les
outils de l'[atelier 05½](../05a-data-evaluation/README.md), cette fois sur des
images. La matrice de confusion montre les six erreurs : trois confondent les
deux *maladies* entre elles, et trois concernent « healthy » (saine) :

![matrice de confusion](figures/confusion_matrix.png)

Des prédictions par classe avec leur confiance, dont une erreur honnête et sûre
d'elle (une feuille saine appelée `bean_rust`) :

![prédictions](figures/predictions.png)

**Devine d'abord.** CLIP a appris à associer des images à leurs légendes. Décris-lui
chaque classe de feuille en quelques mots, sans aucun entraînement sur beans. Le
hasard donne 33%, et notre ViT affiné a obtenu 95.3% : combien obtient CLIP ? Note un
nombre.

**5 : CLIP en zero-shot, sans aucun entraînement.** [CLIP](https://huggingface.co/openai/clip-vit-base-patch32)
a été pré-entraîné à associer des images à leurs légendes. On classe le *même* jeu
de test de beans avec rien d'autre que des prompts textuels qui décrivent les
symptômes visibles, sans fine-tuning. La matrice de similarité montre le choix de
CLIP (cadre rouge) pour chaque image ; il s'effondre vers une seule classe et
arrive à **43.8%** (56 sur 128,
[`results/clip_zeroshot.json`](results/clip_zeroshot.json)), à peine au-dessus des
33% du hasard et bien en dessous des **95.3%** de notre modèle affiné.

![similarité CLIP](figures/clip_similarity.png)

La leçon n'est pas « CLIP est mauvais » : CLIP est *stupéfiant* en reconnaissance à
vocabulaire ouvert (il peut noter n'importe quelle classe que tu écris en texte,
pas une liste fixe) pour les choses qu'il a vues pendant son pré-entraînement. La
leçon, c'est qu'un énorme a priori généraliste ne remplace **pas** quelques
minutes de fine-tuning propre à la tâche sur une distribution étroite et
spécialisée (des maladies agricoles aux différences fines). L'échelle et le
fine-tuning se complètent, ils ne se remplacent pas.

CLIP ViT-B/32 date de 2021. Des encodeurs image-texte plus récents sont plus forts
et plus petits : SigLIP 2 ([arXiv 2502.14786](https://arxiv.org/abs/2502.14786))
apporte une meilleure localisation et de meilleures caractéristiques denses, et MobileCLIP2
([arXiv 2508.20691](https://arxiv.org/abs/2508.20691)) vise les téléphones. Mets-en
un ici à la place de CLIP et vois si l'écart avec le fine-tuning se réduit ; on ne
l'a pas essayé. Les modèles de vision conçus pour les téléphones mélangent aussi
les deux côtés de ce module : MobileNetV4 ([arXiv 2404.10518](https://arxiv.org/abs/2404.10518))
et l'encodeur de FastVLM ([arXiv 2412.13303](https://arxiv.org/abs/2412.13303))
utilisent des convolutions au début, là où les images sont grandes, et l'attention
ensuite.

## Pas-à-pas pratique

Tout tourne depuis le projet uv `python/`. Synchronise d'abord l'environnement
(il récupère torch, transformers, datasets ; les modèles et les jeux de données se
téléchargent dans le cache Hugging Face par défaut, jamais dans le dépôt) :

```bash
cd modules/08-vision/python
```

```bash
uv sync
```

**La convolution de zéro** : applique les noyaux classiques et affiche une
autovérification (instantané) :

```bash
uv run python src/conv.py
```

**Entraîne le tout petit CNN** et regarde-le apprendre (~15 s sur M5, télécharge
FashionMNIST une fois). Il mesure l'exactitude sur 1 000 images de test de
FashionMNIST après chaque époque ; ces images servent donc de jeu de validation :

```bash
uv run python src/cnn.py
```

**Anatomie d'un ViT** : découpe une image vide en patchs et confirme la forme de la
séquence, (196, 768) (instantané) :

```bash
uv run python src/vit_anatomy.py
```

**L'attention rollout** sur la photo de Grace Hopper fournie (~5 s après le
téléchargement de ViT-base) :

```bash
uv run python src/attention.py
```

**Affine ViT-tiny sur beans** : le vrai entraînement (~1 min sur M5, donne des
exactitudes de validation et de test honnêtes) :

```bash
uv run python src/finetune.py
```

**CLIP en zero-shot** sur le jeu de test de beans (~15 s, affiche l'exactitude
zero-shot) :

```bash
uv run python src/clip_zeroshot.py
```

**Régénère toutes les figures** de ce README (réentraîne le CNN *et* le ViT sur
beans, donc prévois ~3 min sur M5) :

```bash
uv run python src/figures.py
```

Tu peux aussi ne générer que certaines figures, par exemple celles du Vision
Transformer :

```bash
uv run python src/figures.py patches attention
```

### Durées honnêtes sur M5

| étape | ce qu'elle fait | durée (M5, MPS) | résultat |
| --- | --- | --- | --- |
| `src/conv.py` | autovérification de la convolution numpy | < 1 s | — |
| `src/cnn.py` | entraîne TinyCNN, 6 époques | ~15 s | 79.3% en validation |
| `src/attention.py` | rollout de ViT-base, 1 image | ~5 s | "military uniform" |
| `src/finetune.py` | affine ViT-tiny, 4 époques | ~55 s | **95.3%** en test |
| `src/clip_zeroshot.py` | CLIP zero-shot, 128 images | ~15 s | **43.8%** |
| `src/figures.py` (toutes) | réentraînement + les 9 figures | ~3 min | 9 PNG |

(Les premières exécutions sont plus lentes : elles téléchargent les jeux de données
et les trois checkpoints, ViT-tiny 23 Mo, ViT-base 346 Mo, CLIP 605 Mo.) Chaque
script d'entraînement écrit ses chiffres dans [`results/`](results/) : `cnn.json`,
`finetune.json`, `clip_zeroshot.json`, et `swap_dataset.json` pour l'exercice (c).
Relancés le 2026-10-19 : les quatre se reproduisent.

## Exercices

Des squelettes avec des marqueurs `# TODO(you):` dans [`exercises/`](exercises/) ;
des solutions de référence vérifiées dans [`solutions/`](solutions/). Vérifie (a)
depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -k patchify -v` ; (b) et (c)
montrent leur propre résultat. Sans `CHECK=exercises`, les tests vérifient nos
solutions.

- **(a) `exercise_a_patchify.py`** : implémente la fonction `patchify` de zéro avec
  numpy (reshape → transpose → reshape). C'est la toute première opération d'un
  ViT ; le test vérifie à la fois la forme de la sortie et l'ordre des patchs.
- **(b) `exercise_b_your_photo.py`** : branche le script d'attention rollout et
  lance-le sur **ta propre photo**, puis interprète la carte de chaleur. Essaie une
  photo de studio bien nette, puis une scène encombrée :

  ```bash
  uv run python ../exercises/exercise_b_your_photo.py /path/to/your_photo.jpg
  ```

- **(c) `exercise_c_swap_dataset.py`** : remplace `beans` par un autre petit jeu
  d'images de HF ([`Bingsu/Cat_and_Dog`](https://huggingface.co/datasets/Bingsu/Cat_and_Dog),
  2 classes) et relance le fine-tuning. Comme les chats et les chiens sont très
  présents dans ImageNet, ViT-tiny se transfère presque instantanément : la
  solution de référence atteint **96%** d'exactitude de test (96.5% en validation)
  sur un sous-ensemble de 800 images en environ 18 s d'entraînement (2 époques).
  Rends compte de ce qui se transfère : les caractéristiques fines des maladies du
  haricot ont dû être apprises de zéro ; chat contre chien est presque résolu par
  le backbone pré-entraîné.

  ```bash
  uv run python ../solutions/solution_c_swap_dataset.py
  ```

## Lancer tous les tests

```bash
uv run pytest
```

Les tests rapides (convolution numpy, patchify, équivalence des solutions) tournent
en ~2 s ; le seul test marqué `slow` télécharge Cat_and_Dog et entraîne quelques pas
pour prouver que la solution du changement de jeu de données tourne vraiment
(~12 s). Exclus-le avec `-m "not slow"`.

## Bilan : tu sais maintenant…

- implémenter la convolution 2D et expliquer les noyaux de contours, de flou et de
  netteté comme des sommes pondérées locales, et pourquoi le padding (remplissage)
  `same` ou `valid` change la forme de la sortie ;
- décrire le **biais inductif de la convolution** et pourquoi les filtres de la
  première couche d'un CNN entraîné ressemblent à des détecteurs de contours
  orientés et de taches ;
- expliquer, de bout en bout, comment un ViT transforme une image en une suite de
  tokens de patch, et associer chaque bloc du ViT à son équivalent dans le
  transformer de texte du module 04 ;
- calculer et lire des cartes de chaleur d'**attention rollout**, et raisonner sur
  un modèle dont l'attention va à la bonne région alors qu'il prédit la mauvaise
  étiquette (hors distribution) ;
- affiner un ViT pré-entraîné avec le `Trainer`, et interpréter des courbes
  d'entraînement, une matrice de confusion et des prédictions accompagnées de leur
  confiance ;
- lancer une classification **zero-shot avec CLIP** et dire quand un
  pré-entraînement généraliste bat le fine-tuning et quand il ne le bat pas.

## Suite

[Module 09](../09-diffusion/README.md) : ce module classait des images. Le
module 09 en fabrique : il entraîne un réseau qui part de bruit pur et le retire
pas à pas.

## Liens

- [Hugging Face Community Computer Vision Course](https://huggingface.co/learn/computer-vision-course)
  — unités 1–3 (bases, CNN, Vision Transformers)
- [transformers : guide de la tâche de classification d'images](https://huggingface.co/docs/transformers/tasks/image_classification)
- [Documentation de `timm` (PyTorch Image Models)](https://huggingface.co/docs/timm)
- [L'article ViT : *An Image is Worth 16×16 Words*](https://arxiv.org/abs/2010.11929)
- [Attention rollout : Abnar & Zuidema, 2020](https://arxiv.org/abs/2005.00928)
- [Model card de CLIP : `openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32)
- [Jeu de données `beans`](https://huggingface.co/datasets/AI-Lab-Makerere/beans)
