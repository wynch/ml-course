<!-- i18n: source=README.md sha256=877ff28e355b -->
# Module 09 — Diffusion : apprendre à débruiter

*Détruire est facile ; apprendre à inverser la destruction, c'est la modélisation
générative.* Le module 08 a appris à un réseau à nommer ce qu'il y a dans une
image ; celui-ci apprend à un réseau à en fabriquer une. Tu as construit des
transformers et affiné des LLM, des modèles qui prédisent le token suivant. Les
modèles de diffusion génèrent autrement : ils partent de **bruit pur** et
**l'enlèvent petit à petit** jusqu'à ce qu'une structure apparaisse. Ce module
construit cette idée trois fois : d'abord sur un nuage de points 2D que tu peux
regarder se dissoudre et se reformer, puis avec un DDPM écrit de zéro sur les
images de FashionMNIST, puis la même chose à la manière industrielle avec
`diffusers` de Hugging Face. Il se termine sur la route vers Stable Diffusion. Il
adapte les unités 1–2 du
[cours de Hugging Face sur les modèles de diffusion](https://huggingface.co/learn/diffusion-course).

**🕹 Interactif :** [Diffusion sur une spirale](../../explorables/09-diffusion.html) —
amène une spirale 2D jusqu'au bruit pur avec le curseur, puis lance en direct dans ton
navigateur le débruiteur entraîné de ce module pour en ressortir la spirale.

**✅ Quiz :** [10 questions](../../quizzes/09.html) — teste-toi une fois que le débruiteur produit des échantillons.

## Objectifs

À la fin, tu sauras :

- Expliquer le **processus avant** (ajouter du bruit gaussien selon une
  planification) et pourquoi il a une forme close qui te fait sauter à n'importe
  quel pas de temps d'un seul coup.
- Expliquer le **processus inverse** et l'**objectif de prédiction du bruit** :
  entraîner un réseau à prédire le bruit ajouté, puis le soustraire pas à pas.
- Implémenter la diffusion de bout en bout sur des données 2D : planification,
  embedding (plongement) temporel sinusoïdal, MLP, boucle d'échantillonnage ; et
  *voir* le champ de vecteurs de débruitage appris.
- Écrire un petit **UNet** et entraîner un **mini-DDPM** sur FashionMNIST jusqu'à
  des échantillons reconnaissables (quoique flous) en quelques minutes sur un Mac à
  puce M.
- Utiliser `diffusers` pour charger un DDPM pré-entraîné, puis **changer de
  scheduler** (DDPM→DDIM) et lire le compromis entre qualité et nombre de pas, en
  reliant chaque pièce à ce que tu as construit à la main.
- Décrire la **diffusion latente**, le **conditionnement par le texte** et le
  **guidage sans classifieur** (classifier-free guidance) : les trois idées qui
  font d'un débruiteur Stable Diffusion.

## Ce que tu verras

Le **processus avant** sur une spirale 2D : la structure se dissout en bruit
gaussien isotrope à mesure que le pas de temps `t` augmente. Il est *donné*, pas
appris : de l'algèbre pure.

![processus avant](./figures/forward_process.png)

Le **processus inverse**, la partie qu'on apprend. Du bruit pur, réorganisé en
spirale par un petit MLP appliqué ~200 fois :

![processus inverse](./figures/reverse_process.gif)

**Devine d'abord.** Prends un point qui n'est presque que du bruit. Dans quelle
direction le réseau entraîné le pousse-t-il : vers le bras le plus proche de la
spirale, ou vers le milieu de toute la forme ? Choisis une réponse.

Ce que le réseau a vraiment appris : le **champ de vecteurs de débruitage**
(`−ε`, qui est proportionnel au score des données bruitées). Le *score* est
`∇ₓ log p(x_t)`, la direction dans laquelle les données bruitées deviennent plus
probables ; `−ε/√(1−ᾱ_t)` en est une estimation. Quand `t` est grand, le champ
pointe en gros vers le centre de masse des données ; quand `t` est petit, il se
resserre vers la variété que forme la spirale :

![champ de vecteurs](./figures/vector_field.png)

Quand le bruit est fort, un point peut venir de n'importe où sur la spirale : la
meilleure estimation est donc la moyenne de toute la spirale.

La même idée, sur des **images**. Un UNet écrit de zéro, entraîné sur
FashionMNIST (les images de vêtements du module 02) : les mêmes 16 bruits de
départ, et le même bruit à chaque pas inverse, échantillonnés à des checkpoints
successifs de l'entraînement. Il apprend à *mieux rêver* :

![mieux rêver](./figures/ddpm_dreaming.png)

La **trajectoire de débruitage** d'un échantillon, `t = T → 0` (du bruit pur au
vêtement) :

![trajectoire de débruitage](./figures/ddpm_trajectory.png)

Les échantillons finaux du mini-DDPM écrit de zéro : des chemises, des pantalons,
des sacs et des bottines reconnaissables :

![échantillons du mini-DDPM](./figures/ddpm_samples.png)

**À la manière de Hugging Face** : un DDPM pré-entraîné, échantillonné avec
**DDIM** en 10 / 50 / 200 pas (même UNet, même graine). Regarde la qualité monter
avec le nombre de pas, et note le coût en temps écoulé :

![pas de DDIM et qualité](./figures/ddim_steps_quality.png)

## Théorie : détruire est facile, inverser la destruction, c'est la modélisation générative

### Le processus avant (fixe)

Prends un point de données `x0`. Ajoute un peu de bruit gaussien, encore et
encore, pendant `T` pas. Chaque pas est `x_t = sqrt(1-β_t)·x_{t-1} + sqrt(β_t)·ε`.
Les valeurs `β_t` sont la **planification du bruit**. Après assez de pas, on ne
peut plus distinguer les données de `N(0, I)` : toute la structure a disparu.
« Assez » dépend de la planification : l'intervalle linéaire `1e-4 → 0.02` a été
réglé pour `T = 1000` ; avec moins de pas, il faut l'agrandir, sinon `x_T` garde
une partie des données. À `T = 300`, il laisse `√ᾱ_T = 0.22` ; le DDPM
d'images de ce module multiplie donc l'intervalle par `1000 / T`.

La magie, c'est que tu ne simules jamais ces pas. Comme une somme de tirages
gaussiens indépendants est gaussienne, il existe une **forme close** pour sauter
directement à n'importe quel `t` :

```
x_t = sqrt(ᾱ_t)·x0 + sqrt(1 − ᾱ_t)·ε,     ε ~ N(0, I)
```

où `ᾱ_t = Π_{s≤t}(1 − β_s)`. Les données sont multipliées par `√ᾱ_t` : `ᾱ_t` est
donc la part de la variance du signal qui survit. Tu implémentes cette seule
ligne dans l'exercice (a) : c'est tout le processus avant.

### Le processus inverse (appris)

On veut défaire le bruitage : à partir de `x_t`, produire un `x_{t-1}` un peu plus
propre. DDPM entraîne un réseau `ε_θ(x_t, t)` à **prédire le bruit** `ε` qui a été
ajouté, avec la perte la plus simple du monde :

```
L = ‖ ε − ε_θ(x_t, t) ‖²          (mean-squared error on the noise)
```

C'est tout : tire au hasard un point de données, un pas de temps, un bruit ;
bruite le point avec la forme close ; demande au réseau de retrouver le bruit ;
MSE (l'erreur quadratique moyenne). L'expérience 2D et le DDPM d'images ont un
objectif *identique* ; seul le réseau diffère (MLP ou UNet). Pour
**échantillonner**, pars de `x_T ~ N(0, I)` et descends la chaîne : à chaque pas,
soustrais le bruit prédit et remets-en un peu (le terme stochastique). Tirer
ainsi chaque `x_{t−1}`, bruit neuf compris, s'appelle l'*échantillonnage
ancestral* :

```mermaid
flowchart LR
    subgraph Forward["forward q — fixed, closed form"]
        x0["x0 (data)"] -->|"+ noise"| xt["x_t"] -->|"+ noise"| xT["x_T ≈ N(0, I)"]
    end
    subgraph Reverse["reverse p — learned denoiser ε_θ"]
        xT2["x_T (noise)"] -->|"predict ε, subtract"| xt2["x_{t-1}"] -->|"repeat T times"| x02["x0 (sample)"]
    end
    xT -.->|"train ε_θ to predict the added noise"| xT2
```

Le réseau doit savoir *quel* niveau de bruit il regarde ; on lui donne donc le pas
de temps `t` par un **embedding sinusoïdal** : l'encodage de position de l'article
original sur le transformer, réutilisé pour le temps. (Le GPT du module 04
apprenait plutôt une table de positions ; la sinusoïde n'a pas besoin
d'entraînement et marche pour n'importe quel `t`.)

## Pratique

Tout tourne avec `uv` depuis le dossier `python/`. Les durées sont des mesures
honnêtes sur un **Apple M5 (MPS)**.

```bash
cd modules/09-diffusion/python
uv sync
```

**1. La diffusion en 2D (toute l'idée, en quelques secondes).** Entraîne le modèle
de la spirale pendant 2 500 pas, un lot (batch) aléatoire à chaque pas, avec la planification cosinus et `T = 200`, et produit
la figure du processus avant, le GIF du processus inverse, le champ de vecteurs et
la perte.

```bash
uv run python run_toy2d.py     # 7 s train + figures on M5
```

```
device: mps
step  2499/2500 | loss 0.3366
trained in 6.1s | final loss 0.3366
```

Les chiffres sont dans [`results/toy2d.json`](results/toy2d.json). L'explorable
utilise une nouvelle exécution du même script, sur CPU, qui finit à une perte de
0.369.

**2. Mini-DDPM sur FashionMNIST (de zéro).** Un UNet de ~377K paramètres, 10k
images, 40 époques, `T = 300` pas sur la planification linéaire remise à l'échelle
par `1000 / T` (des betas de `3.3e-4 → 0.0667`, donc `√ᾱ_T = 0.006`). Télécharge
~30 Mo de FashionMNIST la première fois (mis en cache dans `~/.cache/huggingface` ;
rien n'est versionné).

```bash
uv run python run_ddpm.py      # 3.2 min on M5, figures included
```

```
params: 376,833
epoch   0/40 | loss 0.2678
epoch  39/40 | loss 0.0480
trained in 3.1 min | final loss 0.0480
```

Les chiffres sont dans [`results/ddpm.json`](results/ddpm.json). La planification
change ce que la perte mesure : ne compare donc des pertes qu'au sein d'une même
planification. On a aussi essayé ici la planification cosinus ([`results/ddpm_cosine.json`](results/ddpm_cosine.json)) :
ses derniers betas atteignent 0.999, notre échantillonneur n'écrête pas l'image
prédite, et les échantillons sont sortis saturés, en noir et blanc.

**3. À la manière de Hugging Face (`diffusers`).** Charge le modèle pré-entraîné
`google/ddpm-cifar10-32`, génère, puis passe de DDPM à DDIM et chronomètre
10/50/200 pas. Télécharge ~100 Mo de poids la première fois.

```bash
uv run python run_diffusers.py
```

```
model: google/ddpm-cifar10-32 | UNet params: 35,746,307
DDIM  10 steps | 6 imgs | 0.65s (65 ms/step)
DDIM  50 steps | 6 imgs | 1.91s (38 ms/step)
DDIM 200 steps | 6 imgs | 7.53s (38 ms/step)
```

Les poids de l'UNet sont les mêmes du début à la fin : seul le **scheduler** a
changé. C'est tout l'intérêt de l'abstraction (section suivante). Dix pas de DDIM
donnent déjà une image plausible ; les 190 pas de plus achètent de la netteté pour
~10× le coût.

**4. Schémas de la route vers SD** (aucun modèle à télécharger, instantané) :

```bash
uv run python run_roadmap.py
```

### L'abstraction de `diffusers`, reliée à ce que tu as construit

`diffusers` découpe un modèle de diffusion en trois objets. Tu as écrit les trois à
la main ; la bibliothèque les rend simplement interchangeables :

| objet `diffusers` | ce que c'est | ta version écrite de zéro |
| --- | --- | --- |
| **model** (`UNet2DModel`) | prédit le bruit `ε_θ(x_t, t)` | `TinyUNet` dans `src/ddpm_mnist.py` |
| **scheduler** (`DDPMScheduler`, `DDIMScheduler`, …) | la planification du bruit **et** les maths du pas d'échantillonnage | `Diffusion` dans `src/schedules.py` (`betas`, `q_sample`, `p_sample_step`) |
| **pipeline** (`DDPMPipeline`) | la colle : tirer le bruit, faire tourner le scheduler en boucle sur le modèle, renvoyer des images | le `p_sample_loop` que tu appelles dans les scripts d'exécution |

Comme le scheduler est un objet à part, tu peux entraîner avec DDPM et
*échantillonner* avec DDIM, un solveur déterministe qui atteint une qualité proche
en bien moins de pas, sans rien réentraîner. C'est cet échange que montre la figure
de `run_diffusers.py`.

Le défaut de planification que tu rencontres dans l'exercice (b), un dernier pas
qui contient encore une partie des données, porte un nom : Lin et al.,
[Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/abs/2305.08891).
Les schedulers de `diffusers` acceptent `rescale_betas_zero_snr=True` pour le
corriger, de sorte que `ᾱ_T` atteigne exactement zéro.

## La route vers Stable Diffusion

Le DDPM écrit de zéro débruite des **pixels** et il est **non conditionnel**. Trois
idées mènent d'ici à un modèle texte-vers-image comme Stable Diffusion. Cette
section est conceptuelle (aucun poids de SD n'est téléchargé) ; le traitement
complet est dans les
[unités 3–4 du cours sur la diffusion](https://huggingface.co/learn/diffusion-course).

**Diffusion latente.** Débruiter des mégapixels est du gaspillage. Stable Diffusion
compresse d'abord l'image ~48× avec l'encodeur d'un VAE et fait tourner *tout* le
processus de diffusion dans ce petit espace latent ; il ne décode en pixels qu'à la
toute fin. L'UNet que tu as construit reste le même dans l'esprit : il débruite
juste un latent `64×64×4` au lieu d'une image `512×512×3`.

![diffusion latente](./figures/latent_diffusion.png)

**Conditionnement par le texte.** Un encodeur de texte **CLIP** encode le prompt en
une suite d'embeddings, et les couches d'**attention croisée** (cross-attention) de
l'UNet laissent chaque position spatiale de la carte de caractéristiques prêter
attention à ces embeddings de mots, à la plupart des résolutions de l'UNet. Le
débruiteur devient `ε_θ(x_t, t, text)` : même objectif, une entrée de plus.

![conditionnement par le texte](./figures/text_conditioning.png)

**Guidage sans classifieur (CFG, classifier-free guidance).** Pour que les
échantillons suivent le prompt de plus près, lance le débruiteur deux fois, une fois avec
le prompt, une fois avec un prompt vide, et extrapole :
`ε = ε_uncond + w·(ε_cond − ε_uncond)`. Un `w` plus grand donne des images plus
nettes, plus fidèles au prompt, moins diverses. Tu implémentes exactement ça, en
2D, dans l'exercice (c).

![guidage sans classifieur](./figures/cfg.png)

**Depuis 2023.** Cette section s'arrête à Stable Diffusion 1.x, mais les modèles
d'images ont bougé sur quatre points :

| Ce module (SD 1.x) | Modèles plus récents | Source |
| --- | --- | --- |
| débruiteur UNet | un débruiteur transformer | courant dès 2024 |
| processus de bruit de DDPM | *flow matching* (appariement de flots) : un chemin droit du bruit aux données, le long duquel le réseau prédit la vitesse | Lipman et al., [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) |
| prédire le bruit `ε` | prédire l'image propre ; en grande dimension, l'entraînement à prédire ε peut échouer | Li & He, [Back to Basics: Let Denoising Generative Models Denoise](https://arxiv.org/abs/2511.13720) |
| des dizaines de pas d'échantillonnage | un à quatre, par distillation ou en entraînant sur la vitesse moyenne | Geng et al., [Mean Flows](https://arxiv.org/abs/2505.13447) ; Chen et al., [SANA-Sprint](https://arxiv.org/abs/2503.09641) |

Le DDPM que tu as construit reste la base dont partent les quatre.

## Exercices

Des squelettes dans [`python/exercises/`](./python/exercises) avec des marqueurs
`# TODO(you):` ; des réponses vérifiées dans [`python/solutions/`](./python/solutions).
Chaque exercice tourne seul et se vérifie lui-même. Lance-les depuis `python/`.

**(a) Implémente le processus avant `q_sample`.** Complète la forme close
`x_t = sqrt(ᾱ_t)·x0 + sqrt(1−ᾱ_t)·ε`. Deux vérifications : une correspondance
exacte avec la référence, et des données placées en `(5, 5)`, qui doivent rester en
place à `t = 0` et devenir un bruit de moyenne nulle et de variance 1 à `t = T−1`.

```bash
uv run python exercises/ex_a_q_sample.py   # raises until you fill it in
uv run python solutions/ex_a_q_sample.py   # ALL PASS
```

**(b) Change la planification du bruit (linéaire ou cosinus).** Implémente la
planification cosinus, puis compare les deux GIF du processus inverse et les
courbes de décroissance de `ᾱ_t`. Produit `figures/ex_b_linear.gif`,
`ex_b_cosine.gif`, `ex_b_schedules.png`.

```bash
uv run python solutions/ex_b_schedule.py   # ~11 s
```

**(c) Génération conditionnelle avec guidage sans classifieur (2D).** Entraîne sur
two-moons (deux lunes) un seul modèle à qui on peut dire *quelle* lune dessiner, puis fais
varier l'échelle de guidage `w ∈ {0, 1, 3}`. `w=0` ignore l'étiquette (les deux
lunes), `w=1` choisit la lune, `w=3` se resserre dessus. Produit
`figures/ex_c_conditional.png`.

```bash
uv run python solutions/ex_c_conditional.py   # ~11 s
```

## Bilan : tu sais maintenant…

- [ ] Énoncer la forme close du processus avant et expliquer pourquoi le bruitage
      n'a aucun paramètre à apprendre.
- [ ] Expliquer l'objectif de prédiction du bruit et écrire de mémoire son pas
      d'entraînement en deux lignes.
- [ ] Implémenter un modèle de diffusion 2D complet (planification, embedding
      temporel, MLP, boucle d'échantillonnage) et interpréter le champ de vecteurs
      de débruitage qu'il a appris.
- [ ] Écrire un petit UNet et entraîner un DDPM sur FashionMNIST jusqu'à des
      échantillons reconnaissables sur le GPU d'un ordinateur portable.
- [ ] Expliquer le découpage model / scheduler / pipeline de `diffusers` et relier
      chaque partie au code que tu as écrit à la main.
- [ ] Expliquer le compromis entre qualité et nombre de pas, et pourquoi passer de
      DDPM à DDIM ne demande aucun réentraînement.
- [ ] Expliquer la diffusion latente, le conditionnement par le texte avec CLIP et
      le guidage sans classifieur, et comment le CFG oriente la génération.

## Suite

[Module 33](../33-text-by-denoising/README.md) : ce module a transformé du bruit en
images. Le module 33 le transforme en texte : il retire le masque causal du
char-GPT du module 04 et l'entraîne à démasquer des caractères.

## Liens

- Cours de Hugging Face sur les modèles de diffusion : <https://huggingface.co/learn/diffusion-course>
- Documentation de `diffusers` : <https://huggingface.co/docs/diffusers>
- Article DDPM — Ho, Jain, Abbeel 2020, *Denoising Diffusion Probabilistic
  Models* : <https://arxiv.org/abs/2006.11239>
- Article DDIM — Song, Meng, Ermon 2021, *Denoising Diffusion Implicit Models* :
  <https://arxiv.org/abs/2010.02502>
- Improved DDPM (planification cosinus) — Nichol & Dhariwal 2021 :
  <https://arxiv.org/abs/2102.09672>
- La diffusion ne sert pas qu'aux images. Les modèles de langage à diffusion
  masquée écrivent du texte en démasquant beaucoup de tokens à la fois
  (le [module 33](../33-text-by-denoising/README.md) en construit un petit) :
  LLaDA 8B, Nie et al. 2025, *Large Language Diffusion Models* :
  <https://arxiv.org/abs/2502.09992> ; Dream 7B, Ye et al. 2025 :
  <https://arxiv.org/abs/2508.15487>.
