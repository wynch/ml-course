<!-- i18n: source=README.md sha256=2f5792f447b5 -->
# Module 13 : À l'intérieur des modèles de vision et JEPA

Les modules 11 et 12 ouvraient des modèles de langage. Celui-ci ouvre des modèles
de vision, et un petit modèle du monde. Il traite quatre questions, chacune avec
une figure et les chiffres à côté :

1. **Le neurone V** : le canal 4e:55 d'InceptionV1 répond-il aux formes en V, comme on le dit ?
2. **La visualisation de caractéristiques** (feature visualisation) : quelle image un canal veut-il, si on lui en peint une ?
3. **À l'intérieur de CLIP** : à partir de quel bloc une droite peut-elle lire la classe, et à quoi répondent des neurones pris un par un ?
4. **Ce que contient un latent de JEPA** : la position, les voisins, et la longueur du chemin jusqu'au but.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/),
écrit par le script qui l'a mesuré.

À la question du parcours, ce module ajoute une leçon : une lecture peut échouer à
son test sans être fausse. Les sections 1 et 4 font deux mesures planifiées, dont
les résultats attendus étaient écrits avant l'exécution. Les deux ont manqué leur
prévision. Ce module les montre telles qu'elles sont sorties ; ses scripts
reproduisent les chiffres jusqu'à la dernière décimale, et un test le vérifie.

C'est le troisième module du parcours 4, **Regarder à l'intérieur**, après le
[module 11](../11-inside-a-language-model/README.md) (hooks, sondes, patching,
pôles des neurones, câblage) et le [module 12](../12-features-and-dictionaries/README.md)
(superposition, auto-encodeurs parcimonieux, pilotage, neurones comparés à des
directions aléatoires). Ensuite, le
[module 32](../32-is-the-explanation-real/README.md) clôt le parcours en
comparant ce genre de découvertes à des témoins ; puis le
[module 14](../14-how-training-finds-a-solution/README.md) ouvre le parcours 5 et
demande comment l'entraînement arrive à trouver une solution.

**🕹 Interactif :** [À l'intérieur des modèles de vision et JEPA](../../explorables/13-inside-vision-and-jepa.html) :
fais défiler les canaux 45 à 65 de la couche 4e sur six jeux d'images, regarde les
rendus, choisis un neurone de CLIP et vois ses meilleures images, compare les
sondes du JEPA.

**✅ Quiz :** [10 questions](../../quizzes/13.html) : teste-toi une fois les quatre scripts lancés.

## Objectifs

À la fin, tu sauras :

- lire un canal d'un réseau convolutif avec un hook, sur des images que tu dessines toi-même ;
- dire pourquoi une affirmation sur une unité demande un jeu de comparaison et un rang parmi ses voisines ;
- produire une visualisation de caractéristiques, et dire ce qu'elle montre et ne montre pas ;
- sonder un vision transformer couche par couche, face à un témoin à poids aléatoires ;
- lire un neurone par ses meilleures images, et dire pourquoi trois neurones ne prouvent rien ;
- sonder un encodeur JEPA pour savoir ce qu'il garde, et lire un R² négatif.

## Mise en place

Il te faut InceptionV1 (Lucent le télécharge), CLIP ViT-B/32 du module 08,
imagenette, des chats et des voitures, et l'encodeur JEPA versionné dans le dépôt.
Le même garde-fou du portable qu'au module 11 plafonne la mémoire du GPU ; aucun
script ne prend plus d'une minute et demie. Tu peux lire la leçon sans rien lancer. Ce qu'il
faut télécharger, les durées et la mémoire sont dans [Lancer](#lancer) ; le
garde-fou, les vérifications MPS contre CPU et les remarques sur les outils sont
dans les [notes de labo](#notes-de-labo).

## 1 · Le neurone V

InceptionV1 (GoogLeNet) est le réseau que les premiers travaux d'interprétabilité
ont le plus étudié, parce que ses canaux ont souvent l'air lisibles. Le canal 55 de
la couche `mixed4e` a longtemps été lu comme un mélange de chats et de voitures.
L'essai de Goodfire
[Neural networks are already clean](https://already-clean.goodfire.com/)
(Cammarata, 2026) y lit un seul neurone de la forme en V : sur des photos, les
choses pointues (museaux, oreilles pointues, avants de voitures, flammes, un train
à grande vitesse) l'activent, et les choses rondes (une balle de golf, une horloge)
le rendent négatif. On teste ici une version étroite de cette affirmation : des V
dessinés contre des photos de chats et de voitures.

`src/v_neuron.py` dessine 200 V et 200 O (ouverture, épaisseur du trait, couleurs
et position aléatoires) et prend 200 chats, 200 voitures de CIFAR-10 (32 pixels,
agrandies 7×), 200 camions-poubelles et 200 autres photos d'imagenette. Pour chaque
image, il enregistre, avec un forward hook (hook de passe avant), la plus grande
valeur des canaux 45 à 65, où qu'elle soit sur la carte 14 × 14, lue **avant la ReLU** pour
qu'elle puisse être négative :

```python
h = model.mixed4e_1x1_pre_relu_conv.register_forward_hook(
    lambda mod, inp, out: seen.__setitem__("a", out))
model(x * 255 - 117)                          # Lucent's InceptionV1 input range
a = seen["a"][:, 45:66].amax(dim=(2, 3))      # (N, 21): spatial max per channel
```

Attendu avant l'exécution : une médiane sur les V au moins égale à celle des chats
et à celle des voitures, les O au plus bas et négatifs, 4e:55 premier sur 21.

![4e:55 sur six jeux d'images, poids entraînés et aléatoires, et l'écart des canaux 45 à 65](figures/v_neuron.png)

| Jeu (200 images chacun) | Médiane de 4e:55 | Moitié centrale |
|---|---|---|
| V dessinés | 68.0 | 32.2 à 108.7 |
| O dessinés | 34.8 | 17.5 à 52.2 |
| chats | **798.2** | 519.5 à 1028.1 |
| voitures de CIFAR | 194.6 | 148.3 à 255.8 |
| camions-poubelles | 247.2 | 194.5 à 320.4 |
| autres images d'imagenette | 153.1 | 108.5 à 205.3 |

Les V ne battent que les O. Les chats activent le canal plus de dix fois plus fort
que les V.

**Une unité a besoin de voisines.** Un canal peut classer les V au-dessus des chats
pour des raisons sans rapport avec les V ; le test demande donc si 4e:55 le fait
*plus que ses voisins*. Pour chacun des canaux 45 à 65, l'**écart** est la médiane
sur les V moins la plus grande des médianes des chats et des voitures, divisée par
l'écart type combiné des trois jeux (la racine carrée de la moyenne de leurs trois
variances). Si 4e:55 était le canal des V, il serait premier sur 21 ; un canal pris
au hasard est premier une fois sur 21.

| | Écart de 4e:55 | Rang sur 21 |
|---|---|---|
| entraîné, chats et voitures | **−3.48** | **21** |
| entraîné, chats et camions-poubelles | −3.44 | 20 |
| poids aléatoires, chats et voitures | −1.06 | 16 |

4e:55 a l'écart le plus négatif des 21. Les 21 écarts sont tous sous zéro (le plus
grand, celui de 4e:52, vaut −0.21) : à cette profondeur, les photos activent tous
ces canaux plus fort que des dessins plats. Le test du rang est équitable, mais
ici il compare 21 canaux qui répondent à peine aux dessins.

**Le témoin à poids aléatoires.** Le même réseau avec des poids aléatoires bouge à
peine en 4e:55 (médianes de 0.032 à 0.036 sur les six jeux), et pourtant son écart
est de −1.06, pas proche de 0 : les photos sont légèrement au-dessus des dessins.
Photos et dessins plats diffèrent par de simples statistiques d'image, et un
réseau qui n'a rien appris le capte. Le seuil prévu pour ce témoin était un écart
dans ±0.5 : le témoin a donc échoué, lui aussi.

`figures/v_examples.png` montre, pour chaque jeu, les cinq images les plus hautes et
les cinq plus basses pour 4e:55.

**C'est une mesure, avec une prévision manquée.** Les V sont sortis sous les chats
et les voitures, les O au plus bas mais positifs, 4e:55 dernier.

**Ce que cet échec montre et ne montre pas.** L'unité est la bonne : Lucent charge
les mêmes poids TensorFlow que Lucid et joint les branches de `mixed4e` dans le même
ordre ; son canal 55 est donc bien le 4e:55 de l'essai. Le stimulus, lui, ne
correspond peut-être pas à l'affirmation. Le V de l'essai est une forme pointue dans
une photo, et l'essai compte les chats et les voitures parmi les choses pointues qui
activent l'unité : une médiane élevée sur les chats, c'est aussi ce qu'il attend. Il
ne cite aucun trait dessiné, et rien n'y dit que les V devraient battre les chats.
De simples dessins au trait n'activent presque aucun canal à cette profondeur. Cette
exécution échoue donc à *ce test* de la lecture en V ; elle ne réfute pas la
lecture. Un test plus juste comparerait des formes pointues et des formes rondes à
l'intérieur de photos.

## 2 · La visualisation de caractéristiques

Une sonde demande ce que fait une unité sur de vraies images. La visualisation de
caractéristiques pose la question dans l'autre sens : quelle image l'activerait le
plus fort ? `src/feature_vis.py` part de bruit et fait 512 pas de gradient sur les
pixels pour augmenter la valeur moyenne d'un canal, avec les réglages par défaut de
Lucent : l'image vit dans une base de Fourier aux couleurs décorrélées, et chaque
pas applique de petits décalages, changements d'échelle et rotations aléatoires,
pour que le résultat ne puisse pas s'appuyer sur un seul motif de pixels.

```python
from lucent.optvis import param, render
img = render.render_vis(model, "mixed4e:55",
                        param_f=lambda: param.image(128, fft=True, decorrelate=True),
                        thresholds=(512,), show_image=False)
```

![Rendus de Lucent pour 4e:54, 4e:55 et 4e:56](figures/feature_vis.png)

| Canal | Le rendu atteint | Meilleure des 1 200 vraies images | Rapport |
|---|---|---|---|
| 4e:54 | 2885.9 | 980.4 | 2.94 |
| 4e:55 | 3634.8 | 1788.1 | 2.03 |
| 4e:56 | 3229.5 | 1174.0 | 2.75 |

Lu à l'œil : le rendu de 4e:55 montre des têtes de chats (yeux, fourrure, nez
roses), celui de 4e:56 des têtes de chiens, celui de 4e:54 des amas arrondis. Cela
concorde avec la section 1, où les chats dominaient de loin en 4e:55, mais c'est le
portrait d'une image que l'optimiseur a trouvée, pas une mesure de ce que fait le
canal. L'essai qui lit 4e:55 comme un V attend lui aussi un tel rendu : selon lui,
l'optimiseur trouve la route des chats vers l'unité et emporte les moustaches au
passage. Les rendus atteignent deux à trois fois la meilleure vraie image : ils
montrent ce qui fait monter un canal à la limite, une limite que les vraies images
n'atteignent jamais.

## 3 · À l'intérieur de CLIP

CLIP ViT-B/32 découpe une image en 7 × 7 patchs de 32 pixels, ajoute un token CLS et
fait tourner 12 blocs de transformer. `src/clip_inside.py` prend 1 000 images
d'entraînement d'imagenette (100 par classe) et 500 images mises de côté (50 par
classe), et lit la tour image de deux façons.

**Une sonde de classe par bloc.** Comme au module 11, une régression logistique par
couche lit la classe (10 classes) dans le vecteur CLS, ici après chaque bloc. Le
témoin est la même architecture avec des poids aléatoires.

![Exactitude de la sonde par bloc, modèle entraîné contre poids aléatoires](figures/clip_probe.png)

| | Exactitude sur les images mises de côté |
|---|---|
| hasard (10 classes) | 10.0% |
| embeddings, entraîné ou aléatoire | 10.0% |
| entraîné, après le bloc 1 | 32.4% |
| entraîné, après le bloc 4 | 78.2% |
| entraîné, après le bloc 8 | 89.2% |
| **entraîné, après le bloc 12** | **98.0%** |
| poids aléatoires, meilleur bloc (11) | 33.6% |

Avant le bloc 1, le token CLS est le même vecteur appris pour toutes les images :
aucune sonde ne peut y battre le hasard. La courbe du modèle entraîné monte à chaque
bloc. Le réseau aléatoire reste entre 24.6% et 33.6% après le bloc 1 : une attention
à poids aléatoires mélange quand même du contenu des patchs dans CLS, assez pour
qu'une droite y lise un peu.

**Trois neurones tirés au hasard.** Dans le MLP de chaque bloc, la valeur d'un
neurone est une des 3 072 valeurs de la couche cachée, après son activation (quick GELU, x·sigmoid(1.702x), un substitut bon marché de GELU). On tire un neurone dans
les blocs 3, 7 et 11 avec `numpy.random.default_rng(0)`, on note chacune des 1 500
images par la plus grande valeur du neurone sur les 49 patchs, et on montre les huit
premières.

![Les huit images qui activent le plus fort chacun des trois neurones de CLIP](figures/clip_neurons.png)

| Neurone | Valeur maximale (médiane sur 1 500) | Classes dans les 8 premières | Lu à l'œil |
|---|---|---|---|
| L3/N2613 | 1.708 (0.456) | lecteur de cassettes 3, pompe à essence 2, cor d'harmonie, springer, camion-poubelle | mélangé ; pas de thème unique |
| L7/N1956 | 3.542 (0.209) | lecteur de cassettes 3, pompe à essence 2, parachute 2, église | surtout des machines en forme de boîte (pompes, chaînes stéréo), plus deux parachutes et une église |
| L11/N1570 | 1.238 (−0.036) | tronçonneuse 4, pompe à essence 2, camion-poubelle, tanche | des tronçonneuses, et des gens qui tiennent un outil ou un poisson |

**C'est une démonstration, pas une mesure.** Huit images par neurone et l'œil d'un
lecteur ne prouvent rien sur les 36 861 autres neurones. Imagenette n'a que dix
classes : les meilleures images d'un neurone viennent de ces dix-là, quoi que ce
soit qui l'active.

## 4 · Ce que contient un latent de JEPA

Un JEPA (joint-embedding predictive architecture) apprend en prédisant le *latent*
de l'observation suivante, jamais ses pixels. L'encodeur vient ici de **gridjepa,
une expérience antérieure de l'auteur** ([provenance](artifacts/README.md)) : un CNN
de 0.36 million de paramètres qui transforme une fenêtre de 15 × 15 d'un monde fait de cases
(murs, blocs, clés, portes, dangers, un but ; l'agent au centre) en 128 nombres. Il a
été entraîné seulement à prédire le latent suivant à partir du latent courant et de
l'action, avec un encodeur cible EMA (une seconde copie de l'encodeur, dont les poids
suivent ceux de la première avec retard, en moyenne glissante lente) et un
stop-gradient (aucun gradient n'entre dans cette copie) ; aucune étiquette n'est
entrée dans l'entraînement. Le [module 16](../16-self-supervised-and-jepa/README.md)
construit des JEPA de zéro. Des JEPA plus récents abandonnent ces deux astuces :
LeJEPA ([Balestriero et LeCun,
2025](https://arxiv.org/abs/2511.08544)) évite l'effondrement des latents avec un
seul terme de perte en plus, SIGReg, qui les pousse vers un nuage gaussien rond ; le
module 16 l'essaie.

`src/jepa_probe.py` gèle l'encodeur, encode 10 000 images de 97 épisodes (une arène
chacun, des arènes sur lesquelles le modèle ne s'est jamais entraîné), sépare par
épisodes entiers (6 905 images d'entraînement, 3 095 mises de côté) et interroge
trois sondes linéaires :

- **la position** : le (x, y) de l'agent dans l'arène, régression ridge (des moindres
  carrés avec une petite pénalité sur la taille des poids), notée par le R² (1 moins
  l'erreur quadratique de la sonde divisée par celle qu'on a en devinant toujours la
  moyenne : 1 est parfait, 0 ne fait pas mieux que la moyenne, sous 0 fait pire) ;
- **les voisins** : le contenu de chacune des 8 cases autour de l'agent, régression logistique à 10 classes, exactitude moyenne ;
- **la longueur du chemin** : le plus petit nombre de déplacements pour aller de l'agent au but
  (parcours en largeur de l'arène ; murs, blocs, portes et dangers bloquent un déplacement),
  plafonnée à 30, un but inaccessible comptant 30, régression ridge, R².

Témoins : trois encodeurs de même forme à poids aléatoires (graines 0, 1, 2), une
sonde sur des étiquettes mélangées, et une sonde sur la fenêtre brute (2 250 entrées
one-hot).

Attendu avant l'exécution : un R² de 0.5 à 0.75 pour l'encodeur entraîné, au moins
0.10 au-dessus du meilleur encodeur aléatoire.

![Scores des sondes par encodeur, et longueurs de chemin devinées face à la vérité](figures/jepa_probe.png)

| Encodeur | R² de la position | Voisins, exactitude | R² de la longueur du chemin |
|---|---|---|---|
| **entraîné** | **0.983** | **97.4%** | **−0.347** |
| aléatoire, graine 0 | 0.960 | 89.8% | −0.214 |
| aléatoire, graine 1 | 0.944 | 88.2% | −0.210 |
| aléatoire, graine 2 | 0.950 | 86.6% | −0.218 |
| fenêtre brute | 0.894 | 91.4% | −0.629 |

Longueur du chemin sur des étiquettes mélangées : R² −0.034. Le rapport de gridjepa
donnait 0.989 et 97.9% pour la position et les voisins sur cet encodeur, avec une
séparation image par image et ses propres images.

**La position et les voisins.** Le latent entraîné contient bien les deux. Les
encodeurs aléatoires s'en approchent (position de 0.944 à 0.960, voisins de 86.6% à
89.8%). Une supposition que cette exécution ne teste pas : un CNN aléatoire sur une
fenêtre one-hot garde une bonne part de l'emplacement des murs, et les murs
trahissent la position.

**La longueur du chemin.** Tous les R² sont sous zéro : sur les arènes mises de côté,
chaque sonde fait pire que de deviner la moyenne des données mises de côté.
L'encodeur entraîné fait pire que les aléatoires. La fenêtre brute, qui montre le but
dès qu'il est en vue, fait le pire score de tous. Donc cette sonde, sur ces images,
ne peut lire la longueur du chemin dans rien, pas même dans l'entrée. 5.65% des
étiquettes sont au plafond, toutes sur des images dont le but est inaccessible ; dans
le nuage de points, elles forment la colonne à 30.

Mesuré : −0.347, soit 0.138 *sous* le meilleur encodeur aléatoire (avant arrondi).

**Ce qui a mal tourné, lu après coup.** 10 000 images, ça paraît beaucoup, mais elles
viennent de 97 arènes, et 85% de la variance de l'étiquette se trouve entre les
arènes. Une raison probable : la sonde s'ajuste aux 67 arènes d'entraînement et ne se transpose pas aux 30 nouvelles. Une
seconde lecture, faite après la première et non planifiée, a tiré 10 000 images, mais
de 875 arènes. Tous les R² sont devenus positifs : entraîné 0.092, aléatoires de 0.022 à
0.031, fenêtre brute 0.353 ; sur les seules images où le but est accessible, entraîné
0.234 contre 0.066 à 0.083 pour les aléatoires. Cette exécution n'est pas reproduite
ici ; les [notes de labo](#notes-de-labo) disent pourquoi. Même avec beaucoup
d'arènes, la longueur du chemin reste loin sous la position : dans cette lecture, le
latent garde *où* bien mieux que *à quelle distance*.

## Lancer

```bash
cd modules/13-inside-vision-and-jepa/python
```

```bash
uv sync
```

```bash
uv run python src/fetch_imagenette.py
```

| Il te faut | Taille | Où |
|---|---|---|
| InceptionV1 (la copie par Lucent des poids TensorFlow, `inception5h.pth`) | 27 Mo | `~/.cache/torch/hub/checkpoints/`, téléchargé par Lucent à la première utilisation |
| CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) | ~600 Mo | cache de Hugging Face ; le module 08 l'a déjà téléchargé |
| imagenette2-160 (fast.ai) | 99 Mo à télécharger, 129 Mo décompressé | `~/.cache/huggingface/mlcourse/imagenette/`, par `src/fetch_imagenette.py` (vérifie le SHA-256) |
| Chats (`Bingsu/Cat_and_Dog`) et voitures (`uoft-cs/cifar10`) | 435 Mo et 274 Mo en cache | cache de Hugging Face ; les modules 05a et 08 les ont déjà téléchargés |
| L'encodeur de gridjepa et 10 000 images | 1.4 Mo et 0.2 Mo | versionnés : [`artifacts/`](artifacts/README.md) |

La copie d'imagenette sur Hugging Face (`frgfm/imagenette`) est un script de
chargement qui télécharge le même fichier de fast.ai ; le module récupère donc le
fichier lui-même. Sa version 160 px garde le petit côté de chaque image à 160 pixels ;
les scripts agrandissent à 224.

Temps et pic de mémoire de chaque script :

| Script | Minutes | Pic RSS | Pic pilote MPS |
|---|---|---|---|
| `src/v_neuron.py` | 0.16 | 2.04 Go | 3.22 Go |
| `src/feature_vis.py` | 1.24 | 0.56 Go | 0 (tourne sur le CPU) |
| `src/clip_inside.py` | 0.38 | 2.21 Go | 1.36 Go |
| `src/jepa_probe.py` | 0.49 | 0.85 Go | 0 (tourne sur le CPU) |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1.

Chaque script affiche ses chiffres, écrit `results/<name>.json` et, avec
`--figures`, redessine ses figures. Lance `v_neuron.py` avant `feature_vis.py`, qui
compare chaque rendu à la meilleure vraie image de la section 1.

```bash
uv run python src/v_neuron.py --figures
```

```bash
uv run python src/feature_vis.py --figures
```

```bash
uv run python src/clip_inside.py --figures
```

```bash
uv run python src/jepa_probe.py --figures
```

Redessine toutes les figures à partir des JSON versionnés, sans charger de modèle :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable à partir des JSON :

```bash
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de
prédire avant de lancer.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_channel_hook.py`** : écris le hook qui lit le maximum spatial de
  4e:55, puis lance-le sur huit nouveaux V et huit nouveaux O. CPU, quelques secondes.
- **(b) `exercise_b_gap_rank.py`** : calcule l'écart et le rang de la section 1 à
  partir des activations versionnées, puis remplace les voitures par les
  camions-poubelles. Aucun modèle.
- **(c) `exercise_c_path_probe.py`** : écris le parcours en largeur et la sonde ridge
  en forme close, et retrouve le R² de la longueur du chemin de la section 4 pour
  l'encodeur entraîné et un encodeur aléatoire. CPU, quelques secondes.

## Tests

```bash
uv run pytest
```

119 tests, environ 10 secondes une fois les poids en cache. Ils comparent nos
solutions aux scripts ; les résultats au budget du portable ; tous les chiffres que les
sections 1 et 4 ont en commun avec les mesures plus anciennes, à la copie figée du module
dans `results/measured.json` (et aux fichiers de la mesure elle-même, quand ils se
trouvent à côté du cours) ; et l'explorable aux résultats.

## Pour aller plus loin

- [Feature Visualization](https://distill.pub/2017/feature-visualization/) (Olah, Mordvintsev et Schubert, Distill, 2017) : comment marchent les rendus, et pourquoi les transformations comptent.
- [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) (Distill, 2018) et le [fil Circuits](https://distill.pub/2020/circuits/) (Distill, 2020) : InceptionV1 lu canal par canal, avec entre autres des détecteurs de courbes.
- [Multimodal Neurons in Artificial Neural Networks](https://distill.pub/2021/multimodal-neurons/) (Goh et al., Distill, 2021) : des neurones de CLIP qui, à eux seuls, répondent à un concept en photo, en dessin et en texte.
- I-JEPA ([Assran et al., 2023](https://arxiv.org/abs/2301.08243)) et V-JEPA ([Bardes et al., 2024](https://arxiv.org/abs/2404.08471)) : des JEPA sur des images et de la vidéo.
- V-JEPA 2 ([Assran et al., 2025](https://arxiv.org/abs/2506.09985)) : un JEPA vidéo entraîné sur plus d'un million d'heures de vidéo, à qui l'on donne ensuite des actions et qui sert à planifier les mouvements d'un bras robotique vers une image but.
- LeJEPA ([Balestriero et LeCun, 2025](https://arxiv.org/abs/2511.08544)) : un JEPA sans copie EMA ni stop-gradient.
- Des auto-encodeurs parcimonieux sur des modèles de vision : Stevens et al., [Interpretable and Testable Vision Features via Sparse Autoencoders](https://arxiv.org/abs/2502.06755) (2025). L'outil du module 12 sur un ViT, au lieu d'un neurone à la fois.
- [DINOv3](https://arxiv.org/abs/2508.10104) (Siméoni et al., 2025) et V-JEPA 2 sont les modèles de vision de base (backbones) que l'on sonderait en 2026 ; CLIP ViT-B/32 reste un choix raisonnable sur un portable.
- Pour le domaine dans son ensemble, la page de recherche du cours [Interpretability](../../research/interp.html).

## Bilan : tu sais maintenant…

- poser un hook sur un canal d'un CNN et noter des images par son maximum spatial ;
- expliquer pourquoi une affirmation sur une unité demande un rang parmi ses voisines et un témoin à poids aléatoires ;
- dire ce que montre une visualisation de caractéristiques, et pourquoi ce n'est pas une mesure ;
- lire la courbe d'une sonde couche par couche pour un vision transformer, face à son témoin aléatoire ;
- lire un neurone par ses meilleures images, avec les réserves qu'il faut ;
- sonder un encodeur gelé, et lire un R² négatif comme « pire que la moyenne ».

## Suite

[Module 32](../32-is-the-explanation-real/README.md). Les deux mesures planifiées
ont ici manqué leur prévision, et sans vérité connue, un échec ne pouvait pas dire
si c'était la lecture ou le test qui avait tort. Le module 32 construit un modèle
dont les unités sont connues et note les outils face à cette vérité.

## Liens

- [Lucent](https://github.com/greentfrapp/lucent), la visualisation de caractéristiques pour PyTorch
- [Model card de CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [Imagenette](https://github.com/fastai/imagenette) (fast.ai)
- Szegedy et al., [Going Deeper with Convolutions](https://arxiv.org/abs/1409.4842) (2014), InceptionV1
- Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (2021), CLIP
- LeCun, [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022), la proposition des JEPA

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant torch. Ce
fichier fixe `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` (le GPU Apple peut prendre au plus
la moitié de la mémoire de travail que Metal recommande, soit un plafond de 5.92 Go sur ce Mac de
16 Go) et `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`. Chaque script note son pic de mémoire
et son temps dans son fichier de résultats ; le tableau est dans [Lancer](#lancer).

### MPS contre CPU

Deux passes avant vérifiées sur MPS contre le CPU, toutes deux dans `results/` :

- InceptionV1, 8 V dessinés, canaux 45 à 65 de 4e : différence absolue maximale
  0.00098, sur des activations qui vont de −15.1 à 1788.1 ;
- CLIP, 16 images, le vecteur CLS final : différence absolue maximale 1.7 × 10⁻⁵, sur
  des valeurs qui vont de −1.82 à 1.65.

### Outils

InceptionV1 et la visualisation de caractéristiques viennent de
[Lucent](https://github.com/greentfrapp/lucent) 0.1.8, le portage PyTorch de Lucid. Il
s'importe et tourne avec torch 2.14.1. Il choisit son matériel par « CUDA ou CPU » :
ses rendus tournent donc sur le CPU. CLIP vient de `transformers` 5.20 ; dans cette
version, `CLIPVisionModel` contient directement l'encodeur (`model.encoder`), et non
sous `model.vision_model` comme en 4.x.

### Section 4 : comment les arènes ont été fixées, et la seconde lecture

Le plan fixait le nombre d'images, pas celui des arènes ; les 97 viennent des réglages
de collecte de gridjepa, repris tels quels, un choix fait avant l'exécution.

La seconde lecture, sur 875 arènes, utilisait le générateur de mondes de gridjepa, que ce module
ne fournit pas ; ses chiffres sont donc copiés dans `results/measured.json`, et non
reproduits ici.
