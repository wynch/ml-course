<!-- i18n: source=README.md sha256=92977dc34d6a -->
# Module 11 : À l'intérieur d'un modèle de langage

Les modules 04 à 10, et le 33, construisaient des modèles et s'en servaient. Celui-ci
en ouvre un pendant qu'il tourne et demande ce qu'il contient.

**Parcours 4 · Regarder à l'intérieur** demande : *Quand un outil dit qu'une unité du modèle signifie
quelque chose, comment savoir si c'est vrai ?* On lit l'intérieur d'un modèle pour le
déboguer, et pour savoir quand lui faire confiance. Ce module lit des neurones un par
un avec des hooks, des sondes et du patching ; le module 12 demande si le neurone est
la bonne unité et essaie des dictionnaires parcimonieux ; le module 13 applique les
mêmes outils à des modèles de vision et à un JEPA, où deux mesures prévues ont manqué
leur cible ; le module 32 construit un modèle dont on connaît les vraies unités et s'en
sert pour noter les outils.

La deuxième partie du cours commence ici, et la méthode change. À partir d'ici, chaque
leçon est une petite expérience qui tourne sur un ordinateur portable. Quand elle le
peut, la leçon écrit ses prévisions avant les exécutions, lit chaque résultat face à un
témoin et garde les prévisions manquées. La voie Zig reste dans la première partie.

Ce module couvre cinq outils, chacun sur un vrai modèle, chacun avec une figure ou une
sortie affichée, et les chiffres à côté :

1. **Hooks** : lire et modifier un neurone du char-GPT du module 04 en PyTorch pur.
2. **Une sonde linéaire** : à quelle couche de SmolLM2-360M, le modèle que tu as ouvert dans le module 05, le sentiment devient-il lisible ?
3. **Patching d'activations** : où SmolLM2 garde-t-il « Eiffel Tower » jusqu'à ce qu'il dise Paris ?
4. **Pôles d'un neurone** : à quoi réagissent trois neurones de SmolLM2, dans les deux signes.
5. **Câblage** : quelles écritures alimentent l'un de ces neurones, et quels neurones le lisent plus loin.

Chaque chiffre de ce README vient d'un fichier JSON de [`results/`](results/), écrit
par le script qui l'a mesuré.

**🕹 Interactif :** [À l'intérieur d'un modèle de langage](../../explorables/11-inside-a-language-model.html) :
parcours les trois neurones pôle par pôle, survole la courbe de la sonde et la carte de
chaleur du patching.

**✅ Quiz :** [10 questions](../../quizzes/11.html) : teste-toi une fois que tu as lancé les quatre premiers scripts.

## Objectifs

À la fin, tu sauras :

- écrire un forward hook (hook de passe avant) qui lit la sortie d'un module, et un autre qui la modifie ;
- extraire le flux résiduel à chaque couche et ajuster une sonde par couche ;
- expliquer pourquoi une sonde a besoin d'un témoin à poids aléatoires ;
- coller une activation propre dans une exécution corrompue et lire la carte de chaleur ;
- lire un neurone de MLP par ses contextes les plus forts, au pôle positif comme au pôle négatif ;
- décomposer exactement les entrées gate et up d'un neurone en les écritures qui les alimentent ;
- dire ce que chacun de ces outils peut montrer, et ce qu'il ne peut pas.

## Mise en place

Il te faut le char-GPT du module 04 et SmolLM2-360M du module 05 ; les premières
exécutions récupèrent SST-2 et une tranche de wikitext-103. Chaque script plafonne sa
mémoire GPU et s'arrête sur une erreur au lieu de pousser le Mac dans le swap. Tu peux
lire la leçon sans rien lancer. Ce qu'il faut installer et télécharger, les durées et la
mémoire sont dans [Lancer](#lancer) ; la construction du garde-fou, les vérifications de
nnsight et quatre pièges de nnsight sont dans les [notes de labo](#notes-de-labo).

## 1 · Les hooks, de zéro

Un forward hook est une fonction que PyTorch appelle juste
après l'exécution d'un module. Il voit l'entrée et la sortie du module. S'il ne renvoie rien,
il ne fait que lire. S'il renvoie un tenseur, ce tenseur remplace la sortie, et le reste
du réseau tourne sur la valeur modifiée. Des bibliothèques comme nnsight et
TransformerLens reposent sur ce mécanisme.

```python
def hook(module, inputs, output):
    seen.append(F.gelu(output)[0, :, neuron])     # read: return nothing
handle = model.blocks[1].mlp.fc.register_forward_hook(hook)
model(ids[None])
handle.remove()                                    # or it fires on every later call
```

`src/hooks.py` charge le char-GPT entraîné par le module 04, depuis son fichier de poids
versionné. Il enregistre les 1 536 neurones de MLP (3 blocs × 512) sur 20 000 caractères
du jeu de validation, sur lequel le modèle ne s'est jamais entraîné. Puis il choisit un
neurone selon une règle énoncée : celui dont la valeur suit de plus près « ce caractère
est une espace ».

Le gagnant est **le neurone 139 du bloc 1** : r de Pearson = 0.967. Sa valeur moyenne est
1.822 sur les espaces et −0.082 ailleurs. Le long d'un passage jamais vu, il s'active sur
chaque espace et reste près de zéro sur les lettres :

![Le neurone des espaces le long d'un passage de Shakespeare, et la perte quand on le met à zéro](figures/hook_neuron.png)

**Modifier.** Un second hook met le neurone à zéro (GELU(0) = 0 : il met donc à zéro la
pré-activation). Perte sur le caractère suivant, en nats, sur les mêmes 20 000
caractères :

| | Après une espace (3,038 caractères) | Ailleurs (16,961 caractères) |
|---|---|---|
| Intact | 3.046 | 1.443 |
| Neurone 139 mis à zéro | 3.068 | 1.445 |
| Les 10 neurones les plus liés aux espaces mis à zéro (r ≥ 0.83) | 3.122 | 1.456 |

Le neurone se lit nettement, mais le retirer ne fait presque pas de mal. Retirer les dix
neurones qui suivent les espaces n'en fait guère plus : la perte sur la première lettre
d'un mot passe de 3.046 à 3.122 nats, ailleurs de 1.443 à 1.456. Le modèle doit donc
marquer aussi les débuts de mot d'une autre façon ; cette exécution ne dit pas où. Un
neurone qui explique un motif n'est pas la même chose qu'un neurone dont le modèle a
besoin.

## 2 · Une sonde linéaire, couche par couche

Une sonde demande si un fait est *lisible linéairement* dans le flux résiduel à une
couche donnée : une ligne droite dans cet espace à 960 dimensions peut-elle séparer les
cas ? `src/probe.py` donne à SmolLM2-360M des phrases de critiques de films tirées de
SST-2, garde le vecteur résiduel au dernier token après chaque bloc, et ajuste une
régression logistique par couche (2 000 phrases d'entraînement, 872 mises de côté,
caractéristiques standardisées, C = 0.1).

Deux témoins :

- **La couche 0**, les embeddings (plongements) des tokens avant tout bloc. Le dernier
  token est en général un point ou un mot : on voit donc ce que ce seul token trahit.
- **La même architecture avec des poids aléatoires** (graine 0). Une sonde peut trouver
  des motifs dans n'importe quelle grande projection aléatoire des mots. Si elle
  obtenait un bon score ici, un score élevé sur le modèle entraîné nous renseignerait
  sur la sonde, pas sur le modèle.

Le témoin à poids aléatoires est honnête mais faible : un transformer profond à
l'initialisation aléatoire mélange mal les tokens, donc avec 58% la barre est basse. Un
témoin plus fort serait une régression logistique en sac de mots sur la phrase
elle-même ; c'est elle que les couches d'un modèle devraient battre. Ce module ne la
lance pas.

![Exactitude de la sonde par couche, modèle entraîné contre poids aléatoires](figures/probe_by_layer.png)

| | Exactitude |
|---|---|
| Toujours répondre la classe majoritaire | 50.9% |
| Couche 0 (embeddings) | 51.5% |
| Poids aléatoires, meilleure couche (couche 1) | 58.0% |
| Entraîné, couche 9 | 76.4% |
| Entraîné, couche 11 | 69.7% |
| Entraîné, couche 16 | 83.6% |
| **Entraîné, plateau à partir de la couche 18** | **87.4%** |
| Entraîné, meilleure couche (couche 20) | 88.3% |
| Entraîné, dernière couche (32) | 86.5% |

La règle du plateau, fixée avant de lire la courbe : la première couche à moins d'un
point de la meilleure. Le sentiment arrive en deux temps : une première montée jusqu'à 76.4% à
la couche 9, un creux, puis un saut entre les couches 15 et 17. À partir de la couche 18,
la courbe reste entre 86.0% et 88.3%. Celle des poids aléatoires reste plate, entre 51.7%
et 58.0% à toutes les profondeurs.

Une sonde montre que l'information est *là*, sous une forme qu'une ligne droite peut
lire. Elle ne montre pas que le modèle s'en *sert*. Le patching intervient, et s'en
approche donc davantage ; la section 3 dit jusqu'où.

## 3 · Patching d'activations

Deux prompts qui ne diffèrent que par le monument, tous deux longs de 10 tokens :

| | Prompt | Token suivant |
|---|---|---|
| propre (clean) | `The Eiffel Tower is located in the city of` | ` Paris` |
| corrompu (corrupt) | `The Colosseum is located in the city of` | ` Rome` |

Le monument occupe les positions 1 à 3 dans les deux (` E`, `iffel`, ` Tower` contre
` Col`, `osse`, `um`). `src/patching.py` exécute une fois le prompt propre et garde son
flux résiduel. Puis il relance le prompt corrompu 330 fois, en collant à chaque fois un
vecteur propre dans une case (couche, position). La métrique est la différence de logits
LD = logit(` Paris`) − logit(` Rome`), mise à l'échelle pour que 0 soit l'exécution
corrompue (LD = −12.20) et 1 l'exécution propre (LD = +15.43).

![Carte de chaleur du patching, couche par position](figures/patching_heatmap.png)

La carte de chaleur montre deux endroits :

- **Sur le monument, du début au milieu.** Patcher la position 2 (`iffel`) rétablit 0.919
  de la réponse à la couche 3 (cadre plein). Les positions du monument rétablissent au
  moins la moitié de la réponse, des embeddings jusqu'à la couche 26.
- **Sur le dernier token, tard.** Sur ` of`, le patching rétablit au plus 0.004 jusqu'à la
  couche 24, 0.061 à la couche 25 et 0.11 à la couche 26, puis 0.792 à la couche 27
  (cadre en pointillés) et 1.0 à la couche 32.

Le modèle garde donc « Eiffel Tower » sur les tokens du monument pendant la plus grande
partie de sa profondeur, et le déplace vers la dernière position à la couche 27. Le logit
lens du module 05 voyait lui aussi ` Paris` atteindre le rang 1 à la couche 27. Deux
méthodes, une seule couche.

Les positions intermédiaires (de ` is` à ` city`) ne dépassent jamais 0.08 : le modèle
n'y entrepose pas le monument.

Lis la carte de chaleur pour ce qu'elle teste. Cette exécution colle du propre dans du
corrompu : elle demande si une case *suffit* à ramener Paris. L'inverse, coller du
corrompu dans du propre, demande si le modèle a *besoin* de cette case. Les deux peuvent
être en désaccord (Heimersheim et Nanda,
[How to use and interpret activation patching](https://arxiv.org/abs/2404.15255)).
Et une seule paire de prompts est un exemple, pas une règle.

## 4 · Les pôles d'un neurone

Dans le MLP SwiGLU de SmolLM2, la valeur d'un neurone est

```
value = silu(gate_proj(x)) * up_proj(x)        # what down_proj reads; 2,560 per layer
```

Elle peut être grande et positive, ou grande et négative : chaque neurone a donc deux
**pôles**. L'essai de Goodfire [Neural networks are already
clean](https://already-clean.goodfire.com/) (Cammarata, 2026) lit les neurones ainsi,
pôle par pôle, et rapporte qu'environ 90% des pôles de Qwen3-32B font un seul travail
principal. `src/poles.py` montre la méthode sur trois neurones.

Il fait passer dans SmolLM2 les 999 936 premiers tokens de wikitext-103 (3 906 lignes de
256 tokens) et garde, pour chaque neurone des couches 4, 16 et 28, les contextes les plus
forts de chaque signe, un par ligne. Ici les couches se comptent à partir de 0, comme
dans `model.model.layers[i]` : `L28/N1308` est le neurone 1 308 de `layers[28].mlp`.

**Comment les trois ont été choisis.** Pas à la main. Dans chacune des trois couches,
garder les neurones dont les deux pôles sont vivants (valeur la plus forte d'au moins 1%
de la médiane des valeurs les plus fortes de la couche pour ce signe), puis en tirer un
avec `numpy.random.default_rng(0)`. Les 2 560 neurones ont tous passé le filtre dans
chaque couche : le tirage portait donc sur la couche entière.

![Contextes les plus forts aux deux pôles pour trois neurones](figures/neuron_poles.png)

Ce que montrent les dix contextes par pôle, lus à la main :

| Neurone | pôle + | pôle − |
|---|---|---|
| L4/N2177 (max +2.82 / −2.73) | le tiret entre des dates ou des nombres dans une liste (`1895 –`), et des morceaux de mots comme `Cour·ant` | le deuxième morceau d'un nom (`Ing·mar`, `Eas·ley`) et `State Department` (trois sur dix) |
| L16/N1630 (max +3.12 / −6.19) | surtout une préposition juste après *is* ou *were* (`is on`, `were of`, `was at`) | le verbe ou `which` après une part d'un tout (`7 of them coming`, `one third of which`, `most of which relate`) |
| L28/N1308 (max +16.06 / −18.07) | mélangé : `explorer` après une nationalité, `hath`, `power of`, une espace avant un nombre | surtout le premier mot d'un nom de personne ou de lieu, souvent après une préposition ou une virgule (`of Edward`, `Charles`, `Mount`, `Princess`, `Uncle`) |

À l'œil, certains pôles semblent faire un seul travail ; d'autres semblent en faire deux,
ou un mélange. Dans L28/N1308, le pôle positif est un mélange et le pôle négatif se lit
nettement ; une lecture du seul côté positif passerait à côté. Dans les 60 contextes les
plus forts, `silu(gate)` est positif : dans ces contextes, c'est donc le signe de
`up_proj` qui fixe le pôle. La « double négation » de l'essai (les deux négatifs, produit
positif) n'apparaît pas parmi eux.

**Ce qu'une étude plus large a trouvé.** Le papier technique de l'essai, [Neurons as an Interpretable
Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)
(Tigges et al., Goodfire, 2026-11-10), étudie un autre modèle avec une autre mesure. Sur
Qwen3.6-35B-A3B, un modèle à mélange d'experts, il trie les travaux de chaque pôle en
modes, selon les neurones qui le déclenchent (la section 5 montre ce câblage sur SmolLM2).
47% des pôles ont un seul mode, et 69% ont un mode qui cause au moins 90% des dégâts quand
on met le pôle à zéro ; les 69% comprennent les 47%. Aucun des deux chiffres ne se compare
directement aux 90% de l'essai. Les activations à partir du 99.9e centile portent 73% de
ces dégâts. Sur ces activations, un modèle à qui l'on donne une courte description de
chaque pôle devine ses valeurs, et ses réponses réparent 73% des dégâts que répareraient
des réponses parfaites : un second 73%, sans rapport avec le premier. Les limites : un
seul modèle, un modèle de langage juge les modes, la page n'indique aucun code, et aucun
groupe extérieur n'a encore vérifié le résultat.

**C'est une démonstration, pas une mesure.** Trois neurones et l'œil d'un lecteur ne
prouvent rien sur les 81 917 autres. Une mesure demande plus : 100 neurones, les deux
pôles, un étiqueteur vérifié face à un témoin, et une prévision écrite avant l'exécution.
C'est une autre expérience, en dehors de ce cours ; ce module ne la lance pas.

## 5 · Un neurone, deux travaux : qui l'alimente, qui le lit

La section 4 lisait les neurones par le texte sur lequel ils s'activent. Le papier de
Goodfire les lit par leur câblage : quels neurones, avant, provoquent une activation, et
quels neurones, après, la captent. La question à laquelle il répond : un neurone écrit
toujours dans la même direction ; quand il a deux travaux, comment le reste du modèle les
distingue-t-il ?

**Le mécanisme, d'après le papier.** Un neurone situé plus loin (un « lecteur », *reader*)
est lui-même `silu(gate) * up`. Il peut recevoir le premier neurone sur son entrée up
pendant que son entrée gate (sa porte) écoute le contexte. Il ne s'active alors que si le premier
neurone s'active *et* que son propre contexte est présent. Dans le cas du papier, le
neurone L18_E219_N55 de Qwen3.6-35B-A3B s'active sur la chirurgie buccale et sur des
textes qui parlent de la mer. Les deux groupes de lecteurs reçoivent N55 par leur entrée up ; des
neurones de contexte, que le papier appelle amorces (primers), alimentent leurs entrées gate et
décident quel groupe le lit (Tigges et al., 2026, « How models disambiguate heterogeneous
meanings: two circuit case studies »). Ce qui distingue les deux travaux d'un même
neurone, c'est qui le lit, et sous quelle porte.

Des nombres fabriqués à la main rendent la chose concrète. N vaut 2.0 dans les deux
contextes. L'entrée up de chaque lecteur est N ; son entrée gate vaut +2 quand son amorce est
active et −2 quand elle ne l'est pas :

| Contexte | N | Lecteur marin `silu(gate) * up` | Lecteur dentaire |
|---|---|---|---|
| marin | 2.0 | silu(+2) × 2 = **+3.523** | silu(−2) × 2 = −0.477 |
| dentaire | 2.0 | −0.477 | **+3.523** |
| marin, N muet | 0.0 | 0.000 | 0.000 |

L'écriture de N est la même dans les deux premières lignes ; ce sont les portes qui
choisissent le lecteur.

**Qui alimente un neurone, c'est de l'arithmétique.** SmolLM2-360M est un modèle Llama, et
son MLP est lui aussi à porte : `src/wiring.py` vérifie sur les poids chargés que chaque
MLP contient `gate_proj`, `up_proj`, `down_proj` et une SiLU, sans biais. L'entrée du MLP
d'une couche est `RMSNorm(h)`, et `h`, le flux résiduel à ce token, est une simple somme :
l'embedding du token, la sortie de chaque couche d'attention jusque-là, et la valeur de
chaque neurone antérieur multipliée par sa colonne de `down_proj`. RMSNorm divise `h` par
sa moyenne quadratique et multiplie chaque coordonnée par un poids fixe. Prends ce
diviseur à sa valeur réelle, et les entrées gate et up sont linéaires en `h` : chacune se
décompose donc en un terme par écriture :

```
z_gate = sum over writes w of  (gate_proj[n] * norm.weight / rms(h)) . w
```

C'est une identité, pas une estimation : le script vérifie par une assertion que la somme
des termes redonne la valeur du modèle, à 10⁻⁴ près. Le papier fait de même, avec sa
« RMSNorm scale held at its actual value » (échelle de RMSNorm maintenue à sa valeur
réelle ; « Identifying Computational Functions
From Subcircuits »). Deux choses que cela ne te donne pas. Si tu retirais une écriture,
`rms(h)` changerait : un terme n'est donc pas « ce que ferait le retrait de cette
écriture ». Et un terme d'attention est la sortie d'un bloc ; ce qui alimente l'attention
n'est pas linéaire.

**Qui le lit, c'est une estimation.** Vers l'avant, le script prend l'écriture du neurone,
`value * down_proj[:, n]`, la fait passer par la normalisation de chaque couche suivante
(figée à sa valeur réelle), et estime au premier ordre le changement de chaque neurone
situé plus loin. Cela ne couvre que le chemin direct ; les blocs intermédiaires
transmettent aussi l'écriture. Il met donc ensuite le neurone à zéro à ce token, relance
et compare.

Le neurone est L4/N2177, de la section 4. Son pôle + s'activait sur le tiret entre deux
dates et sur des morceaux de mots comme `Cour·ant`. Le script coupe deux de ces contextes
les plus forts au token qui active le neurone (ils sont plus courts que les lignes de 256
tokens de la section 4, donc les valeurs diffèrent un peu : +1.488 contre +1.71, +2.140
contre +2.26).

```bash
cd modules/11-inside-a-language-model/python
uv run python src/wiring.py
```

Ce que tu devrais voir (CPU, 7 secondes ; sortie abrégée) :

```
[date dash] '... ( 21 December 1895 –': L4/N2177 = +1.488 (silu(gate) +0.581 x up +2.562)
  gate +0.833 = embedding -0.003 + attention +0.786 + neurons +0.050   (error 6.0e-07)
  up   +2.562 = embedding -0.028 + attention +0.892 + neurons +1.698   (error 5.9e-07)
       biggest neuron terms: L3/N1023 +0.225, L0/N957 +0.119, L0/N765 +0.101, ...

[word piece] ' James Endrst of the Hartford Courant': L4/N2177 = +2.140 (silu(gate) +2.359 x up +0.907)
  gate +2.545 = embedding -0.013 + attention +0.644 + neurons +1.913   (error 1.6e-06)
       biggest neuron terms: L0/N1168 +0.391, L2/N173 +0.231, L3/N2332 +0.204, ...
  up   +0.907 = embedding +0.027 + attention +0.823 + neurons +0.058   (error 1.1e-06)

shared, of the top 20:
  date dash | word piece: gate feeders 0, up feeders 0, readers 4
readers that hear N on their up lane in every context (date dash | word piece):
  L5/N2062   up gets -0.242 | -0.292   silu(gate) -0.154 | +0.276   effect -0.018 | -0.213   zeroed for real -0.005 | -0.168
             effect via up +0.037 | -0.081   via gate -0.055 | -0.133   N moves its gate input for real +0.132 | +0.169
  L13/N2308  up gets -0.238 | -0.278   silu(gate) +1.617 | -0.245   effect -0.479 | +0.070   zeroed for real +0.088 | +0.014
             effect via up -0.385 | +0.068   via gate -0.094 | +0.001   N moves its gate input for real -0.004 | +0.029
first-order estimate against zeroing, top 10 readers x 2 contexts: median relative error 80%, worst 646%; same sign 16/20
  readers in layer 5 (n=4): median 20%; later layers (n=16): median 114%
```

Quatre choses à y lire :

- **La somme tombe juste.** Chaque décomposition retombe sur la valeur du modèle à
  environ 10⁻⁶ près.
- **Deux contextes, deux jeux de sources (feeders).** Sur le tiret, le neurone s'active
  par son entrée up (2.562), alimentée surtout par des neurones antérieurs (+1.698) ; la
  porte est à peine ouverte (0.581). Sur `ant`, c'est la porte qui fait le travail
  (2.359), alimentée par des neurones antérieurs (+1.913), et l'attention fixe la plus
  grande partie de l'entrée up. Entre les deux contextes, les 20 premières sources de
  chaque voie n'ont aucun neurone en commun.
- **Un lecteur, deux contextes.** L5/N2062 reçoit de N2177 à peu près le même signal sur
  son entrée up dans les deux contextes (−0.242 et −0.292). Sa porte, fixée surtout par le
  reste du contexte, est un peu négative sur le tiret (silu −0.154) et ouverte sur `ant`
  (+0.276). Mets vraiment N2177 à zéro, et L5/N2062 bouge de −0.005 sur le tiret et de
  −0.168 sur `ant`. Cela ressemble au mécanisme du papier, à une différence près : N2177
  alimente aussi l'entrée gate de ce lecteur (le mettre à zéro déplace cette entrée de +0.132
  et +0.169), et sur `ant` l'estimation fait passer une plus grande part de l'effet par
  l'entrée gate (−0.133) que par l'entrée up (−0.081). Sur le tiret, les deux routes s'annulent. C'est donc
  bien un lecteur qui entend le neurone dans un contexte et pas dans l'autre, mais pas une
  séparation nette « up vient du neurone, gate vient du contexte ».
- **L'estimation des lecteurs peut se tromper.** Pour les lecteurs de la couche suivante,
  l'estimation par le chemin direct a un écart médian de 20% avec le vrai changement. Pour
  les lecteurs plus éloignés, l'écart médian est de 114%, et 4 sur 20 ont le mauvais signe :
  L13/N2308 a l'air d'un second cas net (−0.479 contre +0.070) jusqu'à ce que le vrai
  changement donne +0.088. Le papier utilise la même estimation au premier ordre pour ses
  lecteurs (« Methods: Subcircuit and Mode Methods »), et cette vérification, sur un seul
  neurone, ne dit rien de sa qualité là-bas.

**Exercice.** Parmi les autres contextes les plus forts de la section 4 pour ce pôle, il y
a `Dayton[ (]` et `Raj B·under`. Ajoutes-en un à `CONTEXTS` et `FIRES_ON`, coupé au token
qui active le neurone. Avant de lancer, prédis : le neurone s'active-t-il par son entrée gate,
comme `ant`, ou par son entrée up, comme le tiret ? La liste des sources de son entrée
gate a-t-elle des neurones en commun avec l'un des deux ? Puis relance et vérifie : le script
affiche le recouvrement pour chaque paire de contextes.

**Limites.**

- Le papier montre le mécanisme dans deux études de cas. Il dit qu'elles « do not
  establish how prevalent these mechanisms are » (elles n'établissent pas à quel point ces
  mécanismes sont répandus ; « Summary: Neurons as Atomic
  Units of Computation »). Ce script ajoute un cas partiel, pas un taux.
- La chaîne de traitement du papier s'appuie sur des modèles de langage : Claude Opus 5.5
  nomme les sous-circuits et les regroupe en modes, et un second modèle simule
  (« Identifying Computational Functions From Subcircuits » ; « Simulation »).
- Il publie des données et des étiquettes, et n'indique aucun code.
- Notre modèle n'est pas le leur. SmolLM2-360M est dense, avec 32 couches et 2 560
  neurones par couche. Qwen3.6-35B-A3B est un mélange d'experts avec 40 couches, 256
  experts de 512 neurones par couche, un poids de routeur sur chaque neurone, et une
  RMSNorm qui multiplie par `1 + weight`. Les sommes ont ici la même forme ; les chiffres
  ne se transposent pas.
- Deux contextes et un neurone, pris dans le tirage de la section 4, et non cherchés pour
  faire un bon exemple. L5/N2062 sort d'un classement que le script affiche ; rien ne l'a
  vérifié sur un autre texte.

## Le logit lens

Le module 05 a déjà construit le logit lens : fais passer le flux résiduel de chaque
couche par la normalisation finale et la tête de sortie, et lis ce qu'il prédirait. Il
voyait ` Paris` atteindre le rang 1 à la couche 27 pour le même prompt que dans la
section 3. Vois le [module 05](../05-transformers-library/README.md) et son
[explorable](../../explorables/05-transformer-anatomy.html), panneau 3. Ce module ne le
reconstruit pas.

## Lancer

```bash
cd modules/11-inside-a-language-model/python
```

```bash
uv sync
```

| Il te faut | Taille | Où |
|---|---|---|
| Le char-GPT entraîné du module 04 | 2.5 Mo | versionné : `../04-attention-transformer/artifacts/` |
| SmolLM2-360M-Instruct | ~700 Mo | cache Hugging Face ; le module 05 l'a déjà récupéré |
| SST-2 (`stanfordnlp/sst2`) | ~3 Mo à télécharger, 5.3 Mo en cache | cache des jeux de données Hugging Face, à la première exécution de `probe.py` |
| wikitext-103, premier million de tokens | ~2.6 Mo lus dans un fichier de 157 Mo | `~/.cache/huggingface/mlcourse/`, à la première exécution de `poles.py` |

Le fichier d'entraînement de wikitext est un Parquet de 157 Mo, découpé en groupes de
lignes (row groups) de 1 000 lignes. `src/corpus.py` l'ouvre par HTTP et lit des groupes
de lignes jusqu'à avoir un million de tokens : 15 groupes de lignes, 9 678 lignes de texte, environ 2.6 Mo du fichier.

Durée et pic de mémoire de chaque script :

| Script | Minutes | Pic RSS | Pic du pilote MPS |
|---|---|---|---|
| `src/hooks.py` | 0.02 | 0.61 Go | 0 (tourne sur le CPU) |
| `src/probe.py` | 1.3 | 2.61 Go | 2.48 Go |
| `src/patching.py` | 0.12 | 2.51 Go | 2.46 Go |
| `src/poles.py` | 4.2 | 3.13 Go | 3.46 Go |
| `src/wiring.py` | 0.12 | 1.97 Go | 0 (tourne sur le CPU) |

Mesuré sur un Apple M5 avec 16 Go, torch 2.14.1. Aucun script ne garde deux gros modèles
à la fois : `probe.py` libère le modèle entraîné avant de construire celui à poids
aléatoires.

Chaque script affiche ses chiffres et écrit `results/<name>.json` ; avec `--figures`, les
quatre scripts qui tracent une figure la retracent.

```bash
uv run python src/hooks.py --figures
```

```bash
uv run python src/probe.py --figures
```

```bash
uv run python src/patching.py --figures
```

```bash
uv run python src/poles.py --figures
```

```bash
uv run python src/wiring.py
```

Retrace toutes les figures depuis les JSON versionnés, sans charger de modèle :

```bash
uv run python src/figures.py
```

Réécris le bloc de données de l'explorable à partir des JSON :

```bash
uv run python src/export_explorable.py
```

## Exercices

Des squelettes avec `# TODO(you):` se trouvent dans [`exercises/`](exercises/) ; les
solutions de référence sont dans [`solutions/`](solutions/). Chacun te demande de prédire
avant de lancer.

Vérifie ton travail depuis `python/` avec
`CHECK=exercises uv run pytest tests/test_solutions.py -v` ; chaque fichier donne
sa propre commande. Sans `CHECK=exercises`, les tests vérifient nos solutions.

- **(a) `exercise_a_hooks.py`** : écris le hook de lecture et un *pré*-hook de
  modification qui multiplie un neurone par k, sur le char-GPT du module 04. Tourne sur le
  CPU en une seconde.
- **(b) `exercise_b_plain_probe.py`** : extrais les vecteurs résiduels de la sonde avec de
  simples appels à `register_forward_hook`, sans nnsight, et écris la règle du plateau. Le
  test compare tes vecteurs à ceux de nnsight.
- **(c) `exercise_c_patch_cell.py`** : patche une case (couche, position) avec deux hooks
  et normalise la différence de logits. Le test compare trois cases à la carte de chaleur.

## Tests

```bash
uv run pytest
```

Seize tests, moins de 15 secondes une fois SmolLM2 en cache. Ils vérifient nos solutions
face aux scripts, les résultats versionnés face au budget de l'ordinateur portable, et
l'explorable face aux résultats.

## Pour aller plus loin

Des modèles ouverts plus grands sont accompagnés de jeux publics d'auto-encodeurs
parcimonieux (SAE), qui lisent des caractéristiques (features) au lieu de neurones bruts
(le [module 12](../12-features-and-dictionaries/README.md) les explique). Chacun demande
d'accepter une licence sur le Hub de Hugging Face : ce module ne fournit donc pas de code
pour eux. [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-pt)
avec [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2), et
[Gemma 2 2B](https://huggingface.co/google/gemma-2-2b) avec
[Gemma Scope](https://huggingface.co/google/gemma-scope), sont les deux par lesquels commencer. [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B)
suit la même recette que SmolLM2, en plus grand. [Neuronpedia](https://www.neuronpedia.org)
te laisse parcourir les neurones et les caractéristiques de ces modèles dans un navigateur.
Le [chapitre 1 d'ARENA](https://learn.arena.education/) (interprétabilité des transformers)
traite longuement des hooks, des sondes, du patching et des circuits. Pour le domaine dans
son ensemble, lis la page de recherche du cours
[Interprétabilité](../../research/interp.html), et Sharkey et al.,
[Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496)
(2025), une carte de ce qui reste ouvert. Une mise en garde avant le module 12 : pour le
sondage parcimonieux (sparse probing), les auto-encodeurs parcimonieux n'ont pas battu de
façon fiable des références (baselines) simples comme une sonde sur les activations brutes
(Kantamneni et al.,
[Are Sparse Autoencoders Useful?](https://arxiv.org/abs/2502.16681), 2025), ce qui va dans
le sens de la position de ce module : « une démonstration, pas une mesure ».

## Bilan : tu sais maintenant…

- enregistrer, utiliser et retirer un forward hook et un pré-hook, pour lire et pour modifier ;
- dire pourquoi un neurone qui suit un motif peut quand même être un neurone dont le modèle a à peine besoin ;
- ajuster une sonde par couche et nommer la couche où l'exactitude atteint son plateau ;
- expliquer ce que le témoin à poids aléatoires écarte ;
- lire une carte de chaleur de patching : où se trouve l'information, et quand elle se déplace ;
- lire un neurone SwiGLU à ses deux pôles, et dire pourquoi trois neurones ne prouvent rien ;
- dire pourquoi « qui alimente ce neurone » est une somme exacte, alors que « qui le lit » est une estimation.

## Suite

[Module 12](../12-features-and-dictionaries/README.md). La section 4 a trouvé des neurones
dont les pôles se lisent comme un seul travail et d'autres qui se lisent comme deux ou un
mélange, et trois neurones ne prouvent rien ; le module 12 demande si le neurone est même
la bonne unité à lire.

## Liens

- [Documentation de nnsight](https://nnsight.net)
- [`register_forward_hook` de PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)
- Meng et al., [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) (2022), l'origine du traçage causal (causal tracing)
- Belinkov, [Probing Classifiers: Promises, Shortcomings, and Advances](https://arxiv.org/abs/2102.12452) (2021)
- Cammarata, [Neural networks are already clean](https://already-clean.goodfire.com/) (Goodfire, 2026)
- [Model card de SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

## Notes de labo

### Le garde-fou du portable

Chaque script importe `src/common.py` avant
torch. Il fixe `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` : le GPU Apple peut prendre au plus
la moitié de la mémoire de travail que Metal recommande, soit un plafond de 5.92 Go sur ce Mac de 16 Go.
Une exécution qui dépasse cette limite s'arrête sur une erreur au lieu de pousser le Mac
dans le swap. Torch exige aussi que la marque basse soit sous la marque haute : le script
fixe donc `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`. Chaque script note son pic de mémoire
(la RSS du processus par `getrusage`, et `torch.mps.driver_allocated_memory()`) et sa
durée dans son fichier de résultats ; le tableau est dans [Lancer](#lancer).

### nnsight 0.8 : vérifications et pièges

**Outils.** Les sections sur SmolLM2 utilisent [nnsight](https://nnsight.net) 0.8. Il a
marché sur cette pile (torch 2.14.1, transformers 5.20.1). Deux vérifications avant de lui
faire confiance, toutes deux dans `results/patching.json` :

- la passe avant tracée par nnsight contre la passe avant ordinaire de Hugging Face :
  écart absolu max sur les logits 0.0 ;
- une passe avant sur MPS contre les mêmes poids sur le CPU : écart absolu max sur les
  logits 1.5 × 10⁻⁴ (les logits vont de −22.9 à 22.0), même token en tête à chaque
  position.

Quatre choses à propos de nnsight 0.8 qui ont coûté du temps ici :

- `LanguageModel("repo id", device_map="mps")` a besoin d'`accelerate`. Nous chargeons le
  modèle avec `transformers` et nous l'enveloppons : `TransformersModel(model, tokenizer=tok)`.
- Lis les sites dans l'ordre où le modèle les exécute. Demander l'entrée du MLP de la
  couche 5 après la sortie de la couche 5 lève une `OutOfOrderError`.
- Seuls les noms liés au premier niveau du bloc `with` et marqués `.save()` lui survivent.
  Construis un seul tenseur (`torch.stack(...)`) et sauvegarde celui-là.
- `tracer.stop()` saute le reste de la passe avant en levant une exception. Sa trace
  d'appels garde en vie chaque cadre de la passe avant. Lors de notre première exécution
  de `poles.py`, la mémoire MPS grandissait d'environ 1 Go par lot (batch) et a atteint le
  plafond ; un `gc.collect()` après chaque lot a réglé le problème.
