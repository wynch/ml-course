<!-- i18n: source=SETUP.md sha256=bc72e0b193a5 -->
# Mise en place

Ce cours vise un **Mac Apple silicon**. Tout ce qui suit tourne en local.
Parcours cette page une fois avant le module 01 ; chaque vérification doit
afficher une version ou une confirmation. S'il manque une commande, installe
l'outil depuis le lien de sa section, puis relance la vérification. Ici, chaque
chemin part du dossier du cours, celui qui contient cette page : reviens-y avant
chaque `cd`.

Les outils de référence avec lesquels ce cours a été construit :

- **uv** 0.11.28
- **Zig** 0.16.0
- **CLI `hf`** 1.24.0 (connecté)

---

## Ouvrir le lecteur du cours

Le lecteur, sans dépendance, est le moyen le plus simple de parcourir le
contenu. Il comprend la recherche en texte intégral, la progression locale, les
quiz et tous les explorables interactifs. Construis-le avec la bibliothèque
standard de Python et sers-le en local :

```bash
python3 scripts/build_reader.py
python3 -m http.server 8000 --directory reader
```

Avec [Node](https://nodejs.org) sur la machine, la commande crée aussi les
fichiers de questions de la page **À revoir aujourd’hui**, la liste qui ramène
les questions de quiz que tu as manquées ; sans lui, seuls les quiz 34 à 36 y
reviennent.

Ouvre ensuite <http://localhost:8000>. Après la première visite, l'application
web installée peut rouvrir le lecteur sans connexion. Pour préparer aussi les
caches des modèles et des jeux de données, suis [le guide des packs hors ligne](OFFLINE.md).

---

## Vérifier tes outils

**[uv](https://docs.astral.sh/uv/)** — environnement Python et lanceur de scripts.

```bash
uv --version
```

**[Zig](https://ziglang.org/download/)** — la voie système, écrite de zéro.

```bash
zig version
```

**[CLI `hf`](https://huggingface.co/docs/huggingface_hub/guides/cli)** — client du Hub de Hugging Face.

```bash
hf version
```

Vérifie que tu es connecté au Hub (nécessaire pour `datasets`, les
téléchargements de modèles et la voie cloud) :

```bash
hf auth whoami
```

Si `hf auth whoami` indique que tu n'es pas connecté, lance `hf auth login` et
colle un token créé sur <https://huggingface.co/settings/tokens>.

---

## Comment uv sert dans chaque module

Chaque module est son **propre projet uv** : ses dépendances sont figées dans le
`python/pyproject.toml` du module, isolées de tous les autres modules. Tu ne
gères jamais d'environnement global et tu n'actives jamais de virtualenv à la
main.

Va dans le dossier `python/` du module et lance un script ; uv résout et installe
les dépendances du module à la première utilisation, puis l'exécute. Le module 02
en a un rapide, qui vérifie ses gradients :

```bash
cd modules/02-neural-networks/python
uv run python gradcheck.py   # GRADCHECK: PASS
```

Crée ou mets à jour l'environnement d'un module explicitement (facultatif :
`uv run` le fait pour toi) :

```bash
uv sync
```

Lance les commandes **depuis le dossier `python/` du module** : c'est là qu'uv
cherche le fichier de projet, pas dans le dossier du module, un cran au-dessus.

---

## Installations facultatives pour les modules suivants

Tu n'en as **pas** besoin pour le module 01. Installe-les quand un module le demande.

**PyTorch** (à partir du module 04) et **mlx-lm** (la voie d'entraînement et
d'inférence Apple silicon du module 06, dans son dossier `mlx/`, et de quelques
modules suivants) : rien à faire. Les modules qui s'en servent les déclarent dans
leur fichier de projet, et `uv run` les installe.

**graphviz `dot`** : facultatif pour le module 01, il sert seulement à mettre en
page l'image du graphe de calcul de l'autograd. Sans lui, le module dessine le
même graphe avec matplotlib ; installe-le si tu veux une mise en page plus nette :

```bash
brew install graphviz
```

**Lean 4** : le vérificateur de preuves du module 36 ; seul le module 36 en a
besoin. [`elan`](https://github.com/leanprover/elan) est le gestionnaire de
versions de Lean (4.5.0 ici) ; il installe la chaîne d'outils que le module fixe
dans `modules/36-proofs-a-machine-can-check/lean/lean-toolchain`. Lean de base
uniquement : pas de Mathlib.

```bash
brew install elan-init
elan toolchain install leanprover/lean4:v4.36.0
cd modules/36-proofs-a-machine-can-check/lean && lean --version   # Lean (version 4.36.0, ...)
```
