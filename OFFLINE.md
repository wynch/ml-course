# Offline use

The course has three offline levels so you can download only what you need.
Preparing a pack requires a connection once; using and verifying it does not.

| Pack | Contains | Best for |
|---|---|---|
| **Reader** | Lessons, figures, source files, search, progress, quizzes, and every browser explorable | Reading and visual experiments on any laptop |
| **Core** | Reader + Python 3.12, locked dependencies, FashionMNIST, the SmolLM3 tokenizer, and modules 01–04, 05½, and 07 | The from-scratch path |
| **Full** | Core + all model snapshots, datasets, and environments used by modules 05–36 | A completely disconnected workshop |

External models and datasets are downloaded from their original repositories
on your machine. They are pinned to commit revisions in
[`offline/manifest.json`](offline/manifest.json); the course does not
redistribute them.

## Reader pack

The reader is published at <https://wynch.github.io/ml-course/reader/>, rebuilt
by CI from this repository on every push to `main`. Open it once and install it,
and every lesson, figure, explorable and quiz is available with the network off.
Everything below builds the same thing locally — `reader/` is a build output and
is not committed.

Prepare the static reader:

```bash
python3 scripts/prefetch_offline.py --pack reader
```

Without Node on the machine, the reader is built all the same, but its list of
missed questions, "Due today", stays without those of quizzes 00a to 33.

Then disconnect from the network and serve it:

```bash
python3 -m http.server 8000 --directory reader
```

Open <http://localhost:8000>. The first visit saves every file, which takes a
few minutes on the public site. The label in the top bar gives the share saved
so far; wait for "Offline ready" before you go offline. Progress and quiz
answers stay in the browser.
**Export JSON**, in the top-right progress menu, moves the lessons you marked
complete and your answers to the short quizzes inside lessons to another
device. Your answers to the 40 quizzes and the "Due today" list do not move.

The original files under [`explorables/`](explorables/) also work independently
and contain no remote runtime assets.
The research companion under [`research/`](research/) is bundled the same
way, at `research/` inside the reader, and so are the scroll summary under
[`moves/`](moves/), at `moves/`, and the model house under
[`palace/`](palace/), at `palace/`.

### Updates

Each build of the reader has an id: the first 12 hex digits of a SHA-256 over
every file in the offline list. `scripts/build_reader.py` writes it, with the
build's date and time in Paris (`YYYY-MM-DD HH:MM`), into `index.html` and
`sw.js`.

An open reader checks for a new build when it starts, when it comes back into
view, when the network returns and when it is shown again, at most once
every 60 s. When a new build takes over:

| The page | What happens |
|---|---|
| opened under 3 s ago, and not yet touched or typed in | it reloads at once |
| any other | a toast says "New version available", with **Reload** and × |

The installed reader on a phone resumes without loading again, so the service
worker tells every open page when it takes over.

A new build fetches the shell again and any listed file the device lacks. It
does not fetch a saved file again: a saved lesson or explorable refreshes the
next time it opens online.

**Pull to refresh.** On a touch screen, at the top of a page, pull down more
than 80 px. A ring spins while the reader checks:

| Result | What you see |
|---|---|
| a new build is ready | the page reloads |
| a new build is still downloading | "Updating…" |
| no new build | "Up to date (version 2026-10-24 21:05)", the date of your build |
| no network | "No network" |
| anything else | "Could not check for updates" |

A pull never deletes a cache and never downloads the page again.

**Version row.** The Offline packs page shows "Version" and the build's date.
**Check for updates** reports "New version installed" (with **Reload**),
"Updating…", "Up to date", "No network" or "Could not check for updates".
**Force the update** waits until the service worker serves the newest build,
then deletes this reader's older caches and reloads. Saved lessons stay. If
the newest build is not in place within 90 s, nothing is deleted and the
reader says "Update failed. Try again with a network."

The cache name, `ml-course-reader-v16` in `site/sw.js`, changes only by hand.
A new name makes every device download the whole offline list again, about
70 MB (83 MB in French or Spanish), so bump it only when every saved file must
be fetched again.

## Core and full lab packs

The pack builder uses a portable cache under `.offline-cache/` rather than
assuming your global `uv` or Hugging Face cache will travel with the course.

```bash
# Foundations and from-scratch work
python3 scripts/prefetch_offline.py --pack core

# Every local lab; expect several gigabytes
python3 scripts/prefetch_offline.py --pack full
```

Use `--cache-dir /path/on/an/external/drive` to put the cache elsewhere. The
full pack includes the 1.7B agent model and is intentionally optional.

## Prove it works before leaving

Verification explicitly disables package, Hub, and dataset network access:

```bash
python3 scripts/check_offline.py --pack reader
python3 scripts/check_offline.py --pack core
python3 scripts/check_offline.py --pack full
```

Do not treat “it ran once while online” as an offline test. The verifier creates
or checks environments with `UV_OFFLINE=1`, `HF_HUB_OFFLINE=1`, and
`HF_DATASETS_OFFLINE=1`.

## Run a lab from the portable cache

Set these variables in the shell that will run the course:

```bash
export UV_CACHE_DIR="$PWD/.offline-cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.offline-cache/python"
export HF_HOME="$PWD/.offline-cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export UV_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export MLCOURSE_OFFLINE=1
```

Then use the normal module commands, adding `--offline --frozen` when invoking
`uv` directly:

```bash
uv run --offline --frozen --directory modules/05a-data-evaluation/python pytest -q
```

## What still needs a connection

- Links in the Resources page open the original external source.
- The optional cloud lane, Hub pushes, Spaces, Jobs, and hosted tracking.
- A model or dataset not listed in the selected pack.
- The first run of module 11's `src/poles.py`. It reads about 2.6 MB of
  wikitext-103 over HTTP (one row group at a time, not the whole 157 MB file)
  and caches the slice under `$HF_HOME/mlcourse/`. The manifest cannot pin a
  partial file, so run that script once while online; after that it works
  offline.
- The first run of module 12's `src/gpt2_sae.py`, for the same reason: it
  reads the first two row groups of the same file (about 0.37 MB) and caches
  them under `$HF_HOME/mlcourse/`.
- The first run of module 19's `src/corpus.py` and module 23's
  `src/corpus.py`, for the same reason. Module 19 reads the first 5M
  characters of the same file (about 12 MB), unless module 11's cached slice
  is already there; module 23 reads its first two row groups, as module 12
  does. Both cache the text under `$HF_HOME/mlcourse/`.
- The first run of module 28's section 1 (`src/chars.py`), for the same
  reason. It reads row groups of the same file until it holds 20M characters
  (about 12 MB of the file), unless an earlier module cached a slice at least
  that long, and caches the text under `$HF_HOME/mlcourse/`.
- The first run of module 17's `src/data.py`, for the same reason: it reads
  the first eight row groups of the preference data's train file (about
  17 MB) and its test file, and caches the pairs under `$HF_HOME/mlcourse/`.
  The full pack pins both upstream files at the module's revision, but the
  script reads over HTTP, so run it once while online.
- Two plain downloads outside the Hub, pinned with their SHA-256 under
  `url_downloads` in the manifest; the pack builder does not fetch them. The
  imagenette 160-px archive (99 MB) lands in
  `~/.cache/huggingface/mlcourse/imagenette/` on the first run of module 13's
  `src/fetch_imagenette.py` or module 15's `src/intrinsic_dim.py`. Lucent's
  InceptionV1 weights (27 MB) land in the torch hub cache on the first run of
  module 13's `src/v_neuron.py`. Run those scripts once while online.
- Lean 4, for module 36: the `elan` version manager and the toolchain
  `leanprover/lean4:v4.36.0` (in
  `~/.elan/toolchains/leanprover--lean4---v4.36.0`). The manifest holds only
  Hub models and datasets, so the pack builder does not fetch them; install
  both while online as [the setup page](SETUP.md) shows. Core Lean only: no
  Mathlib, no Lake fetch. The module never lets `elan` download: without the
  toolchain folder it reports Lean as absent, and its Lean tests skip with
  the reason, as they do off macOS. The model is the full pack's Qwen3-4B,
  needed only to run sections 3 and 4 again; the statements are committed in
  the module's `data/`.
- Preparing a pack for a different operating system or CPU architecture.

Python wheels and managed Python builds are platform-specific. Prepare the lab
pack on the same macOS/Apple-silicon family on which it will run. The Reader
pack is platform-independent.

## Updating a pack

Pack revisions are deliberate. To update one:

1. change its commit revision in `offline/manifest.json`;
2. prepare the pack while online;
3. run the network-disabled verifier;
4. regenerate any figures or expected outputs affected by the update; and
5. record the change in the commit message.

This prevents a model, dataset, or dependency update from silently changing a
lesson.
