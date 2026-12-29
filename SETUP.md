# Setup

This course targets an **Apple-silicon Mac**. Everything below runs locally.
Work through this page once before module 01; each check should print a version
or confirmation. If a command is missing, install the tool from the link in its
section, then re-run the check. Every path here starts at the course folder,
the one that holds this page: go back there before each `cd`.

The reference toolchain this course was built against:

- **uv** 0.11.28
- **Zig** 0.16.0
- **`hf` CLI** 1.24.0 (logged in)

---

## Open the course reader

The dependency-free reader is the easiest way to navigate the material. It
includes full-text search, local progress, quizzes, and all interactive
explorables. Build it with Python's standard library and serve it locally:

```bash
python3 scripts/build_reader.py
python3 -m http.server 8000 --directory reader
```

With [Node](https://nodejs.org) on the machine, the build also makes the question
files of **Due today**, the list that brings back the quiz questions you miss;
without it, only quizzes 34 to 36 come back there.

Then open <http://localhost:8000>. After the first visit, the installed web app
can reopen the reader without a connection. To prepare model and dataset caches
too, follow [the offline pack guide](OFFLINE.md).

---

## Verify your toolchain

**[uv](https://docs.astral.sh/uv/)** — Python environment and script runner.

```bash
uv --version
```

**[Zig](https://ziglang.org/download/)** — the from-scratch systems lane.

```bash
zig version
```

**[`hf` CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)** — Hugging Face Hub client.

```bash
hf version
```

Confirm you are logged in to the Hub (needed for `datasets`, model downloads,
and the cloud lane):

```bash
hf auth whoami
```

If `hf auth whoami` reports you are not logged in, run `hf auth login` and paste
a token from <https://huggingface.co/settings/tokens>.

---

## How uv is used per module

Each module is its **own uv project** — its dependencies are pinned in that
module's `python/pyproject.toml`, isolated from every other module. You never
manage a global environment and never activate a virtualenv by hand.

Move into the module's `python/` folder and run a script; uv resolves and
installs the module's dependencies on first use, then executes. Module 02 has a
quick one, which checks its gradients:

```bash
cd modules/02-neural-networks/python
uv run python gradcheck.py   # GRADCHECK: PASS
```

Materialize or refresh a module's environment explicitly (optional — `uv run`
does this for you):

```bash
uv sync
```

Run commands from **inside the module's `python/` folder**: uv looks for the
project file there, not in the module folder above it.

---

## Optional installs for later modules

You do **not** need these for module 01. Install them when a module asks.

**PyTorch** (module 04 on) and **mlx-lm** (the Apple-silicon training/inference
lane of module 06, in its `mlx/` folder, and of some later modules) — nothing to
do: the modules that use them list them in their project files, and `uv run`
installs them.

**graphviz `dot`** — optional for module 01, used only to lay out the picture of
the autograd computation graph. Without it the module draws the same graph with
matplotlib; install it if you want the tidier layout:

```bash
brew install graphviz
```

**Lean 4** — the proof checker of module 36; only module 36 needs it.
[`elan`](https://github.com/leanprover/elan) is Lean's version manager (4.5.0
here); it installs the toolchain the module pins in
`modules/36-proofs-a-machine-can-check/lean/lean-toolchain`. Core Lean only:
no Mathlib.

```bash
brew install elan-init
elan toolchain install leanprover/lean4:v4.36.0
cd modules/36-proofs-a-machine-can-check/lean && lean --version   # Lean (version 4.36.0, ...)
```
