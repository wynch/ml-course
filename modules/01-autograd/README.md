# Module 01 — Autograd from scratch

> The single idea underneath every neural network: build a graph of tiny
> operations, then let gradients flow **backwards** through it. Get this and the
> rest of deep learning is bookkeeping.

In this module you build a **scalar automatic-differentiation engine** — a
`Value` type that records every `+`, `*`, `tanh`, `exp`, `pow`, `relu` you apply
to it, then differentiates the whole expression with one call to `backward()`.
On top of it you build a tiny MLP (a multilayer perceptron: layers of neurons,
each a weighted sum passed through a nonlinearity such as tanh) and train it to
classify the two-moons dataset (two interleaved half-circles of 2-D points)
to 100% accuracy on its 100 training points (there is no held-out set here;
module 02 adds one). Then you do it **again in Zig**, so you can see the same
algorithm with all of its memory and ownership made explicit.

**Track 1 · Foundations** asks: *How does a machine learn from examples, and
how does text become numbers it can learn from?* This module builds the
gradient that every model here learns by; [module 02](../02-neural-networks/README.md)
trains a whole network with it on real images, scored on data it never saw;
[module 03](../03-tokenization/README.md) turns text into the integer ids a
model can learn from.

This is a from-scratch reconstruction of Karpathy's
[micrograd](https://github.com/karpathy/micrograd), extended with a second
language lane and a graphical-first treatment.

**🕹 Interactive:** [Gradient descent & backprop](../../explorables/01-gradient-descent.html) —
roll a ball down a loss surface at the learning rate you pick, then step this
module's computation graph forward and backward in your browser.

**✅ Quiz:** [10 questions](../../quizzes/01.html) — check yourself once `backward()` works.

## Goals

By the end you can:

- explain reverse-mode autodiff as **message passing on a graph**;
- implement the backward pass for `+`, `*`, `pow`, `exp`, `tanh`, `relu`;
- run a **topological sort** and understand why the reverse order is required;
- **gradient-check** an engine numerically and catch a wrong derivative;
- train a from-scratch MLP to convergence and read its **decision boundary**;
- map every line of the Python engine onto its Zig counterpart.

## What you'll see

Every concept in this course produces a figure you can look at. This module ships four.

**Guess first.** Take one neuron, `o = tanh(x1*w1 + x2*w2 + b)`, with `x2 = 0`
and `w2 = 1`. Nudge `x2` a little; put it back; then nudge `w2`. Which of the
two nudges leaves `o` exactly where it was? Pick one.

**A computation graph, with forward values (blue) and gradients (red).**
One tanh neuron, `o = tanh(x1*w1 + x2*w2 + b)`, after `backward()`. Read it
right-to-left to watch gradient flow from the output back to every input.

![Computation graph with values and gradients](figures/computation_graph.png)

A node's gradient says how much `o` moves when you nudge that node. The
gradient of `w2` is 0: this weight reaches `o` only multiplied by `x2`, and
`x2` is 0.

**The training loss** falling as the MLP learns make_moons:

![Training loss curve](figures/loss_curve.png)

**The decision boundary** the trained network carves out — the two interleaving
moons, cleanly separated:

![Decision boundary on make_moons](figures/decision_boundary.png)

**A gradient check**: analytic gradients (from `backward()`) vs numerical
finite-difference estimates. They agree to ~1e-10, which is how you *know* the
engine is correct:

![Analytic vs numeric gradient check](figures/grad_check.png)

## Theory in one minute — the chain rule as message passing

An expression is a directed acyclic graph. Each node holds a value (the
**forward** pass) and, after we run **backward**, a gradient
`∂(output)/∂(node)`.

Backprop is one rule applied everywhere: a node takes the gradient arriving from
its output, multiplies by its own **local derivative**, and adds the result into
each input. Do this in reverse topological order — every consumer before its
producer — and each node's gradient is complete by the time it passes messages on.

Two terms. A **directed acyclic graph (DAG)** is a graph whose arrows never loop
back to where they started. A **topological sort** lists its nodes so that every
node comes after all the nodes it reads from; walking that list backwards visits
each consumer before its producer.

The graph below is the neuron from the figure, with inputs `x1 = 2`, `w1 = −3`,
`x2 = 0`, `w2 = 1`, `b = 6.8814`. Then `n = 0.8814`, `o = tanh(n) = 0.7071`, and
the local derivative of tanh is `1 − o² = 0.5`.

```mermaid
flowchart RL
    O["o = tanh(n)<br/>grad = 1.0"] -->|"× (1 − o²)"| N["n<br/>grad = 0.5"]
    N -->|"× 1"| S["x1·w1 + x2·w2<br/>grad = 0.5"]
    N -->|"× 1"| B["b<br/>grad = 0.5"]
    S -->|"× 1"| P1["x1·w1<br/>grad = 0.5"]
    S -->|"× 1"| P2["x2·w2<br/>grad = 0.5"]
    P1 -->|"× w1"| X1["x1<br/>grad = −1.5"]
    P1 -->|"× x1"| W1["w1<br/>grad = 1.0"]
    P2 -->|"× w2"| X2["x2<br/>grad = 0.5"]
    P2 -->|"× x2"| W2["w2<br/>grad = 0.0"]
```

Each arrow is "multiply the incoming gradient by this local derivative." That is
the entire algorithm. A full side-by-side derivation in Python **and** Zig lives
in [ALGORITHM.md](ALGORITHM.md).

### What the gradient is for

The network you train below sorts points into two classes, labelled −1 and +1,
and the loss is the **hinge** (max-margin) loss: each
point costs `max(0, 1 − y·score)`, so it stops costing anything once it sits on
the right side with a margin of 1. The accuracy printed at each step is measured
on the training points, before that step's update.

What one training step does: the loss scores the current predictions,
`backward()` gives every weight its gradient, and each weight takes a small
step downhill, `w ← w − lr · grad`. The **learning rate** `lr` sets the size of
that step; in `train_moons.py` it shrinks as training goes on.
([Module 00a](../00a-perceptron/README.md), in the optional Origins track after
module 03, treats gradient descent at more length.)

## Hands-on walkthrough (Python lane)

Everything lives in `python/`, a `uv` project. Move there first:

```bash
cd modules/01-autograd/python
```

Draw the computation graph above (values **and** gradients labelled). If the
graphviz `dot` binary is installed it is used; otherwise the graph is laid out
with pure matplotlib — no system packages required:

```bash
uv run scripts/computation_graph.py
```

Train the MLP on make_moons and produce the loss curve and decision-boundary figures.

```bash
uv run scripts/train_moons.py
```

Convince yourself the gradients are right by checking them against **finite
differences**: nudge one input by a tiny `ε` each way and measure how much the
output moves, `(f(x+ε) − f(x−ε)) / 2ε`. That needs no calculus, so it is an
independent check:

```bash
uv run scripts/grad_check.py
```

The engine itself is small and worth reading top to bottom:

- `python/src/micrograd/engine.py` — the `Value` class and `backward()`
- `python/src/micrograd/nn.py` — `Neuron`, `Layer`, `MLP` built on `Value`
- `python/src/micrograd/draw.py` — the graph renderer (graphviz or matplotlib)

## The Zig lane

The same scalar engine, rewritten in Zig 0.16. Where Python attaches a *closure*
to each node, Zig stores the operation as an `Op` enum and the children as array
indices, and the backward pass is one `switch`. Nodes live in a single
arena-backed `ArrayList` that is reused across training steps. Read
[ALGORITHM.md](ALGORITHM.md) for the line-by-line comparison.

Both lanes draw from the same generator (`make_moons`, noise 0.1, seed 1337),
but the Zig lane uses a smaller sample and net: 40 points and a 2→8→1 MLP,
against 100 points and 2→16→16→1 in Python. `python/scripts/gen_zig_data.py`
writes the 40 points to `zig/moons_data.zig` as a Zig array.

Regenerate the shared dataset (optional — a copy is committed):

```bash
uv run scripts/gen_zig_data.py
```

Then train the Zig MLP and print its loss table (run from the `zig/` directory):

```bash
cd ../zig && zig run main.zig
```

Or via the build script:

```bash
zig build run
```

You'll watch accuracy climb from ~43% to ~95% on the 40-point sample:

- `zig/engine.zig` — `Engine`, `Node`, the ops, and topological `backward()`
- `zig/nn.zig` — the persistent-parameter MLP
- `zig/main.zig` — the training loop and loss table
- `zig/build.zig` — a minimal build with a `run` step

## Exercises

Skeletons are in `exercises/` (look for `# TODO(you):`), full answers in
`solutions/`. Run them from the `python/` directory, e.g.
`uv run ../exercises/ex1_exp_pow.py`.

1. **`ex1_exp_pow.py`** — the engine has `exp` and `pow` forward passes but no
   backward. Write the two `_backward` closures; a built-in gradient check tells
   you when they're right.
2. **`ex2_relu.py`** — implement a `relu` op (forward + backward), switch the
   network's nonlinearity to ReLU, and retrain on make_moons.
3. **`ex3_gradcheck.py`** — one operation in `exercises/buggy_engine.py` has a
   wrong backward pass. Write a numerical gradient checker and let it point at
   the guilty op. (No peeking — let the math find it.)

## Checkpoint — you should now be able to…

- [ ] draw a computation graph and annotate each node with its value and gradient;
- [ ] implement `backward()` for a new op by writing its local derivative;
- [ ] explain why backward walks the graph in **reverse topological order**;
- [ ] gradient-check an engine and interpret a mismatch;
- [ ] train a scalar-autograd MLP to separate make_moons and plot its boundary;
- [ ] read the Zig engine and point to the line that corresponds to any Python line.

## Next

You just built the machinery that PyTorch and JAX scale up to billions of
parameters. [Module 02](../02-neural-networks/README.md) moves from scalars to
matrices: the same backward pass, written by hand for whole layers, trained on
real images with a held-out set. For a wider view of where this leads, the
**Hugging Face LLM Course, Chapter 1** is a good companion:
<https://huggingface.co/learn/llm-course/chapter1>.

Reference for this module: Karpathy's original
[micrograd](https://github.com/karpathy/micrograd).
