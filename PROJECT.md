# Run your own experiment

The course has shown you many results. This last page asks for one of yours: a
small question, a guess, a run, and a page of notes. Part one is enough to
start: the first three questions below need nothing else.

## What makes a question small enough

- **One thing changes**: one line or one option. All the rest stays.
- **One number is read**, and you choose it before the run.
- **It runs in minutes** on a laptop, so you can run it again.
- **Both answers would teach you something.** If one of them would make you
  shrug, ask another question.

## The steps

1. **Ask the question** in one sentence, and pick the number and the data that
   will answer it ([lab 05½](modules/05a-data-evaluation/README.md)).
2. **Write your guess before the run**, with a number in it, and the result
   that would change your mind.
3. **Run the control**: the run yours is compared with. Here it is the same
   code with nothing changed;
   [module 32](modules/32-is-the-explanation-real/README.md#3--the-random-weight-control)
   used a model with random weights.
4. **Find the noise**: run other seeds
   ([module 32](modules/32-is-the-explanation-real/README.md#4--a-second-seed)).
   A gap no larger than the one between two seeds tells you nothing yet.
5. **Change the one thing, and run.**
6. **Put the result beside the guess**, and keep the misses.
   [Module 25](modules/25-world-models-and-planning/README.md#3--planning-by-random-shooting)
   guessed that its JEPA planner would reach 20% to 50% of the goals. It
   reached 3.7%, no better than random moves. The lesson prints both, and
   says why.
7. **Say what it does not show**: other sizes, other data, other seeds
   ([module 35](modules/35-evolution-with-an-llm-mutator/README.md#what-this-shows-and-what-it-does-not)).

## Six questions to start from

The scripts write over `results/`, `figures/` and saved models, so work on a
copy of the module's folder, with a new name for each question:

```bash
cp -R modules/08-vision my-experiment
```

From its `python/` folder, run the script unchanged: that is your control, and
its number should be close to the lesson's. Then make the change. We ran each
one to be sure it works; the answers are not here. Times are for one run on an
Apple M5.

For step 4, the seed is in the same file: the argument `seed` in questions 1
and 2, `SEED` in 3, `INIT_SEED` in 4, and `TEST_SEED` in 6 (use 4 or more: the
models trained on seed 1). Question 5 already runs 20 seeds.

**With part one**

1. **Must neighbouring pixels stay neighbours for a CNN to learn?**
   [Module 08](modules/08-vision/README.md), `src/cnn.py`. In
   `train_tiny_cnn`, just after `load_fashion_subset`, shuffle the pixels, in
   the same order for every image:

   ```python
   order = torch.randperm(784, generator=torch.Generator().manual_seed(0))
   xtr, xte = (x.flatten(1)[:, order].view(-1, 1, 28, 28) for x in (xtr, xte))
   ```

   Compare the final validation accuracy for `seed` 0, 1 and 2. About 15 seconds
   a run.
2. **What do wrong labels cost?**
   [Module 02](modules/02-neural-networks/README.md), `train_fashion.py`. Just
   after `train_val_split`, give 20% of the training images a random label:

   ```python
   noise = np.random.default_rng(1)
   y_tr = np.where(noise.random(len(y_tr)) < 0.2, noise.integers(0, 10, len(y_tr)), y_tr)
   ```

   Compare the final test accuracy. About 15 seconds.
3. **Do four heads beat one?**
   [Module 04](modules/04-attention-transformer/README.md), `src/config.py`:
   set `N_HEAD` to 1. The number of weights stays the same. Compare the final
   validation loss of `scripts/train.py`. About 4 minutes.

**With part two**

4. **Does the model still grok with fewer examples?**
   [Module 14](modules/14-how-training-finds-a-solution/README.md#4--grokking),
   `src/grok.py --wd 1.0`: set `TRAIN_FRAC` to 0.2. Compare the step at which
   test accuracy reaches 95%. About two and a half minutes.
5. **Must an agent move at random to learn?**
   [Module 24](modules/24-reinforcement-learning/README.md#2--tabular-q-learning),
   `src/qlearning.py`: set `EPSILON` to 0. Compare how many of the 20 seeds end
   with the shortest path, 36 moves. A few seconds.
6. **Does looking further ahead reach more goals?**
   [Module 25](modules/25-world-models-and-planning/README.md#3--planning-by-random-shooting),
   `src/plan.py`: set `HORIZON` to 16. Compare the success of the `onehot`
   planner. About 15 seconds.

## A page to copy

- **Question**: one sentence, with a question mark.
- **Guess**: a number, and the date you wrote it.
- **What would change my mind**: the result that would prove the guess wrong.
- **Setup**: the file, the line changed, the command, the machine.
- **Control**: the unchanged run, and its number for each seed.
- **Result**: the changed run, and its number for each seed.
- **Against the guess**: met or missed, and by how much.
- **What this does not show**: what you did not vary.
- **Next**: the question this one opens.

## Judge it yourself

- Did you write the guess, with its number, before the run?
- Is there only one difference between the control and the run?
- Do you say whether the gap is larger than the gap between seeds?
- Could someone else run it again from your page alone?
- Do you say what it does not show?

Five times yes, and the experiment is a full success. A clear "my guess was
wrong" counts as much as a guess that held.

## Where to take it

The [edge research agenda](research/agenda.html) holds eleven open questions
that one person can work on with a laptop. Each comes with a first experiment,
written down before any code.
