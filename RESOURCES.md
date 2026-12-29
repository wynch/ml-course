# Resources — where to go next

This course was distilled from the free, open [Hugging Face learning
platform](https://huggingface.co/learn). We took the parts that teach you to
**build** — autograd, attention, tokenizers, fine-tuning — and rebuilt them from
scratch, twice, with pictures. But HF Learn is much bigger than what we cover,
and the open web beyond it is bigger still. Every one of our modules has a
natural sequel in both places.

This page is the full menu, in two parts. **Part 1** maps each of our modules
back to the HF Learn course that goes deeper, then catalogs every course on the
platform — what it covers, what you need first, how hands-on it is, and whether
it grants a certificate. **Part 2** is everything else: the explorables,
from-scratch courses, annotated implementations, university syllabi, and
in-browser demos that live outside Hugging Face. Every link in Part 2 was
fetched and verified in **July 2026**, with cost and staleness stated honestly.

---

## Contents

**Part 1 · [Hugging Face Learn](#part-1--hugging-face-learn)**

- [Go deeper, module by module](#go-deeper-module-by-module)
- [The full catalog](#the-full-catalog)
- [Certifications you can collect](#certifications-you-can-collect)
- [Suggested continuation paths](#suggested-continuation-paths)

**Part 2 · [Beyond Hugging Face](#part-2--beyond-hugging-face)**

- [The five must-reads](#the-five-must-reads)
- [Further study, module by module](#further-study-module-by-module)
- [Interactive and visual explainers](#interactive-and-visual-explainers)
- [From-scratch courses and series](#from-scratch-courses-and-series)
- [RL and agents](#rl-and-agents)
- [Math foundations](#math-foundations)
- [Papers as pedagogy](#papers-as-pedagogy)
- [Graphical-first and in-browser](#graphical-first-and-in-browser)
- [Link rot notes](#link-rot-notes)

---

# Part 1 · Hugging Face Learn

## Go deeper, module by module

Each row: what you built here → where to continue on HF Learn.

| Our module | Continue with | Why |
|---|---|---|
| [01 · autograd](modules/01-autograd) · [02 · neural-networks](modules/02-neural-networks) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 1–2 · [CV Course](https://huggingface.co/learn/computer-vision-course) unit 1 | Foundations background: what a Transformer is, and the fundamentals-of-vision framing for the networks you just hand-wrote. |
| [03 · tokenization](modules/03-tokenization) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 6 | The full tokenizers library — training a tokenizer, fast tokenizers, and the pipeline behind the BPE you built by hand. |
| [04 · attention-transformer](modules/04-attention-transformer) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 1 ("how Transformers work") | The conceptual companion to your char-GPT: attention, architectures, and the encoder/decoder families. |
| [05 · transformers-library](modules/05-transformers-library) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 1–4 | `pipeline`, `AutoModel`, fine-tuning basics — the canonical tour of the library whose anatomy you dissected. |
| [05½ · data-evaluation](modules/05a-data-evaluation) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 5 · [Evaluate](https://huggingface.co/docs/evaluate) | Turn a working model into an honest experiment: leakage-safe splits, thresholds, calibration, slices, and an evaluation card. |
| [06 · fine-tuning](modules/06-fine-tuning) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 11–12 · **[smol-course](https://huggingface.co/learn/smol-course)** | The main sequel. LLM ch. 11 is SFT / chat templates / LoRA / eval with TRL; ch. 12 is RL and GRPO (Open R1). smol-course is the deep, project-based post-training track. |
| [07 · inference-internals](modules/07-inference-internals) | llama.cpp / GGUF ecosystem · [CV Course](https://huggingface.co/learn/computer-vision-course) unit 9 (model optimization) | No single HF course owns inference internals; the GGUF/llama.cpp world and the CV optimization unit (quantization, distillation, pruning) are the closest continuations of your KV-cache and quantization work. |
| [08 · vision](modules/08-vision) | [Community Computer Vision Course](https://huggingface.co/learn/computer-vision-course) | The full breadth: CNNs, ViTs, multimodal, generative vision, and the task zoo beyond the single ViT you fine-tuned. |
| [09 · diffusion](modules/09-diffusion) | [Diffusion Course](https://huggingface.co/learn/diffusion-course) | From your toy denoiser to DDPMs, guidance, Stable Diffusion, and the `diffusers` library end to end. |
| [10 · agents](modules/10-agents) | [Agents Course](https://huggingface.co/learn/agents-course) · [MCP Course](https://huggingface.co/learn/mcp-course) · [Context Course](https://huggingface.co/learn/context-course) | The whole agentic stack: agent frameworks and certification, the Model Context Protocol in depth, and context engineering for code agents. |
| [11 · inside-a-language-model](modules/11-inside-a-language-model) | No HF Learn course yet · [nnsight tutorials](https://nnsight.net/tutorials/) | HF Learn does not teach interpretability. The nnsight tutorials take the tool this module uses further: attribution patching, steering, and runs on remote models. |
| [12 · features-and-dictionaries](modules/12-features-and-dictionaries) | No HF Learn course yet · [SAELens tutorials](https://github.com/jbloomAus/SAELens/tree/main/tutorials) | SAELens's own notebooks go from loading a published SAE, as this module does, to training one on a real model and analysing its features. |
| [13 · inside-vision-and-jepa](modules/13-inside-vision-and-jepa) | [Community Computer Vision Course](https://huggingface.co/learn/computer-vision-course) · [Lucent](https://github.com/greentfrapp/lucent) | The CV course covers the CNNs, ViTs and CLIP this module opens. HF Learn does not teach feature visualisation; Lucent's notebooks take that part further. |
| [14 · how-training-finds-a-solution](modules/14-how-training-finds-a-solution) | No HF Learn course yet · [`transformers` optimisers and schedules](https://huggingface.co/docs/transformers/main_classes/optimizer_schedules) | HF Learn does not teach optimisation on its own. The docs list every optimiser and schedule `Trainer` accepts: the knobs this module turns by hand. |
| [15 · geometry-of-representations](modules/15-geometry-of-representations) | No HF Learn course yet | HF Learn does not cover the shape of what a network learns; the papers in the short list below are the way on. |
| [16 · self-supervised-and-jepa](modules/16-self-supervised-and-jepa) | No HF Learn course yet · [DINOv2 in `transformers`](https://huggingface.co/docs/transformers/model_doc/dinov2) | HF Learn has no self-supervised track. The DINOv2 page shows how to load and fine-tune the encoder this module probes. |
| [17 · learning-from-preferences](modules/17-learning-from-preferences) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 11–12 · **[smol-course](https://huggingface.co/learn/smol-course)** | Both run preference alignment with TRL on larger models and data than this module's 200 DPO steps. |
| [18 · beyond-attention](modules/18-beyond-attention) | No HF Learn course yet · [Mamba in `transformers`](https://huggingface.co/docs/transformers/model_doc/mamba) | HF Learn does not teach recurrent or state-space models. The docs cover Mamba and Mamba-2, with the CUDA kernels this module did without. |
| [19 · scaling-laws](modules/19-scaling-laws) | No HF Learn course yet | HF Learn does not teach scaling laws; the papers in the short list below are the way on. |
| [20 · in-context-learning](modules/20-in-context-learning) | No HF Learn course yet · [Prompting guide in `transformers`](https://huggingface.co/docs/transformers/tasks/prompting) | HF Learn does not study in-context learning itself. The guide covers the few-shot prompts this module scores, on larger models. |
| [21 · retrieval-and-memory](modules/21-retrieval-and-memory) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 5 · [Open-Source AI Cookbook](https://huggingface.co/learn/cookbook) | The LLM Course builds semantic search over embeddings; the Cookbook's RAG notebooks add rerankers, vector stores and evaluation. |
| [22 · reasoning-at-test-time](modules/22-reasoning-at-test-time) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 12 | The reasoning chapter trains a model to reason with GRPO: the training this module only describes. |
| [23 · compression](modules/23-compression) | No HF Learn course yet · [Quantization in `transformers`](https://huggingface.co/docs/transformers/quantization/overview) | HF Learn has no compression course. The docs list every quantisation scheme `transformers` loads, from bitsandbytes to GPTQ and AWQ. |
| [24 · reinforcement-learning](modules/24-reinforcement-learning) | **[Deep RL Course](https://huggingface.co/learn/deep-rl-course)** | The same ideas at full size: Q-learning, deep Q-networks, policy gradients and PPO, on real environments. |
| [25 · world-models-and-planning](modules/25-world-models-and-planning) | No HF Learn course yet | HF Learn does not teach world models or planning; the papers in the short list below are the way on. |
| [26 · rl-with-a-checker](modules/26-rl-with-a-checker) | [LLM Course](https://huggingface.co/learn/llm-course) ch. 12 · [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) | The reasoning chapter trains with GRPO and TRL, the trainer this module's section 4 runs with LoRA, on larger models. |
| [27 · memory-as-a-matrix](modules/27-memory-as-a-matrix) | No HF Learn course yet | HF Learn does not teach linear attention or the delta rule; the papers in the short list below are the way on. |
| [28 · fewer-bits-trained-in](modules/28-fewer-bits-trained-in) | No HF Learn course yet · [Quantization in `transformers`](https://huggingface.co/docs/transformers/quantization/overview) | The docs list the quantisation schemes `transformers` loads; this module trains its bits in instead of rounding afterwards. |
| [29 · learning-new-keeping-old](modules/29-learning-new-keeping-old) | No HF Learn course yet · [PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora) | HF Learn does not measure forgetting. The PEFT guide covers the LoRA adapters this module sets against full fine-tuning. |
| [30 · learning-without-a-backward-pass](modules/30-learning-without-a-backward-pass) | No HF Learn course yet | HF Learn does not teach training without backpropagation; the papers in the short list below are the way on. |
| [31 · world-model-from-pixels](modules/31-world-model-from-pixels) | No HF Learn course yet | HF Learn does not teach world models or planning; the papers in the short list below are the way on. |
| [32 · is-the-explanation-real](modules/32-is-the-explanation-real) | No HF Learn course yet · [SAELens tutorials](https://github.com/jbloomAus/SAELens/tree/main/tutorials) | SAELens's notebooks train and evaluate SAEs on real models; this module adds the controls that test what they find. |
| [33 · text-by-denoising](modules/33-text-by-denoising) | [Diffusion Course](https://huggingface.co/learn/diffusion-course) | The course teaches diffusion on images with `diffusers`; this module carries the idea to text. |
| [34 · prompts-as-parameters](modules/34-prompts-as-parameters) | [DSPy](https://dspy.ai/) · [DSPy GEPA tutorials](https://dspy.ai/api/optimizers/GEPA/overview/) | DSPy treats the prompts of a program as parameters and tunes them against a metric: the library lane of this module. |
| [35 · evolution-with-an-llm-mutator](modules/35-evolution-with-an-llm-mutator) | [OpenEvolve](https://github.com/codelion/openevolve) | An open re-implementation of AlphaEvolve's loop, run here against a local model. |
| [36 · proofs-a-machine-can-check](modules/36-proofs-a-machine-can-check) | No HF Learn course yet · [Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/) · [The Natural Number Game](https://adam.math.hhu.de/#/g/leanprover-community/nng4) | HF Learn does not teach proof assistants. The book teaches Lean 4 from its logic up; the game teaches tactics one level at a time in the browser. |

---

## The full catalog

Every course currently on [huggingface.co/learn](https://huggingface.co/learn),
with an honest status note where it matters.

### LLM Course

The flagship. A 12-chapter path from Transformer fundamentals to fine-tuning and
modern reasoning models, built on the `transformers`, `datasets`, and `tokenizers`
libraries.

- **Chapters 1–4** — Transformer fundamentals: how models work, using `transformers`, fine-tuning.
- **Chapters 5–8** — the `datasets` library, the `tokenizers` library, and classic NLP tasks.
- **Chapter 9** — building and sharing demos with Gradio.
- **Chapters 10–12** — advanced: curating datasets, supervised fine-tuning with TRL (chat templates, LoRA, evaluation), and "Open R1 for Students" (RL intro, the DeepSeek R1 paper, GRPO in TRL).

Prerequisites: comfortable Python; basic deep-learning familiarity helps. Hands-on
via Colab notebooks throughout. No formal certificate, but it is the backbone of
the platform.

### smol-course (v2)

The deep post-training track — hands-on fine-tuning of small models (SmolLM3,
SmolVLM2) with TRL and PEFT, designed to run on a local machine. This is the main
sequel to our module 06.

- Instruction Tuning — SFT, chat templates, instruction following.
- Evaluation — benchmarks and custom domain evaluation.
- Preference Alignment — aligning to human preferences with DPO.
- Vision Language Models — adapting and using multimodal models.
- Reinforcement Learning — policy-based optimization.
- Synthetic Data — generating datasets for custom domains.
- Award Ceremony — final projects and showcase.

Prerequisites: the LLM Course (or our modules 05–06) and working PyTorch. Very
hands-on, local-first. **Two free certificates:** a Fundamentals certificate (unit
1) and a Certificate of Completion (all units + final project).

### Agents Course

Build and ship AI agents, from first principles to a graded final assignment.

- Units 0–4 — fundamentals, agent frameworks (smolagents, LangGraph, LlamaIndex), real use cases, and a final hands-on assignment.
- Bonus units — fine-tuning a model for function-calling, agent observability and evaluation, and agents in games.

Prerequisites: Python and basic LLM familiarity. Hands-on with runnable notebooks
and a leaderboard-graded final project. **Two free certifications** (fundamentals
and a completion certificate).

### MCP Course

The Model Context Protocol in depth — the open standard for connecting tools and
data to models and agents.

- MCP fundamentals and architecture.
- End-to-end and deployed use cases.
- Examples in both Python and TypeScript.

Prerequisites: general programming; the Agents Course helps but is not required.
Hands-on. **Free certifications** available.

### Context Course

Context engineering for code agents, built on the Claude Agent SDK / Claude Code.
The newest addition to the platform.

- Unit 0 — onboarding and setup.
- Unit 1 — building and sharing agent skills.
- Unit 2 — the Model Context Protocol for connecting tools.
- Unit 3 — plugins and workflow design.
- Unit 4 — multi-agent patterns and coordination.
- Units 5–6 — lifecycle hooks and building a minimal agent loop.

Prerequisites: comfort with agents and a coding agent. Hands-on. **Two free
certificates:** a Fundamentals certificate (units 1–2) and an Engineering
certificate (all units + capstone).

### Community Computer Vision Course

A broad, community-written tour of modern computer vision in 13 units.

- Fundamentals; CNNs; Vision Transformers; multimodal models (CLIP); generative
  vision; the task zoo; video; 3D vision; model optimization; synthetic data;
  zero-shot; ethics; and current trends.

Prerequisites: deep-learning basics and PyTorch. Hands-on notebooks per unit. No
formal certificate. Solid and comprehensive; breadth over polish, as befits a
community effort.

### Diffusion Course

Denoising diffusion models with the `diffusers` library, in four units.

- Unit 1 — introduction to diffusion models.
- Unit 2 — fine-tuning and guidance.
- Unit 3 — Stable Diffusion.
- Unit 4 — going further with diffusion.

Prerequisites: PyTorch and comfort with training loops. Hands-on notebooks.
**Certificate** available (see the course FAQ). Older material but still solid and
accurate.

### Deep RL Course

Reinforcement learning from theory to hands-on agents, pairing readings with Colab
practice on Stable-Baselines3, CleanRL, and Sample Factory.

- Q-learning and value methods; policy gradients; Actor-Critic; PPO; multi-agent
  RL; and advanced topics across the units.

Prerequisites: Python and solid deep-learning basics. Hands-on Colabs.
**Certificate** available. **Status note:** this course is in low-maintenance mode.
Unit 7's AI-vs-AI leaderboard is no longer operational, so that head-to-head
exercise cannot be completed as written — the rest of the course and the
certification still work.

### Audio Course

Audio machine learning end to end, in seven units.

- Unit 1 — working with audio data.
- Unit 2 — audio pipelines and applications.
- Unit 3 — Transformer architectures for audio.
- Unit 4 — building a music-genre classifier.
- Unit 5 — automatic speech recognition and meeting transcription.
- Unit 6 — text-to-speech.
- Unit 7 — putting it together into real applications.

Prerequisites: the LLM Course (or equivalent Transformer familiarity) helps.
Hands-on. Older material but well-structured and still solid.

### Robotics Course

**New and in progress.** Real-world robotics with LeRobot.

- The classical-robotics units are done; units on reinforcement learning,
  imitation learning, and robot foundation models are still being written.

Prerequisites: Python and RL basics. Hands-on with LeRobot. Check back as units
land — the syllabus is not yet complete.

### Open-Source AI Cookbook

A growing collection of practical, task-focused recipe notebooks rather than a
chaptered course — RAG, agents, fine-tuning, structured generation, and more. Dip
in for a specific technique. No certificate; not meant to be read in order.

### ML for Games and ML for 3D

Two lighter, older tracks: [Machine Learning for
Games](https://huggingface.co/learn/ml-games-course) and [Machine Learning for
3D](https://huggingface.co/learn/ml-for-3d-course). Narrower in scope and less
actively maintained than the courses above, but useful if those domains are your
target.

---

## Certifications you can collect

Several HF courses grant a free certificate that shows on your Hugging Face
profile:

- **[Agents Course](https://huggingface.co/learn/agents-course)** — two: a fundamentals certificate and a completion certificate.
- **[MCP Course](https://huggingface.co/learn/mcp-course)** — free certification.
- **[Context Course](https://huggingface.co/learn/context-course)** — two: a Fundamentals certificate and an Engineering certificate (with capstone).
- **[smol-course](https://huggingface.co/learn/smol-course)** — two: a Fundamentals certificate and a Certificate of Completion.
- **[Deep RL Course](https://huggingface.co/learn/deep-rl-course)** — certificate available (course in low-maintenance mode; see the status note above).
- **[Diffusion Course](https://huggingface.co/learn/diffusion-course)** — certificate available (see the course FAQ).

---

## Suggested continuation paths

Three routes out of this course, each stitched from HF Learn courses.

**The LLM path.** You liked module 06 and want to master post-training. Do the
[LLM Course](https://huggingface.co/learn/llm-course) chapters 11–12, then
**[smol-course](https://huggingface.co/learn/smol-course)** end to end: instruction
tuning → DPO preference alignment → GRPO and Open R1 for RL-based reasoning. Finish
with the smol-course completion certificate.

**The multimodal path.** You want breadth across senses. Start with the
[Community Computer Vision Course](https://huggingface.co/learn/computer-vision-course),
add the [Audio Course](https://huggingface.co/learn/audio-course) for speech and
sound, then close the loop with the Vision Language Models module of
**[smol-course](https://huggingface.co/learn/smol-course)** to fine-tune a
multimodal model yourself.

**The agentic path.** You want models that act. Do the
[Agents Course](https://huggingface.co/learn/agents-course) (and earn both
certificates), go deep on tool-and-data plumbing with the
[MCP Course](https://huggingface.co/learn/mcp-course), then learn to engineer the
context that makes code agents effective in the
[Context Course](https://huggingface.co/learn/context-course).

---

# Part 2 · Beyond Hugging Face

The best free material on the open web, grouped the way you would actually reach
for it. Every URL below was fetched and checked in **July 2026**; the `Cost`
column is honest about freemium and paid-book cases, and the `Modules` column
says which of our modules a resource enriches. Several famous resources are
frozen, archived, or have moved — those caveats are stated inline and collected
in [Link rot notes](#link-rot-notes) at the end.

Nothing here duplicates Part 1: no item below is an HF Learn course.

## The five must-reads

If you read nothing else in Part 2, read these.

1. **[Transformer Explainer](https://poloclub.github.io/transformer-explainer/)** (Polo Club)
   A real GPT-2 small running client-side, with live numbers at every stage from
   embeddings through attention to softmax. It is the proof-of-concept for this
   course's whole explorables approach — study its abstraction-level transitions
   before you touch module 04's diagrams.

2. **[Google PAIR AI Explorables](https://pair.withgoogle.com/explorables/)** + **[VISxAI Hall of Fame](https://visxai.io/index.html)**
   Taken as a pair, the two highest-yield sources of explorable *design patterns*
   on the open web — and unlike Distill, both are still producing new work in 2026.

3. **[Stanford CS336 — Language Modeling from Scratch](http://cs336.stanford.edu/)**
   The one public university course whose assignment ladder mirrors ours almost
   exactly: tokenizer, model, Triton/FlashAttention, scaling laws, data pipeline,
   RL. Videos and repos free, self-study explicitly invited. The natural "go
   deeper" target for modules 03, 04 and 07.

4. **[labml.ai — Annotated Paper Implementations](https://nn.labml.ai/)**
   One actively-maintained site with ~60+ side-by-side annotated PyTorch
   implementations spanning modules 04, 06, 07, 08 and 09. The highest
   coverage-per-link on this entire page.

5. **[How to Scale Your Model](https://jax-ml.github.io/scaling-book/)** (Google DeepMind)
   Free, figure-heavy, and the clearest treatment anywhere of the arithmetic that
   makes module 07's Zig engine fast or slow — rooflines, memory bandwidth,
   KV-cache economics — worked through on real LLaMA-3 numbers.

---

## Further study, module by module

The short list. Two to four external picks per module, chosen rather than dumped
— the full sets are in the category tables below.

| Our module | Best external picks |
|---|---|
| [00a · perceptron](modules/00a-perceptron) | [Why Machines Learn](https://anilananthaswamy.com/why-machines-learn) (the perceptron and least-squares chapters) · [MLU-Explain](https://mlu-explain.github.io/) linear regression · [The Matrix Calculus You Need](https://explained.ai/matrix-calculus/index.html) |
| [00b · bayes-knn-pca](modules/00b-bayes-knn-pca) | [Why Machines Learn](https://anilananthaswamy.com/why-machines-learn) (Bayes, nearest neighbours, eigenvectors) · [Mathematics for Machine Learning](https://mml-book.github.io/) ch. 6 and 10 · [Explained Visually](https://setosa.io/ev/) PCA · [Immersive Linear Algebra](https://immersivemath.com/ila/index.html) · [e-means paper](https://arxiv.org/abs/2611.09501) (preprint, 2026), its [project page](https://e-means.github.io/) and [2-D playground](https://e-means.github.io/playground.html) (part 5) |
| [00c · kernels-hopfield](modules/00c-kernels-hopfield) | [Why Machines Learn](https://anilananthaswamy.com/why-machines-learn) (kernels, Hopfield, the modern bridge) · [MLU-Explain](https://mlu-explain.github.io/) bias-variance and double descent · ["Hopfield Networks is All You Need"](https://arxiv.org/abs/2008.02217) · [Mathematics for Machine Learning](https://mml-book.github.io/) ch. 12 |
| [01 · autograd](modules/01-autograd) | [micrograd](https://github.com/karpathy/micrograd) (the reference target) · [Karpathy Zero to Hero](https://karpathy.ai/zero-to-hero.html) lectures 1–2 · [Backprop Explainer](https://xnought.github.io/backprop-explainer/) · [The Matrix Calculus You Need](https://explained.ai/matrix-calculus/index.html) |
| [02 · neural-networks](modules/02-neural-networks) | [TensorFlow Playground](https://playground.tensorflow.org/) · [MLU-Explain](https://mlu-explain.github.io/) (neural networks, bias-variance, double descent) · [3Blue1Brown](https://www.3blue1brown.com/) NN series · [Dive into Deep Learning](https://d2l.ai/) |
| [03 · tokenization](modules/03-tokenization) | [Cornell BPE-vs-WordPiece visualizer](https://www.cs.cornell.edu/courses/cs4782/2026sp/demos/bytepair) · [Tiktokenizer](https://tiktokenizer.vercel.app/) · Karpathy's "Let's build the GPT Tokenizer" ([Zero to Hero](https://karpathy.ai/zero-to-hero.html)) · [CS336](http://cs336.stanford.edu/) assignment 1 |
| [04 · attention-transformer](modules/04-attention-transformer) | [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) · [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) · [LLM Visualization](https://bbycroft.net/llm) (3D inference path) · [The Illustrated Transformer](https://jalammar.github.io/) |
| [05 · transformers-library](modules/05-transformers-library) | [Hands-On LLM notebooks](https://github.com/HandsOnLLM/Hands-On-Large-Language-Models) · [Build a LLM (From Scratch) code](https://github.com/rasbt/LLMs-from-scratch) · [mlabonne LLM Course](https://github.com/mlabonne/llm-course) roadmaps · [Embedding Atlas](https://apple.github.io/embedding-atlas/) |
| [06 · fine-tuning](modules/06-fine-tuning) | [nanochat](https://github.com/karpathy/nanochat) (tokenizer → pretrain → SFT → eval, one repo) · [CS336](http://cs336.stanford.edu/) assignment 5 (alignment + reasoning RL) · [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) bonus LoRA material · [CleanRL](https://docs.cleanrl.dev/) |
| [07 · inference-internals](modules/07-inference-internals) | [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) · [Inside vLLM](https://www.aleksagordic.com/blog/vllm) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [llm.c](https://github.com/karpathy/llm.c) (has a Zig port) · [GPT in 60 Lines of NumPy](https://jaykmody.com/blog/gpt-from-scratch/) |
| [08 · vision](modules/08-vision) | [CNN Explainer](https://poloclub.github.io/cnn-explainer/) · [CS231n lecture notes](https://cs231n.stanford.edu/) · [labml.ai](https://nn.labml.ai/) ViT implementation · [Explained Visually](https://setosa.io/ev/) image kernels |
| [09 · diffusion](modules/09-diffusion) | [Diffusion Explainer](https://poloclub.github.io/diffusion-explainer/) · [The Annotated Diffusion Model](https://huggingface.co/blog/annotated-diffusion) · [Step-by-Step Diffusion tutorial](https://arxiv.org/abs/2406.08929) · [fast.ai Part 2](https://course.fast.ai/) (diffusion from foundations) |
| [10 · agents](modules/10-agents) | [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) · [Effective Context Engineering for AI Agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) · [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) · [Lil'Log](https://lilianweng.github.io/) |
| [11 · inside-a-language-model](modules/11-inside-a-language-model) | [ARENA chapter 1](https://learn.arena.education/) (transformer interpretability) · [Neuronpedia](https://www.neuronpedia.org) · [Transformer Circuits Thread](https://transformer-circuits.pub/) · [Neural networks are already clean](https://already-clean.goodfire.com/) (Goodfire, 2026) |
| [12 · features-and-dictionaries](modules/12-features-and-dictionaries) | [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) · [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) · [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) · [Neuronpedia](https://www.neuronpedia.org) · [Neural networks are already clean](https://already-clean.goodfire.com/) (Goodfire, 2026) · [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) (Goodfire, 2026) |
| [13 · inside-vision-and-jepa](modules/13-inside-vision-and-jepa) | [Feature Visualization](https://distill.pub/2017/feature-visualization/) (Distill) · [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/) · [Multimodal Neurons](https://distill.pub/2021/multimodal-neurons/) · [Lucent](https://github.com/greentfrapp/lucent) |
| [14 · how-training-finds-a-solution](modules/14-how-training-finds-a-solution) | [Why Momentum Really Works](https://distill.pub/2017/momentum/) (Distill) · [Visualizing the Loss Landscape of Neural Nets](https://arxiv.org/abs/1712.09913) · [Do Machine Learning Models Memorize or Generalize?](https://pair.withgoogle.com/explorables/grokking/) (PAIR, grokking) · [Edge of Stability](https://arxiv.org/abs/2103.00065) |
| [15 · geometry-of-representations](modules/15-geometry-of-representations) | [Deep ReLU Networks Have Surprisingly Few Activation Patterns](https://arxiv.org/abs/1906.00904) · [TwoNN](https://www.nature.com/articles/s41598-017-11873-y) · [Intrinsic dimension of data representations in deep neural networks](https://arxiv.org/abs/1905.12784) · [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) (CKA) |
| [16 · self-supervised-and-jepa](modules/16-self-supervised-and-jepa) | [Self-Supervised Representation Learning](https://lilianweng.github.io/posts/2019-11-10-self-supervised/) (Lil'Log) · [SimCLR](https://arxiv.org/abs/2002.05709) · [I-JEPA](https://arxiv.org/abs/2301.08243) · [LeJEPA](https://arxiv.org/abs/2511.08544) |
| [17 · learning-from-preferences](modules/17-learning-from-preferences) | [Illustrating RLHF](https://huggingface.co/blog/rlhf) · [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) · [RLHF book](https://rlhfbook.com) (Lambert) · [Disentangling Length from Quality in DPO](https://arxiv.org/abs/2403.19159) |
| [18 · beyond-attention](modules/18-beyond-attention) | [The Annotated S4](https://srush.github.io/annotated-s4/) · [A Visual Guide to Mamba](https://www.maartengrootendorst.com/blog/mamba/) · [Mamba](https://arxiv.org/abs/2312.00752) · [RWKV](https://arxiv.org/abs/2305.13048) · sliding windows: [Longformer](https://arxiv.org/abs/2004.05150) (Beltagy, Peters and Cohan, 2020) · [Mistral 7B](https://arxiv.org/abs/2310.06825) (Jiang et al., 2023) · [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) (Gemma Team, 2025), section 5.2 on the local:global ratio |
| [19 · scaling-laws](modules/19-scaling-laws) | [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (Kaplan) · [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla) · [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102) · [Reconciling Kaplan and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907) · mixture of experts: [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538) (Shazeer et al., 2017) · [Switch Transformers](https://arxiv.org/abs/2101.03961) (Fedus, Zoph and Shazeer, 2021) · [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (Dai et al., 2024) · [Auxiliary-Loss-Free Load Balancing](https://arxiv.org/abs/2408.15664) (Wang et al., 2024) · [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (Jiang et al., 2024) |
| [20 · in-context-learning](modules/20-in-context-learning) | [What Can Transformers Learn In-Context?](https://arxiv.org/abs/2208.01066) · [Transformers learn in-context by gradient descent](https://arxiv.org/abs/2212.07677) · [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) · [Rethinking the Role of Demonstrations](https://arxiv.org/abs/2202.12837) |
| [21 · retrieval-and-memory](modules/21-retrieval-and-memory) | [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019) · [Sentence-BERT](https://arxiv.org/abs/1908.10084) · [Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) · [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906) |
| [22 · reasoning-at-test-time](modules/22-reasoning-at-test-time) | [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) · [Self-Consistency](https://arxiv.org/abs/2203.11171) · [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) |
| [23 · compression](modules/23-compression) | [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) · [Learning both Weights and Connections](https://arxiv.org/abs/1506.02626) (pruning) · [LLM.int8()](https://arxiv.org/abs/2208.07339) · [GPTQ](https://arxiv.org/abs/2210.17323) |
| [24 · reinforcement-learning](modules/24-reinforcement-learning) | [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) (Sutton and Barto) · [Spinning Up in Deep RL](https://spinningup.openai.com/) · [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347) · [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) |
| [25 · world-models-and-planning](modules/25-world-models-and-planning) | [World Models](https://worldmodels.github.io/) (Ha and Schmidhuber) · [MuZero](https://arxiv.org/abs/1911.08265) · [DreamerV3](https://arxiv.org/abs/2301.04104) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) |
| [26 · rl-with-a-checker](modules/26-rl-with-a-checker) | [DeepSeekMath](https://arxiv.org/abs/2402.03300) (GRPO) · [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783) (Dr. GRPO) · [Does Reinforcement Learning Really Incentivize Reasoning Capacity?](https://arxiv.org/abs/2504.13837) · [Spurious Rewards](https://arxiv.org/abs/2506.10947) |
| [27 · memory-as-a-matrix](modules/27-memory-as-a-matrix) | [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174) · [Parallelizing Linear Transformers with the Delta Rule](https://arxiv.org/abs/2406.06484) · [Gated Delta Networks](https://arxiv.org/abs/2412.06464) · [Zoology](https://arxiv.org/abs/2312.04927) (MQAR) |
| [28 · fewer-bits-trained-in](modules/28-fewer-bits-trained-in) | [The Era of 1-bit LLMs](https://arxiv.org/abs/2402.17764) (BitNet b1.58) · [ParetoQ](https://arxiv.org/abs/2502.02631) · [KIVI](https://arxiv.org/abs/2402.02750) · [QuaRot](https://arxiv.org/abs/2404.00456) |
| [29 · learning-new-keeping-old](modules/29-learning-new-keeping-old) | [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) · [RL's Razor](https://arxiv.org/abs/2509.04259) · [Maintaining Plasticity in Deep Continual Learning](https://arxiv.org/abs/2306.13812) · [Continual Learning via Sparse Memory Finetuning](https://arxiv.org/abs/2510.15103) |
| [30 · learning-without-a-backward-pass](modules/30-learning-without-a-backward-pass) | [Fine-Tuning Language Models with Just Forward Passes](https://arxiv.org/abs/2305.17333) (MeZO) · [The Forward-Forward Algorithm](https://arxiv.org/abs/2212.13345) · [Predictive Coding Approximates Backprop](https://arxiv.org/abs/2006.04182) · [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) |
| [31 · world-model-from-pixels](modules/31-world-model-from-pixels) | [LeWorldModel](https://arxiv.org/abs/2603.19312) · [LeJEPA](https://arxiv.org/abs/2511.08544) · [Planning with Latent Dynamics Models](https://arxiv.org/abs/2502.14819) (PLDM) · [What Drives Success in Physical Planning with JEPA World Models?](https://arxiv.org/abs/2512.24497) |
| [32 · is-the-explanation-real](modules/32-is-the-explanation-real) | [Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers](https://arxiv.org/abs/2501.17727) · [Sparse Autoencoders Trained on the Same Data Learn Different Features](https://arxiv.org/abs/2501.16615) · [Transcoders Beat Sparse Autoencoders](https://arxiv.org/abs/2501.18823) · [SAEBench](https://arxiv.org/abs/2503.09532) |
| [33 · text-by-denoising](modules/33-text-by-denoising) | [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) · [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA) · [Block Diffusion](https://arxiv.org/abs/2503.09573) · [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) |
| [34 · prompts-as-parameters](modules/34-prompts-as-parameters) | [APE](https://arxiv.org/abs/2211.01910) · [OPRO](https://arxiv.org/abs/2309.03409) · [TextGrad](https://arxiv.org/abs/2406.07496) · [GEPA](https://arxiv.org/abs/2507.19457) · [MIT MAS.S62, How to AI an AI for (Almost) Anything](https://mit-mi.github.io/how2ai-course/fall2026/) |
| [35 · evolution-with-an-llm-mutator](modules/35-evolution-with-an-llm-mutator) | [FunSearch](https://doi.org/10.1038/s41586-023-06924-6) · [AlphaEvolve](https://arxiv.org/abs/2506.13131) · [OpenEvolve](https://github.com/codelion/openevolve) · [MIT MAS.S62, How to AI an AI for (Almost) Anything](https://mit-mi.github.io/how2ai-course/fall2026/) |
| [36 · proofs-a-machine-can-check](modules/36-proofs-a-machine-can-check) | Lean: [Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/) ([source](https://github.com/leanprover/theorem_proving_in_lean4), Apache-2.0) · [The Natural Number Game](https://adam.math.hhu.de/#/g/leanprover-community/nng4) ([source](https://github.com/leanprover-community/NNG4), Apache-2.0) · [Lean](https://lean-lang.org/) and its version manager [elan](https://github.com/leanprover/elan) · [Mathematics in Lean](https://leanprover-community.github.io/mathematics_in_lean/) (Avigad and Massot), real maths with Mathlib · [Lean Language Reference](https://lean-lang.org/doc/reference/latest/), the manual, with the kernel and external kernels · [The Lean 4 Theorem Prover and Programming Language](https://doi.org/10.1007/978-3-030-79876-5_37) (de Moura and Ullrich, CADE 28, 2021). History: [The mathematical language AUTOMATH](https://doi.org/10.1007/BFb0060623) (de Bruijn, LNM 125, 1970) · The formulae-as-types notion of construction (Howard, 1980) · Formal Proof: The Four-Color Theorem (Gonthier, Notices of the AMS 55(11), 2008) · [A formal proof of the Kepler conjecture](https://doi.org/10.1017/fmp.2017.1) (Hales et al., Forum of Mathematics, Pi, 2017). Many provers at once: [leanblueprint](https://github.com/PatrickMassot/leanblueprint), the graph of lemmas human projects use to track what is proved · [Comparator](https://github.com/leanprover/comparator), which checks that a proof proves the challenge's statement with allowed axioms only · [Olympiad-level formal mathematical reasoning with reinforcement learning](https://www.nature.com/articles/s41586-025-09833-y) (Hubert et al., Nature, 2025; AlphaProof) · [Automatic Textbook Formalization](https://arxiv.org/abs/2604.03071) (Gloeckle et al., 2026), a week-long swarm on one textbook, with its failures · [Formalizing Mathematics at Scale](https://arxiv.org/abs/2605.29955) (Rammal et al., 2026), 26 books, a task graph and a test of workers per task · [Prove2Me](https://arxiv.org/abs/2608.28433) (Chen et al., 2026), an open platform where statements are fixed and humans check only the core · [What mathematicians should know about the Lean theorem prover](https://terrytao.wordpress.com/2026/10/09/what-mathematicians-should-know-about-the-lean-theorem-proverquestions-of-reliability-and-ai/) (Hales, 2026), how far to trust "Lean accepted it" · [miniF2F-Lean Revisited](https://arxiv.org/abs/2511.03108) (Ospanov et al., 2025), how often a benchmark's Lean statement is not the problem |

---

## Interactive and visual explainers

The category that matters most for this course's own in-browser explorables —
both as design inspiration and as further viewing.

| Resource | URL | What it is | Cost | Modules |
|---|---|---|---|---|
| **Transformer Explainer** (Polo Club) | https://poloclub.github.io/transformer-explainer/ | Live GPT-2 small (124M) running in-browser via ONNX Runtime; step through embeddings → attention → softmax with live numeric updates and adjustable temperature. CHI 2026 paper, 490k+ users. | Free | 04, 05 |
| **LLM Architecture Gallery** (Sebastian Raschka) | https://sebastianraschka.com/llm-architecture-gallery/ | One card per model, 120+ models from GPT-2 to 2026, each with his own architecture diagram; the data export is https://github.com/rasbt/llm-architecture-gallery (Apache-2.0). The inspiration for our [LLM architecture explorer](explorables/05b-architecture-explorer.html), which links his diagrams per model and never copies them. Our records take their numbers from each model's own `config.json`, weights index, model card and paper; where a record cites his gallery data it is marked as a secondary source. | Free | 04, 05 |
| **LLM Visualization** (Brendan Bycroft) | https://bbycroft.net/llm | 3D walkthrough of a single token's inference path through nano-GPT / GPT-2 / GPT-3, every matmul rendered as geometry. | Free | 04, 07 |
| **CNN Explainer** (Polo Club) | https://poloclub.github.io/cnn-explainer/ | Interactive CNN layer by layer — convolution windows, ReLU, pooling — on a live TinyVGG. | Free | 02, 08 |
| **Diffusion Explainer** (Polo Club) | https://poloclub.github.io/diffusion-explainer/ | Stable Diffusion explained visually: prompt → text encoder → iterative denoising, with interactive guidance-scale comparison. | Free | 09 |
| **GAN Lab** (Polo Club) | https://poloclub.github.io/ganlab/ | Train a GAN in-browser (TensorFlow.js): generator manifold as a warped grid, discriminator as a heatmap, slow-motion and step-by-step modes. | Free | 02, 09 |
| **TensorFlow Playground** | https://playground.tensorflow.org/ | The canonical in-browser NN sandbox — pick a dataset, add layers, watch weights and the decision boundary train live. Apache-licensed, built to be forked. | Free | 02 |
| **Google PAIR — AI Explorables** | https://pair.withgoogle.com/explorables/ | ~16 interactive essays from Google Research: sparse autoencoders, patchscopes, grokking, model confidence, out-of-distribution data, fairness, differential privacy. Actively maintained. | Free | general, 04, 06 |
| **VISxAI "Hall of Fame"** | https://visxai.io/index.html | The workshop that exists to solicit explainables about AI; the Hall of Fame indexes award-winning submissions 2018–2025 (9th edition Oct 2026). Best single place to mine explorable ideas. | Free | general |
| **Distill.pub** | https://distill.pub/ | The gold standard for interactive ML articles. **On hiatus since July 2021** — archive fully live and still the best writing on feature visualization, interpretability, momentum, GNNs. | Free | general, 02, 08 |
| **Distill — A Gentle Introduction to GNNs** | https://distill.pub/2021/gnn-intro/ | Named exemplar: hoverable message-passing diagram plus a live TF.js "GNN Playground" for molecule prediction. A reference implementation for explorable UX. | Free | general |
| **MLU-Explain** (Amazon MLU) | https://mlu-explain.github.io/ | 16 scroll-driven visual explainers — neural networks, linear/logistic regression, trees, random forests, ROC/AUC, cross-validation, bias-variance, double descent. Beautiful D3, source on GitHub. | Free | 02, general |
| **colah's blog** (Chris Olah) | https://colah.github.io/ | "Understanding LSTM Networks", "Neural Networks, Manifolds and Topology", "Calculus on Computational Graphs: Backpropagation", "Conv Nets: A Modular Perspective", the Circuits series. The intellectual ancestor of every good ML explainer. | Free | 01, 02, 04, 08 |
| **Jay Alammar — Illustrated series** | https://jalammar.github.io/ | The Illustrated Transformer / GPT-2 / BERT / Word2vec / Stable Diffusion / Retrieval Transformer. **Blog is frozen** — new work moved to Substack (next row) — but all the classics remain live. | Free | 03, 04, 05, 09 |
| **Jay Alammar — Substack** | https://newsletter.languagemodels.co/ | Where the illustrated series continues: The Illustrated DeepSeek-R1 (Jan 2025), The Illustrated GPT-OSS (Aug 2025), NeurIPS 2025 embedding map. Key illustrated posts free. | Free (freemium) | 04, 05, 06 |
| **Transformer Circuits Thread** (Anthropic) | https://transformer-circuits.pub/ | Interactive interpretability research articles — verbalizable representations as a global workspace (Jul 2026), natural-language autoencoders, emotion concepts in Sonnet 4.5, attention-computation tracing. Dense, but the interactive figures are exemplary. | Free | 04, 07 |
| **Neuronpedia** | https://neuronpedia.org/ | Open-source interpretability platform — browse and steer model internals, Circuit Tracer, 5+ TB of free activations and feature explanations, free API and Python/TS libs. | Free | 04, 07 |
| **Backprop Explainer** | https://xnought.github.io/backprop-explainer/ | Small interactive explainer for backpropagation and gradient flow. The closest existing analogue to a module-01 explorable. | Free | 01 |
| **Tokenization visualizer** (Cornell CS4782) | https://www.cs.cornell.edu/courses/cs4782/2026sp/demos/bytepair | Step-through BPE **vs WordPiece** side by side: watch the merge table build, then test the learned vocab on new text. Exactly the shape of a module-03 explorable. | Free | 03 |
| **Tiktokenizer** | https://tiktokenizer.vercel.app/ | Paste text, see live token boundaries and counts across tokenizers (GPT-4o and others), whitespace toggle. Open source. The fastest "tokenizers are weird" demo. | Free | 03 |
| **Seeing Theory** (Brown) | https://seeing-theory.brown.edu/ | Six chapters of D3 probability and statistics visualizations — distributions, CLT, frequentist vs Bayesian inference, regression. **Banner says archived for reference**; the interactives all still work. | Free | general, 09 |
| **Explained Visually** (setosa.io) | https://setosa.io/ev/ | Bret-Victor-inspired interactives: image kernels, PCA, eigenvectors, OLS, Markov chains, conditional probability. **Last updated Feb 2015** — dated, but the image-kernels and eigenvector pieces are still the clearest around. | Free | 08, general |
| **Dodrio** (Polo Club) | https://poloclub.github.io/dodrio/ | Compares transformer attention heads against linguistic and syntactic knowledge. Niche; useful as a "what else can you show about attention" reference. | Free | 04 |
| **Explorable Explanations directory** | https://explorable-explanations.com/en/ | Curated directory of interactive articles with an explicit "AI Models" section. Good for idea-mining; quality of listed items is uneven — treat it as an index, not a recommendation. | Free | general |

---

## From-scratch courses and series

| Resource | URL | What it is | Cost | Modules |
|---|---|---|---|---|
| **Karpathy — Neural Networks: Zero to Hero** | https://karpathy.ai/zero-to-hero.html | 8 lectures (~14h): micrograd → makemore → MLP → BatchNorm → backprop ninja → WaveNet → "Let's build GPT" → "Let's build the GPT Tokenizer". Still marked ongoing. The closest thing to this course's spine. | Free | 01, 02, 03, 04 |
| **micrograd** | https://github.com/karpathy/micrograd | ~100-line scalar autograd plus a 50-line NN lib with a PyTorch-like API. The reference target for module 01. | Free | 01 |
| **nanochat** | https://github.com/karpathy/nanochat | Full pipeline in one minimal repo: tokenizer → pretrain → SFT → eval → CLI chat. A single `--depth` knob sets all hyperparameters. ~$48 on 8×H100 (~2h) for GPT-2-class, ~$15 spot. | Free (code) | 03, 04, 05, 06 |
| **nanoGPT** | https://github.com/karpathy/nanoGPT | ~300-line GPT training script that reproduced GPT-2 124M. **Explicitly deprecated as of Nov 2025** — the README points to nanochat. Still the cleanest single-file read; treat it as historical reference, not a starting point. | Free | 04 |
| **llm.c** | https://github.com/karpathy/llm.c | GPT-2/GPT-3 training in raw C/CUDA, no PyTorch. ~1000-line CPU version plus optimized kernels, currently ~7% faster than PyTorch nightly. Has **Zig**, Rust and Go ports — directly relevant to our Zig engine. | Free | 07 |
| **Stanford CS336 — Language Modeling from Scratch** | http://cs336.stanford.edu/ | Spring 2026 is current. Five public assignments: basics (tokenizer/model/optimizer), systems (Triton + FlashAttention2, distributed), scaling laws, Common Crawl data pipeline, alignment + reasoning RL. Full YouTube playlist. Explicitly welcomes self-study. | Free | 03, 04, 06, 07 |
| **ARENA curriculum** | https://learn.arena.education/ | Chapters 0–4: fundamentals/CNNs/backprop/generative, transformer interpretability (13 sections, TransformerLens), RL including RLHF, LLM evals with Inspect, alignment science. Free and open-access; program applications are separate. | Free | 01, 02, 04, 06, 10 |
| **ARENA_3.0 repo** | https://github.com/callummcdougall/ARENA_3.0 | The exercises and notebooks behind the curriculum above, with Colab links and an install script. | Free | 01, 02, 04, 10 |
| **fast.ai — Practical Deep Learning for Coders** | https://course.fast.ai/ | Part 1 (9 lessons: vision, NLP, tabular, collaborative filtering) plus Part 2 "Deep Learning Foundations to Stable Diffusion" (25+ lessons). Part 2 is the standout — it builds diffusion up from scratch. Free book online; runs on Kaggle free tiers. | Free | 02, 08, 09 |
| **Dive into Deep Learning (d2l.ai)** | https://d2l.ai/ | v1.0.3. Interactive textbook where every chapter is a runnable notebook, in PyTorch / JAX / TF / NumPy simultaneously. Adopted at 500 universities. Free online; Cambridge print edition paid. | Free | 02, 04, 08, general |
| **Understanding Deep Learning** (Simon Prince) | https://udlbook.github.io/udlbook/ | Free-PDF textbook with per-chapter Python notebooks plus downloadable figures and slides. The figure set is unusually good for teaching material. | Free (PDF) | 02, 04, 08, 09 |
| **Build a LLM (From Scratch)** — code | https://github.com/rasbt/LLMs-from-scratch | Sebastian Raschka's repo, 100k+ stars: 7 chapters from text data → attention → GPT → pretraining → classification finetune → instruction finetune, plus bonus LoRA / Llama / Qwen / Gemma / RL material. Runs on a laptop. Code free; book paid (Manning). | Free (code) | 03, 04, 05, 06 |
| **MIT 6.S191 — Intro to Deep Learning** | http://introtodeeplearning.com/ | 2026 edition ran Mar–May 2026. All lectures on YouTube, all labs open-sourced under MIT license. The fastest credible survey — vision, robotics, language, generative. | Free | 02, 08, 09, general |
| **Stanford CS231n** | https://cs231n.stanford.edu/ | Spring 2026 offering live. The legendary lecture notes remain public at `cs231n.github.io`; prior-year videos on YouTube. Current-quarter videos and assignments are Canvas-gated. | Free (notes) | 02, 08 |
| **Stanford CS224n** | https://web.stanford.edu/class/cs224n/ | Winter 2026 offering live. Slides public per lecture, notes public for roughly the first half, 2024 lecture videos free on YouTube. Current videos Canvas-gated. (XCS224N is the paid version.) | Free (slides) | 03, 04, 05 |
| **Cornell CS4782 — Intro to Deep Learning** | https://www.cs.cornell.edu/courses/cs4782/2026sp/ | Spring 2026. Student-compiled lecture notes public and — the reason to bookmark it — a set of public in-browser `demos/`, including the BPE/WordPiece one above. Assignments enrollment-gated. | Free (partial) | 02, 03, 04 |
| **Umar Jamil — from-scratch video series** | https://umarjamil.org/videos | Long-form "code it from scratch in PyTorch" videos: Transformer, LLaMA 2, Stable Diffusion, Flash Attention with Triton, multimodal VLM. Slides and code on GitHub (`hkproj`). Site last updated Sep 2024; videos free on YouTube. | Free | 04, 06, 07, 08, 09 |
| **mlabonne — LLM Course** | https://github.com/mlabonne/llm-course | 81k stars. Three tracks (fundamentals / LLM Scientist / LLM Engineer) with visual roadmaps and Colab notebooks for finetuning, quantization, model merging. The best "what next, and in what order" map. | Free | 05, 06, 07 |
| **Hands-On Large Language Models** — notebooks | https://github.com/HandsOnLLM/Hands-On-Large-Language-Models | Jay Alammar + Maarten Grootendorst, O'Reilly 2024, ~300 custom illustrations. All 12 chapters' notebooks free and Colab-ready (Apache-2.0); the book itself is paid. | Free (code) | 03, 05, 06 |

---

## RL and agents

| Resource | URL | What it is | Cost | Modules |
|---|---|---|---|---|
| **OpenAI Spinning Up in Deep RL** | https://spinningup.openai.com/en/latest/ | Still the best on-ramp: RL intro essays, "spinning up as a deep RL researcher", exercises, and clean implementations of VPG, TRPO, PPO, DDPG, TD3, SAC in PyTorch and TF. Long-term-support mode, not actively expanded. | Free | 06, 10 |
| **CleanRL** | https://docs.cleanrl.dev/ | Single-file, dependency-light implementations of 13+ algorithms (PPO, DQN, C51, DDPG, SAC, TD3, PPG, RND, RPO, PPO-TrXL, PQN, Rainbow, QDagger), benchmarked across 34+ games with tracked runs. The "read the whole algorithm in one file" library. | Free | 06, 10 |
| **Sutton & Barto — Reinforcement Learning: An Introduction (2e)** | http://incompleteideas.net/book/the-book-2nd.html | The canonical RL textbook, free PDF from Sutton's own site, plus errata, code and teaching aids. **The HTTPS certificate is self-signed** — fine in a browser, breaks automated fetchers. | Free (PDF) | 06, 10 |
| **Anthropic — Building Effective Agents** | https://www.anthropic.com/engineering/building-effective-agents | Dec 2024. The pattern vocabulary everyone now uses: augmented LLM, prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer, then autonomous agents. Argues hard for simplicity over frameworks. | Free | 10 |
| **Anthropic — Effective Context Engineering for AI Agents** | https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents | Sep 2025. Context as a finite resource: context rot, tool design, just-in-time retrieval, compaction, structured note-taking, sub-agents. The essential companion to the above. | Free | 10 |
| **12-Factor Agents** | https://github.com/humanlayer/12-factor-agents | 24.9k stars, 2025. Twelve production principles — own your prompts, own your context window, tools as structured output, stateless reducers, explicit human-contact points, compact errors. Framework-skeptical and concrete. | Free | 10 |
| **Lil'Log** (Lilian Weng) | https://lilianweng.github.io/ | Still active: "Harness Engineering for Self-Improvement" (Jul 2026), "Scaling Laws, Carefully" (Jun 2026), "Why We Think" (2025), plus the reference posts on LLM-powered autonomous agents, reward hacking, and diffusion. | Free | 09, 10, general |

---

## Math foundations

| Resource | URL | What it is | Cost | Modules |
|---|---|---|---|---|
| **3Blue1Brown** | https://www.3blue1brown.com/ | Essence of Linear Algebra, Essence of Calculus, and the Neural Networks series — which now extends through GPT, attention and transformers and, as of Jul 2026, a cross-entropy and "compression is intelligence" arc. Manim-rendered; the visual bar our figures should aim at. | Free (Patreon optional) | 01, 02, 04, general |
| **Why Machines Learn: The Elegant Math Behind Modern AI** | https://anilananthaswamy.com/why-machines-learn | Anil Ananthaswamy, Dutton 2024. A narrative history of the mathematics — perceptrons and their convergence proof, least squares, Bayes, nearest neighbours, eigenvectors and PCA, kernels and SVMs, Hopfield networks, and the bias-variance story up to double descent — told through the people who found it, with the derivations kept honest. The book Track 0 is patterned on: read it beside those modules, which rebuild the same ideas in original code and figures. | Paid (book) | 00a, 00b, 00c primarily · 02, 04, 08 |
| **Mathematics for Machine Learning** | https://mml-book.github.io/ | Deisenroth, Faisal & Ong, CUP 2020. Part I: linear algebra, analytic geometry, matrix decompositions, vector calculus, probability, optimization. Part II: regression, PCA, GMMs, SVMs. Jupyter tutorials and solutions. The authors commit to keeping the PDFs free. | Free (PDF) | general, 01, 02 |
| **The Matrix Calculus You Need For Deep Learning** | https://explained.ai/matrix-calculus/index.html | Parr & Howard. Exactly the Jacobian and chain-rule vocabulary needed to read a backward pass, and nothing more. Printable copy at https://arxiv.org/abs/1802.01528. | Free | 01 |
| **Immersive Linear Algebra** | https://immersivemath.com/ila/index.html | Ström, Åström & Akenine-Möller — "the world's first linear algebra book with fully interactive figures", 10 chapters through eigenvalues. Another strong interactive-figure design reference. | Free to read online | general, 01 |

---

## Papers as pedagogy

Annotated implementations — paper text interleaved with runnable code. The format
this course's algorithm cards are related to, and worth studying as a genre.

| Resource | URL | What it is | Cost | Modules |
|---|---|---|---|---|
| **The Annotated Transformer** | https://nlp.seas.harvard.edu/annotated-transformer/ | Harvard NLP's line-by-line PyTorch reimplementation of "Attention Is All You Need". The archetype of the genre. | Free | 04 |
| **labml.ai — Annotated Paper Implementations** | https://nn.labml.ai/ | Actively maintained, ~60+ side-by-side annotated PyTorch implementations: transformers (ViT, GPT, Flash Attention, RoPE), DDPM/DDIM, Stable Diffusion, StyleGAN2, GANs, PPO/DQN, GATs, U-Net, LSTM, optimizers, normalization layers. The best breadth-per-click resource on this page. | Free | 04, 06, 07, 08, 09 |
| **The Annotated Diffusion Model** | https://huggingface.co/blog/annotated-diffusion | Rogge & Rasul, Jun 2022. DDPM from scratch in PyTorch — variance schedules, reparameterization, U-Net with ResNet blocks/attention/position embeddings, training on Fashion-MNIST, sampling. An HF-hosted blog post, not an HF Learn course; still the canonical annotated diffusion walkthrough. | Free | 09 |
| **Step-by-Step Diffusion: An Elementary Tutorial** | https://arxiv.org/abs/2406.08929 | Nakkiran, Bradley, Zhou & Advani. 35 pages, 11 figures, CC BY-NC-SA. An accessible first course on diffusion *and flow matching* assuming no diffusion background — the theory companion to the annotated implementation above. | Free | 09 |
| **The Annotated S4** | https://srush.github.io/annotated-s4/ | Sasha Rush's annotated JAX implementation of Structured State Spaces. Worth linking as the "what came after attention" branch, and as a second worked example of the format. | Free | 04, 07 |
| **GPT in 60 Lines of NumPy** | https://jaykmody.com/blog/gpt-from-scratch/ | Jay Mody. A full GPT-2 forward pass in 60 lines of NumPy (120 commented), loading OpenAI's released weights and verified against the official repo. The clearest proof that inference is just matmuls. | Free | 04, 07 |
| **Transformers from Scratch** (Brandon Rohrer) | https://brandonrohrer.com/transformers.html | Builds attention from one-hot vectors and dot products upward, with toy vocabularies, assuming no matrix calculus. | Free | 04 |

---

## Graphical-first and in-browser

The 2025–2026 material on running and visualizing real models client-side, plus
the systems reading behind module 07.

| Resource | URL | What it is | Cost | Modules |
|---|---|---|---|---|
| **Transformers.js — WebGPU guide** | https://huggingface.co/docs/transformers.js/en/guides/webgpu | The one-line switch (`device: 'webgpu'`) that puts real models on the GPU in-browser via ONNX Runtime Web. Direct blueprint for in-browser experiments. | Free | 05, 07, 08 |
| **webml-community Spaces** | https://huggingface.co/spaces/webml-community | The live gallery of what browsers can now run client-side: a 1-bit 27B LLM on WebGPU, Gemma/Llama/Qwen variants, in-browser image generation, SOTA audio transcription, TTS, PII masking, video captioning, a 3D "Semantic Galaxy" embedding explorer. The best proof-of-possible for module 07. | Free | 05, 07, 08, 09 |
| **WebLLM** (MLC) | https://webllm.mlc.ai/ | In-browser LLM inference engine on WebGPU with an OpenAI-compatible API; supports Llama, Phi, Gemma. Live demo at chat.webllm.ai. The alternative runtime to compare against Transformers.js. | Free | 07 |
| **Embedding Atlas** (Apple) | https://apple.github.io/embedding-atlas/ | MIT-licensed WebGPU tool that renders and cross-filters millions of embeddings with automatic clustering and live search. Runs in the browser — excellent for a "look at your own embedding space" exercise. | Free | 03, 05, 08 |
| **How to Scale Your Model** (Google DeepMind) | https://jax-ml.github.io/scaling-book/ | Feb 2025, 12 chapters, ten DeepMind authors. Rooflines, TPU/GPU architecture, matmul arithmetic, the transformer math, training and inference parallelism worked through on LLaMA-3, then JAX profiling. The systems-thinking backbone for module 07. | Free | 06, 07 |
| **Inside vLLM: Anatomy of a High-Throughput Inference System** | https://www.aleksagordic.com/blog/vllm | Aug 2025, pinned to a specific commit. Scheduling, paged attention, continuous batching, chunked prefill, prefix caching, FSM-guided decoding, speculative decoding, multi-GPU, then benchmarking latency vs throughput. Exactly the map module 07's Zig engine re-derives. | Free | 07 |
| **llama.cpp** | https://github.com/ggml-org/llama.cpp | 122k stars. Dependency-free C/C++ inference, 1.5–8-bit quantization, Metal/CUDA/HIP/SYCL backends, `llama-cli` and an OpenAI-compatible `llama-server`. The reference implementation to read alongside a hand-rolled engine. | Free | 07 |
| **Google — Machine Learning Crash Course** | https://developers.google.com/machine-learning/crash-course | The refreshed edition, with animated videos, interactive visualizations and exercises, plus newer modules on AutoML and intro-to-LLMs. Uneven depth for this audience, but the interactive widgets are worth studying as UI patterns. | Free | general, 02 |

---

## Link rot notes

Verified July 2026. If a link above surprises you, the reason is probably here.

- **Distill.pub** — on hiatus since 2 Jul 2021; the archive is fully live. Cite it as an archive.
- **Jay Alammar** — `jalammar.github.io` is frozen; new work is at `newsletter.languagemodels.co`. Link both.
- **nanoGPT → nanochat** — nanoGPT's README declares it deprecated (Nov 2025) in favour of **nanochat**. Any "start here" pointer should go to nanochat.
- **`e2eml.school/transformers.html`** → 301 → `brandonrohrer.com/transformers.html`.
- **`stanford-cs336.github.io/spring2025/`** → 301 → `cs336.stanford.edu`; the Spring 2025 site is explicitly labelled archived. Use the Spring 2026 root.
- **`ggerganov/llama.cpp`** → moved to the `ggml-org` org: `ggml-org/llama.cpp`.
- **ARENA** — the old `arena-chapter*.streamlit.app` URLs now redirect to a Streamlit auth wall. The free curriculum lives at `learn.arena.education`.
- **Seeing Theory** carries an "archived for reference" banner (the interactives still work); **setosa.io/ev** has not been updated since Feb 2015.
- **incompleteideas.net** (Sutton & Barto) serves a self-signed TLS certificate — fine in a browser, breaks automated fetches.
- **FT — "Generative AI exists because of the transformer"** (`ig.ft.com/generative-ai`) could not be verified during this pass, so it is deliberately **not** listed above.
