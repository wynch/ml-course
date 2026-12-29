<!-- i18n: source=README.md sha256=1a37a5dfb51c -->
# Módulo 06 — Fine-tuning: haz tuyo el modelo

*En el módulo 05 desmontaste un transformer preentrenado y lo viste generar. Aquí
cambias su comportamiento.* Harás el **fine-tuning supervisado (SFT)** de un
pequeño modelo instruct (un modelo base que ya pasó por un fine-tuning, o ajuste
fino, para seguir instrucciones en un chat) con un adaptador **LoRA**, entrenando menos del **3% de los pesos**;
verás bajar una curva de pérdida real en la GPU de tu Mac, y obtendrás pruebas
de **antes/después** de que la voz del modelo cambió de verdad. Luego, dos vías
más: **MLX**, el entorno nativo de Apple, que entrena el mismo modelo ~7× más
rápido, y una vía en la **nube**, para alquilar una GPU cuando tu Mac no alcance.

Este módulo adapta el [smol-course](https://huggingface.co/learn/smol-course) de
Hugging Face y el [capítulo 11 del curso de LLM](https://huggingface.co/learn/llm-course/chapter11).

**🕹 Interactivo:** [Rango bajo: lo que LoRA entrena de verdad](../../explorables/06-lora-rank.html) —
mueve el control del rango y mira cómo el ΔW real entrenado en este módulo se
reconstruye con 7 direcciones singulares, mientras que el peso congelado al que
se suma necesita 15.

**✅ Cuestionario:** [10 preguntas](../../quizzes/06.html) — ponte a prueba cuando el adaptador esté entrenado.

## Objetivos

Al terminar podrás:

- Explicar el **objetivo del SFT** (entropía cruzada del siguiente token sobre
  pares instrucción/respuesta seleccionados) y en qué se diferencia del
  preentrenamiento.
- Explicar **por qué funciona LoRA** (el *bajo rango intrínseco* de la
  actualización) y dónde deja de funcionar; leer en un gráfico el presupuesto de
  parámetros "entrenas el X%".
- Ejecutar un **SFT real con LoRA** de SmolLM2-360M-Instruct con el `SFTTrainer`
  de TRL + `peft` en tu Mac, seguirlo con **trackio** en modo local y dibujar la
  pérdida.
- Producir generaciones de **antes/después** y juzgar con honestidad *qué cambió y
  qué no*: los límites del SFT a pequeña escala.
- Ajustar el mismo modelo **de forma nativa en Mac con MLX** y razonar sobre la
  diferencia de velocidad.
- Escribir (sin ejecutarlo) un **Job en la nube** que lleve la receta a mayor
  escala, y evitar la trampa del límite de 30 minutos.
- Saber hacia dónde seguir: **DPO** (alineación con preferencias) y **GRPO**
  (razonamiento / RL).

## Lo que verás

**Entrenas una pequeña porción del modelo.** Un fine-tuning completo actualiza
todos y cada uno de los 362M parámetros; LoRA con rango 16 entrena **8.7M: el
2.3%**. Los recuentos del adaptador son reales (envolvemos el modelo de verdad y
contamos):

![recuento de parámetros: completo y LoRA](./figures/param_count_bars.png)

**Dónde se coloca el adaptador.** LoRA congela cada proyección `W₀` de la atención
y del MLP, y aprende a su lado un pequeño desvío de rango bajo, `B(A·x)`. `A`
empieza con valores aleatorios y `B` empieza en **cero**, así que en el paso 0 el
adaptador no hace nada y el modelo *es* el modelo base:

![LoRA en el bloque de atención](./figures/lora_in_attention.png)

**La pérdida baja de verdad.** 200 pasos de SFT con LoRA sobre ~512 ejemplos de
conversaciones cotidianas, en el backend MPS del M5: inicio **1.25 → final 0.60**:

![curva de pérdida del SFT](./figures/loss_curve.png)

Esta es la pérdida de *entrenamiento* en unas tres pasadas (200 pasos × 8 ejemplos
= 1 600 extracciones de entre 512) por los mismos ejemplos, así que por sí sola no
puede distinguir aprender de memorizar.

**Adivina primero.** Evalúa 119 conversaciones con las que no entrena ninguna
ejecución, contando solo las respuestas del asistente. ¿Baja ahí la pérdida más o
menos lo mismo, la mitad o casi nada? Elige una respuesta.

`eval_heldout.py` evalúa las 119 conversaciones de prueba, con las que no entrena
ninguna ejecución: ahí la pérdida baja de **1.29 (base) a 0.67**, así que la mejora es
real, no memorizada. Pero fíjate en qué tokens la aportan. Solo en las respuestas del
asistente, la pérdida apenas pasa de **0.83 a 0.79**; la mayor parte de la bajada está
en los demás tokens: el prompt de sistema fijo, los marcadores de chat y los turnos de
los usuarios (mira [El objetivo del SFT](#el-objetivo-del-sft)). Los números están en
[`python/results/heldout.json`](./python/results/heldout.json).

Para resultados como este se hizo la ficha de evaluación del
[laboratorio 05½](../05a-data-evaluation/README.md#the-evaluation-card). Puedes
rellenar la mayor parte: la tarea, la división (119 conversaciones de prueba con
las que no entrena ninguna ejecución), el adaptador y la métrica con su subgrupo,
las respuestas. La línea de la fuga de datos queda vacía, porque este
README no registra ninguna comprobación de fuga, y la de la semilla, a medias:
`sft_train.py` baraja los datos con la semilla 0 y no indica ninguna para el
entrenamiento. Rellénalas antes de fiarte del número.

**El entregable estrella: antes y después.** La misma decodificación voraz (greedy),
los mismos prompts, modelo base frente a base+adaptador. El modelo ajustado empieza
sus respuestas con el registro más cálido de los datos de entrenamiento; la
longitud, el formato de las listas y los hechos apenas se mueven, y los dos modelos
siguen inventándose cosas (texto completo y comentarios en
[`sample_generations.md`](./sample_generations.md)):

![generaciones de antes/después](./figures/before_after_panel.png)

## Teoría: el SFT y por qué funciona LoRA

### El objetivo del SFT

El preentrenamiento enseña a un modelo a continuar texto *arbitrario*. El
**fine-tuning supervisado** lo acota a un *comportamiento*: dados unos pares
`(instruction, response)` seleccionados, minimizar la entropía cruzada del
siguiente token. Eso es todo: la misma pérdida que en el preentrenamiento, sobre
conversaciones elegidas a mano.

Muchas recetas además *enmascaran* el prompt, de modo que la pérdida solo cuenta
los tokens del asistente y el modelo aprende a *producir* respuestas, no a
predecir las preguntas:

```
   dataset:  [user turn]  →  [assistant turn]
   loss:      (masked)         cross-entropy on these tokens
```

**Este laboratorio no lo hace.** El `SFTTrainer` de TRL calcula la pérdida sobre
todos los tokens de un conjunto de datos `messages`, salvo que pongas
`assistant_only_loss=True` (que necesita una plantilla de chat que marque los
turnos del asistente). Así que nuestro modelo también aprende a predecir los turnos
de los usuarios y el prompt de sistema que la plantilla de SmolLM2 añade a cada
conversación. Los números con datos reservados muestran lo que cuesta: la pérdida
sobre todos los tokens baja de 1.29 a 0.67; sobre las respuestas, solo de 0.83 a
0.79. La vía MLX hace lo mismo (`mask_prompt: false`).

Como el modelo base *ya* está entrenado para seguir instrucciones, unos cientos de
ejemplos mueven sobre todo **el registro, la longitud y el formato**, no el
conocimiento en bruto. Tenlo presente cuando leas el antes/después.

### Por qué funciona LoRA: bajo rango intrínseco

El fine-tuning convierte una matriz de pesos `W₀` en `W₀ + ΔW`. El *rango
intrínseco* de una matriz es el número de direcciones independientes que usa de
verdad: cuenta sus valores singulares grandes. La apuesta de LoRA: para cambios
pequeños de comportamiento, **`ΔW` tiene un rango intrínseco bajo**, la
actualización útil vive en un subespacio pequeño. Así que, en vez de guardar una
actualización completa de `d_out×d_in`, LoRA la factoriza en dos matrices estrechas
`ΔW = (α/r)·B·A` con `A ∈ ℝ^{r×d_in}`, `B ∈ ℝ^{d_out×r}` y
`r ≪ d_in, d_out` (aquí r = 4/16/32; d_in y d_out van de 320 a 2 560 en
SmolLM2-360M). `α` (`lora_alpha`) es una constante que fija con cuánta fuerza se
suma la salida del adaptador: la actualización se multiplica por `α/r`. Solo
entrenas `A` y `B`; `W₀` queda congelada. Menos parámetros, menos memoria, y el
adaptador ocupa unos pocos MB que puedes poner y quitar.

La apuesta tiene límites. *LoRA Learns Less and Forgets Less*
([arXiv 2405.09673](https://arxiv.org/abs/2405.09673)) observa que el fine-tuning
completo con código y matemáticas aprende actualizaciones de un rango 10–100× mayor
que los ajustes habituales de LoRA, y que ahí LoRA se queda atrás; a cambio, olvida
menos de lo que sabía el modelo base. Un rango bajo basta para el estilo y el
formato, no para habilidades nuevas. El factor `α/r` también tiene un defecto
conocido: encoge la actualización cuando `r` crece, así que un rango mayor aprende
más despacio. rsLoRA ([arXiv 2312.03732](https://arxiv.org/abs/2312.03732))
multiplica en su lugar por `α/√r` (`use_rslora=True` en `peft`), y DoRA
([arXiv 2402.09353](https://arxiv.org/abs/2402.09353)) entrena por separado la
longitud y la dirección de un peso. El ejercicio (a) se topa con este defecto de
escala.

### El recorrido de los datos de entrenamiento

```mermaid
flowchart LR
    A[smoltalk<br/>everyday-conversations] --> B[apply chat template]
    B --> C[SFTTrainer batches]
    C --> D[Frozen SmolLM2-360M<br/>+ LoRA adapters A,B]
    D --> E[next-token loss<br/>on all tokens]
    E -->|backprop| F[update ONLY A,B<br/>~2.3% of params]
    F --> C
    D --> G[report_to=trackio<br/>+ save loss_history.json]
    G --> H[loss_curve.png]
```

El código de [`python/sft_train.py`](./python/sft_train.py) sigue este diagrama paso
a paso.

## Práctica (PyTorch + MPS, la vía principal)

Preparación, una sola vez:

```bash
cd modules/06-fine-tuning/python
uv sync                       # ~2 min: transformers, trl, peft, torch, trackio
```

**Figuras de conceptos** (sin entrenamiento: envuelve el modelo y cuenta los
parámetros, ~30 s):

```bash
uv run python figures_concept.py
```

**Ejecuta el laboratorio de SFT**: SFT con LoRA de SmolLM2-360M sobre ~512 ejemplos,
200 pasos. *Duración honesta en un M5: ~12 minutos.* Entrena el adaptador, guarda el
historial de la pérdida y escribe `figures/loss_curve.png`:

```bash
uv run python sft_train.py --steps 200
```

Los ajustes del trainer en `sft_train.py`, en una línea cada uno:

| Ajuste | Significado |
|---|---|
| `per_device_train_batch_size=2`, `gradient_accumulation_steps=4` | suma los gradientes de 4 lotes (batch) de 2 antes de cada actualización: un lote efectivo de 8 con el costo en memoria de 2 |
| `lr_scheduler_type="cosine"`, `warmup_steps=10` | la tasa de aprendizaje sube desde 0 durante 10 pasos y luego baja por medio coseno hasta 0 en el último paso |
| `packing=False` | una conversación por fila, completada con padding (relleno); `True` uniría las cortas en filas de longitud completa para desperdiciar menos cómputo |
| `bf16=False`, `fp16=False` | entrena en fp32: la media precisión en el backend de GPU de Apple todavía no es fiable, y 360M cabe en memoria |

> ¿Demasiado lento? `export MLCOURSE_MODEL=HuggingFaceTB/SmolLM2-135M-Instruct` antes
> de ejecutar para bajar al modelo de 135M, o pasa `--steps 100`.

**Míralo en trackio**, la herramienta de Hugging Face para registrar experimentos
(un archivo SQLite local más un panel web). El entrenamiento se registró en una base de datos **local**
de trackio (sin Space, sin subir nada). Abre el panel en tu navegador:

```bash
uv run trackio show           # then visit the printed http://localhost:7860 URL
```

La ejecución está en el proyecto por defecto, **`huggingface`**. *También* guardamos
el historial de la pérdida sin procesar en `outputs/sft-lab/loss_history.json` y
dibujamos nuestro propio PNG: nunca dependas de una captura de pantalla de un panel
para un entregable.

**Pruebas de antes/después**: genera respuestas para el conjunto fijo de prompts con
el modelo base y con el adaptador, y escribe `sample_generations.md` y la figura
comparativa. *~2 min:*

```bash
uv run python generate_compare.py
```

**Pérdida con datos reservados**: evalúa las 119 conversaciones de prueba con el
modelo base y con cada adaptador guardado (necesita los adaptadores del laboratorio y
del ejercicio (a)), *~2 min*:

```bash
uv run python eval_heldout.py
```

Los adaptadores y los registros van a `python/outputs/` (ignorado por git). Lo que sí
está guardado en el repositorio: las figuras, `sample_generations.md` y
`python/results/` (las pérdidas con datos reservados, una copia del historial de
pérdida de cada ejecución y el resumen de velocidad del laboratorio).

## La vía MLX: nativa en Mac, ~7× más rápida

El framework de arrays de Apple supera a PyTorch sobre MPS (Metal Performance
Shaders, el backend de PyTorch para la GPU de Apple) en este hardware. Mismo modelo,
mismos datos, medido aquí: **~479 tok/s (PyTorch/MPS) frente a ~3 500 tok/s (MLX)**.
Recorrido completo y salvedades honestas en [`mlx/README.md`](./mlx/README.md):

```bash
cd ../mlx
uv sync
uv run python convert_dataset.py --n 512
uv run python -m mlx_lm lora \
    --model mlx-community/SmolLM2-360M-Instruct \
    --train --data data --iters 100 --batch-size 4 \
    --num-layers 16 --learning-rate 2e-4 --adapter-path adapters
```

## La vía en la nube: alquila una GPU (opcional, cuesta dinero)

Cuando quieras ajustar algo más grande (SmolLM3-3B) con más datos de los que MPS puede
digerir, ejecuta la **misma receta** en una GPU alquilada con Hugging Face Jobs.
[`cloud/sft_job.py`](./cloud/sft_job.py) es un script de uv autónomo (PEP 723);
[`cloud/README.md`](./cloud/README.md) tiene la guía completa. El único comando:

```bash
hf jobs uv run --name sft-smollm --flavor a10g-small --timeout 2h \
    --secrets HF_TOKEN ../cloud/sft_job.py
```

- **~$1/h** en `a10g-small` (24 GB, bf16). Una T4 (`t4-small`, ~$0.40/h) no tiene bf16
  y solo tiene 16 GB: úsala para la prueba rápida con el modelo de 360M.
- No hemos ejecutado este job. Antes de la ejecución completa, cronometra una de 10
  pasos en el tipo de máquina que elijas, multiplica los segundos por paso por
  `MAX_STEPS` y pon `--timeout` al doble de eso; el costo es ese tiempo por la tarifa.
- Gestiónalo con `hf jobs ls` / `wait` / `logs` / `cancel`.
- ⚠️ **La trampa de los 30 minutos:** si omites `--timeout`, Jobs mata tu ejecución a
  los 30 min.
- Curvas de pérdida en vivo con **trackio en un Space gratuito** (`trackio_space_id`).
- Requiere **créditos prepagados** y es totalmente **opcional**: este curso nunca lo
  lanza. Documentación: <https://huggingface.co/docs/trl/main/en/jobs_training>.

## Ejercicios

En [`exercises/`](./python/exercises), con marcadores `# TODO(you):`; respuestas
verificadas en [`solutions/`](./python/solutions).

- **(a) ¿Importa el rango?** Ajusta con r=4 y con r=32, superpón las curvas de pérdida y
  compara el número de parámetros entrenables. *Verificado de extremo a extremo
  (~8 min); genera `figures/ex_a_rank_comparison.png`.* Resultado: la misma pérdida
  final de entrenamiento (0.6549 frente a 0.6553) y la misma pérdida con datos
  reservados (0.6661 frente a 0.6662) con 8 veces los parámetros. Dos salvedades. Las dos
  ejecuciones mantienen α = 32, así que r = 32 da pasos efectivos 8× más pequeños
  (α/r = 1 frente a 8). Y la pérdida de entrenamiento con datos vistos unas dos veces
  (120 pasos × 8 = 960 extracciones de entre 512) es una prueba débil. Prueba
  `use_rslora=True` o α = 2r para que la comparación sea justa.
- **(b) ¿Dónde va el adaptador?** Solo `q_proj`+`v_proj` frente a todas las capas
  lineales. Compara la pérdida y el número de parámetros. *Tarda ~8 min.*
- **(c) Enséñale tu voz al modelo.** Escribe 20 pares de instrucciones propios, haz el
  fine-tuning y mira cómo el modelo adopta tu estilo con prompts reservados. *Tarda
  ~4 min.* La solución usa un personaje pirata para que la transferencia sea
  inconfundible.

```bash
cd ../python
uv run python solutions/ex_a_rank.py      # ~8 min
uv run python solutions/ex_c_your_style.py # ~4 min, prints held-out generations
```

## Qué viene después: más allá del SFT

El SFT enseña al modelo a *imitar* buenas respuestas. Dos familias van más lejos:

- **DPO / alineación con preferencias** ([smol-course](https://huggingface.co/learn/smol-course), módulo 3;
  construido desde cero más adelante, en el [módulo 17](../17-learning-from-preferences/README.md)).
  En lugar de una sola respuesta objetivo, le muestras al modelo *pares*, una respuesta
  preferida y otra rechazada, y **Direct Preference Optimization** desplaza masa de
  probabilidad hacia la preferida *sin* un modelo de recompensa aparte. Así pasas de
  "respuestas con el formato correcto" a "respuestas que la gente prefiere de verdad".
- **GRPO / razonar con RL** ([curso de LLM, capítulo 12: Open R1](https://huggingface.co/learn/llm-course/chapter12)).
  **Group Relative Policy Optimization** es la receta de aprendizaje por refuerzo que hay
  detrás de modelos de razonamiento como DeepSeek-R1: muestrear varias respuestas por
  prompt, puntuarlas con una recompensa verificable (¿salió bien la cuenta?) y empujar la
  política hacia las muestras con mejor puntuación. Así aprenden los modelos a *razonar*,
  no solo a imitar. DeepSeek-R1 ([arXiv 2501.12948](https://arxiv.org/abs/2501.12948))
  la hizo famosa; Dr. GRPO ([arXiv 2503.20783](https://arxiv.org/abs/2503.20783))
  elimina un sesgo de GRPO hacia las respuestas incorrectas largas. Aquí no hay
  implementación: más adelante, el [módulo 24](../24-reinforcement-learning/README.md)
  construye los gradientes de política desde cero.

## Punto de control: ahora deberías poder…

- [ ] Enunciar el objetivo del SFT y por qué mueve el comportamiento, no el
      conocimiento.
- [ ] Explicar la factorización de rango bajo de LoRA y por qué `B` empieza en cero.
- [ ] Leer un presupuesto de "entrenas el X%" en el gráfico de parámetros.
- [ ] Ejecutar un SFT con LoRA usando `SFTTrainer` + `peft`, seguirlo en trackio en local y
      dibujar la pérdida a partir del historial guardado.
- [ ] Producir e *interpretar con honestidad* generaciones de antes/después.
- [ ] Hacer fine-tuning de forma nativa en Mac con MLX y explicar la diferencia de
      velocidad con PyTorch/MPS.
- [ ] Escribir un Job en la nube, calcular su costo y evitar la trampa del límite de
      tiempo.
- [ ] Decir qué añaden DPO y GRPO al SFT.

## Siguiente

[Módulo 07](../07-inference-internals/README.md): has construido un modelo, abierto uno,
medido uno y adaptado uno. Lo que falta es ejecutar uno: el módulo 07 carga el char-GPT
del módulo 04 en Zig, sin framework, y hace visibles la caché KV y la cuantización.

## Enlaces

- **smol-course** de Hugging Face — <https://huggingface.co/learn/smol-course>
- **Curso de LLM, cap. 11** (fine-tuning) — <https://huggingface.co/learn/llm-course/chapter11>
- **Curso de LLM, cap. 12** (Open R1 / GRPO) — <https://huggingface.co/learn/llm-course/chapter12>
- Documentación de **TRL** — <https://huggingface.co/docs/trl>
- Documentación de **PEFT** — <https://huggingface.co/docs/peft>
- Documentación de **trackio** — <https://huggingface.co/docs/trackio>
- TRL en Jobs — <https://huggingface.co/docs/trl/main/en/jobs_training>
