<!-- i18n: source=README.md sha256=8ebc5910f132 -->
# Módulo 05 — La biblioteca transformers: anatomía de un LLM real

En el módulo 04 construiste un transformer **a mano**: la atención, el flujo
residual, un bloque de decodificador, un bucle de muestreo. ~300 líneas para que
un char-GPT diminuto balbuceara Shakespeare. Funcionó, y ahora sabes exactamente
qué hace cada línea.

Este módulo es el **giro**. La disposición de los bloques es la misma, pero dejas
de escribirla y empiezas a *manejarla*. Cargas un modelo instruct real,
preentrenado, de 360 millones de parámetros, **SmolLM2-360M-Instruct**, con tres
líneas de código de Hugging Face, y luego lo desmontas: dónde están sus
parámetros, cómo convierte un vector de 960 dimensiones en la elección del token
siguiente, cómo la temperatura y el top-p (quedarse solo con los tokens más
probables que cubren una parte `p` de la probabilidad) alteran esa elección, en
qué capa "decide" una respuesta (el *logit lens* lee lo que adivina cada capa a
través de la cabeza de salida; la *capa de decisión* es aquella donde la
respuesta final toma el primer puesto y lo conserva), y cómo su espacio de
embeddings ya sabe que July es un mes y que `def` es código. Todo se ve en
imágenes, y cada imagen sale del modelo real ejecutándose en tu Mac.

**🕹 Interactivo:** [Anatomía de un transformer](../../explorables/05-transformer-anatomy.html) —
mira cómo un pulso sube un token por la pila del decodificador, pasa el cursor
sobre cualquier componente para ver las formas reales de sus tensores y lee el
logit lens de SmolLM2 capa por capa.

**🧬 Arquitecturas reales:** [Explorador de arquitecturas de LLM](../../explorables/05b-architecture-explorer.html) —
el mismo bloque en modelos reales, de GPT-2 a 2026, dibujado a partir de sus
configuraciones, con fuentes para cada número.

**✅ Cuestionario:** [10 preguntas](../../quizzes/05.html) — ponte a prueba cuando hayas desmontado SmolLM2.

## Objetivos

Al terminar podrás:

- usar `pipeline()` para generar texto, analizar sentimiento y clasificar en
  zero-shot (sin ejemplos), con tres líneas en cada caso, y explicar lo que
  oculta;
- cargar cualquier modelo de lenguaje causal con `AutoTokenizer` /
  `AutoModelForCausalLM`, recorrer su árbol de módulos y dar cuenta de **dónde
  está cada parámetro**;
- conectar al gigante con el juguete: SmolLM2 conserva la disposición de tu
  bloque del módulo 04, con piezas más nuevas y números más grandes, y SmolLM3-3B
  es la misma receta, todavía más grande;
- leer una distribución del token siguiente y predecir cómo la van a remodelar
  la **temperatura**, el **top-k**, el **top-p** y el **min-p**;
- usar el **logit lens** para ver cómo una respuesta converge capa por capa, y
  encontrar la "capa de decisión";
- diseccionar una **plantilla de chat** hasta los tokens especiales, y ver cómo
  el espacio de embeddings agrupa números, meses, países y código;
- ejecutar todo esto en **MPS**, y saber cuándo MPS *no* es el carril rápido.

## El giro: tres líneas frente a trescientas

Esto es ahora todo lo que hace falta para "generar texto":

```python
from transformers import pipeline
gen = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-360M-Instruct")
print(gen([{"role": "user", "content": "One surprising fact about octopuses?"}],
          max_new_tokens=64)[0]["generated_text"][-1]["content"])
```

Es el mismo cálculo que escribiste en el módulo 04: tokenizar, pasar a
embeddings, ejecutar N bloques de decodificador, proyectar a logits, muestrear,
repetir. Pero el tokenizador, los pesos, la caché KV (las claves y los valores
guardados de los tokens pasados, de modo que cada token nuevo necesita una sola
fila nueva en vez de volver a procesar todo el prompt; el módulo 07 construye
una) y el bucle de muestreo quedan plegados detrás de una sola llamada. El resto
de este módulo vuelve a abrir esa llamada, pero con un modelo *real* dentro.

## Lo que verás

**Adivina primero.** Los parámetros de SmolLM2 están en su tabla de embeddings, sus
capas de atención y sus MLP. Ordena los tres, de mayor a menor, y anota qué porcentaje
tiene el primero.

**Dónde están 361.8M parámetros.** Carga el modelo, recorre sus módulos y suma
los tensores por función. Dos tercios de SmolLM2 son **MLP**; la atención es solo
~22%; la tabla de embeddings (compartida con la cabeza de salida) es ~13%
(`results/anatomy.json`).
En cada capa, el MLP tiene tres matrices de 960 × 2 560, mientras que la mayor de las
cuatro de la atención es de 960 × 960.

La disposición es la misma que la de tu bloque del módulo 04: normalización,
atención, suma, normalización, MLP, suma. Las piezas son más nuevas: RMSNorm en lugar de LayerNorm,
un MLP SwiGLU con compuerta en lugar de GELU, posiciones rotatorias (RoPE) en
lugar de una tabla aprendida, atención de consultas agrupadas (GQA: 15 cabezas de
consulta comparten 5 cabezas de clave/valor, lo que reduce la caché KV), y ningún
sesgo. SmolLM3-3B conserva esa receta y quita RoPE de una de cada cuatro capas.
La tabla "Qué ha cambiado desde GPT-2" del módulo 04 explica cada cambio. La figura pone los tres modelos lado a lado; la columna del
char-GPT diminuto es el checkpoint del módulo 04 guardado en el repositorio,
619 776 parámetros.

![presupuesto de parámetros y comparación de modelos](figures/param_budget.png)

**Un token siguiente con confianza.** Una pasada hacia delante da logits sobre
los 49 152 tokens. Tras `"The capital of France is"`, el modelo pone un **91%**
en `␣Paris` (`results/sampling.json`). Los laboratorios de muestreo y de logit
lens le dan texto en bruto, sin plantilla de chat, como se haría con un modelo
base, para leer la continuación simple del modelo Instruct; la plantilla de chat
viene después.

![distribución del token siguiente](figures/next_token_dist.png)

**La temperatura remodela los mismos logits.** Divide los logits por `T` antes
del softmax: un `T` bajo concentra la distribución hacia la elección voraz
(greedy), un `T` alto la aplana hacia el caos. Nada cambió en el modelo, solo
cómo leemos sus puntuaciones.

![barrido de temperatura](figures/temperature_sweep.png)

**top-k es un recuento; top-p es un presupuesto; min-p es una proporción.** Con
un prompt abierto (`"My favorite color is"`) la distribución es *plana*: una
docena de colores son todos plausibles. `top-k=5` conserva siempre exactamente 5;
`top-p=0.8` conserva los que hagan falta para cubrir el 80% de la masa (aquí 14).
top-p **se adapta** a la confianza del modelo; top-k no. **min-p** (`min_p=0.1`)
conserva todo token que tenga al menos una décima parte de la probabilidad del
primero: `␣blue` tiene aquí un 40%, así que el listón queda en el 4% y pasan 5
tokens. Cuando el modelo está seguro del primer token, el listón sube y no
pasa casi nada; cuando no lo está, pasan más tokens. El muestreador por defecto de llama.cpp lo
usa, y transformers acepta `min_p=`
([Nguyen et al., 2407.01082](https://arxiv.org/abs/2407.01082)).

![top-k frente a top-p](figures/topk_topp.png)

**Adivina primero.** SmolLM2 tiene 32 capas. Lee cada una como si fuera la última, con
`"The Eiffel Tower is located in the city of"`. ¿En qué capa queda `␣Paris` en primer
lugar por primera vez? Anota un número.

**El logit lens: mira cómo aparece una respuesta.** Toma el estado oculto de cada
capa, pásalo por la normalización *final* y la cabeza de salida, y mira qué token
predeciría. Para `"The Eiffel Tower is located in the city of"`, las capas
iniciales e intermedias predicen cosas sin sentido; la respuesta correcta,
`␣Paris`, no salta al puesto n.º 1 hasta la **capa 27 de 32** (71%), y luego se
queda ahí y termina en el 98.5%, la salida del propio modelo
(`results/logit_lens.json`). En esta lectura, el modelo no da ninguna respuesta
útil hasta la capa 27. No saques demasiadas conclusiones de ese sinsentido: el
logit lens lee cada capa en los términos de la última, que las primeras capas no
usan. El tuned lens entrena una pequeña transformación afín por capa y las lee
con más fidelidad ([Belrose et al., 2303.08112](https://arxiv.org/abs/2303.08112)).

Un detalle del código: en transformers 5.x, `hidden_states[-1]` ya ha pasado por
la normalización final, así que `logit_lens.py` aplica la normalización a todas las filas menos
la última. Normalizar dos veces la última fila da un 79% donde el modelo dice
98.5%, y con `"The capital of France is"` cambia la respuesta a `␣located`.

![logit lens](figures/logit_lens.png)

**Una plantilla de chat es exacta.** Un modelo instruct se entrenó con un
envoltorio concreto. `apply_chat_template` lo construye; aquí cada token es un
recuadro y los tokens especiales de estructura (`<|im_start|>`, `<|im_end|>`) van
en naranja. Fíjate en que `system` / `user` / `assistant` son tokens
*corrientes*: solo los delimitadores son especiales.

Las plantillas también añaden texto que nunca escribiste. Envía a SmolLM2 un solo
mensaje de usuario, sin mensaje de sistema, y su plantilla inserta igualmente un
turno de sistema: "You are a helpful AI assistant named SmolLM, trained by
Hugging Face". Por eso `build_chat_prompt` y la aplicación de Gradio envían un
turno de sistema que tú nunca escribiste. Imprime
`apply_chat_template(..., tokenize=False)` antes de fiarte de un prompt.

![disección de la plantilla de chat](figures/chat_template.png)

**El significado es geometría.** La matriz de embeddings de entrada es un mapa
aprendido. Proyecta en 2D con PCA unos cuantos tokens elegidos a mano y las
familias se separan (números, meses, países, palabras clave de código, colores)
*antes de que se ejecute una sola capa*. Una búsqueda de vecinos más cercanos lo
confirma: los tokens más cercanos a `July` son `June`, luego `July` sin su
espacio inicial, y después `August` y `September`. Una misma palabra puede ser
dos tokens.

![PCA de los embeddings](figures/embedding_pca.png)

## Consigue el modelo

SmolLM2-360M-Instruct ocupa ~700 MB y vive en tu **caché de Hugging Face**
(`~/.cache/huggingface`), nunca en este repositorio. Puedes descargarlo por
adelantado con el comando `hf`:

```bash
hf download HuggingFaceTB/SmolLM2-360M-Instruct
```

…o dejar que el código lo traiga la primera vez que lo uses: la llamada a
`AutoModel` de abajo lo descarga y lo guarda en caché la primera vez, y a partir
de ahí lo carga al instante para siempre:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
```

Su hermano mayor es
[SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B): ~3.08 mil
millones de parámetros, un vocabulario de 128 256 tokens, entrenado con
un contexto de 64k y ampliado a 128k con YaRN, y con RoPE quitado de una de cada
cuatro capas ([blog de SmolLM3](https://huggingface.co/blog/smollm3)). Los
scripts de anatomía y de logit lens funcionan con él si cambias el id del modelo.
La plantilla de chat no se traslada: añade al turno de sistema un bloque de
metadatos (fecha de corte del conocimiento, fecha de hoy) y un interruptor de
razonamiento `/think`. (Leemos el `config.json` de SmolLM3 para la tabla
comparativa, pero **no** descargamos sus pesos).

## Recorrido práctico

Todo se ejecuta desde el proyecto uv `python/`. Sincroniza una vez:

```bash
cd modules/05-transformers-library/python
```

```bash
uv sync
```

**Primer contacto**: generación de texto, sentimiento y zero-shot en llamadas de
tres líneas. La primera ejecución descarga dos modelos, uno por tarea, con la
versión fijada en `pipelines.py`: un modelo de sentimiento DistilBERT (~256 MB) y
`facebook/bart-large-mnli` para zero-shot (~1.5 GB):

```bash
uv run python src/pipelines.py
```

**Anatomía**: recorre el árbol de módulos, imprime el presupuesto de parámetros y
(con `--figure`) dibuja el treemap y la comparación tiny-GPT/SmolLM2/SmolLM3:

```bash
uv run python src/anatomy.py --figure
```

**Laboratorio de muestreo**: distribución del token siguiente, barrido de temperatura, top-k frente a top-p y min-p:

```bash
uv run python src/sampling_lab.py --figures
```

**Logit lens**: la tabla de convergencia capa por capa y el mapa de calor (prueba
tu propio `--prompt`):

```bash
uv run python src/logit_lens.py --figure
```

**Plantilla de chat + embeddings**: disecciona la plantilla y luego proyecta los
embeddings:

```bash
uv run python src/chat_template.py --figure
```

```bash
uv run python src/embeddings.py --figure
```

**Regenera todas las figuras de este README** de una vez (~1–2 min en MPS):

```bash
uv run python src/figures.py
```

## El banco de pruebas de Gradio

Chatea con SmolLM2 mientras un panel de barras muestra la distribución del
**primer token de su respuesta** a tu último mensaje, después de aplicar
temperatura, top-k y top-p. Mueve un control deslizante y el panel se redibuja
para el mismo mensaje, así que puedes ver cómo la distribución se concentra, se
aplana o pierde la cola:

```bash
uv run python app.py
```

La construcción de la aplicación y un arranque y cierre sin interfaz se prueban
en `tests/test_app.py`, así que las pruebas nunca dejan un servidor abierto.

## Una nota sobre los dispositivos: MPS no siempre es el carril rápido

Cada script elige **MPS** (la GPU de Apple) automáticamente con `get_device()`.
Pero el ejercicio (c) mide una sorpresa: para este modelo de 360M en
**decodificación voraz, token a token**, la simple **CPU es más rápida que MPS**
en esta máquina (29.4–32.5 frente a 15.7–20.7 tokens/s, pasada del prompt incluida;
`results/tokens_per_sec.json`). La decodificación autorregresiva ejecuta un
producto matricial diminuto por paso, y la sobrecarga de lanzar kernels en cada
paso en MPS (el costo fijo que paga la CPU por entregar cada tarea pequeña a la
GPU) pesa más que su ventaja de velocidad con un lote (batch) de tamaño 1. MPS
gana en trabajos grandes y *paralelos* (prompts largos, lotes grandes,
entrenamiento), no en bucles secuenciales y estrechos. Mide, no supongas.

![tokens por segundo](figures/tokens_per_sec.png)

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las
soluciones de referencia verificadas, en [`solutions/`](solutions/). Ejecuta un
ejercicio desde `python/` con `uv run python ../exercises/<file>.py`. Por
defecto, las pruebas comprueban las soluciones de referencia. Para comprobar las
tuyas:

```bash
CHECK=exercises uv run pytest tests/test_solutions.py -v
```

- **(a) `exercise_a_greedy.py`** — implementa la **decodificación voraz a mano** a
  partir de los logits en bruto (argmax, añadir, repetir, sin `.generate`), luego
  la variante con muestreo, y confirma que la voraz es determinista y que el
  muestreo depende de una semilla.
- **(b) `exercise_b_decision_layer.py`** — usa las herramientas del logit lens
  para encontrar la **capa de decisión** de tres prompts. Verás que difieren:
  `"…city of"` → Paris se decide en la capa 27, `"…symbol for gold is"` → Au solo
  en la última capa de todas, `"Two plus two equals"` → four en la capa 26
  (`results/logit_lens.json`).
- **(c) `exercise_c_tokens_per_sec.py`** — implementa el núcleo del cronometraje y
  mide los **tokens/s en MPS frente a CPU** con tres longitudes de prompt, lo que
  produce la figura de arriba.

## Ejecuta todas las pruebas

```bash
uv run pytest
```

Esto carga el modelo real y ejecuta generaciones reales, así que tarda un par de
minutos la primera vez.

## Punto de control: ahora deberías poder…

- usar `pipeline()` para varias tareas y explicar con precisión lo que te oculta
  respecto a tu código del módulo 04;
- cargar un modelo con `AutoModelForCausalLM`, recorrer `named_parameters()` y
  decir dónde están los parámetros (MLP ≫ atención > embeddings ≫ normalizaciones);
- situar el char-GPT diminuto, SmolLM2-360M y SmolLM3-3B en un mismo continuo: la
  misma disposición, piezas más nuevas, números más grandes;
- tomar logits en bruto y razonar sobre temperatura, top-k, top-p y min-p antes
  de ejecutar nada;
- ejecutar el logit lens e interpretar una capa de decisión;
- leer una plantilla de chat token a token y explicar por qué importa el
  envoltorio;
- razonar sobre MPS o CPU para una carga de trabajo dada en vez de suponer que
  gana la GPU.

## Siguiente

[Laboratorio 05½](../05a-data-evaluation/README.md): el módulo 06 hará el ajuste
fino de este modelo. Antes de cambiarlo, aprende a saber si un cambio lo ha
mejorado: divisiones de datos, métricas, umbrales y fuga de datos, construidos a
mano.

## Enlaces

- Hugging Face **LLM Course**, capítulo 1 — [Transformer models](https://huggingface.co/learn/llm-course/chapter1)
- Hugging Face **LLM Course**, capítulo 2 — [Using Transformers](https://huggingface.co/learn/llm-course/chapter2)
- Hugging Face **LLM Course**, capítulo 3 — [Fine-tuning a model](https://huggingface.co/learn/llm-course/chapter3)
- Hugging Face **LLM Course**, capítulo 4 — [Sharing models and tokenizers](https://huggingface.co/learn/llm-course/chapter4)
- [Documentación de `transformers`](https://huggingface.co/docs/transformers)
- [Model card de SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- [Model card de SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) — la versión "misma receta, más grande"
