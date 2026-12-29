<!-- i18n: source=README.md sha256=ab36556027d7 -->
# Módulo 04 — La atención y el transformer: construye un GPT diminuto

> Una sola operación, la atención, reemplazó a la red recurrente y abrió paso a la
> última década de modelos de lenguaje. No es más que una **búsqueda flexible en un
> diccionario**: cada posición hace una pregunta, cada posición ofrece una clave y
> un valor, y la respuesta son los valores ponderados según lo bien que las claves
> encajan con la pregunta. Apila eso con un MLP, un flujo residual (el vector en
> curso que cada bloque lee y al que suma) y LayerNorm, enmascara el futuro, y
> tienes un GPT.

En este módulo construyes un **transformer de solo decodificador** (decoder-only)
a partir de las primitivas de `nn.Module`: escribes tú mismo `MultiHeadAttention`,
el bloque `MLP` y el cableado residual + LayerNorm, sin `nn.Transformer`. Luego lo
entrenas con **tiny-shakespeare**, a nivel de caracteres, en la GPU de un chip de
Apple (MPS). Lo ves pasar del ruido a la ortografía y de ahí a versos al estilo de
Shakespeare, miras dentro de sus cabezas de atención y exportas sus pesos en un
formato binario documentado que el **módulo 07** cargará para reimplementar en Zig
la inferencia de este mismo modelo.

La **Ruta 2 · Transformers y LLM** pregunta: *¿Qué hay dentro de un modelo de lenguaje, y cómo se mide, se adapta y se ejecuta?*
Este módulo construye uno a mano;
[el módulo 05](../05-transformers-library/README.md) abre un modelo real de 360M
parámetros y encuentra los mismos bloques;
[el laboratorio 05½](../05a-data-evaluation/README.md) construye el sistema de
evaluación que dice si un cambio ayudó;
[el módulo 06](../06-fine-tuning/README.md) adapta un modelo con LoRA; y
[el módulo 07](../07-inference-internals/README.md) ejecuta el modelo de este
módulo sin ningún framework, con la caché KV y la cuantización a la vista.

Por qué caracteres y no el BPE del módulo 03: el vocabulario son solo los 65
símbolos de tiny-shakespeare, lo que mantiene el modelo pequeño y permite que cada
celda de un mapa de atención represente un carácter que puedes leer.

Antes de todo eso, implementas la atención por producto escalar escalado (scaled
dot-product attention) en **numpy puro**, para que el cálculo central se lea bien
antes de que PyTorch lo esconda.

Es una reconstrucción desde cero, que empieza por lo visual, en el espíritu de
[nanoGPT](https://github.com/karpathy/nanoGPT) de Karpathy.

**🕹 Interactivo:** [La atención, una consulta a la vez](../../explorables/04-attention.html) —
un mapa de calor Q·Kᵀ que puedes manejar, con máscara causal, temperatura y las
cabezas de atención reales del GPT diminuto que estás a punto de entrenar.

**✅ Cuestionario:** [10 preguntas](../../quizzes/04.html) — ponte a prueba cuando el GPT diminuto esté entrenado.

## Objetivos

Al terminar podrás:

- deducir e implementar la **atención por producto escalar escalado** y explicar el `√d_head`;
- explicar la **máscara causal** y mostrar qué se rompe sin ella;
- construir a mano la atención **multicabeza**, un bloque MLP y el bloque de
  transformer **residual pre-norm**;
- entrenar un GPT pequeño en MPS hasta un descenso claro de la pérdida y muestras
  legibles;
- leer **mapas de calor de atención** y ver cómo las cabezas se especializan de una capa a otra;
- controlar la generación con la **temperatura** y el muestreo **top-k**;
- exportar los pesos entrenados a un formato exacto byte a byte que otro lenguaje puede cargar.

## Lo que verás

Aquí cada concepto produce una figura.

**La atención por producto escalar escalado, y lo que hace la máscara causal**, en
una secuencia de juguete de 6 tokens: las puntuaciones en bruto `QKᵀ/√d`, las
mismas tras enmascarar el futuro, y el softmax de cada una. La de abajo a la
derecha es la única válida desde el punto de vista causal: la matriz es triangular
inferior y cada fila suma 1.

![Atención por producto escalar escalado y enmascaramiento](figures/step1_sdpa_masking.png)

**Adivina primero.** Antes de su primer paso, el modelo no sabe nada de sus 65
caracteres. ¿De qué pérdida debería partir? Calcula la entropía cruzada de una
predicción uniforme sobre los 65 y anótala.

**La pérdida de entrenamiento**, que baja en tiny-shakespeare (entropía cruzada de
entrenamiento y de validación):

![Curva de pérdida de entrenamiento/validación](figures/loss_curve.png)

Una predicción uniforme cuesta ln 65 ≈ 4.17 nats, y el modelo sin entrenar parte justo
por encima, en 4.22.

**Míralo aprender.** El mismo prompt `"ROMEO:"` muestreado al 0 / 25 / 50 / 100 %
del entrenamiento: caracteres al azar, luego una ortografía plausible, luego palabras,
luego líneas al estilo de Shakespeare con el nombre de quien habla:

![La generación a lo largo del entrenamiento](figures/generation_over_training.png)

**La atención de cada cabeza en el modelo entrenado**: una cuadrícula capa ×
cabeza para un prompt. Cabezas distintas aprenden tareas distintas: unas atienden
al token anterior, otras al inicio de la línea, otras se reparten por el contexto
reciente:

![Cuadrícula de atención por cabeza](figures/attention_heads.png)

**La matriz aprendida de embeddings de posición** (posición en el contexto ×
dimensión del embedding). Las bandas verticales estructuradas significan que el
modelo ha aprendido una noción útil de *dónde* está un token:

![Mapa de calor de los embeddings de posición](figures/positional_embeddings.png)

**Cómo evoluciona la atención de una cabeza durante el entrenamiento** (capa 0,
cabeza 0), en un bucle corto: el patrón difuso del principio se afina y toma estructura:

![Patrón de atención que evoluciona durante el entrenamiento](figures/attention_head_evolution.gif)

## La teoría en un minuto: la atención como búsqueda flexible en un diccionario

Una búsqueda en un `dict` de Python es *estricta*: la clave buscada coincide con
exactamente una clave guardada y obtienes su valor. La atención es la versión
*flexible y diferenciable*. Cada posición `t` emite una **consulta** `qₜ`; cada
posición `j` emite una **clave** `kⱼ` y un **valor** `vⱼ`. La puntuación de
coincidencia es un producto escalar, escalado y convertido en pesos con softmax, y
la salida es la media ponderada de los valores:

```
scores = Q Kᵀ / √d_head           # how well each query matches each key
scores[t, j] = −∞  for j > t        # causal mask: can't read the future
A = softmax(scores)                 # weights, each row sums to 1
out = A V                           # values, averaged by match strength
```

El `√d_head` evita que los productos escalares crezcan con la dimensión y saturen
el softmax. La atención **multicabeza** simplemente ejecuta `h` de estas en
paralelo sobre porciones de tamaño `d_head`, para que cabezas distintas puedan
atender a cosas distintas, y luego concatena y proyecta los resultados.

El **bloque** del transformer envuelve la atención y un MLP aplicado posición a
posición en conexiones *residuales pre-norm* (normalizar, transformar, volver a
sumar), así que los gradientes fluyen sin trabas por el flujo residual y la
profundidad sale barata. **LayerNorm** reescala el vector de cada posición a media
0 y varianza 1, y luego aplica una escala y un desplazamiento aprendidos.
*Pre-norm* la coloca al inicio de cada subcapa, fuera de la conexión directa
(skip), de modo que el propio flujo residual nunca se normaliza. **GELU** es una
ReLU suave: multiplica `x` por la probabilidad de que una normal estándar caiga
por debajo de `x`.

```mermaid
flowchart TB
    x["x  (B, T, d_model)"] --> ln1["LayerNorm"]
    ln1 --> attn["Multi-Head<br/>Causal Attention"]
    attn --> add1((＋))
    x --> add1
    add1 --> ln2["LayerNorm"]
    ln2 --> mlp["MLP<br/>Linear → GELU → Linear"]
    mlp --> add2((＋))
    add1 --> add2
    add2 --> y["out  (B, T, d_model)"]
```

El modelo completo es: embedding de token + embedding de posición → `n_layer` de
estos bloques → LayerNorm final → proyección a los **logits** del vocabulario, las
puntuaciones en bruto, una por carácter, que el softmax convierte en
probabilidades. La proyección de salida está *compartida* (tied) con el embedding
de token: una sola matriz sirve para ambos, así que la puntuación de un carácter es
el producto escalar del vector final con el embedding de ese mismo carácter, y el
modelo se ahorra `vocab × d_model` parámetros. Entrénalo para predecir el carácter
siguiente; muestréalo de forma autorregresiva para generar.

### Qué ha cambiado desde GPT-2

Este bloque es el diseño de GPT-2, de 2019. Es el que conviene construir primero, y
todas sus piezas se siguen usando, pero un modelo de 2026 cambia la mayoría de
ellas. La disposición (normalización, atención, suma, normalización, MLP, suma) se mantiene.

| Aquí (GPT-2) | En la mayoría de los modelos de 2025–2026 | Qué se gana |
|---|---|---|
| tabla de posiciones aprendida | posiciones rotatorias, RoPE ([Su et al., 2104.09864](https://arxiv.org/abs/2104.09864)): rotar cada consulta y cada clave un ángulo fijado por su posición | la puntuación depende de la distancia entre tokens; no hay tabla que se quede pequeña |
| LayerNorm (γ, β) | RMSNorm ([Zhang & Sennrich, 1910.07467](https://arxiv.org/abs/1910.07467)): dividir por la media cuadrática, sin media ni desplazamiento | menos operaciones, misma estabilidad |
| Linear → GELU → Linear | SwiGLU ([Shazeer, 2002.05202](https://arxiv.org/abs/2002.05202)): `down(silu(gate(x)) * up(x))` | mejor pérdida con el mismo cómputo |
| una clave y un valor por cabeza | atención de consultas agrupadas, GQA ([Ainslie et al., 2305.13245](https://arxiv.org/abs/2305.13245)): varias cabezas de consulta comparten una cabeza de clave/valor | una caché KV más pequeña en la inferencia (módulo 07) |
| `q·k` en bruto | QK-norm ([Henry et al., 2010.04245](https://arxiv.org/abs/2010.04245)): normalizar consultas y claves antes del producto escalar | las puntuaciones no pueden dispararse, así que el entrenamiento es más estable |
| sesgos en todas partes | sin sesgos | menos parámetros; la calidad se mantiene |

Dos resultados de 2025 van más lejos. La atención con compuerta (gated attention)
pone una compuerta sigmoide en la salida de cada cabeza; estabiliza el
entrenamiento y elimina los attention sinks (sumideros de atención), cabezas que
vuelcan su peso en el primer token ([Qiu et al., 2505.06708](https://arxiv.org/abs/2505.06708)).
Dynamic Tanh, `tanh(αx)` con un `α` aprendido, puede sustituir por completo las
capas de normalización ([Zhu et al., 2503.10622](https://arxiv.org/abs/2503.10622)).
El módulo 05 abre SmolLM2, que usa todas las filas de la tabla menos QK-norm.

**El optimizador.** `train.py` usa AdamW con un weight decay (decaimiento de pesos)
de 0.1 en todos los tensores, incluidas las ganancias y los sesgos de LayerNorm.
nanoGPT exime a esos tensores 1-D, porque tirar de una ganancia hacia 0 encoge una
señal en lugar de limitar un peso. Aquí dejamos un solo grupo en el optimizador
para que el código sea corto, y no medimos la diferencia; separar los grupos es un
ejercicio extra de diez líneas.
Desde finales de 2024, muchas carreras de velocidad (speed runs) con modelos
pequeños entrenan las matrices de pesos 2-D con Muon, que ortogonaliza cada
actualización ([Liu et al., 2502.16982](https://arxiv.org/abs/2502.16982), cerca
del doble de eficiencia de cómputo que AdamW en sus ejecuciones). Ponerlo aquí en
su lugar es un buen ejercicio extra.

## Práctica

Todo se ejecuta desde el proyecto uv `python/`. La primera vez, la preparación
descarga los wheels de Torch para MPS:

```bash
cd modules/04-attention-transformer/python && uv sync
```

**Paso 1: la atención en numpy.** Todavía sin red neuronal; solo el cálculo central
y la máscara, en una figura:

```bash
uv run python scripts/step1_numpy_attention.py
```

**Paso 2: entrena el GPT diminuto con tiny-shakespeare (MPS).** ~620k parámetros,
3 capas, 4 cabezas, `d_model=128`, contexto de 128. Los checkpoints y un registro
del entrenamiento quedan en `../models/` (ignorado por git):

```bash
uv run python scripts/train.py
```

Lo esperado en un **Apple M5**: unos **4 minutos** para 5000 iteraciones (239 s en
nuestra ejecución). Deberías ver la pérdida de entrenamiento bajar de 4.22 a 1.54 y
la de validación hasta 1.73 (`results/train_summary.json`), con una muestra final
de este estilo:

```
ROMEO:
With her the hunts destrend this and
From not, and shall of you have will for you?

BANVOLIO:
O he mean.
```

No es inglés, pero hay nombres de personajes, puntuación, saltos de línea y
cadencia shakespeariana, todo aprendido a partir de caracteres en bruto.

**Paso 3: las figuras** (curva de pérdida, cuadrícula de atención, generación a lo
largo del entrenamiento, embeddings de posición y el gif de atención), a partir del
checkpoint entrenado:

```bash
uv run python scripts/figures.py
```

**Paso 4: exporta los pesos** para el proyecto final en Zig del módulo 07. Escribe
`artifacts/tiny_gpt_weights.bin` (f32 en bruto, little-endian, con orden fijo de
tensores), `tiny_gpt_config.json` (dimensiones + manifiesto por tensor) y `tokenizer_chars.json`,
todos documentados en [`artifacts/EXPORT_FORMAT.md`](artifacts/EXPORT_FORMAT.md):

```bash
uv run python scripts/export_weights.py
```

## Ejercicios

Esqueletos en [`exercises/`](exercises/) con marcadores `# TODO(you):`; respuestas
verificadas en [`solutions/`](solutions/). Ejecútalos desde `python/`, por ejemplo
`uv run python ../exercises/ex_a_single_head_attention.py`.

- **(a) Atención de una sola cabeza en numpy**: implementa la pasada hacia delante
  de una cabeza causal a partir de `X` y las proyecciones `W_q/W_k/W_v`. El
  ejercicio compara tu resultado con una referencia; confirma que las filas suman 1
  y nunca atienden al futuro.
- **(b) Quita la máscara causal**: implementa `make_noncausal`, y luego una *sonda
  de fuga del futuro*, determinista, lo demuestra: cambiar un token en `t+1` mueve
  la predicción del modelo causal en `t` exactamente `0`, pero sí mueve la del
  modelo no causal. La etiqueta, es decir, el token siguiente que el modelo debe
  predecir, queda a la vista a través de la atención. Después el script de medición
  entrena un modelo causal pequeño y uno no causal pequeño durante 1 500 pasos cada
  uno y evalúa ambos en validación (`results/ex_b_causal_mask.json`, unos 75 s en
  un M5):

  | Modelo | Pérdida de validación |
  |---|---:|
  | causal | 1.910 |
  | no causal, futuro visible | 2.329 |
  | no causal, con la máscara puesta de nuevo, como al generar | 2.875 |

  Aprovechar la fuga requiere un circuito de copia, que este modelo pequeño no ha
  formado en 1 500 pasos, así que ver el futuro no baja su pérdida. El daño aparece
  al generar, donde el futuro no existe: vuelve a poner la máscara y el modelo no
  causal es casi un nat entero peor. El entrenamiento y la generación deben ver la
  misma máscara.
- **(c) Muestreo top-k y temperatura**: implementa la temperatura y el filtrado
  top-k de los logits, y genera una figura que compara las muestras del modelo
  entrenado con cuatro configuraciones (mira `figures/ex_c_sampling_comparison.png`).
  Observa cómo el texto se vuelve prudente y repetitivo con una temperatura baja, y
  se descontrola con una alta.

## Punto de control: ahora deberías poder…

- escribir desde cero la atención por producto escalar escalado y decir por qué se escala;
- explicar la máscara causal y *demostrar* qué se rompe sin ella;
- montar un GPT con atención multicabeza, un MLP y un bloque residual pre-norm,
  usando solo las primitivas de `nn.Module`;
- entrenar ese GPT en MPS y leer su curva de pérdida, sus muestras y sus cabezas de atención;
- orientar la generación con la temperatura y top-k;
- serializar un transformer entrenado en un formato exacto byte a byte, independiente del lenguaje.

## Siguiente

[Módulo 05](../05-transformers-library/README.md): conoces cada línea de un GPT de
620k parámetros. El módulo 05 carga un modelo preentrenado de 360M parámetros con
la biblioteca de Hugging Face y encuentra dentro la misma disposición de bloques,
con piezas más nuevas.

## Lecturas adicionales

- Curso de LLM de Hugging Face, capítulo 1: [How do Transformers work?](https://huggingface.co/learn/llm-course/chapter1)
- Andrej Karpathy: [nanoGPT](https://github.com/karpathy/nanoGPT) (este módulo es un primo más pequeño, que empieza por lo visual)
- Andrej Karpathy: [nanochat](https://github.com/karpathy/nanochat) (octubre de 2025): todo el proceso en un solo repositorio pequeño, desde el tokenizador y el preentrenamiento hasta el fine-tuning para chat, la evaluación y una interfaz web

> **Más adelante:** el módulo 07 reimplementa la *inferencia* de este mismo modelo en **Zig**,
> leyendo directamente de `artifacts/` los pesos que exportaste aquí, sin Python en
> tiempo de ejecución. La disposición de bytes de la que depende está fijada en `artifacts/EXPORT_FORMAT.md`.
