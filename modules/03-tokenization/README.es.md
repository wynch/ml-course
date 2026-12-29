<!-- i18n: source=README.md sha256=215f7c798ef1 -->
# Módulo 03 — Tokenización: de bytes a tokens

La red del módulo 02 leía píxeles, que ya son números. El texto no.
Antes de que un modelo de lenguaje vea un solo número, algo tiene que cortar el
texto en trozos. Ese algo es el **tokenizador**, y sus decisiones se propagan a
todo: la longitud de contexto, el costo, qué idiomas salen baratos, incluso qué
aritmética puede hacer un modelo. En este módulo construyes un tokenizador
**BPE** (Byte-Pair Encoding) a nivel de bytes *desde cero* (dos veces, una en
Python y otra en Zig) y luego pasas al estilo de Hugging Face y comparas tu
juguete con el tokenizador de producción de SmolLM3, de 128k tokens.

**🕹 Interactivo:** [BPE, una fusión a la vez](../../explorables/03-bpe-stepper.html) —
recorre paso a paso las 60 primeras fusiones reales que tu entrenador aprende
con tiny-shakespeare y luego aplícalas al texto que escribas.

**✅ Cuestionario:** [10 preguntas](../../quizzes/03.html) — ponte a prueba cuando tu tokenizador haga la ida y vuelta.

## Objetivos

Al terminar podrás:

- explicar por qué los LLM modernos tokenizan a nivel de **subpalabras**, entre
  los bytes en bruto y las palabras enteras;
- implementar BPE a nivel de bytes de principio a fin: `train` → `encode` →
  `decode`, con la ida y vuelta garantizada;
- leer el *mismo* algoritmo en Python y en Zig y entender por qué la versión
  compilada es ~20× más rápida y da la misma salida;
- entrenar un BPE de verdad con la biblioteca `tokenizers` y cargar el
  tokenizador de SmolLM3 (solo los archivos, sin los pesos del modelo);
- **ver** la tokenización: curvas de compresión, distribuciones de longitud de
  los tokens, tokens coloreados y lo injustos que son los tokenizadores entre
  idiomas, medido como "fertilidad" (tokens gastados por palabra).

## ¿Por qué subpalabras? (la teoría)

Los tokenizadores se sitúan en un espectro. En un extremo, los
**bytes/caracteres**: un vocabulario diminuto (256 bytes) que puede escribirlo
todo, pero las secuencias son largas y el modelo tiene que volver a aprender a
deletrear desde cero. En el otro extremo, las **palabras enteras**: secuencias
cortas, pero un vocabulario gigante que aun así no cubre cada nombre, cada
errata o cada idioma, así que te ahogas en tokens "desconocidos". Las
**subpalabras** son el punto justo: las palabras comunes se vuelven un solo
token, las raras se parten en unos pocos trozos y, como trabajamos a nivel de
**bytes**, *nunca* hay un token desconocido.

```mermaid
flowchart LR
    B["bytes / chars<br/>vocab≈256"] --> S["subwords (BPE)<br/>vocab 30k–130k"] --> W["whole words<br/>vocab 500k+"]
    B -. "sequences too long,<br/>no word structure" .-> S
    W -. "huge vocab,<br/>&lt;unk&gt; for rare words" .-> S
    S --> G["the sweet spot:<br/>common words = 1 token,<br/>rare words = a few pieces,<br/>never &lt;unk&gt;"]
```

BPE lo consigue con una idea absurdamente simple: **fusionar una y otra vez el
par adyacente más frecuente** de tokens. Empiezas por los bytes; el par
`('t','h')` está por todas partes en inglés, así que lo fusionas en un token
nuevo `th`; ahora `('th','e')` es común, lo fusionas en `the`; y así
sucesivamente. La lista ordenada de fusiones *es* el modelo.

Cada token acaba siendo un id entero, y ese id es todo lo que ve un modelo de
lenguaje: lo busca en una **tabla de embeddings** (el módulo 04 construye una),
y su salida es un softmax sobre el vocabulario entero, la misma jugada que la
capa de salida del módulo 02, un softmax sobre sus diez clases.

Los tokenizadores de producción añaden un paso antes de BPE: la
**pretokenización**. Primero una regex divide el texto en palabras, números y
puntuación, conservando el espacio inicial de cada palabra, y las fusiones
nunca cruzan esos trozos. Por eso GPT-2 y SmolLM3 aprenden `" the"` pero nunca
`"e "`. Nuestro entrenador se salta este paso, así que sus fusiones cruzan los
límites entre palabras; verás el efecto más abajo.

Las subpalabras son lo habitual hoy, no la última palabra. SuperBPE deja que
las fusiones crucen espacios a propósito, en una segunda etapa del
entrenamiento; con un vocabulario de 200k usa hasta un 33% menos de tokens para
el mismo texto ([arXiv 2503.13423](https://arxiv.org/abs/2503.13423)). El Byte
Latent Transformer prescinde del vocabulario fijo y agrupa los bytes en parches
según lo difícil que sea predecir el byte siguiente
([arXiv 2412.09871](https://arxiv.org/abs/2412.09871)). H-Net aprende su propia
segmentación a partir de los bytes en bruto, de extremo a extremo
([arXiv 2507.07955](https://arxiv.org/abs/2507.07955)).

## Lo que verás

**Rendimientos decrecientes.** Cada fusión encoge el corpus, pero la ganancia se
va reduciendo: las 100 primeras fusiones dan mucha más compresión que las
400 siguientes.

![curva de compresión](figures/compression_curve.png)

**Los tokens se alargan a medida que fusionas.** Con 100 fusiones, la mayoría
de los tokens aún tienen 1–2 bytes; hacia las 500 fusiones aparece una cola de
tokens de 4–7 bytes. Como nuestro entrenador nunca divide antes el texto en
palabras, muchos abarcan espacios y puntuación: `'to the '`, `',\nAnd '`,
incluso `'LOUCESTER:\n'`.

![histograma de longitudes de tokens](figures/token_length_hist.png)

**Adivina primero.** El vocabulario de SmolLM3 tiene unos 128 000 tokens. ¿Cómo parte
los números `4096` y `2026`: un token para cada uno, uno por cifra o de otra forma?
Anota tus cortes.

**El mismo texto, tres tokenizadores.** Cada recuadro de color es un token.
Fíjate en cómo el vocabulario de 128k de SmolLM3 se traga palabras enteras
mientras nuestro juguete de 500 fusiones mordisquea byte a byte, y en cómo
todos los tokenizadores sufren más con los acentos del francés y con el código.

![tokenización coloreada](figures/colored_tokens.png)

Mira la fila "numbers" (los números). SmolLM3 parte `4096` en `409` + `6` y
`2026` en `202` + `6`: agrupa las cifras de tres en tres desde la izquierda,
así que la misma posición de cifra cae en tokens distintos según el número. Así
es como un tokenizador moldea la aritmética. Escribir los números con comas
fuerza grupos de tres desde la derecha; Singh y Strouse vieron que esto mejoraba
en gran medida la aritmética de GPT-3.5 y GPT-4
([arXiv 2402.14903](https://arxiv.org/abs/2402.14903)).

**Los tokenizadores son injustos entre idiomas.** "Fertilidad" = tokens
gastados por palabra. El inglés sale barato; el francés y el código cuestan
más. SmolLM3 (entrenado con muchos más datos) es uniformemente más eficiente
que nuestro juguete, pero la *brecha entre idiomas* persiste. Los tokens por
palabra son una medida burda, porque los idiomas usan distinto número de
palabras para el mismo contenido. Petrov et al. comparan el total de tokens del
mismo texto traducido y encuentran brechas de hasta 15× entre idiomas
([arXiv 2305.15425](https://arxiv.org/abs/2305.15425)). La brecha se puede
reducir en el entrenamiento: el BPE atento a la paridad (parity-aware BPE)
elige cada fusión para ayudar al idioma peor comprimido hasta ese momento, y
recorta la desigualdad entre idiomas hasta en un 89% casi sin costo en la
compresión global ([arXiv 2508.04796](https://arxiv.org/abs/2508.04796)).

![comparación de fertilidad](figures/fertility.png)

## Recorrido práctico

Todo se ejecuta desde el proyecto uv `python/`. Primero, sincroniza el entorno:

```bash
cd modules/03-tokenization/python
```

```bash
uv sync
```

Entrena el BPE desde cero y mira cómo sale bien una ida y vuelta (~33 s para
500 fusiones con el corpus de ~1.1 MB):

```bash
uv run python src/bpe.py ../corpus/input.txt 500
```

Ejecuta la comparación con Hugging Face, que entrena un BPE de `tokenizers`,
carga SmolLM3 y luego imprime cómo los tres dividen el inglés, el francés, el
código y los números:

```bash
uv run python src/hf_way.py
```

Regenera todas las figuras de este README (entrena 500 fusiones, ~40 s):

```bash
uv run python src/figures.py
```

## La vía Zig + verificación cruzada

La gracia de escribir el entrenador dos veces es **demostrar** que dos
implementaciones independientes coinciden. Las dos usan el mismo desempate
determinista (el recuento más alto; los empates se resuelven con el par más
pequeño en orden lexicográfico), así que sus listas de fusiones deben coincidir
byte a byte. Compila el entrenador de Zig en modo release:

```bash
cd ../zig
```

```bash
zig build -Doptimize=ReleaseFast
```

Entrena 500 fusiones; es el mismo algoritmo que `bpe.py`, pero compilado:

```bash
./zig-out/bin/bpe ../corpus/input.txt 500 /tmp/zig_merges.txt
```

La prueba entre lenguajes compila el binario, entrena en los dos lados y
comprueba que las listas de fusiones son idénticas:

```bash
cd ../python && uv run pytest tests/test_cross_language.py -v
```

**El marcador** (mismo corpus, mismas 500 fusiones, Apple serie M):

| implementación | 500 fusiones | relativo |
| --- | --- | --- |
| Python `bpe.py` | ~33 s | 1× |
| Zig `main.zig` (ReleaseFast) | ~1.5 s | **~21× más rápido** |

Salida idéntica, ~20× la velocidad: el algoritmo es el mismo, el factor
constante lo explica todo. La comparación sección por sección, con comentarios
sobre la elección de claves de las tablas hash y la disposición en memoria en
cada lenguaje, está en [`ALGORITHM.md`](ALGORITHM.md).

## El banco de pruebas de Gradio

Escribe un texto, mira cómo se rompe en tokens coloreados y cambia entre tu BPE
desde cero, el BPE entrenado con HF y SmolLM3 con una lista desplegable:

```bash
uv run python app.py
```

La aplicación carga al instante el tokenizador desde cero a partir de la lista
de fusiones guardada en el repositorio (`artifacts/scratch_merges.txt`), entrena
el BPE de HF en un segundo o dos y carga el tokenizador de SmolLM3 desde la
caché. Un arranque y cierre sin interfaz se prueba en `tests/test_app.py`, así
que el servidor nunca se queda abierto.

## Ejercicios

Los esqueletos con marcadores `# TODO(you):` están en
[`exercises/`](exercises/); las soluciones de referencia verificadas, en
[`solutions/`](solutions/).
Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada
archivo da su propio comando. Sin `CHECK=exercises`, las pruebas comprueban
nuestras soluciones.

- **(a) `exercise_a_merge.py`** — implementa la función que aplica una fusión,
  la primitiva central que comparten el entrenamiento y la codificación.
- **(b) `exercise_b_specials.py`** — añade el manejo de `<|endoftext|>` para
  que un token especial haga la ida y vuelta como un único id atómico y no como
  sus caracteres literales.
- **(c) `exercise_c_fertility.py`** — mide y dibuja la fertilidad de SmolLM3
  en un idioma de tu elección frente al inglés. La solución de referencia usa
  pangramas en español y obtiene 1.72× los tokens por palabra. Los pangramas
  acumulan palabras raras, así que también cuenta el total de tokens en cinco
  frases corrientes y sus traducciones: el español cuesta 1.36×
  (`results/fertility.json`). Elige tus frases con cuidado.

## Ejecuta todas las pruebas

```bash
uv run pytest
```

Comprueban el módulo y nuestras soluciones, no tus archivos.

## Punto de control: ahora deberías poder…

- describir el equilibrio bytes ↔ subpalabras ↔ palabras y por qué el BPE a
  nivel de bytes evita los tokens desconocidos;
- entrenar BPE a mano: contar pares, elegir el mejor con un desempate
  determinista, aplicar fusiones y hacer la ida y vuelta `encode`/`decode`;
- explicar por qué un algoritmo idéntico corre ~20× más rápido en Zig, en
  términos de representación de las claves, disposición en memoria y copias
  ocultas;
- usar la biblioteca `tokenizers` y cargar un tokenizador de producción
  (SmolLM3) sin traer los pesos del modelo ni torch;
- leer un gráfico de fertilidad y explicar por qué los tokenizadores son
  "injustos" entre idiomas, y lo que eso les cuesta a los usuarios de idiomas
  infrarrepresentados.

## Siguiente

**La ruta 1 de un vistazo.** *¿Cómo aprende una máquina a partir de ejemplos, y
cómo se convierte el texto en números de los que pueda aprender?* 01: con la
retropropagación, donde cada nodo multiplica el gradiente que le llega por su
derivada local, recorriendo el grafo al revés. 02: la misma regla, a mano para
capas enteras, lleva un MLP por encima del 85% en imágenes de FashionMNIST que
nunca vio, y la curva de validación muestra que sobreajustó. 03: BPE a nivel de
bytes convierte cualquier texto en ids a partir de una lista de fusiones, sin
ningún token desconocido, nunca.

El [módulo 04](../04-attention-transformer/README.md) entrena tu primer modelo
de lenguaje, y lee caracteres, no estos tokens BPE: un vocabulario de 65
símbolos mantiene el modelo pequeño y sus mapas de atención legibles. BPE
vuelve en el [módulo 05](../05-transformers-library/README.md), dentro del
tokenizador de un modelo real.
El módulo 04 es también donde el curso pasa de numpy a PyTorch. Su autograd es
tu motor del módulo 01 llevado a arrays enteros de números, así que reconocerás
lo que hace por ti.

Si quieres primero las matemáticas clásicas, la ruta opcional Orígenes
([00a](../00a-perceptron/README.md)–00c) encaja aquí; termina donde empieza el
módulo 04.

## Enlaces

- [Hugging Face LLM Course — Chapter 6: The Tokenizers library](https://huggingface.co/learn/llm-course/chapter6)
- [Documentación de `tokenizers`](https://huggingface.co/docs/tokenizers)
- Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages*, [arXiv 2305.15425](https://arxiv.org/abs/2305.15425)
- Foroutan et al., *Parity-Aware Byte-Pair Encoding*, [arXiv 2508.04796](https://arxiv.org/abs/2508.04796)
- Singh y Strouse, *Tokenization counts: the impact of tokenization on arithmetic in frontier LLMs*, [arXiv 2402.14903](https://arxiv.org/abs/2402.14903)
- Liu et al., *SuperBPE: Space Travel for Language Models*, [arXiv 2503.13423](https://arxiv.org/abs/2503.13423)
- Pagnoni et al., *Byte Latent Transformer: Patches Scale Better Than Tokens*, [arXiv 2412.09871](https://arxiv.org/abs/2412.09871)
- Hwang, Wang y Gu, *Dynamic Chunking for End-to-End Hierarchical Sequence Modeling* (H-Net), [arXiv 2507.07955](https://arxiv.org/abs/2507.07955)
