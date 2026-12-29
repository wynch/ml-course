<!-- i18n: source=README.md sha256=33f952daa584 -->
# Módulo 07 — La inferencia por dentro: tu GPT, sin framework

> El módulo 04 *entrenó* un GPT diminuto con un framework que hacía el trabajo
> pesado: autograd, `nn.Linear`, `F.softmax`, `model.generate`. Aquí *ejecutas* ese
> mismo modelo con **nada**: unos cientos de líneas de Zig que leen los bytes en
> bruto de los pesos y dan cuenta de cada float. Sin PyTorch, sin autograd, sin
> bucle de decodificación oculto. Solo embeddings, LayerNorm, atención con caché
> KV, un MLP con GELU y muestreo: la maquinaria de la que está hecho `llama.cpp`,
> a un tamaño que te cabe en la cabeza.

El modelo es el GPT a nivel de carácter del módulo 04, de 619 776 parámetros,
exportado a un blob binario documentado
(`../04-attention-transformer/artifacts/`). El motor en Zig de este módulo carga
ese blob y reproduce los logits de PyTorch con una **diferencia absoluta máxima de
~3e-6**. Después usas ese motor fiable para *ver* las dos cosas que los frameworks
esconden más a fondo: la **caché KV** y la **cuantización**.

**🕹 Interactivo:** [Caché KV e int8](../../explorables/07-kv-cache.html) —
la misma decodificación de 128 tokens con y sin caché, con cada celda de atención
contada, más la curva de velocidad medida en este módulo y la cuantización int8.

**✅ Cuestionario:** [10 preguntas](../../quizzes/07.html) — ponte a prueba cuando el motor en Zig coincida con PyTorch.

## Objetivos

Al terminar podrás:

- **cargar un transformer desde bytes en bruto**: leer un manifiesto de tensores,
  cortar un blob f32 plano y conectar a mano los embeddings, LayerNorm, QKV, la
  atención, el MLP y una cabeza LM que comparte pesos con el embedding;
- explicar e implementar la **caché KV**, y medir la curva de decodificación que
  produce, lineal en vez de cuadrática;
- distinguir el **prellenado (prefill) de la decodificación (decode)** y ver por qué
  la máscara causal desaparece en el bucle de decodificación;
- implementar desde cero el muestreo con **temperatura, top-k y top-p**;
- cuantizar pesos a **int8**, razonar sobre el equilibrio entre tamaño y calidad, y
  relacionarlo con los formatos `Q8_0` / `Q4_K` de GGUF (GGUF es el formato de
  archivo de llama.cpp; mira el laboratorio de cuantización);
- demostrar que tu motor coincide con PyTorch con una **prueba de paridad**, la base
  de la credibilidad de todo lo anterior.

## Lo que verás

Aquí cada idea produce una figura.

**Paridad: todo el módulo se apoya en esto.** El mismo prompt, los mismos pesos, dos
pasadas hacia delante independientes (PyTorch y Zig). Los logits caen sobre la recta
`y = x`; el histograma de errores es un pico en cero (max |Δ| ≈ 3e-6, tolerancia
1e-3). Si esto se cumple, el motor *es* el modelo.

![Diagrama de dispersión de la paridad e histograma de errores](figures/parity_scatter.png)

**La caché KV, dibujada.** Cada paso de decodificación añade una columna de clave (y
una de valor) por cabeza y por capa; la atención lee todas las columnas que hay
hasta el momento. La celda roja es el token nuevo; las azules se reutilizan sin
tocarlas, y esa reutilización es justo el objetivo.

![Lo que guarda la caché KV](figures/kv_cache_schematic.png)

**Adivina primero.** Sin la caché, cada token nuevo obliga a pasar otra vez por el
modelo todo el texto anterior. Para generar 128 tokens, ¿cuántas veces más rápido es
el motor con la caché: 2, 10 o 60? Elige una respuesta.

**Decodificación lineal o cuadrática.** Con la caché, la velocidad se mantiene plana
al crecer el contexto (~500 tok/s); sin ella, cada paso recalcula la secuencia
entera y la velocidad se desploma. La aceleración crece con el contexto: 8× con 16
tokens, **63× con 128**. La línea es plana aquí porque la atención es una parte
pequeña del trabajo con 128 tokens. En un modelo grande con un contexto largo, la
decodificación con caché también se frena, porque cada paso lee la caché entera.

![Tiempos de la caché KV: lineal o cuadrático](figures/kv_cache_timing.png)

**Cuantización int8.** Los pesos siguen casi una gaussiana; el int8 por fila ajusta
cada valor a una rejilla de 255 niveles, con una escala por fila.

![Distribución de los pesos y rejilla int8](figures/quant_weight_hist.png)

**Adivina primero.** int8 guarda cada peso en un byte en lugar de cuatro. ¿Qué le hace
a la velocidad de decodificación de este motor: la sube, la baja o la deja casi igual?
Elige una respuesta.

**Lo que ganas y lo que pagas.** El archivo de pesos baja de 2.48 MB a 0.63 MB (3.9×
más pequeño), mientras que los logits apenas se mueven (max |Δ| ≈ 0.06) y la
perplejidad en texto reservado cambia en 0.0006 (4.6574 → 4.6568; la de int8 es
apenas más baja). La velocidad de decodificación prácticamente no cambia aquí; la
razón, sin adornos, está en el [laboratorio de cuantización](#el-laboratorio-de-cuantización).

![Tamaño del archivo int8](figures/quant_filesize.png)
![Error de los logits, int8 frente a f32](figures/quant_parity_hist.png)

## La historia

Este modelo ya lo construiste; solo que dejaste que un framework lo ejecutara. La
distancia entre "entrené un GPT" y "entiendo cómo se ejecuta un GPT" es exactamente
el código de este módulo. Cargar los pesos te obliga a conocer la disposición de los
bytes. Escribir la atención te obliga a conocer la división QKV y la máscara causal.
Escribir el *bucle de decodificación* te obliga a descubrir la caché KV: sin ella,
generar el token 100 recalcula en vano las claves y los valores de los tokens 0–99,
y puedes ver cómo los tokens por segundo caen en picado. Cuantizar te obliga a
aceptar que la mayoría de los bytes de un modelo toleran una precisión baja. Nada de
esto se ve desde `model.generate(...)`; todo se ve aquí.

## El bucle de decodificación de un vistazo

```mermaid
flowchart TD
    A["prompt tokens"] --> B["PREFILL: step each prompt token,<br/>filling the KV cache"]
    B --> C["logits at last position"]
    C --> D["sample next token<br/>(temperature - top-k - top-p)"]
    D --> E["DECODE: step the new token<br/>at position pos, append K/V to cache"]
    E --> F{"reached token budget<br/>or context limit?"}
    F -- no --> D
    F -- yes --> G["emit generated text"]
    E -. "reads cached K/V for all<br/>earlier positions (O(pos))" .-> E
```

El prellenado llena la caché con el prompt; la decodificación emite un token por
pasada hacia delante, y cada pasada solo procesa el token nuevo y lee de la caché todo
lo demás. La [ficha del algoritmo](ALGORITHM.md) recorre las versiones en Python y en
Zig línea por línea.

## Práctica

Cada cosa es un solo comando.

**Compila el motor** (Zig 0.16; ReleaseFast, el modo de compilación optimizado de
Zig, sin comprobaciones de seguridad, es el modo preferido):

```bash
cd modules/07-inference-internals/zig
zig build            # -> zig-out/bin/tiny-gpt
zig build test       # kernel unit tests: LayerNorm, softmax, GELU, erf
```

**Genera texto**, el comando estrella:

```bash
zig-out/bin/tiny-gpt generate --prompt "ROMEO:" --tokens 200 --temperature 0.8
```

```
ROMEO:
For his a did a day.

LUCENTIO:
Why now, I come the projest their do to put the ...
```

(Es diminuto y trabaja a nivel de carácter: escribe palabras y pone el nombre de
quien habla, pero no mantiene la coherencia. Es la misma calidad que viste al final del
módulo 04. Prueba `--top-k 20`, `--top-p 0.9` o `--seed N`.) Ten en cuenta que el
contexto de este checkpoint es de **128 tokens**; la generación se detiene ahí.

**Demuestra que coincide con PyTorch** (la comprobación de paridad y su figura):

```bash
cd ../python
uv run python scripts/parity.py     # asserts max|Δ logit| < 1e-3, draws the scatter
uv run pytest -q                    # the same check, as a test, + the selfcheck below
```

**Regenera todas las figuras:**

```bash
uv run python scripts/figures.py    # KV-cache + quantization figures and figures/results.json
```

**Mide tú mismo la caché KV:**

```bash
cd ../zig
zig-out/bin/tiny-gpt bench                       # tokens/sec, cache on vs off
zig-out/bin/tiny-gpt generate --prompt "ROMEO:" --tokens 120 --no-cache   # the slow path
zig-out/bin/tiny-gpt selfcheck                   # cached decode vs an independent full recompute
```

### El laboratorio de la caché KV

El motor implementa **las dos** estrategias de decodificación a partir de una sola
primitiva, `step` (mira [`zig/src/gpt.zig`](zig/src/gpt.zig)). Con la caché, cada
paso es O(contexto); con `--no-cache` repite la secuencia entera, O(contexto²) por
paso. Para probar la caché en sí, `selfcheck` ejecuta un tercer camino,
`forwardFull`: todo el prompt en una pasada, con una matriz de puntuaciones T×T
enmascarada y sin caché. Sus logits deben coincidir con los de la decodificación con
caché en cada posición. Coinciden (max |Δ| = 0), y un error en la caché hace fallar
la prueba: leer la casilla una posición más atrás da max |Δ| ≈ 7. Solo cambia la
velocidad:

| contexto | CON caché (tok/s) | SIN caché (tok/s) | aceleración |
|--------:|-----------------:|------------------:|--------:|
| 16      | 582              | 72                | 8×      |
| 64      | 507              | 17                | 30×     |
| 128     | 490              | 8                 | **63×** |

(Apple M5, un solo hilo, ReleaseFast, Zig escalar, de
[`figures/bench.csv`](figures/bench.csv). Los números absolutos son modestos porque
no hay SIMD ni BLAS; la lección es la *forma* de las curvas.)

La aceleración crece con el contexto: con n tokens es de alrededor de n/2. ¿Por qué
alrededor de n/2, y no lo que sale de contar la atención? Sin caché, cada token
nuevo vuelve a pasar todos los tokens anteriores por todas las matrices de pesos:
QKV, proyección de salida, MLP y cabeza, aquí 598 144 multiplicaciones con suma por
token. Las puntuaciones de atención solo añaden 768·t en la posición t. A lo largo
de una generación de n tokens, eso son unas n²/2 pasadas de token frente a n. Contar
los dos términos para los bucles exactos que ejecuta `bench` da 7.5×, 31× y 62× con
16, 64 y 128 tokens ([`figures/results.json`](figures/results.json)), cerca de los
8×, 30× y 63× medidos. La atención sola daría 43× con 128; solo pasa a dominar más
allá de t ≈ 800. Con el contexto lleno, la caché guarda
`2 × 3 layers × 4 heads × 128 × 32 = 98,304` floats (~384 KB); el
[esquema](figures/kv_cache_schematic.png) dibuja exactamente eso. En un LLM real,
ese mismo tensor es lo que hace que los contextos largos consuman tanta memoria.
Llama 3 70B (80 capas, 8 cabezas de clave/valor de 128 dimensiones, bf16) guarda
unos 320 KB por token: unos 40 GB para una sola secuencia de 128K tokens, frente a
140 GB de pesos. Un lote (batch) de secuencias así ocupa más que los pesos. Por eso
los modelos recientes reducen la caché: la atención de consultas agrupadas
(grouped-query attention, GQA, [arXiv
2305.13245](https://arxiv.org/abs/2305.13245)) comparte cada clave y cada valor
entre varias cabezas de consulta, y la atención latente multicabeza (multi-head
latent attention, MLA, [arXiv
2405.04434](https://arxiv.org/abs/2405.04434)) de DeepSeek-V2 guarda en su lugar un
pequeño vector latente.

### El laboratorio de cuantización

`quantize` convierte el blob f32 en un archivo int8 **Q8** con cuantización simétrica
por fila (una escala f32 por fila de salida, valores en `[-127, 127]`):

```bash
cd ../zig
zig-out/bin/tiny-gpt quantize --out tiny_gpt_weights.q8.bin   # 2.48 MB -> 0.63 MB
zig-out/bin/tiny-gpt generate --prompt "ROMEO:" --tokens 120 --q8 tiny_gpt_weights.q8.bin
zig-out/bin/tiny-gpt perplexity --text ../corpus/heldout.txt                       # f32
zig-out/bin/tiny-gpt perplexity --text ../corpus/heldout.txt --q8 tiny_gpt_weights.q8.bin  # int8
```

Resultados en el fragmento reservado de Shakespeare:

| pesos | tamaño del archivo | perplejidad | max \|Δ\| de los logits vs f32 | decodificación |
|---------|----------:|-----------:|-----------------------:|-------:|
| f32     | 2.48 MB   | 4.6574     | —                      | ~480 tok/s |
| int8 Q8 | 0.63 MB   | 4.6568     | 0.06                   | ~490 tok/s |

Los tamaños, las perplejidades y el cambio en los logits están en
[`figures/results.json`](figures/results.json); las velocidades de decodificación
están en `figures/quant_tokens_per_sec.png`. La perplejidad corta el texto en
ventanas de 128 tokens que no se solapan; cada ventana empieza sin contexto, y
ninguna predicción cruza el borde de una ventana.

**Una nota honesta sobre la velocidad.** Nuestro motor *decuantiza* los pesos int8 de
vuelta a f32 al cargarlos y ejecuta exactamente el mismo cálculo, así que la
velocidad de decodificación no cambia. La ganancia que sí ves aquí es de **3.9× en
disco** (en RAM vuelve a ser f32), y lo importante es que no cuesta prácticamente nada en calidad. Los motores
reales también ganan en *velocidad*, pero solo con modelos grandes limitados por el
ancho de banda de la memoria, donde leer menos bytes de pesos por token acelera
directamente las multiplicaciones de matrices (y con kernels int8 de verdad). Un
paso matriz-vector hace una multiplicación con suma por cada peso que lee: dos flops
por cada 4 bytes en f32. Un chip capaz de hacer muchos más flops por byte que eso se
queda esperando a la memoria: el paso está *limitado por el ancho de banda*
(bandwidth-bound), y menos bytes significa más velocidad. Aquí el modelo entero, de
2.48 MB, cabe en las cachés de la CPU y nuestro bucle escalar es lento, así que el
paso está *limitado por el cómputo* (compute-bound): el ritmo lo marca la
aritmética, no la lectura, y no hay ancho de banda que ahorrar. El laboratorio
enseña ese equilibrio con honestidad en lugar de fingir una aceleración.

**Cómo se traslada esto al mundo real.** GGUF es el formato de archivo de llama.cpp
para los pesos. El formato de este laboratorio es un `Q8_0` reducido al mínimo: el
`Q8_0` de GGUF también es simétrico de 8 bits, pero en **bloques de 32** pesos con
una escala fp16 por bloque, no por fila. El `Q4_K` que ves en las model cards
de Hugging Face baja a **4 bits**, en superbloques de 256 pesos con escalas de
subbloque de 6 bits, unos 4.5 bits por peso: la misma idea, más agresiva y con más
datos auxiliares que gestionar. Mira la [especificación de GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md),
[llama.cpp](https://github.com/ggml-org/llama.cpp) y la
[documentación de Hugging Face sobre cuantización](https://huggingface.co/docs/transformers/quantization).

Todo esto es cuantización *posterior al entrenamiento* (post-training): entrenas en
float y redondeas después. Desde 2025, algunos modelos se entrenan con pocos
bits desde el principio. BitNet b1.58 2B4T
([arXiv 2504.12285](https://arxiv.org/abs/2504.12285)) es un modelo de 2B de
parámetros cuyos pesos solo toman los valores −1, 0 y +1, entrenado así y ejecutado
con sus propios kernels de CPU; los modelos gpt-oss de OpenAI se publicaron con los
pesos de sus expertos en el formato MXFP4 de 4 bits. El módulo 23 vuelve a la
cuantización, y el módulo 28 entrena el char-GPT del módulo 04 con pesos ternarios.

## Ejercicios

Esqueletos con una prueba que falla en [`exercises/`](exercises); respuestas
verificadas en [`solutions/`](solutions). Cada uno reimplementa un kernel que también
está en el motor; ejecútalos desde `zig/` con
`zig test ../exercises/<file>.zig`.

- **A: LayerNorm** ([`ex_a_layernorm.zig`](exercises/ex_a_layernorm.zig)):
  implementa el kernel de LayerNorm; la prueba lo compara con valores de referencia
  extraídos de `torch.nn.LayerNorm`. Cuidado con la varianza sesgada y con `eps`.
- **B: muestreo top-p (nucleus)** ([`ex_b_topp.zig`](exercises/ex_b_topp.zig)):
  implementa el corte adaptativo que conserva el conjunto más pequeño de tokens que
  alcanza la masa de probabilidad `p`, y luego renormaliza. Es la misma rutina que
  ejecuta el motor detrás de `--top-p`.
- **C: perplejidad, f32 frente a int8** ([`ex_c_perplexity.zig`](exercises/ex_c_perplexity.zig)
  + el script de medición incluido [`ex_c_perplexity.py`](exercises/ex_c_perplexity.py)):
  completa la "fontanería" de log-softmax/NLL que procesa los logits volcados y luego
  ejecuta el script para medir lo poco que cuesta int8 en texto reservado. El script
  ejecuta el comando `perplexity` del motor ya compilado, no tu función; lo que
  comprueba tu código es `zig test`.

## Punto de control: ahora deberías poder…

- cargar los pesos de un transformer desde un formato binario documentado y ejecutar
  una pasada hacia delante correcta sin framework;
- dibujar la forma exacta de la caché KV y explicar por qué la decodificación es O(n)
  con ella y O(n²) sin ella;
- distinguir el prellenado de la decodificación y decir en qué se va el cómputo de
  cada token;
- implementar el muestreo con temperatura, top-k y top-p;
- cuantizar un modelo a int8, poner números al equilibrio entre tamaño y calidad, y
  situarlo frente a los formatos `Q8_0`/`Q4_K` de GGUF;
- defender que tu motor es correcto con una prueba de paridad por debajo de 1e-3
  frente a PyTorch.

## Siguiente

**La ruta 2 de un vistazo.** *¿Qué hay dentro de un modelo de lenguaje, y cómo se
mide, se adapta y se ejecuta?* 04: atención, un MLP y un flujo residual, entrenados
con caracteres, con cabezas que aprenden tareas distintas. 05: SmolLM2-360M conserva
esa estructura con piezas más nuevas, con dos tercios del modelo en el MLP. 05½: las
divisiones de los datos, una matriz de confusión y una comprobación de fugas
distinguen una mejora real de una falsa. 06: LoRA sobre menos del 3% de los pesos
cambia el comportamiento, no el conocimiento. 07: unos cientos de líneas de Zig
coinciden con PyTorch; la caché KV da 63× con 128 tokens, e int8 reduce el archivo
3.9×.

El [módulo 08](../08-vision/README.md) abre la ruta 3. Los modelos de esta ruta leen
texto de izquierda a derecha; el módulo 08 pregunta si la misma maquinaria funciona
con píxeles.

## Lecturas adicionales

- **[llama2.c](https://github.com/karpathy/llama2.c)** — el motor de inferencia en C
  de Karpathy, en un solo archivo; este módulo es su primo espiritual en Zig.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** y la
  **[especificación de GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)** —
  la versión de producción de todo lo que hay aquí: muchos formatos de cuantización,
  kernels SIMD/Metal, la misma caché KV.
- **[Documentación de Hugging Face sobre cuantización](https://huggingface.co/docs/transformers/quantization)**
  — `Q8_0`, `Q4_K`, GPTQ, AWQ, bitsandbytes en la práctica.
- **El siguiente paso en el mundo real:** descarga un **SmolLM3 en GGUF** y ejecútalo
  con **llama.cpp**. Es *literalmente* lo que acabas de construir, el mismo bucle
  (cargar pesos → prellenar → decodificar con caché KV → muestrear), solo que más
  grande, con una cuantización más fuerte y con kernels afinados a mano. Ya nada de
  lo que hay dentro será un misterio.
- **Decodificar más rápido que un token por pasada.** La decodificación especulativa
  (speculative decoding, [arXiv 2211.17192](https://arxiv.org/abs/2211.17192)) deja
  que un modelo borrador (draft model) pequeño proponga varios tokens y que el
  modelo grande los compruebe en una sola pasada, con la misma distribución de
  salida; EAGLE-3 ([arXiv 2503.01840](https://arxiv.org/abs/2503.01840)) es una
  versión reciente. PagedAttention ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)),
  el núcleo de vLLM, guarda la caché KV en páginas de tamaño fijo para que un
  servidor pueda meter muchas secuencias en memoria.
