<!-- i18n: source=README.md sha256=5e1bddd92343 -->
# Módulo 23: Compresión

Un modelo entrenado es un montón de números. Este módulo reduce ese montón de tres formas y
mide lo que cuesta cada una.

Los módulos 22 y 34 ejecutaron un modelo con pesos de 4 bits sin preguntar cuánto cuestan
esos 4 bits; este módulo mide ese costo, en SmolLM2, y abre la segunda mitad de la ruta 8:
hacer que un modelo sea más barato de ejecutar.

Tiene cuatro secciones, cada una con una figura y sus números al lado:

1. **Destilación**: entrenar una copia de la mitad de tamaño del char-GPT del módulo 04, una vez desde cero y otra a partir de las salidas del maestro.
2. **Poda por magnitud**: poner a cero el 10, el 30 y el 50% de los pesos de SmolLM2-360M-Instruct, empezando por los más pequeños.
3. **Cuantización a mano**: guardar los pesos del mismo modelo en 8 y 4 bits.
4. **Al estilo de la biblioteca**: la copia de 4 bits del modelo hecha por MLX, su perplejidad y su velocidad junto a las de la versión a mano.

Todos los números de este README salen de un archivo JSON de [`results/`](results/),
escrito por el script que los midió. En las tablas de las secciones 2 a 4, la primera fila es el
modelo intacto.

Este es el cuarto módulo de la ruta 8, **Usar bien los modelos**. Léelo después del
[módulo 21](../21-retrieval-and-memory/README.md). A continuación, el
[módulo 28](../28-fewer-bits-trained-in/README.md) lleva los pocos bits al propio
entrenamiento en lugar de redondear después, y redondea la caché KV.

**🕹 Interactivo:** [Compresión](../../explorables/23-compression.html):
cuantiza un bloque de pesos reales de SmolLM2 con los bits y el tamaño de grupo que
elijas y mira el histograma de errores; observa qué pesos quita la poda; reproduce
las curvas de la destilación.

**✅ Cuestionario:** [10 preguntas](../../quizzes/23.html): ponte a prueba cuando hayas ejecutado los cuatro scripts.

## Objetivos

Al terminar podrás:

- escribir la pérdida de destilación y decir qué hace la temperatura;
- podar un modelo por magnitud, y decir por qué hace falta un control aleatorio al lado;
- cuantizar una matriz de pesos a int8 por fila y a 4 bits por grupo, y contar los bytes;
- decir qué mide la cuantización "simulada" y qué no puede medir;
- cuantizar un modelo con `mlx_lm.convert` y comprobar sus pesos con tu propia regla;
- medir la perplejidad de la misma forma en dos frameworks.

## Preparación

`mlx_way.py` hace la copia de 4 bits por su cuenta, una sola vez. Sin contar esa
conversión, cada script se ejecuta en menos de cuatro minutos en un Mac de 16 GB; puedes
leer la lección sin ejecutar nada. Qué instalar, los tiempos y la memoria están al principio de
[Ejecútalo](#ejecútalo); las semillas, una comprobación de la copia de MLX en caché y otra de
que MPS y la CPU coinciden están en las [notas de laboratorio](#notas-de-laboratorio).

**Una sola medida para las secciones 2 a 4.** La perplejidad es la exponencial de la pérdida
media del token siguiente. Nuestro texto: el trozo de wikitext, tokenizado una vez con el
tokenizador de Hugging Face y cortado en 32 ventanas de 1 024 tokens que no se
solapan. Cada ventana predice 1 023 tokens, así que todas las perplejidades de abajo cuentan
los mismos 32 736 tokens. MLX recibe los mismos identificadores de tokens. SmolLM2 se
entrenó con texto de la web que puede incluir Wikipedia, así que lee estos valores como
números para comparar entre sí, no como una prueba del modelo.

## 1 · Destilación

La salida de un modelo grande dice más que su respuesta más probable. Después de `window b`, el
modelo del módulo 04 da `e` 0.48, `y` 0.12, `u` 0.11 (el ejercicio (a) los imprime). Una
etiqueta one-hot solo dice "`e`".
La **destilación** (Hinton et al., [Distilling the Knowledge in a Neural
Network](https://arxiv.org/abs/1503.02531), 2015) entrena a un alumno pequeño para que
reproduzca la distribución entera del maestro:

```
p_T  = softmax(logits / T)                       # T > 1 flattens the distribution
loss = (1 − α) · CE(student, next char)  +  α · T² · KL(teacher_T ‖ student_T)
```

El T² mantiene el gradiente del término suave (la KL) en la misma escala que el del término
CE (la entropía cruzada). Usamos T = 2 y α = 0.5.

El maestro es el char-GPT del módulo 04 (3 capas, anchura 128, 619 776
parámetros, pérdida de validación 1.724). El alumno tiene el mismo diseño con anchura
88: 299 376 parámetros, el 48% del maestro. `src/distil.py` entrena dos
alumnos por semilla. Los dos parten de los mismos pesos y ven los mismos 1 000
lotes de 64 × 128 caracteres, con el mismo AdamW y la misma planificación coseno; solo
cambia la pérdida. Tres semillas. Todas las pérdidas de abajo son la entropía cruzada simple
del carácter siguiente en los datos de validación del módulo 04 (111 539 caracteres), con
los que no se entrenaron ni el maestro ni los alumnos.

![Pérdida de validación de los dos alumnos durante el entrenamiento, y pérdida final pareada por semilla](figures/distil.png)

| Modelo | Parámetros | Semilla 0 | Semilla 1 | Semilla 2 | Media |
|---|---|---|---|---|---|
| Maestro (módulo 04, 5,000 pasos) | 619,776 | | | | 1.724 |
| Alumno, desde cero | 299,376 | 2.054 | 2.083 | 2.062 | 2.066 |
| Alumno, destilado | 299,376 | 2.017 | 2.040 | 2.030 | 2.029 |
| Diferencia, desde cero − destilado | | 0.037 | 0.043 | 0.032 | 0.037 |

En cada una de las tres semillas el alumno destilado acaba más abajo, entre 0.032 y
0.043 nats. La variación entre semillas para un mismo tipo de alumno es más o menos igual de
grande (0.029 desde cero), así que la diferencia solo es clara porque las ejecuciones están
pareadas: el mismo punto de partida, los mismos lotes. Los dos alumnos quedan muy por encima del
maestro; 1 000 pasos con un modelo de la mitad de tamaño no bastan para acercarse.

**Qué muestra esto y qué no.** Un maestro, un tamaño de alumno, un
T y un α, 1 000 pasos. No ajustamos T ni α, ni probamos un entrenamiento más largo, donde
la diferencia puede crecer o reducirse. Es una demostración del método, no una medición de
cuánto ayuda la destilación.

## 2 · Poda por magnitud

La **poda** (pruning) pone pesos a cero. La regla más simple: los pesos con el
|w| más pequeño son los que menos importan, así que se quitan primero. `src/prune.py` la
aplica a SmolLM2-360M-Instruct, en float32 sobre MPS. En cada una de las 224 matrices de
atención y MLP de los 32 bloques (q, k, v, o, gate, up, down), pone a cero la proporción
indicada de pesos, los de |w| más pequeño. Cada matriz pierde la misma proporción; el
embedding (que también es la capa de salida) y las normalizaciones se quedan como están. Un
control pone a cero el mismo número de pesos por matriz en posiciones al azar.

**Adivina primero.** Pon a cero el 10% de cada matriz, una vez empezando por los |w| más
pequeños y otra al azar. ¿Cuánto mueve cada método la perplejidad del modelo intacto, 16.07?

![Perplejidad según la proporción de pesos puestos a cero, por magnitud y al azar](figures/prune.png)

| Pesos puestos a cero por matriz | Proporción de todos los parámetros | Perplejidad, \|w\| más pequeños primero | Perplejidad, al azar |
|---|---|---|---|
| 0% (intacto) | 0% | 16.07 | 16.07 |
| 10% | 8.7% | 16.41 | 714.8 |
| 30% | 26.1% | 45.40 | 6.0 × 10⁶ |
| 50% | 43.5% | 1,485.5 | 3.9 × 10⁸ |

Cada configuración respondió también a "Explain in two sentences why the sky is blue."
(explica en dos frases por qué el cielo es azul; 40 tokens con decodificación voraz,
"greedy"):

| Configuración | Respuesta (cortada) |
|---|---|
| intacto | The sky is blue because of a phenomenon known as Rayleigh scattering, which occurs when sunlight enters Earth's atmosphere … |
| 10%, por magnitud | los mismos 40 tokens que el modelo intacto |
| 30%, por magnitud | The sky is blue because of a phenomenon called Rayleigh scattering, which occurs when sunlight passes through Earth's atmosphere. As sunlight travels from the blue and violet parts of the visible spectrum, it is bent |
| 50%, por magnitud | `i` / `of.--------in-in-` / `ing` … |
| 10%, al azar | Up! Up! Up! Up!Up! Up! Up is the up! … |

Con el 10%, la poda por magnitud cuesta 0.34 de perplejidad y deja la respuesta
igual, palabra por palabra; la poda al azar del 10% rompe el modelo. Con el 30% la
perplejidad casi se ha triplicado y, aun así, la respuesta se lee bien, aunque a ojo su
segunda frase se desvía ("it is bent", "se curva"). Con el 50% el modelo escribe ruido.

Los pesos a cero no ahorran nada por sí solos: las matrices conservan su forma y
sus bytes. Para ganar algo hace falta un formato disperso (sparse) o un hardware que se salte
los ceros, como el patrón 2:4 (dos ceros de cada cuatro pesos) que las GPU recientes de
NVIDIA ejecutan rápido. Los métodos publicados que podan modelos grandes al 50% con poca
pérdida, como [SparseGPT](https://arxiv.org/abs/2301.00774) (2023) y
[Wanda](https://arxiv.org/abs/2306.11695) (2023), miran también las entradas que ve un
peso, no solo su tamaño; y la mayoría de las recetas de poda entrenan después de
podar. Esta sección no hace ninguna de las dos cosas.

## 3 · Cuantización a mano

La **cuantización** guarda cada peso en menos bits. El módulo 07 hizo int8 con el GPT
diminuto, en Zig. Aquí, tres reglas de `src/compress.py`, aplicadas a todos los
pesos 2-D de SmolLM2-360M-Instruct: las 224 matrices de los bloques y el
embedding (361 758 720 pesos; los 62 400 pesos de las normalizaciones siguen en bf16):

```
int8, per row      s = max|w| / 127 per row;          q = round(w / s) in −127..127;  w' = q · s
4-bit, affine      per group: s, b from the group's range; q = round((w − b) / s) in 0..15;  w' = q · s + b
```

Un **grupo** es una serie de pesos vecinos de una misma fila que comparten una escala
s (y, en la regla afín, un sesgo b). "Por fila" significa un grupo por fila: 960 o
2 560 pesos. "Grupo de 64" significa una escala y un sesgo por cada 64 pesos, cada uno
guardado en 16 bits, es decir, 4 + 32/64 = 4.5 bits por peso. La regla afín es la de
MLX: ancla la rejilla en el extremo del intervalo que tiene el |w| más grande
y retoca s para que el cero caiga exactamente en un nivel. Dos detalles del kernel de
MLX importan para una copia exacta: su máximo acumulado empieza en 0, y
redondea las mitades alejándose de cero (`torch.round` las lleva al vecino par).
En SmolLM2 solo el redondeo cambia algún peso: ningún grupo de 64 es todo
negativo, así que el primer detalle nunca entra en juego aquí. Poner el cero exactamente en
un nivel cuesta un poco: en la matriz `blocks[1].mlp.fc.weight` del GPT diminuto, en el
ejercicio (c), a 4 bits con grupos de 64, el error es 0.0905 con un min/max simple y
0.0921 con la regla de MLX.

`src/quant.py` vuelve a poner los pesos reconstruidos w' en el modelo float32 y lo
mide. Esto es **cuantización simulada** (fake quantisation): mide el daño que hace el
redondeo, no la velocidad ni la memoria. Los bytes son los que ocuparían los enteros,
las escalas y los sesgos al guardarlos.

**Adivina primero.** De int8 por fila, 4 bits por fila y 4 bits en grupos de 64,
¿cuál sube más la perplejidad?

![Perplejidad según los bytes, y error de cada peso de una matriz](figures/quant.png)

| Método | Perplejidad | Bytes | Bits por peso | Error relativo medio por matriz |
|---|---|---|---|---|
| intacto (checkpoint bf16, ejecutado en float32) | 16.07 | 723.6 MB | 16 | 0 |
| int8, por fila | 16.12 | 362.5 MB | 8.01 | 0.0093 |
| 4 bits, por fila | 36.15 | 182.3 MB | 4.03 | 0.1419 |
| 4 bits, grupo de 64 | 19.94 | 203.6 MB | 4.5 | 0.0948 |

El error relativo es ‖w' − w‖ / ‖w‖ para una matriz, promediado sobre las 225.

- int8 reduce los bytes a la mitad y mueve la perplejidad en 0.04 (0.044 antes de redondear).
- 4 bits por fila hace más que duplicar la perplejidad. Una sola escala debe cubrir una
  fila entera; el panel derecho muestra una matriz (el `down_proj` de la capa 15, filas de
  2 560 pesos) cuyo peso más grande es 3.98, frente a una dispersión de los valores
  (desviación estándar) de 0.18. Eso estira los 16 niveles y deja pocos para los
  pesos cercanos a cero.
- Los grupos de 64 cuestan 21 MB más y devuelven la perplejidad a 19.94. Sigue
  estando un 24% por encima de los 16.07 del modelo intacto. Los modelos pequeños entrenados
  con muchos tokens para su tamaño, como este, pierden más con pocos bits que los grandes o
  los poco entrenados (Ouyang et al.,
  [arXiv:2411.17691](https://arxiv.org/abs/2411.17691), 2024).

Esta sección solo redondea pesos. La caché KV y las activaciones también se pueden
redondear, y con contextos largos en un portátil importan tanto como los pesos; el módulo
07 midió lo que cuesta la caché.

## 4 · Al estilo de la biblioteca: MLX

[MLX](https://github.com/ml-explore/mlx) es el framework de arrays de Apple, y
[mlx-lm](https://github.com/ml-explore/mlx-lm) ejecuta modelos de lenguaje con él.
Un solo comando cuantiza un modelo:

```python
from mlx_lm import convert, load
convert("mlx-community/SmolLM2-360M-Instruct", mlx_path=out, quantize=True, q_group_size=64, q_bits=4)
model, tokenizer = load(out)
```

A diferencia de nuestra versión simulada, MLX mantiene los enteros de 4 bits en memoria y
multiplica directamente con ellos (`mx.quantized_matmul`). `src/mlx_way.py`
mide la copia de MLX en bf16 y la de 4 bits igual que en las secciones 2 y 3:
los mismos 32 736 tokens y la misma pérdida para la perplejidad; para la velocidad, los mismos
identificadores del prompt de chat, 128 tokens con decodificación voraz y el token de fin de
texto bloqueado, una ejecución de calentamiento y luego la mediana de tres ejecuciones. La
sección 3 cronometró el modelo de torch con el mismo prompt.

![Perplejidad y tokens por segundo, torch a mano frente a MLX](figures/mlx_way.png)

| Configuración | Perplejidad | Tokens por segundo |
|---|---|---|
| torch, float32, intacto | 16.07 | 69.3 |
| torch, 4 bits, grupo de 64, a mano (simulada) | 19.94 | 68.7 |
| MLX, bf16, intacto | 16.08 | 148.3 |
| MLX, 4 bits, grupo de 64 (`mlx_lm.convert`) | 19.94 | 398.9 |

**Comprobación con respuesta conocida.** Para cada una de las 225 matrices cuantizadas,
decuantizamos los pesos que guarda MLX y los comparamos con nuestra regla aplicada al
checkpoint de Hugging Face, ambos en bf16: las 225 son idénticas bit a bit. Las dos
perplejidades de 4 bits difieren en 0.007 (19.936 a mano, 19.943 en MLX), y las
filas del modelo intacto en 0.012 (16.071 frente a 16.083). MLX calcula sus activaciones
en bf16 y nuestra versión a mano en float32, lo que explicaría diferencias tan pequeñas. El
archivo de 4 bits ocupa 203.7 MB; nuestra cuenta para los mismos enteros, escalas, sesgos y
normalizaciones es de 203.6 MB, 81 682 bytes menos: las cabeceras y los nombres del archivo.

**Velocidad.** La versión a mano no va más rápido que el modelo intacto, ya que vuelve
a poner pesos float32. El modelo de 4 bits de MLX genera a 2.7 veces la velocidad
del de bf16. Producir un token lee cada peso una vez; con un lote (batch) de uno,
leer los pesos de la memoria suele ser lo que limita la velocidad, lo que
explicaría la ganancia. No cronometramos las partes por separado.
Las filas de torch ejecutan float32 en un framework distinto, así que el factor
entre torch y MLX dice poco sobre la cuantización. Todas las velocidades vienen de un solo
portátil compartido con otros trabajos; tómalas como aproximadas.

## Ejecútalo

```bash
cd modules/23-compression/python
```

```bash
uv sync
```

| Qué necesitas | Tamaño | Dónde |
|---|---|---|
| El char-GPT entrenado del módulo 04 | 2.5 MB | guardado en el repositorio: `../04-attention-transformer/artifacts/` |
| SmolLM2-360M-Instruct | ~700 MB | caché de Hugging Face; el módulo 05 ya lo descargó |
| `mlx-community/SmolLM2-360M-Instruct` (bf16, disposición de MLX) | 724 MB | caché de Hugging Face, en la primera ejecución de `mlx_way.py` |
| wikitext-103, los 2 primeros grupos de filas (row groups) | 0.37 MB leídos de un archivo de 157 MB | `~/.cache/huggingface/mlcourse/`; los módulos 11 y 12 ya los descargaron |
| La copia de 4 bits | 204 MB | la escribe `mlx_way.py` en `~/.cache/huggingface/mlcourse/` |

**La protección del portátil.** Todos los scripts importan `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`:
la GPU de Apple puede tomar como mucho 5.92 GB en este Mac de 16 GB, y una ejecución que
supera ese tope se detiene con un error en lugar de empujar el Mac al swap. Cada script
registra su tiempo y su pico de memoria en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver de MPS |
|---|---|---|---|
| `src/distil.py` | 3.19 | 0.50 GB | 1.03 GB |
| `src/prune.py` | 1.34 | 2.44 GB | 3.53 GB |
| `src/quant.py` | 1.01 | 2.44 GB | 4.61 GB |
| `src/mlx_way.py` | 0.20 | 2.66 GB | 0 (pico propio de MLX: 2.03 GB) |

Medido en un Apple M5 con 16 GB, torch 2.14.1, MLX 0.32.4, mlx-lm 0.32.2,
mientras otros trabajos compartían la máquina. El tiempo de `mlx_way.py` no incluye la
conversión, que se hizo en una ejecución anterior.

Cada script imprime sus números, escribe `results/<name>.json` y, con
`--figures`, vuelve a dibujar su figura. `mlx_way.py` lee `results/quant.json`, así que
ejecuta antes `quant.py`.

```bash
uv run python src/distil.py --figures
```

```bash
uv run python src/prune.py --figures
```

```bash
uv run python src/quant.py --figures
```

```bash
uv run python src/mlx_way.py --figures
```

Vuelve a dibujar todas las figuras a partir de los JSON del repositorio, sin cargar ningún modelo:

```bash
uv run python src/figures.py
```

Reescribe el bloque de datos del explorable a partir de los JSON:

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de
ejecutar, y cada uno se ejecuta en la CPU en segundos.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_distil_loss.py`**: escribe la distribución suavizada y la
  pérdida de destilación; mira qué le hace T a la predicción del maestro después de `window b`.
  La prueba compara tu pérdida con `src/distil.py`.
- **(b) `exercise_b_prune_tiny.py`**: escribe la máscara por magnitud y luego poda
  el char-GPT del módulo 04 del 0 al 90%, por magnitud y al azar. La prueba
  compara tu máscara con `src/compress.py`.
- **(c) `exercise_c_group_quant.py`**: escribe la cuantización min/max simple por grupos
  y cuenta los bits por peso; compara tamaños de grupo de 16 a 128 con 3 y 4 bits.
  La prueba comprueba la cota de error y el número de niveles.

## Pruebas

```bash
uv run pytest
```

Catorce pruebas, en menos de 5 segundos. Comparan nuestras soluciones con los
scripts, la regla de 4 bits a mano con `mx.quantize` bit a bit, los resultados
guardados en el repositorio con el presupuesto del portátil, y el explorable con los resultados.

## Para ir más lejos

- [GPTQ](https://arxiv.org/abs/2210.17323) (2022) y
  [AWQ](https://arxiv.org/abs/2306.00978) (2023) cuantizan a 4 bits con menos
  pérdida que redondear cada peso por separado: GPTQ corrige el error sobre la
  marcha, columna a columna; AWQ protege los pesos que reciben entradas grandes.
- [LLM.int8()](https://arxiv.org/abs/2208.07339) (2022) mantiene en 16 bits unas pocas
  características (features) con valores atípicos para que int8 funcione en modelos grandes.
- [QLoRA](https://arxiv.org/abs/2305.14314) (2023) ajusta adaptadores encima
  de un modelo de 4 bits; el módulo 06 entrenó adaptadores LoRA.
- [DistilBERT](https://arxiv.org/abs/1910.01108) (2019) destiló BERT en un
  modelo un 40% más pequeño; el modelo de sentimiento del módulo 05 es un DistilBERT ajustado.
- [QuaRot](https://arxiv.org/abs/2404.00456) (2024) y
  [SpinQuant](https://arxiv.org/abs/2405.16406) (2024) rotan los pesos
  y las activaciones antes de redondear, para que ningún valor aislado, como el 3.98 de la
  sección 3 frente a una dispersión de 0.18, estire los niveles.
- Los formatos "microscaling" ([arXiv:2310.10537](https://arxiv.org/abs/2310.10537),
  2023) dan a cada grupo de 32 valores una escala compartida, una potencia de dos, en
  el hardware: los grupos de la sección 3 convertidos en un formato de producción. gpt-oss
  guarda los pesos de su mezcla de expertos en uno de ellos, MXFP4
  ([model card](https://arxiv.org/abs/2508.10925), 2025).
- [BitNet b1.58 2B4T](https://arxiv.org/abs/2504.12285) (2025) toma el
  otro camino: un modelo de 2 mil millones de parámetros entrenado desde el principio con
  pesos de −1, 0 o 1 y con 4 billones (4 × 10¹²) de tokens, no redondeado después del
  entrenamiento.
- [Minitron](https://arxiv.org/abs/2407.14679) (2024) poda porciones enteras de anchura y
  capas enteras, y luego destila a partir del modelo grande. A diferencia de los ceros de la
  sección 2, esto encoge las matrices, así que ahorra bytes; une las secciones 1 y 2.
- La sección 1 usa la KL directa (forward KL) con un texto de entrenamiento fijo. En la
  práctica con LLM también se destila con las muestras del propio alumno, a menudo con la KL
  inversa (reverse KL):
  [GKD](https://arxiv.org/abs/2306.13649) (2023) y
  [MiniLLM](https://arxiv.org/abs/2306.08543) (2023).
- La [documentación de Hugging Face sobre cuantización](https://huggingface.co/docs/transformers/quantization)
  enumera los formatos que transformers puede cargar.

## Punto de control: ahora deberías poder…

- escribir la pérdida de destilación y decir por qué lleva T²;
- decir por qué hace falta un control de poda al azar junto a la poda por magnitud;
- contar los bytes de int8 por fila y de 4 bits con grupos de 64;
- decir por qué los grupos ayudan con 4 bits, y qué cuestan;
- decir qué mide la cuantización simulada y qué no puede medir;
- comprobar los pesos cuantizados de una biblioteca con tu propia regla.

## Siguiente

[Módulo 28](../28-fewer-bits-trained-in/README.md). Este módulo redondeó los
pesos de un modelo después de entrenarlo y lo pagó en perplejidad; el módulo 28
pregunta si entrenar con muy pocos bits desde el principio da mejor resultado con el
mismo tamaño de archivo, y redondea también la caché KV.

## Enlaces

- Hinton, Vinyals, Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015)
- Han et al., [Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626) (2015), poda por magnitud
- Frantar y Alistarh, [SparseGPT](https://arxiv.org/abs/2301.00774) (2023) · Sun et al., [Wanda](https://arxiv.org/abs/2306.11695) (2023)
- Frantar et al., [GPTQ](https://arxiv.org/abs/2210.17323) (2022) · Lin et al., [AWQ](https://arxiv.org/abs/2306.00978) (2023)
- Dettmers et al., [LLM.int8()](https://arxiv.org/abs/2208.07339) (2022) · [QLoRA](https://arxiv.org/abs/2305.14314) (2023)
- Ouyang et al., [Low-Bit Quantization Favors Undertrained LLMs](https://arxiv.org/abs/2411.17691) (2024)
- Ashkboos et al., [QuaRot](https://arxiv.org/abs/2404.00456) (2024) · Liu et al., [SpinQuant](https://arxiv.org/abs/2405.16406) (2024)
- Rouhani et al., [Microscaling Data Formats for Deep Learning](https://arxiv.org/abs/2310.10537) (2023) · OpenAI, [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925) (2025)
- Ma et al., [BitNet b1.58 2B4T Technical Report](https://arxiv.org/abs/2504.12285) (2025)
- Muralidharan et al., [Compact Language Models via Pruning and Knowledge Distillation](https://arxiv.org/abs/2407.14679) (2024)
- Agarwal et al., [On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649) (2023) · Gu et al., [MiniLLM](https://arxiv.org/abs/2306.08543) (2023)
- [MLX](https://github.com/ml-explore/mlx) · [mlx-lm](https://github.com/ml-explore/mlx-lm) · [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

## Notas de laboratorio

### La copia de MLX en caché

La copia de MLX en caché **no** está cuantizada: contiene los mismos pesos bf16 que
el checkpoint de Hugging Face, tensor por tensor (comprobamos los 290), y su
tokenizador da los mismos 144 610 identificadores en nuestro texto (`results/mlx_way.json`,
`mlx_copy_vs_hf`). Por eso `mlx_way.py` hace la
copia de 4 bits por su cuenta, con el propio `convert` de mlx-lm, una sola vez. Ese paso
intenta copiar la model card del repositorio, que la caché no contiene; el script se la
salta para que la conversión funcione sin conexión.

### Semillas

Todos los scripts llaman a `seed_all(0)` (Python, NumPy, torch). La sección 1
fija la semilla de los pesos iniciales de cada alumno y de sus lotes; el control aleatorio
de la sección 2 sortea con `torch.Generator().manual_seed(0)`. La generación es voraz
en todas partes.

### MPS frente a CPU

Una pasada hacia delante de SmolLM2 con los primeros 256 tokens del
trozo de wikitext, en la CPU y luego en MPS: diferencia absoluta máxima en los logits de
1.2 × 10⁻⁴ (los logits van de −28.0 a 26.9), el mismo token top-1 en todas las posiciones.
En `results/prune.json`, `mps_vs_cpu`.
