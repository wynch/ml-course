<!-- i18n: source=README.md sha256=0bd87eaac459 -->
# Módulo 02 — Redes neuronales y el bucle de entrenamiento

*Del autograd escalar a datos reales.* En el módulo 01 construiste un motor de
autograd escalar. Aquí subimos de escala: una pequeña biblioteca de redes
neuronales en **NumPy puro** con una **pasada hacia atrás manual, deducida a
mano**, un **bucle de entrenamiento con SGD por minilotes** de verdad y dos
cosas con las que entrenarla: conjuntos de datos de juguete en 2D que puedes
*ver* aprender, y **FashionMNIST**, cargado desde el Hub de Hugging Face. Nada
de PyTorch: la idea es deducir la retropropagación tú mismo y verla funcionar
con imágenes reales.
Para la pregunta de la ruta 1, esta es la mitad de "aprender a partir de
ejemplos" a tamaño real: una red aprende de 18 000 imágenes y se evalúa con
10 000 que nunca vio.

**🕹 Interactivo:** [Banco de pruebas de redes neuronales](../../explorables/02-nn-playground.html) —
la red desde cero de este módulo, portada a JavaScript, que se entrena en vivo
con dos lunas mientras ves cómo se curva la frontera de decisión.

**✅ Cuestionario:** [10 preguntas](../../quizzes/02.html) — ponte a prueba cuando el bucle de entrenamiento ya funcione.

## Objetivos

Al terminar podrás:

- Implementar `Linear`, `ReLU` y una pérdida fusionada de **softmax + entropía
  cruzada**, con pasadas hacia delante *y* hacia atrás deducidas a mano, y
  verificarlas con una comprobación numérica de gradientes.
- Escribir el bucle de entrenamiento desde cero: división en entrenamiento y
  validación, minilotes, pasada hacia delante, pasada hacia atrás, paso del
  optimizador, métricas por época.
- Entrenar un MLP hasta una **exactitud de prueba ≥85% en FashionMNIST**, medida
  con honestidad sobre el conjunto de prueba completo de 10k imágenes.
- Obtener la intuición gráfica: una frontera de decisión **animada** mientras
  entrena, curvas de pérdida y exactitud, los pesos aprendidos de la primera capa
  y una matriz de confusión.
- Entender por qué los frameworks se apoyan en kernels optimizados de
  multiplicación de matrices (el recuadro de Zig).
- Conocer por primera vez el ecosistema `datasets` de Hugging Face.

## Lo que verás

La imagen insignia: un MLP que curva su frontera de decisión alrededor de
`make_moons` a medida que avanza el entrenamiento (un fotograma cada cuatro
épocas; una **época** es una pasada completa por el conjunto de entrenamiento).
La ejecución usa `SGD(lr=0.1, momentum=0.9)`, igual que el explorable, y termina
en un 97.5% sobre los 600 puntos (`results/toy.json`).
El **momentum** (inercia) lleva una velocidad acumulada de los pasos anteriores y
le suma cada nuevo paso de gradiente, así que los pesos siguen moviéndose en las
direcciones en las que los gradientes coinciden; `momentum=0.9` fija cuánta
velocidad se conserva. **Adam**, el otro optimizador de `optim.py`, además divide
el paso de cada peso por el tamaño de sus gradientes recientes; lo escribes en el
ejercicio (c).

![animación de la frontera de decisión](./figures/decision_boundary_moons.gif)

La misma arquitectura con círculos concéntricos, frontera final:

![frontera en los círculos](./figures/toy_circles.png)

FashionMNIST, una muestra de los datos en bruto con sus etiquetas:

![muestras de FashionMNIST](./figures/fashion_samples.png)

**Adivina primero.** La red da 25 pasadas por sus imágenes de entrenamiento, y su
pérdida en ellas no deja de bajar. ¿Baja durante el mismo tiempo su pérdida en las
imágenes reservadas para la validación? Si crees que deja de bajar, anota la época.

Curvas de entrenamiento y validación del MLP `784 → 256 → 10`:

![curvas de entrenamiento](./figures/fashion_curves.png)

La pérdida de validación baja con altibajos, toca su mínimo en la época 17 y no vuelve
a bajar tanto; [La red sobreajusta](#la-red-sobreajusta) dice por qué.

Lo que *aprendió* la primera capa: cada casilla son los 784 pesos de entrada de
una unidad oculta, reorganizados en 28×28. El rojo y el azul son pesos positivos
y negativos; se ven aparecer plantillas que detectan bordes y trazos:

![pesos de la primera capa](./figures/fashion_weights.png)

Dónde confunde el modelo las clases (normalizado por filas). El bloque brillante
fuera de la diagonal Shirt ↔ T-shirt/Coat/Pullover es el fallo clásico de
FashionMNIST:

![matriz de confusión](./figures/fashion_confusion.png)

## Teoría: pasadas hacia delante y hacia atrás como una regla de la cadena por capas

Una red neuronal es una **composición de funciones**. Los datos fluyen *hacia
delante* por las capas hasta una pérdida; los gradientes fluyen *hacia atrás*
por la regla de la cadena. Esa es toda la idea; lo demás es contabilidad.

Para nuestro MLP, la pasada hacia delante es:

```
x → [Linear W1,b1] → h1 → [ReLU] → a1 → [Linear W2,b2] → logits → [softmax+CE] → loss
```

Los **logits** son las puntuaciones en bruto que la última capa da a cada una de
las 10 clases; softmax las convierte en probabilidades que suman 1.

Cada capa guarda en caché lo que necesita, y luego la retropropagación recorre la
misma cadena al revés, le pasa a cada capa `dL/d(its output)` y le pide
`dL/d(its input)` más los gradientes de sus parámetros:

- **Linear** `y = xW + b` → `dL/dW = xᵀg`, `dL/db = Σ g`, `dL/dx = g Wᵀ`
- **ReLU** `y = max(0,x)` → `dL/dx = g · [x > 0]`
- **Softmax + entropía cruzada** (fusionadas) → `dL/d(logits) = (softmax − onehot)/N`,
  donde `onehot` es la etiqueta como vector: 1 en la clase verdadera, 0 en el
  resto, y `N` es el tamaño del lote (batch)

Ese último gradiente es famoso por lo limpio que sale, *precisamente* porque
fusionamos softmax y pérdida; lo deduces tú mismo en el ejercicio (a), que lo
compara con diferencias finitas. `python/gradcheck.py` hace la misma
comprobación en las tres capas a la vez, en un MLP pequeño `5→7→6→3` (error
relativo máximo 5e-10).

### El bucle de entrenamiento

```mermaid
flowchart TD
    A[Init: He-init weights, pick optimizer] --> B{For each epoch}
    B --> C[Shuffle training set]
    C --> D{For each mini-batch}
    D --> E[Forward: x → logits]
    E --> F[Loss: softmax + cross-entropy]
    F --> G[Backward: dL/dlogits → all param grads]
    G --> H[Optimizer step: SGD / Adam updates params]
    H --> D
    D -->|epoch done| I[Eval: train/val loss & accuracy]
    I --> J[Callback: snapshot boundary for GIF]
    J --> B
    B -->|all epochs done| K[Test on full held-out set]
```

El código sigue este diagrama paso a paso: lee `python/src/train.py` a la par.
La **inicialización de He** toma cada peso de una gaussiana con varianza
`2/fan_in`, donde el fan-in es el número de entradas de la capa; así el tamaño de
la señal se mantiene estable de una capa ReLU a la siguiente.

## Práctica

Todo se ejecuta con `uv`. Trabaja desde el directorio `python/`:

```bash
cd modules/02-neural-networks/python
```

Sincroniza el entorno (numpy, matplotlib, datasets, pillow, scikit-learn):

```bash
uv sync
```

Verifica la pasada hacia atrás manual con una comprobación numérica de
gradientes:

```bash
uv run python gradcheck.py   # GRADCHECK: PASS
```

Entrena con los datos de juguete en 2D y genera el GIF de la frontera de
decisión:

```bash
uv run python train_toy.py
```

Entrena el MLP en FashionMNIST hasta una exactitud de prueba ≥85% y genera las
cuatro figuras:

```bash
uv run python train_fashion.py
```

Para que la ejecución sea corta, el script entrena con una parte de las imágenes
de entrenamiento de FashionMNIST y reserva un trozo de ella para validación, así
que entrenan 18 000 imágenes; el conjunto de prueba es el completo, de 10 000.

La ejecución de FashionMNIST descarga ~30MB la primera vez (en caché en
`~/.cache/huggingface`; no se sube nada al repositorio). Salida representativa;
la exactitud sobre el conjunto de prueba completo se imprime al final:

```
epoch  25/25 | train loss 0.216 acc 0.921 | val loss 0.411 acc 0.865
FINAL TEST ACCURACY (full 10k set): 0.8646
```

El script también escribe los números de cada época en `results/fashion.json`.
La pérdida de entrenamiento es la media sobre los lotes de la época, tomada
mientras los pesos aún se movían; los otros tres números se miden después del
último paso de la época.

### La red sobreajusta

Vuelve a leer esa última línea: pérdida de entrenamiento 0.216, pérdida de
validación 0.411. La red se ajusta mucho mejor a las 18 000 imágenes de
entrenamiento que a imágenes que no ha visto. La pérdida de validación fue la más
baja en la época 17 (0.360, exactitud 0.877) y luego osciló entre 0.36 y 0.45 en
las épocas 21–25 mientras la pérdida de entrenamiento seguía bajando. Eso es
**sobreajuste**: las épocas de más le enseñan a la red detalles de las imágenes
de entrenamiento que no se trasladan a otras. La cura más sencilla es la
**parada temprana** (early stopping): quedarse con los pesos de la época con la
mejor pérdida de validación y parar ahí. Este módulo no lo hace; la exactitud de
prueba (0.8646) sale de los pesos de la época 25.

## La biblioteca de un vistazo (`python/src/`)

| archivo     | contenido                                                       |
| ----------- | --------------------------------------------------------------- |
| `nn.py`     | `Linear`, `ReLU`, `softmax`, `SoftmaxCrossEntropy` fusionada, `MLP` |
| `optim.py`  | `SGD` (con momentum) y `Adam`, ambos desde cero                 |
| `train.py`  | división entrenamiento/validación, iterador de minilotes, el bucle de entrenamiento |
| `../gradcheck.py` | comprobación por diferencias finitas de Linear, ReLU y la pérdida |
| `data.py`   | conjuntos de datos de juguete + FashionMNIST con `datasets` de Hugging Face |
| `plots.py`  | todas las funciones de figuras (curvas, casillas, confusión, frontera) |

## El ecosistema de Hugging Face: primer contacto

Es la primera vez que el curso usa el Hub de Hugging Face, y más adelante lo
verás mucho más. Hay dos formas de obtener un conjunto de datos, y vale la pena
conocer ambas.

**En código**, `datasets` descarga, guarda en caché y te entrega particiones
listas para usar:

```python
from datasets import load_dataset
ds = load_dataset("zalando-datasets/fashion_mnist")
ds["train"][0]  # {'image': <PIL 28x28>, 'label': 9}
```

(El FashionMNIST de referencia ahora vive bajo el espacio de nombres
`zalando-datasets`; el alias suelto `fashion_mnist` es heredado).

**Desde la línea de comandos**, `hf download` baja una copia en bruto de los
archivos del repositorio, útil para ver exactamente qué contiene un conjunto de
datos o para descargarlo por adelantado en un Dockerfile:

```bash
hf download zalando-datasets/fashion_mnist --repo-type dataset
```

`load_dataset(...)` es lo que quieres para entrenar (te da tablas Arrow tipadas y
mapeadas en memoria); `hf download` es lo que quieres para tareas de
infraestructura y para inspeccionar. Para todo lo demás (streaming, `map`,
filtrado, particiones), mira el curso de LLM de Hugging Face, capítulo Datasets:
<https://huggingface.co/learn/llm-course/chapter5>.

## Recuadro de rendimiento: por qué los frameworks usan kernels optimizados (`zig/`)

La pasada hacia delante está dominada por una sola multiplicación de matrices,
`X(256,784) @ W(784,256)`. El programa en Zig la implementa de tres formas
(ingenua, reordenada para la caché y por bloques) y las cronometra; luego la
comparamos con el BLAS de numpy.

```bash
cd ../zig && zig build run
```

**Adivina primero.** Tres bucles de Zig escritos a mano y compilados para ir rápido,
contra un solo `@` de numpy, con las mismas dos matrices. ¿Cuántas veces más rápido
que el bucle más simple es numpy: 2, 20 o 500? Elige una respuesta.

Resultados representativos en un Apple M5 (Zig 0.16, `ReleaseFast`, un solo hilo):

| variante                       | tiempo (ms) | GFLOP/s | aceleración |
| ------------------------------ | --------: | ------: | ------: |
| ingenua (ijk)                  |    31.06  |    3.31 |  1.00x  |
| reordenada (ikj)               |    13.79  |    7.45 |  2.25x  |
| por bloques (en teselas)       |    12.88  |    7.98 |  2.41x  |
| **numpy `@` (Accelerate BLAS)**|   **0.058** | **1773** | **~535x** |

Solo reordenar los bucles ya da 2.25x: mismos FLOPs, mismo resultado, solo un
acceso que aprovecha la caché. Y numpy va *otras* ~220x por delante de nuestro
mejor bucle escrito a mano, porque delega en `sgemm`, la multiplicación de
matrices en precisión simple de un **BLAS** ajustado a mano (Basic Linear Algebra
Subprograms, la biblioteca estándar de kernels de matrices). Esa diferencia es
toda la razón por la que los frameworks de aprendizaje profundo son una capa
fina sobre kernels compilados. El informe completo y la medición de numpy:
[`zig/PERFORMANCE.md`](./zig/PERFORMANCE.md).

Un desajuste que conviene conocer: el benchmark mide float32, pero nuestro
entrenamiento corre en float64, porque `Linear` genera sus pesos en float64 y
NumPy promueve las imágenes float32 para que coincidan. La lección sobre los
kernels vale en ambos casos.

## Ejercicios

Esqueletos en [`python/exercises/`](./python/exercises) con marcadores
`# TODO(you):`; respuestas verificadas en [`python/solutions/`](./python/solutions).
Cada ejercicio se ejecuta por sí solo, desde `python/`. (a) y (c) comprueban tu
código; (b) muestra las dos exactitudes de prueba para que las compares.

**(a) Deriva e implementa la pasada hacia atrás de softmax + entropía cruzada.**
La pasada hacia delante viene dada; tú escribes el gradiente en dos líneas y
pasas la comprobación numérica de gradientes.

```bash
uv run python exercises/ex_a_softmax_backward.py   # GRADCHECK: FAIL until you fill it in
```

**(b) Añade una segunda capa oculta y compara las curvas.** Construye una red
`784→256→128→10` junto a la `784→256→10` y mira si la profundidad ayuda aquí
(spoiler: la capacidad no es el cuello de botella en este montaje pequeño).
Genera `figures/ex_b_depth_comparison.png`.

```bash
uv run python exercises/ex_b_deeper_net.py
```

**(c) Implementa Adam y compáralo con SGD.** Completa la actualización de Adam y
ponlo a competir con SGD+momentum. Genera `figures/ex_c_adam_vs_sgd.png`.

```bash
uv run python exercises/ex_c_adam.py
```

Compara tu trabajo con las soluciones:

```bash
uv run python solutions/ex_c_adam.py
```

**Después de Adam.** Adam es de 2014. Vale la pena conocer de nombre dos
optimizadores posteriores. **AdamW** aplica el weight decay (decaimiento de
pesos: encoger un poco cada peso en cada paso) aparte del escalado adaptativo,
en lugar de meterlo en el gradiente; es el optimizador por defecto para entrenar
transformers. **Muon** sustituye la actualización de cada matriz de pesos por la
matriz ortogonal más cercana; Liu et al. reportan cerca del doble de eficiencia
de cómputo que AdamW al entrenar modelos de lenguaje
([arXiv 2502.16982](https://arxiv.org/abs/2502.16982)). Los dos caben en unas
pocas líneas de `optim.py`.

## Punto de control: ahora deberías poder…

- [ ] Derivar la pasada hacia atrás de Linear, ReLU y softmax+entropía cruzada, y
      confirmar cada una con una comprobación numérica de gradientes.
- [ ] Explicar la retropropagación como la regla de la cadena aplicada capa por
      capa: caché a la ida y recorrido a la vuelta.
- [ ] Escribir un bucle de entrenamiento por minilotes con división
      entrenamiento/validación y métricas por época, sin framework.
- [ ] Entrenar un MLP hasta una exactitud de prueba ≥85% en FashionMNIST y leer
      sus curvas, sus pesos aprendidos y su matriz de confusión.
- [ ] Implementar y contrastar SGD(+momentum) y Adam.
- [ ] Cargar un conjunto de datos con `datasets.load_dataset` y bajar una copia
      con `hf download`.
- [ ] Explicar por qué `x @ W` en numpy es ~200–500x más rápido que un bucle
      limpio escrito a mano, y por qué los frameworks dependen de kernels de
      tipo BLAS.
- [ ] Detectar el sobreajuste en una curva de entrenamiento/validación y decir
      qué conservaría la parada temprana.

## Siguiente

[Módulo 03](../03-tokenization/README.md): esta red leía píxeles, que ya son
números. Para entrenar con texto primero tienes que convertirlo en ids enteros, y
el módulo 03 construye el tokenizador que lo hace.

## Enlaces

- Documentación de `datasets` de Hugging Face: <https://huggingface.co/docs/datasets>
- Curso de LLM de Hugging Face, capítulo Datasets:
  <https://huggingface.co/learn/llm-course/chapter5>
- Recuadro de rendimiento de Zig: [`zig/PERFORMANCE.md`](./zig/PERFORMANCE.md)
