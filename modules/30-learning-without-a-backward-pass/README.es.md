<!-- i18n: source=README.md sha256=8079d097a0c2 -->
# Módulo 30: Aprender sin pasada hacia atrás

La retropropagación entrena en dos pasadas. La pasada hacia delante calcula cada capa y
guarda lo que calculó; la pasada hacia atrás lleva el error desde la salida hacia abajo,
capa por capa, y usa los valores guardados para convertirlo en un gradiente para cada
peso. El módulo 29 encontró que, en un paso de LoRA sobre SmolLM2-360M, las activaciones
guardadas para la pasada hacia atrás costaban más que el propio modelo congelado, y que
el gradient checkpointing (guardar solo algunas y recalcular el resto) las reducía. Este
módulo hace una sola pregunta:

**¿Cuánto cuesta la retropropagación en memoria, y qué devuelven las reglas que solo van
hacia delante y las reglas locales?**

Entrena una red pequeña de seis maneras y mide qué guarda cada una, lo bien que
aprende y cuánto tarda:

1. **Qué guarda el entrenamiento**: la memoria de cada regla por encima de la simple inferencia, en una red de 2 a 16 capas de profundidad.
2. **Seis reglas en FashionMNIST**: retropropagación, retropropagación con checkpointing, MeZO, forward-forward, Mono-Forward y codificación predictiva (predictive coding), 3 semillas cada una.
3. **Cómo viaja el error de la codificación predictiva**: sus actualizaciones frente a las de la retropropagación, paso a paso y capa por capa.
4. **Al estilo de la biblioteca**: MeZO frente a LoRA con retropropagación en un modelo de lenguaje de 360 millones de parámetros.

Cada número de este README sale de un archivo JSON de [`results/`](results/), escrito
por el script que lo midió. La expectativa de cada experimento se escribió antes de
ejecutarlo, en [`results/expectations.json`](results/expectations.json). Cada sección
dice qué falló; las evaluaciones completas están en las
[notas de laboratorio](#notas-de-laboratorio).

Este es el quinto módulo de la ruta 5, **Cómo funciona el aprendizaje**. Léelo después del
[módulo 29](../29-learning-new-keeping-old/README.md); usa el autograd del
[módulo 01](../01-autograd/README.md), la red para FashionMNIST del
[módulo 02](../02-neural-networks/README.md) y el Adam del
[módulo 14](../14-how-training-finds-a-solution/README.md). Luego, el
[módulo 17](../17-learning-from-preferences/README.md) abre la ruta 6.

**🕹 Interactivo:** [Aprender sin pasada hacia atrás](../../explorables/30-learning-without-a-backward-pass.html):
pon a competir las cinco reglas con dos espirales en tu navegador y mira el medidor de
memoria de cada una; luego arrastra los pasos de inferencia de la codificación predictiva
y mira cómo el error llega a las capas inferiores.

**✅ Cuestionario:** [10 preguntas](../../quizzes/30.html): ponte a prueba cuando hayas leído las cuatro secciones.

## Objetivos

Al terminar podrás:

- decir qué guarda la retropropagación para su pasada hacia atrás, y contarlo para una red y un lote dados;
- escribir un paso de orden cero con dos puntos (MeZO) que no almacena ninguna dirección aleatoria ni ningún gradiente;
- escribir una capa que aprende con un objetivo propio (forward-forward, Mono-Forward);
- escribir los pasos de inferencia y de aprendizaje de la codificación predictiva, y decir por qué su error se desvanece con la profundidad;
- distinguir la memoria que ahorra una regla de aprendizaje de la memoria que cuesta su optimizador;
- leer una afirmación sobre memoria junto con su medidor: tensores vivos, o lo que ocupa el proceso.

## Preparación

Necesitas FashionMNIST, del módulo 02; la sección 4 añade SmolLM2-360M-Instruct y SST-2.
Las secciones 1 a 3 corren en la CPU, la sección 4 en la GPU. Cada script limita su propia
memoria, y puedes leer la lección sin ejecutar nada. Las ejecuciones largas van en tramos
de unos 4.5 minutos. Qué descargar, los tiempos y el pico de memoria están al principio de
[Ejecútalo](#ejecútalo); cómo funciona el límite, en las
[notas de laboratorio](#notas-de-laboratorio). La energía no se midió; el tiempo
transcurrido ocupa su lugar.

## 1 · Qué guarda el entrenamiento

Una capa calcula z = a Wᵀ + b y luego una ReLU. Para obtener el gradiente de W, la
retropropagación necesita la entrada a de la capa, así que la pasada hacia delante la
guarda, en cada capa, hasta que la pasada hacia atrás vuelve a bajar. Esas son las
**activaciones guardadas**: una matriz de lote × anchura por capa. Suma los gradientes (un
número por peso) y, con Adam, dos medias móviles por peso (módulo 14). La inferencia no
necesita nada de eso: solo los pesos y una capa a la vez.

Las seis reglas, tal como las escribe [`src/rules.py`](python/src/rules.py):

| Regla | Con qué actualiza | Qué tiene que guardar durante un paso |
|---|---|---|
| **retropropagación** | el gradiente exacto, de la pasada hacia atrás de autograd | la entrada de cada capa, y luego cada gradiente |
| **checkpointing** (Chen et al., 2016; módulo 29, sección 5) | el mismo gradiente | solo las entradas de √n segmentos; cada segmento vuelve a correr hacia delante durante la pasada hacia atrás |
| **MeZO** (Malladi et al., 2023) | la diferencia de pérdida a lo largo de una dirección aleatoria z: g = (L(θ + εz) − L(θ − εz)) / 2ε, y luego θ ← θ − lr · g · z | nada: z se vuelve a generar desde su semilla cada vez que hace falta |
| **forward-forward** (Hinton, 2022) | cada capa por su cuenta: goodness ("bondad": la media de los cuadrados de sus salidas) alta para una imagen con su etiqueta correcta escrita en los 10 primeros píxeles, baja para la misma imagen con una etiqueta equivocada | una capa, dos veces (etiqueta correcta y equivocada) |
| **Mono-Forward** (Gong et al., 2025) | cada capa por su cuenta: su propia cabeza de 10 clases y su propia entropía cruzada | una capa |
| **codificación predictiva** (Whittington y Bogacz, 2017) | cada capa guarda un valor que puede diferir de lo que predice la capa de abajo; los valores se asientan durante T pasos, y luego cada peso reduce el error de su propia capa | un valor y un error por cada capa |

MeZO, forward-forward y Mono-Forward nunca envían nada hacia atrás a través de la red: dos
de ellas sí calculan un gradiente, pero dentro de una sola capa. La codificación predictiva
también envía errores hacia abajo, con pasos locales en lugar de una sola pasada.

**La medición.** [`src/memory.py`](python/src/memory.py) construye una copia más ancha de la
red de la sección 2 (capas ocultas de 1 024, un lote de 2 048 imágenes aleatorias), da tres
pasos de entrenamiento y lo repite en un proceso nuevo para cada regla con 2, 4, 8 y 16
capas ocultas. Dos medidores:

- **tensores vivos**: un modo de despacho (dispatch mode) de torch ve cada tensor que se
  crea, desde el primer peso hasta el final del último paso, y lleva la cuenta de los bytes
  que siguen vivos; su pico es lo que la regla necesita. Es el gemelo en CPU de
  `torch.cuda.max_memory_allocated`. Una prueba lo comprueba con tensores conocidos.
- **proceso entero**: el pico de memoria residente que vio el sistema operativo, que suma el
  propio torch y la memoria que el asignador de C conservó después de usarla.

El número de cada regla es su pico menos el de un proceso que solo hace inferencia a la
misma profundidad (pesos, lote, una pasada hacia delante).

![Memoria por encima de la inferencia según la profundidad; las barras con 16 capas ocultas](figures/memory.png)

| Memoria por encima de la inferencia, MiB (tensores vivos) | 2 capas | 4 | 8 | 16 | proporción de la retropropagación con 16 |
|---|---|---|---|---|---|
| retropropagación | 22.3 | 54.3 | 118.3 | 246.4 | 100% |
| checkpointing | 22.3 | 46.3 | 98.3 | 198.4 | 81% |
| MeZO | 0.0 | 0.0 | 0.0 | 0.0 | 0% |
| forward-forward | 79.2 | 96.2 | 128.2 | 192.3 | 78% |
| Mono-Forward | 35.6 | 52.7 | 85.2 | 150.2 | 61% |
| codificación predictiva | 56.3 | 118.4 | 246.4 | 502.5 | 204% |
| retropropagación, SGD simple | 8.0 | 24.0 | 56.0 | 120.0 | 49% |
| Mono-Forward, SGD simple | 21.3 | 22.3 | 22.4 | 22.7 | 9% |

Con 16 capas ocultas los pesos ocupan 63 MiB, así que los dos búferes de Adam ocupan
126 MiB, y la entrada guardada de una capa ocupa 8 MiB.

Lo que muestran los medidores:

- **MeZO guarda exactamente lo que guarda la inferencia**, 0 MiB más a cualquier
  profundidad: todo su costo son los pesos y una capa a la vez. El trozo de z que genera
  para una matriz de pesos es más pequeño que la salida de capa que la pasada hacia delante
  guarda de todos modos.
- **El optimizador es la mitad de la factura de la retropropagación.** Con 16 capas, la
  retropropagación guarda 246 MiB por encima de la inferencia; con SGD simple en lugar de
  Adam, 120. La retropropagación con SGD crece en la entrada de una capa por cada capa, unos
  8 MiB cada una: activaciones guardadas, nada más.
- **Mono-Forward con SGD es plana**: 21 MiB con 2 capas, 23 con 16. Eso es lo que se gana con
  ser local. Con Adam, sus dos búferes por peso se comen esa ventaja: 150 MiB con 16 capas.
- **El checkpointing ahorra menos de lo esperado.** Lo que autograd guarda para la pasada
  hacia atrás baja de 194 MiB (entre ellos los propios pesos, que la inferencia también
  guarda) a 38 MiB (solo las entradas de 4 segmentos) con 16 capas, pero el pico se desplaza
  al final de la pasada hacia atrás, donde todos los gradientes y los búferes de Adam
  coinciden: 198 MiB, el 81% de la retropropagación.
- **La codificación predictiva es la que más cuesta**: 502 MiB con 16 capas, 2.0 veces la
  retropropagación. Guarda un valor y un error por cada capa, más los gradientes y Adam.
- **El medidor del proceso** marca hasta 80 MiB más que el de tensores vivos (MeZO alrededor
  de 1 MiB, la retropropagación 78 con 16 capas) y ordena las seis reglas igual. Solo la
  retropropagación con SGD simple y Mono-Forward con Adam cambian de lugar: 183 y 166 MiB.

De las expectativas escritas antes de esta ejecución, dos fallaron, y las dos enseñan algo.
Forward-forward (78%) y Mono-Forward (61%) necesitaron más del 60% de la memoria adicional de
la retropropagación, por los búferes de Adam. La codificación predictiva necesitó
alrededor del doble que la retropropagación, no más o menos lo mismo. Las filas con SGD
simple se añadieron después, para separar el optimizador de la regla
([notas de laboratorio](#notas-de-laboratorio)).

## 2 · Seis reglas en FashionMNIST

Una misma red para las seis, la del módulo 02 a mayor escala: 784 → 256 → 256 → 256 → 10,
ReLU, inicialización de He. Las 60 000 imágenes de entrenamiento, lotes de 64, 20 épocas,
evaluada con las 10 000 imágenes de prueba después de cada época; 3 semillas. Los ajustes se
fijaron tras unas ejecuciones piloto cortas, evaluadas con las últimas 10 000 imágenes de entrenamiento,
nunca con el conjunto de prueba (todas en `results/expectations.json`):

| Regla | Optimizador | Otros ajustes |
|---|---|---|
| retropropagación, checkpointing | Adam, tasa 10⁻³ | checkpointing en 3 segmentos |
| MeZO | SGD simple, tasa 2 × 10⁻⁴ | ε = 10⁻³; una dirección por paso |
| forward-forward | Adam, 3 × 10⁻³ | umbral θ = 2; clasifica probando las 10 etiquetas y sumando la goodness |
| Mono-Forward | Adam, 10⁻³ | clasifica con la cabeza de la última capa |
| codificación predictiva | Adam, 10⁻³ | T = 20 pasos de inferencia de tamaño γ = 0.1; clasifica con la pasada hacia delante normal |

![Exactitud de prueba por época; exactitud frente a segundos por época](figures/race.png)

| Regla | Exactitud de prueba tras 20 épocas, media | por semilla | mejor época, media | segundos por época | × retropropagación |
|---|---|---|---|---|---|
| retropropagación | 88.9% | 89.3, 88.6, 88.8 | 89.4% | 1.13 | 1.00 |
| checkpointing | 88.9% | 89.3, 88.6, 88.8 | 89.4% | 1.56 | 1.38 |
| MeZO | 10.0% | 10.0, 10.0, 10.0 | 69.8% | 8.69 | 7.69 |
| forward-forward | 84.6% | 85.0, 83.7, 85.2 | 85.1% | 1.08 | 0.96 |
| Mono-Forward | 88.2% | 88.3, 87.4, 88.9 | 89.4% | 0.77 | 0.68 |
| codificación predictiva | 84.3% | 85.1, 82.8, 84.9 | 86.2% | 4.33 | 3.83 |

Lo que muestran las ejecuciones:

- **El checkpointing da la misma red que la retropropagación**, hasta el último dígito de
  cada semilla, en 1.38 veces el tiempo: calcula el mismo gradiente, pero ejecuta cada
  segmento hacia delante dos veces.
- **Mono-Forward queda a no más de 0.7 puntos de la retropropagación**, y es la más rápida:
  cada capa hace un pequeño producto de matrices adicional para su cabeza y nada de la pasada
  hacia atrás a través de la pila.
- **Forward-forward y la codificación predictiva quedan unos 4.5 puntos por debajo.**
  Forward-forward también paga al clasificar: diez pasadas hacia delante por imagen, una por
  etiqueta. El entrenamiento de la codificación predictiva es irregular: su energía da saltos
  y su exactitud cae hasta 13 puntos en épocas sueltas, así que su última época queda
  1.9 puntos por debajo de la mejor.
- **MeZO divergió con todas las semillas.** Subió hasta cerca del 70% hacia la época 10 (mejor
  valor 69.8% de media, en las épocas 11, 10 y 8); luego su pérdida creció y se volvió NaN
  (not a number, "no es un número") en las épocas 16, 16 y 17; a partir de ahí la red responde
  una sola clase para todas las imágenes, 10%.

**Por qué MeZO deriva.** Cada paso mueve los pesos en lr · g · z, y z contiene un número
aleatorio de tamaño cercano a 1 para cada uno de los 335 114 pesos. La mayor parte de ese paso
es ruido, porque g mide la pendiente a lo largo de una sola dirección; tras muchos pasos el
ruido se acumula y los pesos crecen. Una ejecución de seguimiento con la mitad de la tasa,
10⁻⁴, duró 40 épocas con 3 semillas. Ninguna divergió. Terminaron entre el 74.3% y el 74.8%,
todavía 14 puntos por debajo de la retropropagación, y la norma de los pesos (la longitud
de su vector) creció en cada época, alrededor de un tercio en total: la deriva sigue ahí, solo que
más lenta ([notas de laboratorio](#notas-de-laboratorio): esta ejecución se hizo después de
la divergencia).

De las expectativas escritas antes de estas ejecuciones, las fallidas son las que más dicen.
La codificación predictiva quedó 4.6 puntos por debajo de la retropropagación, no a 1.5
o menos. MeZO divergió en lugar de llegar al 65–80%. La codificación predictiva, Mono-Forward
y forward-forward fueron más rápidas de lo esperado. La evaluación completa está en las
[notas de laboratorio](#notas-de-laboratorio).

**Qué muestra esto y qué no.** Una red pequeña, un conjunto de datos, una configuración por
regla, elegida con ejecuciones piloto cortas; cada regla podría ir mejor con más ajuste, y la
retropropagación fue la que menos recibió. Los tiempos vienen de una CPU compartida. Muestra
que a este tamaño dos reglas locales quedan a pocos puntos de la retropropagación, y que la
regla de orden cero necesita cuidados que la retropropagación no necesita.

## 3 · Cómo viaja el error de la codificación predictiva

La codificación predictiva sustituye la pasada hacia atrás por un proceso de
asentamiento. Se parte de la pasada hacia delante, donde el valor de cada capa es igual
a su predicción y todos los errores son cero. Se fija la etiqueta arriba: ahora solo la capa
superior tiene error. En cada paso de inferencia, cada valor se mueve para bajar la energía

  F = Σ ½‖x_l − μ_l‖² + entropía cruzada en la capa superior,

lo que mueve un poco la capa que está justo debajo del error, lo que crea un error ahí, y así
hacia abajo. [`src/credit.py`](python/src/credit.py) toma dos redes con sus pesos iniciales y
256 imágenes de prueba, ejecuta 200 pasos de inferencia y, después de cada uno, compara la
actualización que recibiría cada matriz de pesos con el gradiente de la retropropagación, en
dirección (el coseno: 1 cuando apuntan al mismo lado, 0 cuando no guardan relación) y en
tamaño.

![Coseno y tamaño de la actualización de cada capa frente a la de la retropropagación, a lo largo de 200 pasos de inferencia](figures/credit.png)

| 8 capas ocultas, tras T pasos | matriz de pesos más baja | 4.ª | 8.ª | salida |
|---|---|---|---|---|
| T = 1 | — | — | cos 1.00, tamaño 0.1 | cos 1.00, tamaño 1 |
| T = 5 | — | cos 1.00, tamaño 1e-05 | cos 0.96, tamaño 0.3 | cos 0.97, tamaño 0.9 |
| T = 10 | cos 0.78, tamaño 1e-07 | cos 0.96, tamaño 0.0006 | cos 0.92, tamaño 0.5 | cos 0.93, tamaño 0.9 |
| T = 20 | cos 0.91, tamaño 4e-05 | cos 0.87, tamaño 0.005 | cos 0.85, tamaño 0.7 | cos 0.86, tamaño 0.9 |
| T = 50 | cos 0.80, tamaño 0.002 | cos 0.78, tamaño 0.03 | cos 0.72, tamaño 0.8 | cos 0.74, tamaño 0.9 |
| T = 200 | cos 0.78, tamaño 0.05 | cos 0.68, tamaño 0.2 | cos 0.50, tamaño 0.9 | cos 0.57, tamaño 1 |

Lo que muestran las ejecuciones:

- **El error baja una capa por paso**, exactamente: en la red de 8 capas ocultas, la matriz de
  pesos más baja recibe su primera actualización distinta de cero en el paso 8, la siguiente en
  el 7, y así sucesivamente (una prueba lo comprueba en las dos redes).
- **Llega apuntando en la dirección correcta, y diez veces más pequeño en cada capa que
  baja.** Al llegar, la actualización de una capa tiene coseno 1.00 con el gradiente de la
  retropropagación en las seis matrices superiores, y un tamaño de γ^k = 0.1^k respecto a él,
  k capas por debajo de la superior, con un margen del 1% en las siete superiores.
- **Abajo, float32 lo ahoga.** Las dos más bajas deberían llegar con 10⁻⁷ y 10⁻⁸ del tamaño de
  la retropropagación; un cambio tan pequeño en un valor cercano a 1 está en el límite de
  resolución de float32 (alrededor de 10⁻⁷) o por debajo, así que lo que llega es redondeo:
  tamaños 6 × 10⁻⁸ y 1 × 10⁻⁹, cosenos 0.73 y 0.02. La más baja no apunta en la dirección
  correcta (por encima de 0.95) hasta el paso 12.
- **Después deriva.** A medida que los valores se asientan, la red que describen se aleja de
  aquella cuyo gradiente calcula la retropropagación, y los cosenos caen:
  a 0.50–0.78 en el paso 200, en la red de 8 capas ocultas.

Este es el problema de profundidad de la codificación predictiva que atacan los artículos
recientes: el error decae geométricamente mientras baja (ePC, Goemaere et al., 2025, lo llama
decaimiento exponencial de la señal en la simulación digital), μPC (Innocenti et al., 2025)
reescala la red para que se puedan entrenar 128 capas, y PC-ALM (Seely, 2026) añade un
multiplicador por capa para que el crédito se reparta por igual. Con Adam, que reescala el paso
de cada peso según su propia historia, las actualizaciones diminutas siguen moviendo las capas
inferiores; por eso las tres capas ocultas de la sección 2 llegan a entrenarse.

De las expectativas escritas antes de esta ejecución, falló una parte. Al llegar, el coseno
estaba por encima de 0.95 en siete de las nueve matrices de pesos, pero no en las dos más
bajas: el caso de float32 de arriba ([notas de laboratorio](#notas-de-laboratorio)).

## 4 · Al estilo de la biblioteca: MeZO frente a LoRA en un modelo de lenguaje

MeZO se creó para este caso: hacer fine-tuning (ajuste fino) de un modelo de lenguaje grande
con la memoria de la inferencia. [`src/library.py`](python/src/library.py) toma
SmolLM2-360M-Instruct en float32 sobre MPS y lo convierte en un clasificador de sentimiento con
el propio prompt de MeZO para SST-2 (frases de críticas de cine, cada una etiquetada como
positiva o negativa): "*sentence* It was", donde *sentence* es la frase; luego se comparan las
puntuaciones que el modelo da a " great" y a " terrible". Entrenamiento: 1 000 frases de
entrenamiento (500 por etiqueta), lotes de 16, la entropía cruzada entre las dos opciones.
Evaluación: las 872 frases de validación.

- **LoRA, retropropagación** (módulo 06): los pesos del modelo quedan congelados y solo se
  entrenan unas matrices pequeñas de rango bajo que se suman a algunos de ellos; aquí,
  adaptadores de rango 8 en las proyecciones de consulta y valor de la atención (819 200 pesos
  entrenables), AdamW con 3 × 10⁻⁴, 300 pasos, cada lote en dos mitades de 8 para reducir a la
  mitad las activaciones guardadas.
- **MeZO, todos los pesos**: los 362 millones de pesos, tasa 10⁻⁵, ε = 10⁻³, 2 000 pasos. Toda
  su ejecución se guarda como 2 000 pares (semilla, g), 166 KB en
  [`results/library/mezo_steps.jsonl`](results/library/mezo_steps.jsonl): al volver a
  aplicarlos sobre el modelo descargado se reconstruyen los pesos entrenados, con una
  perturbación por paso y ninguna pasada hacia delante. Los tramos lo usan para reanudar.

![Exactitud de validación frente a pasos; pico de memoria en la GPU](figures/library.png)

| | Pasos | Exactitud de validación | Segundos por paso | Tensores vivos, pico | Driver de Metal, pico |
|---|---|---|---|---|---|
| sin entrenar | 0 | 52.3% | | | 2.48 GB |
| LoRA, retropropagación | 300 | 91.5% | 0.71 | 2.61 GB | 3.02 GB |
| MeZO, todos los pesos | 2,000 | 75.7% | 0.99 | 1.36 GB | 2.52 GB |

Lo que muestran las ejecuciones:

- **LoRA aprende en unas decenas de pasos**: 88.3% tras 50, 91.5% tras 300, desde un 52.3% sin
  entrenar (antes del entrenamiento, el modelo apenas prefiere la palabra correcta).
- **MeZO aprende, lento y constante**: 68.1% tras 250 pasos, 75.7% tras 2 000, y sigue subiendo.
  Nunca alcanzó la exactitud final de LoRA; al ritmo de sus últimos 1 000 pasos, unos 4 puntos
  por cada 1 000, necesitaría unos 4 000 más, si el ritmo se mantuviera.
- **Su memoria es la de la inferencia**: el driver de Metal (lo que el driver de la GPU de Apple
  retiene para el proceso; aquí, un GB son 2³⁰ bytes) tenía 2.52 GB en el pico de MeZO, frente a 2.48 GB en la evaluación
  del modelo sin entrenar, con lotes de 32, y 3.02 GB con LoRA, aun con el lote de LoRA partido
  en dos mitades. Es el 83% de lo de LoRA. La columna de tensores vivos no es una comparación
  justa aquí: se lee entre operaciones, cuando la pasada hacia delante sin gradientes de MeZO ya
  liberó sus activaciones pero las de LoRA siguen guardadas.
- **Cada paso de MeZO cuesta unas 1.4 veces un paso de LoRA** (0.99 s frente a 0.71 s, ambos
  contando sus evaluaciones): dos pasadas hacia delante y cuatro pasadas de números aleatorios
  sobre 362 millones de pesos, frente a dos mitades de 8, cada una con una pasada hacia delante
  y otra hacia atrás; la pasada hacia atrás recorre todas las capas, pero solo produce
  gradientes para los pesos de los adaptadores.

Aquí la diferencia de memoria es pequeña, porque LoRA ya congela los pesos: no tiene gradientes
ni búferes de Adam para los 362 millones, solo para sus adaptadores. El argumento de la
memoria a favor de MeZO vale frente al fine-tuning completo, que este módulo no ejecutó.

La expectativa escrita antes de esta ejecución falló en la memoria. MeZO ocupó el 83% del pico
del driver con LoRA, no el 70% o menos. Las partes sobre exactitud se cumplieron
([notas de laboratorio](#notas-de-laboratorio)).

## Qué afirman los artículos

| Artículo | Afirmación | Lo visto aquí |
|---|---|---|
| Malladi et al., 2023 (MeZO) | hace fine-tuning con la memoria de la inferencia, hasta 12 veces menos que la retropropagación; exactitud comparable | memoria: sí, 0 MiB por encima de la inferencia; exactitud: mucho más lenta por paso, e inestable desde cero |
| Katti et al., 2025 (orden cero en el dispositivo) | con MeZO caben modelos más grandes en el límite de memoria de un dispositivo, si se le da suficiente tiempo transcurrido | el mismo intercambio: MeZO ocupó el 83% de la memoria de GPU de LoRA y llegó al 75.7% frente al 91.5%, en más pasos |
| Inoue et al., 2026 (perturbación de pesos) | alrededor del 97% en MNIST con lotes grandes, pero 90.2% frente al 97.4% de la retropropagación con menos de 10 épocas | no se ejecutó; con lotes de 64, MeZO tocó techo aquí cerca del 70% en FashionMNIST |
| Hinton, 2022 (forward-forward) | dos pasadas hacia delante sustituyen a la pasada hacia delante y a la pasada hacia atrás | 4.3 puntos por debajo de la retropropagación; diez pasadas para clasificar |
| Gong et al., 2025 (Mono-Forward) | supera a forward-forward; 31% de la memoria de la retropropagación en MLP-Mixers | supera a forward-forward, cerca de la retropropagación; la ganancia de memoria depende del optimizador |
| Li et al., 2025 (NoProp) | cada bloque aprende por su cuenta a eliminar el ruido de una etiqueta ruidosa, sin pasada hacia delante ni hacia atrás por toda la red; probado en MNIST y CIFAR | no se ejecutó |
| Millidge et al., 2020; Whittington y Bogacz, 2017 | la codificación predictiva se aproxima a los gradientes de la retropropagación solo con reglas locales | sí al llegar; después, la deriva y el decaimiento de la sección 3 |
| Pinchetti et al., 2024 (PCX) | un benchmark de codificación predictiva que señala como principal problema abierto escalar a redes más grandes y profundas | una causa del problema de profundidad, medida |
| Innocenti et al., 2025 (μPC); Goemaere et al., 2025 (ePC); Seely, 2026 (PC-ALM) | tres arreglos para el problema de profundidad: reescalar, una variable nueva, un multiplicador por capa | no se ejecutó |

## Ejecútalo

```bash
cd modules/30-learning-without-a-backward-pass/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| `zalando-datasets/fashion_mnist`, revisión `531be5e2` | 34 MB | caché de Hugging Face, en la primera ejecución (la revisión fijada en el módulo 02) |
| `HuggingFaceTB/SmolLM2-360M-Instruct`, revisión `a10cc151` | 724 MB | caché de Hugging Face, solo la sección 4 (la revisión fijada en el módulo 29) |
| `stanfordnlp/sst2`, revisión `8d51e7e4` | 3 MB | caché de Hugging Face, solo la sección 4 (la revisión fijada en el módulo 11) |

Las secciones 1 a 3 corren en la CPU, con 4 hilos. La sección 4 corre en la GPU de Apple
silicon a través de MPS.

Las ejecuciones largas van en tramos de unos 4.5 minutos (cuando se agota su presupuesto, un
tramo termina la época o el paso en curso), y cada uno sigue donde se quedó el anterior. Cada
script registra su tiempo y su pico de memoria:

| Script | Minutos | Pico de RSS | Pico del driver de Metal |
|---|---|---|---|
| `src/memory.py`, 36 procesos nuevos | 2.31 | 0.95 GB (el proceso hijo más grande) | 0 (CPU) |
| `src/train.py`, 11 tramos | 48 en total, tramo más largo 4.63 | 0.66 GB | 0 (CPU) |
| `src/credit.py` | 0.03 | 1.19 GB | 0 (CPU) |
| `src/library.py`, LoRA y MeZO, 16 tramos | 64 en total, tramo más largo 4.01 | 2.4 GB | 3.02 GB |

Medido en un Apple M5 con 16 GB, Python 3.12, torch 2.14.1, mientras otros trabajos compartían
la máquina: toma los tiempos como aproximados.

Reconstruye las figuras y los datos del explorable a partir de los JSON guardados en el
repositorio, sin entrenar nada:

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

La sección 1 (unos 2.5 minutos) y la sección 3 (segundos):

```bash
uv run python src/memory.py --figures
```

```bash
uv run python src/credit.py --figures
```

La sección 2, en tramos de unos 4.5 minutos (unos 48 minutos en total); ejecútala hasta que
imprima `"remaining": 0` y luego haz el resumen. Borra `results/runs/` para empezar de nuevo.

```bash
uv run python src/train.py
```

```bash
uv run python src/train.py --figures
```

La sección 4, en Apple silicon: el modelo sin entrenar una vez, luego cada brazo hasta que
imprima `"remaining": 0`, luego el resumen. Borra `results/library/` para empezar de nuevo.

```bash
uv run python src/library.py base
```

```bash
uv run python src/library.py lora
```

```bash
uv run python src/library.py mezo
```

```bash
uv run python src/library.py summary
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar, y corre
en segundos en la CPU.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_mezo.py`**: escribe la perturbación de MeZO y su estimación con dos puntos,
  con z generada desde una semilla y nunca almacenada. Promédiala sobre 1 a 10 000 direcciones
  en una función cuadrática de 20 pesos y mira cómo sube el coseno con el gradiente verdadero
  (0.18 con una dirección). La prueba la compara con `src/rules.py`.
- **(b) `exercise_b_mono_forward.py`**: escribe a mano la pérdida y los gradientes de una capa de
  Mono-Forward, y luego entrena la red 2 épocas. Predice primero qué capa oculta tiene la
  cabeza que mejor puntúa en el conjunto de prueba.
- **(c) `exercise_c_pc.py`**: escribe el gradiente de la energía de la codificación predictiva
  respecto a cada valor oculto. Predice primero tras cuántos pasos empieza a moverse la
  primera de cinco capas ocultas. La prueba lo compara con `src/rules.py`, que `tests/test_rules.py`
  compara a su vez con autograd.

## Pruebas

```bash
uv run pytest
```

24 pruebas, unos segundos, sin entrenamiento y sin ningún modelo. Comprueban cada gradiente
escrito a mano frente a autograd, el checkpointing frente a la retropropagación hasta el último
bit, la estimación de MeZO frente a la pendiente exacta a lo largo de su dirección, la
codificación predictiva frente a la retropropagación al llegar, el medidor de tensores vivos con
tensores conocidos, nuestras soluciones frente a `src/`, los resultados guardados en el repositorio
frente al presupuesto del portátil y entre sí, y el explorable frente a los resultados.

## Para ir más lejos

- Dale a MeZO una planificación: haz decaer su tasa, o añade weight decay (decaimiento de pesos)
  para contener la norma de los pesos. ¿Pasa del 75% sin divergir?
- Promedia la estimación de MeZO sobre varias direcciones por paso (n = 4, 16): cada paso cuesta
  n veces más pasadas hacia delante; ¿llega a una exactitud dada en menos tiempo?
- Ejecuta la codificación predictiva en float64 y mira si la actualización de la capa más baja
  llega apuntando en la dirección correcta en el paso 8.
- Entrena la red de 8 capas ocultas con codificación predictiva y con retropropagación unas pocas
  épocas: ¿cuánta exactitud cuesta el decaimiento de la sección 3?
- Usa Mono-Forward en una cabeza lo bastante pequeña para un teléfono, sobre un codificador
  congelado: el caso en que la memoria es fija y pequeña.

## Punto de control: ahora deberías poder…

- decir qué guarda la retropropagación para su pasada hacia atrás, y cómo el checkpointing cambia esa memoria por cómputo;
- escribir el paso de MeZO y decir por qué no necesita memoria más allá de la inferencia;
- decir por qué Adam puede ocultar la memoria que ahorra una regla local;
- decir cómo llega el error de la codificación predictiva a una capa k pasos por debajo de la superior, y qué tamaño tiene cuando llega;
- nombrar el costo que paga cada regla a cambio: tiempo, exactitud, estabilidad o memoria;
- leer una cifra de uso de memoria y preguntar qué medidor lo produjo.

## Siguiente

**La ruta 5 de un vistazo.** *¿Qué le hace el entrenamiento a una red, y cuánto cuesta?* El
módulo 14 encontró que, con weight decay, un modelo generalizó unas 45 veces más tarde de lo que
memorizó, y que sin él no generalizó en absoluto en 20 000 pasos. El módulo 15 encontró que el
entrenamiento baja la dimensión intrínseca en cada capa del MLP del módulo 02: entre 8.5 y 10.2 en
la capa oculta, frente a entre 13 y 16 para los píxeles y para la misma red sin entrenar. También
encontró que una CKA alta entre dos redes solo significa algo al lado de un par sin entrenar. El
módulo 16 encontró que un JEPA sin stop-grad colapsa en menos de seis segundos. El módulo 29
encontró que la KL en el texto nuevo no predice el olvido de un método a otro; la KL en el texto
viejo, sí. Este módulo encontró que el optimizador es la mitad de la factura de memoria de la
retropropagación, y que cada una de las otras reglas paga un costo propio: tiempo, exactitud,
estabilidad o memoria.

Todo junto: entrenar es un camino que eligen el optimizador y el weight decay (14). Da otra forma
a lo que contiene cada capa (15). Lo que conserva depende de lo que pide la pérdida (16). Aprender
algo nuevo aleja al modelo de lo que sabía, y rápido (29). Y la pasada hacia atrás que lo mueve
todo guarda una memoria que crece con la profundidad (30).

El [módulo 17](../17-learning-from-preferences/README.md) abre la ruta 6. Conserva la KL del
módulo 29 respecto a un modelo de partida, ahora como penalización: DPO aprende de elecciones
entre dos respuestas mientras un término KL lo mantiene cerca del modelo del que partió.

## Enlaces

- Chen et al., [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174) (2016), checkpointing
- Malladi et al., [Fine-Tuning Language Models with Just Forward Passes](https://arxiv.org/abs/2305.17333) (2023), MeZO
- Katti et al., [On-Device Fine-Tuning via Backprop-Free Zeroth-Order Optimization](https://arxiv.org/abs/2511.11362) (2025)
- Inoue et al., [Approaching Backpropagation Accuracy with Weight Perturbation on MNIST](https://arxiv.org/abs/2610.21665) (2026)
- Hinton, [The Forward-Forward Algorithm: Some Preliminary Investigations](https://arxiv.org/abs/2212.13345) (2022)
- Gong et al., [Mono-Forward: Revisiting Forward-Forward through Objective-Locality Decomposition](https://arxiv.org/abs/2501.09238) (2025)
- Li et al., [NoProp: Training Neural Networks without Full Back-propagation or Full Forward-propagation](https://arxiv.org/abs/2503.24322) (2025)
- Whittington y Bogacz, An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity, *Neural Computation* 29 (2017)
- Millidge et al., [Predictive Coding Approximates Backprop along Arbitrary Computation Graphs](https://arxiv.org/abs/2006.04182) (2020)
- Pinchetti et al., [Benchmarking Predictive Coding Networks -- Made Simple](https://arxiv.org/abs/2407.01163) (2024), PCX
- Innocenti et al., [μPC: Scaling Predictive Coding to 100+ Layer Networks](https://arxiv.org/abs/2505.13124) (2025)
- Goemaere et al., [ePC: Fast and Deep Predictive Coding in Digital Simulation](https://arxiv.org/abs/2505.20137) (2025)
- Seely, [Augmented Lagrangian Predictive Coding](https://arxiv.org/abs/2605.31022) (2026), PC-ALM
- [zalando-datasets/fashion_mnist](https://huggingface.co/datasets/zalando-datasets/fashion_mnist) · [stanfordnlp/sst2](https://huggingface.co/datasets/stanfordnlp/sst2) · [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) · [PEFT](https://github.com/huggingface/peft)

## Notas de laboratorio

### La protección del portátil

Cada script importa `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5`, como en todos los módulos, y limita torch a 4 hilos. Los
tiempos y el pico de memoria están al principio de [Ejecútalo](#ejecútalo).

**La energía no se midió.** El plan era medir los julios por ejecución con `powermetrics`, que
necesita permisos de administrador; estas ejecuciones se hicieron sin ellos. El tiempo
transcurrido ocupa su lugar.

### Sección 1: lo que esperábamos

Las dos filas con SGD simple se añadieron después de la primera medición, para separar el
optimizador de la regla; no estaban en las expectativas.

**Escrito antes de la ejecución**: con 16 capas, MeZO, forward-forward y Mono-Forward necesitan
cada una como máximo el 60% de la memoria adicional de la retropropagación, y MeZO la que menos
(E7); el checkpointing se mantiene más de un 10% por encima de Mono-Forward (E8); la codificación
predictiva difiere de la retropropagación en un 30% como máximo a cualquier profundidad (E9). MeZO la que
menos, cumplida (0%). Forward-forward 78% y Mono-Forward 61%: las dos pasan del 60%, fallida, por los
búferes de Adam. E8 cumplida: el checkpointing está un 32% por encima de Mono-Forward. E9
fallida: la codificación predictiva necesita alrededor del doble que la retropropagación, no más
o menos lo mismo.

### Sección 2: la ejecución de seguimiento de MeZO

**Ejecución de seguimiento, añadida después de la divergencia** (no forma parte de la comparación fijada de antemano;
su expectativa se escribió antes): la misma regla con la mitad de la tasa, 10⁻⁴, 40 épocas, 3
semillas, registrando la norma de los pesos. Ninguna semilla divergió. Llegaron a entre el
71.3% y el 73.5% en la época 20 y a entre el 74.3% y el 74.8% en la época 40 (media 74.6%; mejores
épocas, de 74.9% a 75.9%), todavía 14 puntos por debajo de la retropropagación y subiendo
despacio. La norma de los pesos creció en cada época con cada semilla, de 39.7 a entre 51.9 y
53.2, alrededor de un tercio más: la deriva sigue ahí, solo que más lenta. La expectativa (sin
divergencia; del 68% al 76% al final; norma creciente en cada época) se cumplió. La ejecución
de 100 épocas fijada de antemano, semilla 0 con la tasa fijada de antemano, repitió hasta el último dígito la
ejecución de 20 épocas de la semilla 0 (mismas semillas) y se quedó en NaN desde la época 16
hasta el final.

### Sección 2: lo que esperábamos

**Escrito antes de las ejecuciones** (E1–E6): retropropagación 88–90%, cumplida (88.9%);
checkpointing idéntico, cumplida, en 1.0–1.5 veces el tiempo, 1.38, cumplida; Mono-Forward a no más
de 2 puntos, cumplida; codificación predictiva a no más de 1.5, fallida (4.6 puntos);
forward-forward 3–8 puntos por debajo de la retropropagación y por debajo de Mono-Forward,
cumplida; MeZO 65–80% tras 20 épocas y por debajo del 85% tras 100, fallida (divergió; por debajo
del 85% solo en el sentido trivial); codificación predictiva en 4–10 veces el tiempo de la
retropropagación, fallida por ser más rápida (3.83); MeZO en 3–10 veces, cumplida (7.7);
Mono-Forward y forward-forward en 1–3 veces, fallidas las dos
por ser más rápidas (0.68 y 0.96).

### Sección 3: lo que esperábamos

**Escrito antes de la ejecución** (E12): la actualización de la capa situada k por debajo de la
superior es cero durante los primeros k pasos, cumplida; al llegar, su coseno con la de la
retropropagación está por encima de 0.95, cumplida en siete de nueve matrices y fallida en las dos
más bajas (0.02 y 0.73); el tamaño de la más baja, por debajo del 1% del de la retropropagación a
los 20 pasos, cumplida (3.9e-05).

### Sección 4: las ejecuciones piloto y lo que esperábamos

Las ejecuciones piloto que fijaron la tasa de MeZO se evaluaron con 300 frases de entrenamiento
ajenas a las 1 000 (todas en `results/expectations.json`); la primera, con 10⁻⁶, se movió 1 punto en 100 pasos.

**Escrito antes de la ejecución** (E11): el pico de memoria de MeZO, como máximo el 70% del de
LoRA; LoRA, al menos el 88% en 300 pasos como máximo; MeZO, al menos 3 puntos por encima del modelo sin
entrenar en 2 000 pasos como máximo, pero por debajo de LoRA. LoRA con el 88% o más, cumplida (88.3% en el
paso 50); MeZO más de 3 puntos arriba, cumplida (+23.4), y por debajo de LoRA, cumplida; la memoria
de MeZO como máximo el 70% de la de LoRA, fallida: 83% según el pico del driver.
