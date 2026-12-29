<!-- i18n: source=README.md sha256=4cc965305fad -->
# Módulo 20: Aprendizaje en contexto

Un modelo de lenguaje puede captar una tarea a partir de unos pocos ejemplos en su
prompt, sin ningún cambio en sus pesos. Eso es el **aprendizaje en contexto** (in-context
learning). Este módulo construye a mano el caso más limpio: un transformer pequeño que
aprende a ajustar una recta (en cinco dimensiones) a los pares (x, y) de su prompt. Luego
pregunta cuánto se acerca a la respuesta de los manuales, qué aspecto tiene por dentro y
qué da la misma idea en un modelo de lenguaje real. Cuatro secciones, cada una con una
figura y sus números al lado:

1. **Un transformer que hace regresión en contexto**: 2 bloques, entrenados con prompts de hasta 20 pares, x en 5 dimensiones.
2. **Su error frente a cuatro reglas clásicas**: mínimos cuadrados, ridge, 3 vecinos más cercanos, un paso de gradiente; con un control.
3. **¿Se parece una capa a un paso de gradiente?** Dos lecturas del interior de la red: una demostración, no una medición.
4. **Al estilo de la biblioteca**: clasificar sentimiento en few-shot (con pocos ejemplos) con SmolLM2-360M-Instruct en SST-2, con 0, 1, 4 y 8 ejemplos.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió.

Este es el segundo módulo de la ruta 7, **Escala y contexto**. El siguiente módulo
sugerido es el [módulo 22](../22-reasoning-at-test-time/README.md), sobre razonar en
tiempo de prueba; después, el módulo 34 y luego el módulo 21.

**🕹 Interactivo:** [Aprendizaje en contexto](../../explorables/20-in-context-learning.html):
coloca puntos y mira cómo se mueven juntas la predicción de una red entrenada y la recta de
mínimos cuadrados (la red se ejecuta en la página); recorre las curvas de error, la
demostración del paso de gradiente y los prompts few-shot.

**✅ Cuestionario:** [10 preguntas](../../quizzes/20.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- montar una regresión en contexto: la disposición del prompt, la máscara causal, una pérdida en cada posición;
- calcular mínimos cuadrados, ridge, k vecinos más cercanos y un paso de gradiente para un prompt, y decir cuál es mejor y cuándo;
- diseñar un control que solo puede fallar por un bug, y leerlo;
- leer los "pesos implícitos" de una red entrenada y sondear sus capas, y decir qué puede mostrar eso y qué no;
- puntuar un prompt few-shot en un modelo de lenguaje causal a partir de dos logits del token siguiente, con un intervalo.

## 1 · Un transformer que hace regresión en contexto

Cada prompt es una tarea. Saca w de N(0, I₅), luego 21 puntos x de N(0, I₅), y pon
y = w · x, sin ruido. Dale los puntos como una secuencia:

```
x₁, y₁, x₂, y₂, …, x₂₁, y₂₁                 # 42 tokens
x token = (x, 0)      y token = (0, 0, 0, 0, 0, y)
```

En cada token x, la red predice el y que sigue. Con una máscara causal, la predicción
de y₍ₙ₊₁₎ solo ve los n pares anteriores y el nuevo x, así que un solo prompt sirve para
entrenar y puntuar todos los n de 0 a 20. Como w es nuevo en cada prompt, la red no puede
memorizar ninguna tarea: tiene que leer la regla en los pares cada vez.

`src/icl.py` contiene la red: una aplicación lineal de 6 números a 128, un embedding de
posición aprendido, dos bloques de transformer pre-LayerNorm
(`torch.nn.TransformerEncoderLayer`, 4 cabezas, MLP 512), una LayerNorm final y una
salida lineal, 403 201 pesos en total. `src/train_icl.py` la entrena durante
20 000 pasos de 64 prompts nuevos: AdamW a 3 × 10⁻⁴ tras 500 pasos de warmup, bajada en
coseno hasta 3 × 10⁻⁵, gradientes recortados a 1.0, y como pérdida la media de
(predicción − y)² / d en las 21 posiciones.

El error es **MSE / d** (MSE: error cuadrático medio). Como Var(y) = E|w|² = d, predecir 0
da 1 y una predicción perfecta da 0.

![Pérdida de entrenamiento, y error según el número de pares para la red y cuatro reglas](figures/icl.png)

La pérdida de entrenamiento (un lote cada 100 pasos, con todos los n mezclados) cae rápido
durante 3 000 pasos y después despacio; los últimos valores todavía bajan un poco. La
sección siguiente lee las curvas de la derecha.

## 2 · Su error frente a cuatro reglas clásicas

Cuatro reglas ven los mismos n pares (X, n × 5, e y) y predicen y para el nuevo x:

| Regla | Su vector de pesos | Notas |
|---|---|---|
| mínimos cuadrados | el w de norma mínima cuyo Xw queda más cerca de y | exacta desde n = 5, porque la tarea no tiene ruido: su w es entonces el w verdadero |
| ridge, λ 0.1 | (XᵀX + 0.1 I)⁻¹ Xᵀ y | encoge w un poco |
| 3 vecinos más cercanos | ninguno: el y medio de los 3 x más cercanos | ignora que la regla es lineal; con menos de 3 pares, la media de todos |
| un paso de gradiente | Xᵀy / (n + d + 1) | un paso desde w = 0 sobre ½ Σ (w · xᵢ − yᵢ)², del tamaño que es mejor en promedio para x gaussianos |

**Tres criterios, escritos antes de la ejecución.** El MSE/d de la red con 10 pares (2d),
como mucho 0.05; con 5 pares (d), como mucho 1.5 × el de ridge; con 20 pares, como mucho
0.02. También se fijaron de antemano dos comprobaciones:

- **Una respuesta conocida.** Mínimos cuadrados, en los 1 000 prompts reservados, debe
  quedar por debajo de 10⁻⁶ en todo n ≥ 5. Da 5.7 × 10⁻²⁸ en el peor caso: la puntuación y
  la regla son correctas.
- **Un control que solo puede fallar por un bug.** Una segunda red, con el mismo código y
  la misma receta pero 10 000 pasos, se entrena con prompts cuyos valores y vienen de otro
  prompt. Entonces nada en un prompt predice su y, y lo mejor que puede hacer una red es
  predecir 0, que da 1. Su MSE/d medio en n = 0…20 debe estar entre 0.8 y 1.2; por debajo,
  la red estaría viendo, por una fuga, el y que debe predecir. Da 0.997.

MSE/d en 1 000 prompts reservados:

| n | red | mínimos cuadrados | ridge λ 0.1 | 3 vecinos más cercanos | un paso de gradiente | red de control, valores y barajados |
|---|---|---|---|---|---|---|
| 0 | 1.037 | 1.033 | 1.033 | 1.033 | 1.033 | 1.066 |
| 1 | 0.732 | 0.724 | 0.725 | 1.936 | 0.791 | 1.022 |
| 2 | 0.577 | 0.562 | 0.562 | 1.585 | 0.719 | 0.984 |
| 3 | 0.488 | 0.417 | 0.431 | 1.538 | 0.732 | 1.035 |
| 4 | 0.347 | 0.209 | 0.237 | 1.030 | 0.612 | 0.930 |
| **5** | **0.262** | 0.000 | **0.090** | 0.880 | 0.575 | 1.038 |
| 8 | 0.117 | 0.000 | 0.0056 | 0.678 | 0.444 | 1.017 |
| **10** | **0.075** | 0.000 | 0.0014 | 0.577 | 0.372 | 0.872 |
| 15 | 0.038 | 0.000 | 0.0002 | 0.446 | 0.280 | 1.048 |
| **20** | **0.034** | 0.000 | 0.0001 | 0.389 | 0.220 | 1.005 |

Todos los n están en `results/icl.json`.

**Esta es una medición con tres criterios fallidos.** La respuesta conocida y el control pasan. Los
tres criterios fallan: 0.075 con 10 pares (criterio 0.05), 2.9 × ridge con 5 pares
(criterio 1.5 ×), 0.034 con 20 pares (criterio 0.02). Los dos resultados que anotamos como
"nos haría cambiar de opinión", un error que no baja de 5 a 10 pares o uno por encima de
0.2 con 10, no ocurrieron.

**Lo que muestra la ejecución.** La red aprende una regla de su prompt: su error baja cada
pocos pares, de 1.04 sin ninguno a 0.075 con 10. Su error es unas
cinco veces menor que el de un paso de gradiente (0.372 con 10), y la ventaja sobre los
3 vecinos más cercanos es mayor. Por debajo de 5 pares,
donde ninguna regla puede determinar w, queda cerca de mínimos cuadrados con 1 y 2 pares
(0.732 frente a 0.724 en n = 1) y se queda atrás en n = 4 (0.347 frente a 0.209). Desde n = 5,
mínimos cuadrados es exacto y la red no: se estabiliza cerca de 0.03 desde n = 15. **Lo que
no muestra** es por qué. La pérdida de entrenamiento seguía bajando a los 20 000 pasos, así
que más pasos quizá cerrarían parte de la brecha; más capas, quizá también. Una sola
ejecución de un solo tamaño no puede distinguir un límite de los 2 bloques de un
entrenamiento corto. Garg et al. (2022), los primeros en hacer esta prueba, entrenaron un
GPT-2 de 12 capas y 9.5 millones de pesos durante 500 000 pasos, con un currículo que hacía
crecer d y n, con d = 20; no variaron la profundidad por separado.

**Dos comprobaciones más, no fijadas de antemano.** La red entrenada, con los prompts
barajados, da 1.83 en promedio en n = 1…20, peor que predecir 0: ajusta una regla a pares
que no contienen ninguna. Y reordenar los 20 pares de cada prompt mueve su error en n = 20
de 0.034 a 0.037, pero mueve cada predicción más o menos tanto como su error (cambio
cuadrático medio / d de 0.033): mínimos cuadrados ignora el orden; la red, no del todo.
`tests/test_permutation.py` comprueba la red de control, los prompts barajados, el orden de
los pares y la máscara causal en las redes guardadas en el repositorio.

## 3 · ¿Se parece una capa a un paso de gradiente? (una demostración)

El [módulo 27](../27-memory-as-a-matrix/README.md) mostró una capa que aprende mientras
lee: la regla delta es un paso de gradiente sobre la pérdida ½‖S k − v‖², así que el
estado aprende, token a token, a asociar claves con valores.

Von Oswald et al. (2023) mostraron que una capa de atención *lineal* puede ejecutar
exactamente un paso de gradiente sobre los pares del prompt, y encontraron redes lineales
entrenadas que lo hacen. Akyürek et al. (2023) sondearon redes entrenadas en busca de los
pesos de reglas conocidas. Nuestra red usa atención softmax y un MLP, así que ninguno de
los dos resultados se le aplica tal cual. `src/gd_demo.py` le hace dos preguntas sencillas,
en la CPU:

1. **Pesos implícitos.** Perturba un poco la consulta x y mira cómo se mueve la predicción:
   el gradiente de la predicción respecto a x es un vector de pesos, y la red actúa como si
   lo hubiera ajustado. Para 500 prompts en cada n, compáralo por coseno con
   el w de mínimos cuadrados y con el w de un paso de gradiente.
2. **Sondas.** En n = 10, ajusta una aplicación ridge del estado interno de la red en el
   token de consulta (después del embedding, del bloque 1 y del bloque 2) al w de mínimos
   cuadrados y al w de un paso de gradiente; entrénala con 4 000 prompts y mide el R² en
   otros 1 000. La red sin entrenar es el control.

![Coseno de los pesos implícitos de la red con mínimos cuadrados y con un paso de gradiente; R² de las sondas por capa](figures/gd_demo.png)

| n | cos(red, mínimos cuadrados) | cos(red, un paso) | cos(un paso, mínimos cuadrados) |
|---|---|---|---|
| 2 | 0.923 | 0.866 | 0.902 |
| 5 | 0.813 | 0.793 | 0.725 |
| 10 | 0.891 | 0.800 | 0.834 |
| 20 | 0.926 | 0.858 | 0.911 |

| R² de las sondas, n = 10 | embedding | bloque 1 | bloque 2 |
|---|---|---|---|
| entrenada, w de mínimos cuadrados | −0.003 | −0.026 | 0.491 |
| entrenada, w de un paso | −0.003 | −0.030 | 0.563 |
| sin entrenar, w de mínimos cuadrados | −0.003 | −0.010 | 0.012 |
| sin entrenar, w de un paso | −0.003 | −0.014 | 0.021 |

Lo que leemos, con cautela:

- Desde n = 5, el w de mínimos cuadrados es el w verdadero, así que ahí el primer coseno
  mide lo bien que la red recuperó la tarea.
- Desde n = 2, los pesos implícitos de la red apuntan más cerca del w de mínimos cuadrados
  que del de un paso. En n = 2 y 3, y de nuevo desde n = 9, están más lejos del w de un
  paso que el propio w de mínimos cuadrados (0.800 frente a 0.834 en n = 10). Según esta
  medida, la red no actúa como un paso de gradiente; actúa más como unos mínimos cuadrados
  aproximados. Fu et al. (2023) encuentran que los transformers entrenados actúan como unos
  pocos pasos del método de Newton hacia mínimos cuadrados, donde cada capa intermedia vale
  unos tres, y no como el descenso de gradiente; nuestros cosenos permiten esa lectura,
  aunque no pueden demostrarla.
- Después del bloque 1, ninguna sonda lineal lee ninguno de los dos vectores de pesos en la
  consulta (R² cerca de 0). Después del bloque 2, los dos se leen más o menos a medias
  (0.49 y 0.56). En n = 10 los dos vectores apuntan en direcciones bastante parecidas
  (coseno 0.834), así que las sondas no los distinguen bien; un poco más de R² para el w de
  un paso no es señal de que el bloque 2 lo calcule.
- La red sin entrenar da un R² cerca de 0 en todas partes: una sonda sobre características
  aleatorias de este tamaño no encuentra w por sí sola.

**Es una demostración, no una medición.** Una sola red, una sola semilla, un solo n para
las sondas, ningún criterio escrito antes y un coseno promediado entre prompts. Que una
sonda lineal falle no prueba que el vector no esté; puede estar guardado en una forma que
una aplicación lineal no puede leer. Para probar bien la lectura del paso de gradiente
necesitarías las redes de atención lineal de von Oswald et al., donde la afirmación es
exacta, varias semillas y profundidades, y una expectativa fijada antes de la ejecución.

## 4 · Al estilo de la biblioteca: SST-2 en few-shot

La misma idea en un modelo real. `src/fewshot.py` le da a SmolLM2-360M-Instruct, el modelo
del módulo 05, prompts de texto plano (sin plantilla de chat) como este, con k ejemplos
resueltos:

```
Classify the sentiment of each movie review as positive or negative.

Review: retains an extraordinary faith in the ability of images to communicate the truth of the world around him
Sentiment: positive

Review: it 's a charming and often affecting journey .
Sentiment:
```

El modelo no escribe nada. Leemos los logits del token siguiente para " positive" y
" negative" (un token cada uno, con el espacio delante) y nos quedamos con el mayor. El
formato del prompt y esta puntuación se fijaron en el script antes de su primera ejecución,
pero se guardaron en el repositorio junto con los resultados.

- Conjunto de prueba: las 872 frases de validación etiquetadas de SST-2 (444 positivas, 428
  negativas; decir siempre "positive" da 50.9%).
- Ejemplos: de frases de entrenamiento de 6 a 40 palabras. Para cada frase de prueba, la
  semilla 0 de numpy saca 4 positivas y 4 negativas en orden aleatorio; el prompt de k
  ejemplos toma las k primeras, así que los prompts de 1, 4 y 8 comparten ejemplos.
- Control: los mismos 8 ejemplos, cada uno con una etiqueta al azar (a cara o cruz, semilla 1
  de numpy).

![Exactitud few-shot con intervalos del 95%](figures/fewshot.png)

| Prompt | Exactitud | Intervalo del 95% | Dice "positive" | Tokens por prompt |
|---|---|---|---|---|
| 0 ejemplos | 79.4% | 76.5–81.9% | 33% | 44 |
| 1 ejemplo | 88.6% | 86.4–90.6% | 56% | 70 |
| 4 ejemplos | 87.7% | 85.4–89.7% | 52% | 146 |
| 8 ejemplos | 88.9% | 86.6–90.8% | 51% | 250 |
| 8 ejemplos, etiquetas al azar | 84.2% | 81.6–86.4% | 50% | 250 |

Los intervalos son intervalos de Wilson sobre 872 frases; ignoran que las cinco filas
comparten frases. Si contamos las frases que un prompt acierta y el otro falla: 8 ejemplos
frente a 0, 137 contra 54; 8 ejemplos frente a 4, 48 contra 38; 8 ejemplos frente a las
etiquetas al azar, 82 contra 41.

Lo que muestran los números:

- Un ejemplo sube la exactitud 9.3 puntos (81 frases más de 872), de 79.4% a 88.6%; cuatro
  y ocho no añaden nada que podamos distinguir de uno (88.6%, 87.7%, 88.9%, con intervalos
  que se solapan; 48 contra 38 para 8 frente a 4).
- Sin ejemplos, el modelo dice "negative" dos de cada tres veces, en un conjunto que es
  mitad positivo. Con ejemplos, sus respuestas se reparten más o menos por igual. Parte de
  lo que da un ejemplo puede ser esto: el formato y las palabras de las etiquetas, no la
  tarea.
- Las etiquetas al azar en los mismos 8 ejemplos cuestan 4.7 puntos (84.2% frente a
  88.9%), y aun así superan en 4.8 a no dar ejemplos: cerca de la mitad de la ganancia de
  los 8 ejemplos sobrevive a las etiquetas equivocadas. Min et al. (2022), con 12 modelos
  más grandes, hasta GPT-3, encontraron que las etiquetas aleatorias apenas perjudican;
  aquí cuestan más. Wei et al. (2023) encontraron que los modelos pequeños se apoyan en lo
  que ya saben e ignoran en gran parte las etiquetas que lo contradicen, mientras que los
  grandes siguen esas etiquetas; el ajuste con instrucciones refuerza esa tendencia. Un
  modelo instruct de 360 millones de parámetros está en el extremo pequeño, así que lo
  sorprendente es que las etiquetas importen algo. Parte de la mitad que sobrevive puede
  ser el fin de la inclinación por "negative" que se ve con 0 ejemplos, no el sentimiento.
  Nuestra ejecución cubre un solo modelo, un solo formato de prompt y un solo sorteo de
  ejemplos.

**El vínculo con la sección 1.** En la sección 1 la red tenía que leer la regla en los
pares, porque cada prompt contenía un w nuevo; la red de control, que recibía pares sin
regla, aprendió a predecir 0. Una lectura de la sección 4, que los números permiten pero no
prueban: SmolLM2 ya sabe qué es el sentimiento, así que los ejemplos le indican el formato
y las palabras de las etiquetas tanto como la tarea, y las etiquetas equivocadas perjudican
menos que si aprendiera la regla de ellas. El few-shot en un modelo grande estaría entonces
en algún punto entre estos dos casos.

## Preparación

```bash
cd modules/20-in-context-learning/python
```

```bash
uv sync
```

| Qué necesitas | Tamaño | Dónde |
|---|---|---|
| SmolLM2-360M-Instruct | ~700 MB | caché de Hugging Face; el módulo 05 ya lo descargó |
| SST-2 (`stanfordnlp/sst2`), archivos Parquet de entrenamiento y validación | 3.1 MB | caché de Hugging Face, en la primera ejecución de `fewshot.py`; el módulo 11 ya lo descargó |

Las secciones 1 a 3 no descargan nada: la tarea se genera sobre la marcha. Las redes
entrenadas están guardadas en [`artifacts/`](artifacts/) (1.6 MB cada una para la red de
5 dimensiones y su control, 0.1 MB para la red de rectas del explorable).

Cada script registra su tiempo y su pico de memoria (el RSS del proceso según `getrusage`, y
`torch.mps.driver_allocated_memory()`, medido al final de cada etapa) en su archivo de
resultados:

| Script | Minutos | Pico de RSS | Pico del driver de MPS |
|---|---|---|---|
| `src/train_icl.py` | 3.23 | 0.54 GB | 0.12 GB |
| `src/gd_demo.py` | 0.03 | 2.10 GB | 0 (se ejecuta en la CPU) |
| `src/fewshot.py` | 3.23 | 2.49 GB | 3.19 GB |
| `src/line_net.py` | 0.95 | 0.34 GB | 0 (se ejecuta en la CPU) |

Medido en un Apple M5 con 16 GB, torch 2.14.1. `fewshot.py` libera el modelo en MPS antes
de cargar la copia en CPU que sirve para comparar MPS con la CPU. Esa comparación y
cómo está hecha la protección de memoria están en las [notas de laboratorio](#notas-de-laboratorio).

## Ejecútalo

Cada script imprime sus números, escribe `results/<name>.json` y, con
`--figures`, vuelve a dibujar su figura.

```bash
uv run python src/train_icl.py --figures
```

```bash
uv run python src/gd_demo.py --figures
```

```bash
uv run python src/fewshot.py --figures
```

```bash
uv run python src/line_net.py --figures
```

`gd_demo.py` lee la red que guardó `train_icl.py`. `line_net.py` entrena con rectas la red
pequeña que ejecuta el explorable: x = (u, 1), y = a·u + b, anchura 32, 4 cabezas,
2 bloques, 26 977 pesos, 10 000 pasos en la CPU. Su MSE/d en 1 000 rectas reservadas es
0.085 con 2 puntos, 0.0098 con 5 y 0.0042 con 20, donde mínimos cuadrados es exacto desde
2 puntos
([figura](figures/line.png)).

Vuelve a dibujar todas las figuras a partir de los JSON del repositorio, sin cargar ningún modelo:

```bash
uv run python src/figures.py
```

Reescribe el bloque de datos del explorable (y los pesos de la red de rectas que contiene):

```bash
uv run python src/export_explorable.py
```

`train_icl.py` dio los mismos números hasta el último dígito en dos ejecuciones en este
Mac; con otro chip u otra versión de torch puede que no sea así.

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_rules.py`**: escribe mínimos cuadrados, ridge y un paso de gradiente
  para un prompt, y luego su error en n = 3, 5, 10, 20. Se ejecuta en un segundo.
- **(b) `exercise_b_shuffled.py`**: baraja los y respecto a los x y puntúa las dos redes
  guardadas en el repositorio: la principal y la de control. Se ejecuta en la CPU en segundos.
- **(c) `exercise_c_label_words.py`**: construye el prompt few-shot y lee la respuesta en
  dos logits de SmolLM2-360M-Instruct. La prueba compara tu prompt y tu puntuación con
  `src/fewshot.py`.

## Pruebas

```bash
uv run pytest
```

Diecinueve pruebas, unos 7 segundos cuando SmolLM2 ya está en caché. Comparan nuestras
soluciones con los scripts, los resultados guardados con el presupuesto del portátil, el
explorable con los resultados, y la pasada hacia delante en JavaScript del propio
explorable con PyTorch (en Node; se omite si no está). `tests/test_permutation.py` es la
prueba de permutación del prompt: con prompts barajados nuevos, la red de control da entre
0.8 y 1.2 y la principal no lo hace mejor que predecir 0; reordenar los pares apenas mueve el error
de la red principal; cambiar el y que se predice no cambia la predicción.

## Para ir más lejos

- Lee a Garg et al. para ver la misma prueba en redes más grandes, y en tareas dispersas,
  de árboles de decisión y de redes de dos capas.
- Raventós et al. (2023) varían el número de tareas distintas en el entrenamiento: con
  pocas, la red las memoriza; pasado un umbral, aprende la regresión ridge. Ejercicio:
  entrena la red del módulo con w sacado de una reserva fija de 16 tareas.
- El aprendizaje en contexto puede desvanecerse con el entrenamiento. Singh et al. (2023)
  lo vieron aparecer y luego ceder el paso a respuestas memorizadas mientras la pérdida
  seguía bajando; Wurgaft et al. (2025) dan una explicación bayesiana de cuándo una red
  cambia entre memorizar y generalizar. Los dos tienen que ver con el ejercicio de la
  reserva fija de arriba.
- Las cabezas de inducción (Olsson et al., 2022) son el mecanismo que se suele citar para
  la copia en contexto en los modelos de lenguaje; las herramientas del módulo 11 pueden buscarlas.

## Punto de control: ahora deberías poder…

- disponer un prompt de regresión en contexto, y decir por qué importa un w nuevo en cada prompt;
- calcular mínimos cuadrados, ridge, 3 vecinos más cercanos y un paso de gradiente, y decir cuál gana por debajo y por encima de n = d;
- decir qué prueba el control de los y barajados, y por qué solo puede fallar por un bug;
- decir qué pueden y qué no pueden mostrar los pesos implícitos y una sonda de capa;
- puntuar un prompt few-shot a partir de dos logits, y leer una ganancia frente a su intervalo.

## Siguiente

**La ruta 7 de un vistazo.** *¿Qué gana un modelo con más tamaño y más datos, y con ejemplos
en su prompt?* El módulo 19 encontró que, en seis char-GPT pequeños, un modelo más ancho
tenía una pérdida menor con cualquier número de tokens, y que con esos presupuestos tener más
tokens ganaba a tener más parámetros. Su rejilla de juguete no podía localizar un tamaño
óptimo en cómputo, y su exponente, cercano al de Kaplan, no dice nada por sí solo. Una
mezcla de expertos dividió el tamaño en dos, total y activo. Con el mismo tamaño activo superó a un
modelo denso, sobre todo gracias a la compuerta del enrutador con una tasa de aprendizaje de 10⁻³. Este módulo encontró que un
transformer pequeño aprende una regla de su prompt, unas cinco veces mejor que un paso de
gradiente con 10 pares, pero sin llegar a mínimos cuadrados; en SmolLM2, un ejemplo subió
la exactitud en sentimiento 9.3 puntos, y más ejemplos no añadieron nada que pudiéramos
distinguir.

El [módulo 22](../22-reasoning-at-test-time/README.md) abre la ruta 8. El tamaño, los datos
y los ejemplos son lo que un modelo gana antes de que le preguntes; la ruta 8 pregunta cómo
sacar más de un modelo entrenado, y cómo hacer que sea más barato de ejecutar.

## Enlaces

- Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (2020)
- Garg et al., [What Can Transformers Learn In-Context? A Case Study of Simple Function Classes](https://arxiv.org/abs/2208.01066) (2022)
- Akyürek et al., [What learning algorithm is in-context learning? Investigations with linear models](https://arxiv.org/abs/2211.15661) (2023)
- von Oswald et al., [Transformers learn in-context by gradient descent](https://arxiv.org/abs/2212.07677) (2023)
- Raventós et al., [Pretraining task diversity and the emergence of non-Bayesian in-context learning for regression](https://arxiv.org/abs/2306.15063) (2023)
- Wei et al., [Larger language models do in-context learning differently](https://arxiv.org/abs/2303.03846) (2023)
- Fu et al., [Transformers Learn to Achieve Second-Order Convergence Rates for In-Context Linear Regression](https://arxiv.org/abs/2310.17086) (2023)
- Singh et al., [The Transient Nature of Emergent In-Context Learning in Transformers](https://arxiv.org/abs/2311.08360) (2023)
- Wurgaft et al., [In-Context Learning Strategies Emerge Rationally](https://arxiv.org/abs/2506.17859) (2025)
- Min et al., [Rethinking the Role of Demonstrations: What Makes In-Context Learning Work?](https://arxiv.org/abs/2202.12837) (2022)
- Olsson et al., [In-context Learning and Induction Heads](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) (2022)
- Socher et al., [SST](https://nlp.stanford.edu/sentiment/) (2013); [`stanfordnlp/sst2`](https://huggingface.co/datasets/stanfordnlp/sst2)

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`:
la GPU de Apple puede tomar como mucho 5.92 GB en este Mac de 16 GB, y una ejecución que
supera ese tope se detiene con un error en lugar de empujar el Mac al swap.

### MPS frente a CPU

La red de 5 dimensiones de la sección 1 con 250 prompts reservados, en
MPS y luego en la CPU: diferencia absoluta máxima en las predicciones de 8.6 × 10⁻⁶ (las
predicciones van de −8.6 a 9.2). SmolLM2 con el primer prompt de 8 ejemplos: diferencia
absoluta máxima en los logits de la última posición de 2.6 × 10⁻⁵ (los logits van de −10.8 a
24.6), la misma respuesta. En `results/icl.json` y `results/fewshot.json`, `mps_vs_cpu`.
