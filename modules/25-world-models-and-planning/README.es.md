<!-- i18n: source=README.md sha256=8a24f375a4b9 -->
# Módulo 25: Modelos del mundo y planificación

Los aprendices del módulo 24 encontraban las buenas acciones probándolas en el mundo.
Este módulo le da al agente un **modelo del mundo**: algo que predice qué hará una
acción, para que el agente pueda probar acciones en su cabeza antes de tomar una.
Construye un mundo pequeño, lo modela de dos maneras y planifica en cada una. Tiene
cuatro secciones, cada una con una figura y los números al lado:

1. **Un mundo en cuadrícula de 8 × 8**: muros, una meta, cuatro acciones, escrito aquí en unas 40 líneas.
2. **Dos modelos de ese mundo**: un modelo one-hot que predice la siguiente casilla del agente; un JEPA que predice el siguiente latente (el objetivo del módulo 16).
3. **Planificar por muestreo aleatorio (random shooting)** en cada modelo, frente a acciones al azar, un agente que sigue el camino más corto y un JEPA con pesos aleatorios.
4. **El argumento JEPA a favor de los modelos del mundo**, y qué puede mostrar esta cuadrícula y qué no.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió.

Este es el segundo módulo de la ruta 9, **Actuar y planificar**. Viene después del
[módulo 24](../24-reinforcement-learning/README.md), y usa el objetivo JEPA y los
medidores de colapso del [módulo 16](../16-self-supervised-and-jepa/README.md).
Después, el [módulo 26](../26-rl-with-a-checker/README.md) aplica el gradiente de
política del módulo 24 a un modelo de lenguaje; luego el
[módulo 31](../31-world-model-from-pixels/README.md) vuelve sobre el fallo de este
módulo.

**🕹 Interactivo:** [Modelos del mundo y planificación](../../explorables/25-world-models-and-planning.html):
dibuja muros, coloca el agente y la meta, y mira cómo los dos planificadores eligen sus
movimientos, con el camino que imagina cada uno.

**✅ Cuestionario:** [10 preguntas](../../quizzes/25.html): ponte a prueba cuando hayas ejecutado los tres scripts.

## Objetivos

Al terminar podrás:

- escribir un mundo en cuadrícula, sus reglas y una búsqueda en anchura (breadth-first search, BFS) que dé sus distancias;
- entrenar un modelo que predice el siguiente estado, y otro que predice el siguiente latente;
- planificar por muestreo aleatorio: imaginar muchas secuencias de acciones, puntuarlas, actuar, replanificar;
- leer el resultado de un planificador frente a un suelo, un techo y un control con pesos aleatorios;
- decir por qué una pérdida JEPA baja no significa que el latente sea útil, y cómo comprobarlo;
- decir qué afirma el argumento JEPA a favor de los modelos del mundo, y qué parte puede poner a prueba un ejemplo de juguete.

## Preparación

```bash
cd modules/25-world-models-and-planning/python
```

```bash
uv sync
```

No hay nada que descargar: el mundo, los datos y los dos modelos se crean aquí.

**La protección del portátil.** Cada script importa `src/common.py` antes que torch. Ese
archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, como en todos los módulos, aunque aquí nada usa la
GPU: los modelos son pequeños, y para ellos la CPU es rápida y repetible. `common.py`
también fija torch en 4 hilos. Cada script anota su tiempo y su pico de memoria en su
archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver de MPS |
|---|---|---|---|
| `src/world.py` | 0.03 | 0.58 GB | 0 (CPU) |
| `src/train.py` | 0.13 | 0.73 GB | 0 (CPU) |
| `src/plan.py` | 0.07 | 0.22 GB | 0 (CPU) |

Medido en un Apple M5 con 16 GB, Python 3.12, torch 2.14.1. Como ningún modelo corre en
MPS, no hay comprobación de MPS frente a CPU. Ejecutado por segunda vez en otro entorno
(Python 3.14, torch 2.14.0), el mismo código dio las mismas tasas de éxito en la
sección 3, hasta el último dígito.

## 1 · Un mundo en cuadrícula de 8 × 8

[`src/grid.py`](python/src/grid.py) contiene el mundo entero. Las cinco primeras
funciones ocupan unas 40 líneas:

```python
def make_arena(rng):           # each cell a wall with chance 0.2; agent and goal on two free cells
def step(walls, pos, action):  # up, down, left, right; into a wall or off the grid: stay put
def bfs(walls, goal):          # steps from every cell to the goal, by breadth-first search; -1 if cut off
def observe(walls, agent, goal):  # three 8 × 8 one-hot planes (walls, agent, goal): 192 numbers
def bfs_action(walls, pos, dist): # a move that lowers the BFS distance by one
```

El agente ve toda la cuadrícula. La meta solo termina un episodio cuando el agente está
sobre ella.

![Tres arenas de prueba con la distancia BFS de cada casilla a la meta; la distribución en 10 000 arenas](figures/world.png)

[`src/world.py`](python/src/world.py) genera 10 000 arenas para mostrar qué produce el
generador:

| | Valor |
|---|---|
| Proporción de muros | 20.0% |
| Casillas libres por arena, media | 51.2 |
| Meta alcanzable desde la casilla inicial | 95.4% |
| Distancia BFS cuando es alcanzable: media, máx. | 5.87, 21 |
| Arenas con distancia de 5 a 20 | 60.1% |

**Arenas de prueba.** La planificación se puntúa en 300 arenas con su propia semilla, que
se conservan solo si la casilla inicial está a entre 5 y 20 pasos BFS de la meta: lo
bastante lejos para que unos movimientos al azar rara vez den con ella, lo bastante cerca para que 20 pasos siempre alcancen. Hizo
falta generar 494 para obtener 300. Su distancia media es 7.75 (mediana 7, máx. 17).

**Datos de entrenamiento.** Otras 4 000 arenas, con 25 acciones al azar uniformes en cada
una: 100 000 transiciones. El 30.1% de esos movimientos choca con un muro o con el borde y
deja al agente donde estaba. El agente está sobre la meta en el 1.65% de ellas.

## 2 · Dos modelos de ese mundo

Los dos modelos ven la observación y la acción. Los dos se entrenan durante 6 000 pasos de
Adam de 256 transiciones, con una tasa de 10⁻³, en la CPU, en segundos
([`src/models.py`](python/src/models.py), [`src/train.py`](python/src/train.py)).

- **Modelo one-hot** (49 984 parámetros): un MLP que va de los 192 números más una acción
  one-hot a una puntuación para cada una de las 64 casillas; entropía cruzada con la
  siguiente casilla real del agente. Los muros y la meta nunca se mueven, así que la
  siguiente observación predicha es la anterior con el agente llevado a la casilla de mayor
  puntuación. El modelo puede recibir su propia salida como entrada para imaginar varios
  pasos.
- **JEPA** (codificador de 28 832 parámetros, predictor de 8 864): un codificador convierte los
  192 números en un latente z de 32 números; un predictor convierte (z, acción) en z + un
  cambio aprendido. El objetivo para el siguiente latente viene de un segundo codificador,
  una media móvil lenta (EMA) del primero, con un momentum de 0.996 que sube a 1.0 en una
  rampa coseno, sin gradiente: el objetivo I-JEPA-lite del módulo 16, aplicado al tiempo en
  vez de a parches ocultos. La pérdida es el error cuadrático entre latentes. Nada le pide
  al modelo que reconstruya una casilla.

Un planificador necesita leer una distancia a la meta en lo que imagina un modelo. Con el
modelo one-hot es directo: imagina una casilla. Con el JEPA lo hace una **sonda**: una
regresión ridge que va del latente al desplazamiento del agente hasta la meta (fila de la
meta − fila del agente, columna de la meta − columna del agente), ajustada con 20 000
observaciones de entrenamiento. La sonda lee los latentes del codificador objetivo, el
espacio en el que escribe el predictor.

Todos los números que siguen se midieron con datos reservados: 500 arenas nuevas, 12 500
transiciones.

![Pérdida de entrenamiento; casilla imaginada frente a la real a lo largo de 8 pasos; qué lee una sonda lineal](figures/models.png)

**El modelo one-hot** acierta la siguiente casilla el 93.8% de las veces. Cuando el agente
se movió de verdad, acierta el 97.9% de las veces, así que la mayoría de sus fallos son
movimientos que un muro bloquea. Alimentado con su propia salida durante 8 acciones al
azar, desde 2 000 estados nuevos, imagina la casilla correcta el 92.5% de las veces después
de un paso y el 73.9% después de ocho. Responder "el agente no se movió" obtiene un 31.2% y
un 12.8%.

**El JEPA** llega a una pérdida de 3 × 10⁻⁶ con datos reservados; su pérdida de
entrenamiento ya era de 1.2 × 10⁻⁴ en el paso 200. Sin embargo, su casilla imaginada
coincide con la real el 1.4% de las veces después de un paso y el 1.5% después de ocho,
cerca de 1 de cada 64: el nivel del azar. La sonda dice por qué:

| R² de la sonda ridge, datos reservados | casilla del agente | casilla de la meta | desplazamiento hasta la meta | número de muros |
|---|---|---|---|---|
| latente del JEPA, entrenado | −0.015 | −0.002 | −0.006 | 0.494 |
| latente del JEPA, pesos aleatorios | 0.009 | 0.003 | 0.009 | 0.425 |
| observación en bruto (192 números) | 1.000 | 1.000 | 1.000 | 1.000 |

El latente entrenado no contiene ningún rastro lineal de dónde está el agente ni de dónde
está la meta. Contiene algo de los muros, más o menos lo mismo que un codificador
aleatorio. Un paso real mueve el latente entrenado 0.0066 de media, mientras que los
latentes de dos arenas distintas están a 0.454 uno del otro; para el codificador con pesos
aleatorios, los números son 0.131 y 0.390. Interpretación: el codificador aprendió a describir la
arena y a descartar el agente, lo único que una acción cambia. Entonces el siguiente
latente es igual al actual, y el trabajo del predictor es trivial. La pérdida es casi cero
porque el latente no dice nada de lo que se mueve.

**Los medidores de colapso no lo ven.** Los dos medidores del módulo 16 con 2 048 latentes
reservados: desviación estándar normalizada 0.566, rango efectivo 16.5 de 32; para el
codificador con pesos aleatorios, 0.569 y 21.2. Ninguno señala un problema: los latentes
están bien repartidos, pero a lo largo de lo que no se mueve. Los medidores del módulo 16
detectan un latente que se encoge hasta un punto o una recta; este es un tercer fallo, un
latente bien repartido, pero sobre las cosas equivocadas. Solo una sonda para la etiqueta
correcta lo muestra.

**Qué muestra esto, y qué no.** Una semilla, un tamaño, una configuración, con una entrada
one-hot en la que el agente es 1 número de 192. Muestra que el objetivo JEPA, con un
codificador objetivo EMA y nada más, *puede* acabar en un latente que ignora al agente. No
muestra que todo JEPA lo haga: un latente más grande, un término de varianza y covarianza o
el SIGReg del módulo 16, una entrada centrada en el agente, objetivos más lejanos, o un
predictor que no parta de "ningún cambio" podrían cambiar el desenlace; aquí no se probó
ninguno. (Este predictor da z más un cambio aprendido, así que "nada se mueve" es su
respuesta fácil por defecto.) Como contraste, la sección 4 del
[módulo 13](../13-inside-vision-and-jepa/README.md) leía un JEPA entrenado en un mundo de
casillas más grande a través de una ventana centrada en el agente, donde cada paso cambia
casi toda la entrada; su latente contenía la posición del agente (R² 0.983), aunque unos
codificadores aleatorios se acercaban (de 0.944 a 0.960). Es otro mundo, otro modelo y otro
entrenamiento, así que es una pista, no una prueba.

## 3 · Planificar por muestreo aleatorio

[`src/plan.py`](python/src/plan.py) planifica igual en los dos modelos, y replanifica en
cada paso:

1. generar 64 secuencias de 8 acciones al azar;
2. imaginar cada secuencia en el modelo, desde la observación actual;
3. puntuar cada una con la suma, en sus 8 pasos imaginados, de la distancia a la meta: la
   distancia de Manhattan de la casilla imaginada para el modelo one-hot, la longitud del
   desplazamiento que lee la sonda para el JEPA;
4. ejecutar en el mundo real la primera acción de la secuencia con la puntuación más baja, y repetir.

Esto es **muestreo aleatorio** (random shooting) con control predictivo por modelo (MPC):
el plan se tira después de un paso. No necesita más
entrenamiento que el del modelo. La puntuación ignora los muros a propósito, así que de los
muros se tiene que ocupar el modelo.

Además de los dos planificadores, cuatro agentes sirven de referencia:

- **BFS** sigue uno de los caminos más cortos: el techo.
- **Acciones al azar**: el suelo.
- **JEPA, pesos aleatorios**: el mismo JEPA con sus pesos iniciales, con su propia sonda y
  el mismo planificador. Si este llegara a menudo a la meta, el trabajo lo estaría haciendo
  la sonda o el planificador, no el modelo aprendido.
- **El mundo real como modelo**: muestreo aleatorio con un modelo perfecto. Lo máximo que
  pueden dar esta puntuación y esta búsqueda.

Cada uno dispone de 20 pasos reales por arena. La arena i fija de la misma manera la
semilla de los números aleatorios de todos los agentes.

![Éxito de cada agente en 300 arenas de prueba; una arena, el camino real y el primer plan imaginado de cada planificador](figures/plan.png)

| Agente | Llegó a la meta | de 300 | Media de pasos cuando llegó | BFS 5–6 (109) | 7–8 (91) | 9–10 (64) | 11–20 (36) |
|---|---|---|---|---|---|---|---|
| BFS (techo) | 100% | 300 | 7.75 | 100% | 100% | 100% | 100% |
| mundo real como modelo | 89.0% | 267 | 8.73 | 95% | 96% | 83% | 64% |
| **modelo one-hot** | **75.7%** | **227** | 8.94 | 88% | 84% | 56% | 53% |
| **latente del JEPA** | **3.7%** | **11** | 13.64 | 6% | 3% | 2% | 0% |
| JEPA, pesos aleatorios | 5.7% | 17 | 10.47 | 6% | 9% | 3% | 0% |
| acciones al azar (suelo) | 3.7% | 11 | 14.00 | 10% | 0% | 0% | 0% |

Lo que muestran las ejecuciones:

- **El planificador one-hot llega al 75.7% de las metas**, 13.3 puntos por debajo del mismo
  planificador con un modelo perfecto (89.0%). A grandes rasgos, entonces, de los 24.3
  puntos que le faltan frente a BFS, 11.0 corresponden al planificador y a su puntuación
  ciega a los muros, y 13.3 a los errores del modelo. Con cualquiera de los dos modelos, donde más pierde el
  planificador es en las metas lejanas.
- **El planificador JEPA no lo hace mejor que las acciones al azar** (11 arenas cada uno).
  La sonda de la sección 2 lo explica: el latente no contiene ningún desplazamiento que
  leer, así que el planificador ordena sus 64 secuencias de mejor a peor según el ruido.
- **El JEPA con pesos aleatorios también queda en el nivel del azar** (5.7%), así que la
  sonda y el planificador no aportan nada por sí solos. El control se comporta como debe.

**Escrito antes de la primera ejecución**, con esta configuración: BFS 100%, one-hot al
menos 60%, JEPA del 20% al 50%, acciones al azar del 5% al 15%, JEPA con pesos aleatorios a
menos de 5 puntos de las acciones al azar. La expectativa se cumplió para BFS, one-hot
y el control. Resultó fallida para el JEPA, muy por debajo de su intervalo, y también para
las acciones al azar, con un 3.7%: la distancia mínima de 5 pasos hace que los aciertos por azar sean más raros de lo
esperado. No se cambió nada después de la ejecución.

## 4 · El argumento JEPA, y qué puede mostrar esta cuadrícula

**El argumento.** El artículo de posición de Yann LeCun, [A Path Towards Autonomous
Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022), propone que un
agente planifique con un modelo del mundo que predice en un espacio latente aprendido, no en
píxeles. Un JEPA es ese modelo. La afirmación es que un latente puede descartar los detalles
que nadie puede predecir y conservar lo que importa para actuar, de modo que predecir se
vuelve más fácil y planificar, más barato. Planificar es entonces buscar las acciones cuyo
resultado imaginado puntúa mejor, que es lo que hace la sección 3.

**Qué muestra la cuadrícula.** Pone a prueba un paso del argumento, a escala de juguete: ¿un
JEPA entrenado con su propia pérdida de predicción conserva lo que necesita un planificador?
Aquí no. El latente descartó el agente, lo único que importa para llegar a la meta, y la
pérdida lo recompensó por hacerlo. "Descartar lo difícil de predecir" se convirtió en
"descartar lo que cambia". El modelo one-hot, que tiene que nombrar la siguiente casilla, no
podía tomar esa salida.

**Qué no puede mostrar la cuadrícula.** Todo lo que tiene que ver con la escala. Aquí gana
un modelo one-hot porque el estado son 64 casillas; con imágenes de cámara no hay una lista
de casillas que predecir, y ese es el caso del que trata el argumento. Nada de esto dice que
un modelo de píxeles o one-hot ganaría con vídeo. La cuadrícula no tiene nada impredecible
que descartar, así que la principal ventaja que promete el JEPA nunca entra en juego. Y una
semilla de una sola configuración pequeña es una demostración, no una ley. Del lado de los
píxeles, los [Navigation World Models](https://arxiv.org/abs/2412.03572) (Bar et al., 2024)
predicen el siguiente fotograma de la cámara con un modelo de difusión de mil millones de
parámetros y planifican imaginando rutas.

**Cómo mantienen útil el latente los sistemas más grandes.** Cada sistema publicado que
planifica en un latente aprendido añade algo que impide que el codificador descarte lo que
importa:

| Sistema | Con qué se entrena el modelo latente | Cómo planifica |
|---|---|---|
| [World Models](https://arxiv.org/abs/1803.10122) (Ha y Schmidhuber, 2018) | un VAE que reconstruye los fotogramas, y luego un modelo recurrente de sus latentes | un pequeño controlador, entrenado en el juego real o dentro del modelo |
| [PlaNet](https://arxiv.org/abs/1811.04551) (Hafner et al., 2019) | la reconstrucción de los fotogramas, más la recompensa | CEM, una versión refinada del muestreo aleatorio |
| [MuZero](https://arxiv.org/abs/1911.08265) (Schrittwieser et al., 2020) | la predicción de la recompensa, el valor y la política; sin fotogramas | búsqueda en árbol |
| [TD-MPC2](https://arxiv.org/abs/2310.16828) (Hansen et al., 2024) | la predicción del latente, más la recompensa y el valor | MPPI, otro planificador por muestreo |
| [DreamerV3](https://arxiv.org/abs/2301.04104) (Hafner et al., 2023; Nature 2025) | la reconstrucción de los fotogramas, más la recompensa y la continuación | un actor-crítico entrenado dentro del modelo |
| [PLDM](https://arxiv.org/abs/2502.14819) (Sobal et al., 2025) | la predicción del latente, más términos de varianza, covarianza, suavidad temporal y dinámica inversa | MPPI hacia una meta |
| [DINO-WM](https://arxiv.org/abs/2411.04983) (Zhou et al., 2024) | un codificador DINOv2 preentrenado y congelado; solo se entrena el predictor | CEM hacia una imagen meta |
| [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) (Assran et al., 2025) | un codificador de vídeo V-JEPA 2 congelado; un predictor condicionado por la acción, entrenado con vídeo de robots | CEM hacia una imagen meta |

Los dos últimos son el argumento JEPA llevado a la práctica, y los dos congelan un
codificador entrenado antes en otra tarea, así que la pérdida de planificación no puede
encogerlo. La sección 2 ilustra en pequeño por qué ayuda un codificador congelado, o anclado
de alguna otra forma; no mide cuánto. El término de dinámica inversa de PLDM, que le pide al
latente que diga qué acción se tomó, es una respuesta directa al fallo de la sección 2. El
[módulo 31](../31-world-model-from-pixels/README.md) prueba ese término en esta cuadrícula.

## Ejecútalo

Cada script imprime sus números, escribe `results/<name>.json` y, con `--figures`, vuelve a
dibujar su figura. `train.py` guarda los dos modelos en `artifacts/models.pt` (0.7 MB), que
`plan.py` carga.

```bash
uv run python src/world.py --figures
```

```bash
uv run python src/train.py --figures
```

```bash
uv run python src/plan.py --figures
```

Vuelve a dibujar todas las figuras a partir de los JSON guardados en el repositorio, sin
cargar ningún modelo:

```bash
uv run python src/figures.py
```

Reescribe el bloque de datos del explorable (resultados y pesos) a partir de los JSON y de
`artifacts/models.pt`:

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar, y
corre en segundos en la CPU.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_grid.py`**: escribe `step` y la búsqueda en anchura; cuenta las arenas
  cuya meta no se puede alcanzar. La prueba compara las dos funciones con `src/grid.py` en
  200 arenas.
- **(b) `exercise_b_shooting.py`**: escribe la puntuación y la elección del muestreo
  aleatorio, con el mundo real como modelo; ejecútalo en 100 arenas de prueba. La prueba
  compara tus elecciones con `src/plan.py`.
- **(c) `exercise_c_jepa.py`**: escribe la pérdida JEPA y la actualización EMA; entrena un
  JEPA pequeño durante 1 500 pasos y sondea su latente en busca del agente y la meta. La
  prueba compara las dos funciones con `src/models.py`.

## Pruebas

```bash
uv run pytest
```

Dieciséis pruebas, unos segundos, sin entrenamiento. Comparan nuestras soluciones con los
scripts, comprueban las reglas del mundo, comparan los resultados guardados con el
presupuesto del portátil y entre sí, y el explorable con los resultados.

## Para ir más lejos

- Sustituye el muestreo aleatorio por CEM: conserva las 8 mejores secuencias de 64, reajusta
  a ellas una distribución de acciones y vuelve a muestrear. ¿Cierra el planificador one-hot
  la brecha con el modelo perfecto? MPPI, que usan TD-MPC2 y PLDM, promedia las secuencias
  con pesos que crecen exponencialmente cuando su puntuación mejora, en lugar de conservar las 8
  mejores como iguales.
- Dale al JEPA algo que obligue al agente a entrar en su latente, por ejemplo una entrada
  centrada en el agente, o un término que prediga la acción a partir de dos latentes
  sucesivos, y vuelve a sondear. Escribe primero lo que esperas.
- Puntúa con la distancia BFS en lugar de la distancia de Manhattan, y mira qué parte de lo
  que le faltaba al planificador one-hot venía de la puntuación.

## Punto de control: ahora deberías poder…

- escribir un mundo en cuadrícula y sus distancias BFS;
- entrenar un modelo del siguiente estado y un JEPA con las mismas transiciones;
- planificar por muestreo aleatorio y decir qué hace cada parte;
- leer un planificador frente a BFS, acciones al azar, un modelo perfecto y un control con pesos aleatorios;
- decir por qué una pérdida JEPA cercana a cero puede esconder un latente inútil, y qué comprobación lo descubre;
- decir qué afirma el argumento JEPA, y por qué una cuadrícula de juguete solo pone a prueba un paso de él.

## Siguiente

[Módulo 26](../26-rl-with-a-checker/README.md). El hilo de los modelos del mundo se detiene
aquí, con un planificador JEPA que no lo hace mejor que unos movimientos al azar, y vuelve en
el [módulo 31](../31-world-model-from-pixels/README.md), que pregunta qué corrige ese fallo.
El módulo 26 retoma el otro hilo: el gradiente de política del módulo 24 en un modelo de
lenguaje, donde la recompensa la da un programa que comprueba cada respuesta.

## Enlaces

- LeCun, [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022)
- Ha y Schmidhuber, [World Models](https://arxiv.org/abs/1803.10122) (2018)
- Nagabandi et al., [Neural Network Dynamics for Model-Based Deep RL](https://arxiv.org/abs/1708.02596) (2018), planificación por muestreo aleatorio con un modelo aprendido
- Hafner et al., [PlaNet](https://arxiv.org/abs/1811.04551) (2019)
- Schrittwieser et al., [MuZero](https://arxiv.org/abs/1911.08265) (2020)
- Hansen et al., [TD-MPC2](https://arxiv.org/abs/2310.16828) (2024)
- Hafner et al., [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104) (2023): DreamerV3
- Sobal et al., [Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models](https://arxiv.org/abs/2502.14819) (2025): PLDM
- Bar et al., [Navigation World Models](https://arxiv.org/abs/2412.03572) (2024)
- Zhou et al., [DINO-WM](https://arxiv.org/abs/2411.04983) (2024)
- Assran et al., [V-JEPA 2](https://arxiv.org/abs/2506.09985) (2025)
- Grill et al., [BYOL](https://arxiv.org/abs/2006.07733) (2020), el codificador objetivo EMA y el predictor que toma prestados este JEPA
