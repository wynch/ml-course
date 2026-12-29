<!-- i18n: source=README.md sha256=20760d5908b8 -->
# Módulo 31: Un modelo del mundo a partir de píxeles

El JEPA del módulo 25 aprendió a descartar al agente, y su planificador no llegó a la
meta más a menudo que los movimientos al azar. Este módulo hace una sola pregunta:

> **¿Puede un pequeño JEPA, entrenado de extremo a extremo a partir de fotogramas,
> planificar sin colapsar, y qué arregla el fallo del módulo 25?**

Construye un modelo del mundo a partir de píxeles como lo hace LeWorldModel (LeWM, 2026),
con dos pérdidas y nada más, a escala de portátil; planifica en él de tres maneras; luego
vuelve a la cuadrícula del módulo 25 y añade, uno a uno, los términos adicionales de
PLDM (2025), un modelo del mundo JEPA que añade términos contra el colapso y un término
que nombra la acción entre dos fotogramas. Tiene cinco secciones, cada una con una figura y los números al lado:

1. **Dos habitaciones en 64 × 64 píxeles**: una adaptación de la tarea TwoRoom de stable-worldmodel, sus datos y sus tareas de prueba.
2. **Un LeWorldModel en miniatura**: un codificador, un predictor, una pérdida de predicción y SIGReg; cuatro recetas, tres semillas cada una.
3. **Planificar en el espacio latente**: CEM, muestreo aleatorio (random shooting) y descenso de gradiente, frente a un experto, movimientos al azar, un modelo perfecto y una red sin entrenar.
4. **De vuelta a la cuadrícula del módulo 25**: dinámica inversa, varianza y covarianza, suavidad y SIGReg, uno a uno.
5. **Al estilo de la biblioteca**: el entorno, las pérdidas y el solver CEM de stable-worldmodel frente a los nuestros.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió. Lo que esperábamos, escrito antes de cualquiera
de esas ejecuciones, está en [`results/expectations.json`](results/expectations.json);
el final del README hace el balance.

Este módulo pertenece a la ruta 9, **Actuar y planificar**. Se apoya en el
[módulo 16](../16-self-supervised-and-jepa/README.md) (JEPA, SIGReg, los
medidores de colapso) y en el [módulo 25](../25-world-models-and-planning/README.md)
(modelos del mundo, muestreo aleatorio, el JEPA que descartó al agente). Léelo
después del [módulo 36](../36-proofs-a-machine-can-check/README.md); es el último módulo en
el orden de lectura del curso.

**🕹 Interactivo:** [Un modelo del mundo a partir de píxeles](../../explorables/31-world-model-from-pixels.html):
coloca al agente y la meta, mira el costo del planificador por las habitaciones, observa
cómo los caminos imaginados por CEM se estrechan ronda a ronda, y activa o desactiva los términos de
PLDM en la cuadrícula del módulo 25.

**✅ Cuestionario:** [10 preguntas](../../quizzes/31.html): ponte a prueba cuando hayas leído las cinco secciones.

## Objetivos

Al terminar podrás:

- escribir un mundo pequeño, dibujarlo como fotogramas y recoger trayectorias de un experto con ruido;
- entrenar un modelo del mundo JEPA de extremo a extremo a partir de píxeles con una pérdida de predicción y SIGReg, y decir qué hace cada término;
- distinguir un espacio latente colapsado de uno útil con sondas, medidores de colapso y una curva de distancias;
- planificar en un espacio latente con CEM, muestreo aleatorio y gradientes, y leer cada resultado frente a un suelo, un techo y controles;
- decir por qué un latente que contiene al agente puede aun así hacer fallar a un planificador, y cómo comprobarlo;
- comprobar tu propio código frente al de una biblioteca, línea por línea.

## Preparación

```bash
cd modules/31-world-model-from-pixels/python
```

```bash
uv sync
```

No hay nada que descargar del Hub. `uv sync` instala `stable-worldmodel`
0.1.1 desde PyPI para la sección 5, con OpenCV e imageio, que necesita para
importarse. El mundo, los datos y todos los modelos se fabrican aquí.

**La protección del portátil.** Cada script importa `src/common.py` antes que torch. Ese
archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, como en todos los módulos, y limita torch a
4 hilos. El entrenamiento corre en la GPU (MPS); la planificación y la cuadrícula, en la
CPU. Una ejecución de más de 5 minutos se guarda y sigue en un proceso nuevo,
así que ningún proceso pasa de 5 minutos. Cada script anota su tiempo y su pico de memoria:

| Script | Procesos | El más largo | Total | Pico de RSS | Pico del driver MPS |
|---|---|---|---|---|---|
| `src/world.py` | 1 | 0.0 min | 0.0 min | 0.25 GB | 0 (CPU) |
| `src/train.py --all` (12 ejecuciones) | 19 | 4.54 min | 59.0 min | 1.39 GB | 1.08 GB |
| `src/train.py --summary` | 1 | 2.14 min | 2.1 min | 1.60 GB | 0 (CPU) |
| `src/plan.py --all`, `--followup` (25 filas) | 25 | 4.51 min | 68.3 min | 0.55 GB | 0 (CPU) |
| `src/grid_terms.py --all` (8 brazos) | 8 | 2.69 min | 7.7 min | 0.71 GB | 0 (CPU) |
| `src/grid_terms.py --followup all` (5 brazos) | 5 | 2.91 min | 5.7 min | 0.68 GB | 0 (CPU) |
| `src/library.py --checks`, `--plan` | 2 | 2.51 min | 2.5 min | 0.47 GB | 0 (CPU) |

Medido en un Apple M5 con 16 GB, Python 3.12, torch 2.14.1, mientras otras
tareas compartían la máquina. El entrenamiento en MPS no se repite bit a bit; las
partes en CPU, sí.

## 1 · Dos habitaciones en 64 × 64 píxeles

[`src/tworoom.py`](python/src/tworoom.py) contiene el mundo. Es una adaptación del
`TwoRoomEnv` de stable-worldmodel con sus ajustes por defecto, una tarea en la que
PLDM y DINO-WM (un modelo del mundo construido sobre un codificador de imágenes congelado y
preentrenado) superan a LeWM. El estado vive en las unidades de la propia biblioteca, un
fotograma de 224 × 224, para que la sección 5 pueda comprobar la adaptación paso por paso;
solo la imagen se dibuja a 64 × 64, a 3.5 unidades por píxel.

```python
def step(pos, action):   # move 5 units times the action (in [-1, 1]^2); border; a wall at x = 112 with one door
def render(pos):         # 64 x 64 RGB: white rooms, black wall and border, the agent a red Gaussian dot
def geodesic(p, g):      # walk length: straight within a room, through the door between rooms
def expert_action(pos, goal):  # full speed at the goal, by way of the door
```

![Dos fotogramas; dónde está el agente en los datos de entrenamiento; cuatro episodios de entrenamiento y el experto en una tarea de prueba](figures/world.png)

El fotograma muestra solo al agente: las paredes nunca se mueven y la meta no se dibuja.
La meta le llega al planificador como un segundo fotograma, con el agente dibujado donde
está la meta, como en LeWM.

| | Valor |
|---|---|
| Fotograma | 64 × 64 RGB; 224 unidades de la biblioteca de ancho, 3.5 por píxel |
| Agente | se mueve como mucho 5 unidades por eje en cada paso; su centro se queda en [21, 203] |
| Pared y puerta | x = 112, 10 unidades de grosor; puerta para y en [35, 63] |
| Meta alcanzada | a menos de 16 unidades |
| Datos de entrenamiento | 4 000 episodios × 92 pasos = 368 000 movimientos (372 000 fotogramas) |
| Episodios que cruzan la pared | 70.3% |
| Movimiento medio | 3.99 unidades; 3.6% de los movimientos por debajo de 0.5 unidades |
| Tareas de prueba, otra habitación | 100 (de 101 sorteos); camino de 64.6 a 276.3 unidades, media 170.6; experto: 34.4 pasos de media, 58 como máximo |
| Tareas de prueba, misma habitación | 100 (de 171 sorteos); camino de 60.4 a 182.6 unidades, media 98.1; experto: 16.9 pasos de media, 34 como máximo |

**Datos de entrenamiento.** Los datos TwoRoom de LeWM venían de una heurística con ruido,
10 000 episodios de 92 pasos de media. Aquí: 4 000 episodios de 92 pasos. En el 70% de
ellos, un experto con ruido camina hacia metas al azar (ruido gaussiano de desviación estándar 0.5 en cada
movimiento); en el 30%, el agente deambula con un movimiento que cambia poco a poco. Cada
casilla de una cuadrícula de 32 × 32 puesta sobre el suelo libre contiene algunos fotogramas de
entrenamiento. Los fotogramas se dibujan al sacar cada lote (batch), así que los datos son
unos pocos megabytes de posiciones, no 372 000 imágenes.

**Tareas de prueba.** 100 con la meta en la otra habitación y 100 en la misma
habitación, cada par separado por al menos 60 unidades de camino. Cada agente recibe 150
pasos por tarea.

## 2 · Un LeWorldModel en miniatura

[`src/lewm.py`](python/src/lewm.py), [`src/train.py`](python/src/train.py).

**El modelo.** Un codificador de cuatro convoluciones con stride (64 → 4 píxeles) y una
capa lineal hacia 256 números, luego un proyector (lineal, BatchNorm, GELU,
lineal) hacia el embedding z. Un predictor lleva z y un bloque de 5 movimientos (10
números) al z siguiente, a través de dos capas ocultas de 256 y el mismo tipo de
proyector. Codificador: 904 768 parámetros; predictor: 245 024. LeWM tiene un
codificador ViT-Tiny y un predictor transformer de 6 capas, unos 15 millones en
total; este tiene 1.15 millones. A diferencia del predictor del módulo 25, este no
da z más un cambio, así que "nada se mueve" no sale gratis.

**La pérdida** (la ecuación 3 de LeWM), sobre lotes de 128 clips de 4 fotogramas,
separados por 5 pasos:

```python
z = encoder(frames)                                   # (B, 4, D), gradient flows here...
pred = predictor(z[:, :-1], actions)                  # (B, 3, D)
loss = mse(pred, z[:, 1:]) + 0.1 * sigreg(z)          # ...and here: no EMA copy, no stop-gradient
```

SIGReg ([LeJEPA](https://arxiv.org/abs/2511.08544), módulo 16) sortea 1 024
direcciones aleatorias, proyecta el lote sobre cada una y mide a qué distancia queda la
función característica de cada proyección de la de una normal estándar. Es
cero solo cuando todas las proyecciones se parecen a N(0, 1). Es lo único que
impide que el codificador lleve todos los fotogramas a un solo punto.

**Cuatro recetas**, tres semillas cada una, 3 000 pasos de Adam con tasa de aprendizaje 3 × 10⁻⁴:

- **receta LeWM**, D = 32, λ = 0.1;
- **solo predicción**, D = 32, λ = 0: el control de colapso;
- **D = 8** y **D = 192** (el tamaño del propio LeWM), λ = 0.1.

**Un arreglo antes de cualquier número.** BatchNorm guarda medias móviles de la media y la
dispersión de cada característica (feature) para usarlas en tiempo de prueba. Las características
que entran en cada BatchNorm varían aquí muy poco, y esas medias móviles, recogidas mientras los
pesos aún se movían, quedaron lejos de los valores verdaderos de los pesos finales, medidas en
unidades de esa pequeña dispersión. Una ejecución piloto lo mostró: pérdida con datos reservados de 0.26 en modo de prueba,
y de 0.018 una vez recalculadas las medias (`results/expectations.json`). `lewm.recalibrate` recalcula las medias con los
pesos finales sobre 50 lotes; todos los números de abajo son posteriores a ese paso.

![Pérdida de entrenamiento; R² de la sonda y el medidor de colapso; distancia latente frente a distancia de camino; posición imaginada frente a la real](figures/train.png)

En fotogramas reservados (500 episodios nuevos), tres semillas por receta:

| Receta | R² de la sonda (x, y), 3 semillas | Error de la sonda | Desviación estándar normalizada | Rango efectivo | Spearman con la distancia de camino | Pérdida de predicción con datos reservados |
|---|---|---|---|---|---|---|
| receta LeWM, D = 32 | 0.77, 0.89, 0.80 | 22.0 unidades | 1.00 | 30.9 de 32 | 0.32 | 0.0098 |
| solo predicción, D = 32 | 0.14, 0.14, 0.13 | 54.4 unidades | **0.02** | 28.9 de 32 | 0.31 | 0.000012 |
| receta LeWM, D = 8 | 0.26, 0.28, 0.30 | 51.1 unidades | 1.00 | 7.9 de 8 | 0.34 | 0.0074 |
| receta LeWM, D = 192 | 1.00, 1.00, 1.00 | 1.4 unidades | 1.00 | 41.8 de 192 | 0.41 | 0.0131 |
| red sin entrenar, D = 32 | 0.30 | 46.1 unidades | 0.71 | 23.1 de 32 | 0.03 | |

Sonda: regresión ridge en forma cerrada del embedding a (x, y), ajustada con 20 000
fotogramas de entrenamiento y puntuada con 5 000 reservados; el error es la distancia media
entre la posición que lee la sonda y la verdadera. Spearman: 5 000 pares al azar de
fotogramas reservados, distancia latente frente a distancia de camino. Las columnas
posteriores a la segunda dan la media de tres semillas.

Cómo leerlo:

- **Con solo predicción, el modelo colapsa a un punto.** Su pérdida de predicción cae a
  1.2 × 10⁻⁵, porque todos los fotogramas van a parar a casi los mismos 32 números (una dispersión
  de unos 0.0004 por número). El medidor de desviación estándar normalizada del módulo 16 lo señala con
  0.02; el rango efectivo no (unos 29 de 32), porque no ve la
  escala y la diminuta dispersión que queda apunta en todas las direcciones. La sonda lee el 14% de
  la posición, menos que el 30% de la red sin entrenar.
- **SIGReg impide el colapso en todas las semillas y todos los tamaños.** La desviación estándar normalizada
  es de alrededor de 1.0, y el rango efectivo usa casi todo D con 8 y 32, pero solo
  41.8 de 192.
- **Pero lo que conserva el latente depende de D, y al revés de lo que
  esperábamos.** Con D = 192, una sonda lineal lee la posición casi exactamente
  (R² 0.999, con un error de 1.4 unidades); con D = 32, 0.82; con D = 8, 0.28, menos que la
  red sin entrenar. El mundo tiene dos grados de libertad; SIGReg pide D
  direcciones que parezcan gaussianas. Nuestra lectura, que aquí no hemos puesto a prueba: con pocas
  direcciones que llenar, el codificador pliega las habitaciones sobre sí mismas, y una
  sonda lineal no puede desplegarlas; con 192 puede extender las habitaciones
  en plano en unas pocas direcciones y llenar el resto de alguna otra manera. El sombreado
  del costo en el explorable muestra pliegues así: puntos lejos de la meta que
  el latente pone cerca de ella.
- **La distancia latente es local.** Panel 3: la distancia al cuadrado entre los embeddings
  de dos fotogramas crece durante las primeras 30 unidades de camino y luego se aplana
  (D = 32, semilla 0: mediana de 10.8 por debajo de 10 unidades, 56.6 de 20 a 30, entre 59 y 69 de
  30 a 200). La correlación de Spearman con la distancia de camino es de 0.31 a 0.41 en
  todas las recetas entrenadas. Un costo de planificación construido sobre esta distancia puede distinguir "cerca"
  de "lejos", pero no "lejos" de "más lejos".
- **El predictor es bueno.** Con D = 192, la posición que la sonda lee en un
  embedding imaginado se desvía 6.6 unidades tras un bloque y 7.6 tras seis
  (la sonda en fotogramas reales: 1.4); suponer "sin movimiento" se desvía 16.5 tras
  un bloque y 61.7 tras seis. Con D = 32 el error imaginado es de 21.5 a 22.6,
  no peor que el error de la propia sonda en fotogramas reales (22.0).

## 3 · Planificar en el espacio latente

[`src/plan.py`](python/src/plan.py). Cada planificador ve dos fotogramas, el actual y
el de la meta, y devuelve 5 bloques de 5 movimientos. Su costo es el de LeWM: la distancia al
cuadrado entre el embedding imaginado tras el último bloque y el embedding de la
meta. El agente ejecuta el primer bloque, 5 movimientos, y vuelve a planificar
(control predictivo por modelo, MPC): como máximo 30 planes, 150 pasos.

- **CEM**, con los ajustes de LeWM: saca 300 planes de una gaussiana (media 0, dispersión 1
  al principio), quédate con los 30 más baratos, reajusta la gaussiana a ellos, 10 rondas;
  el plan es la media final.
- **Muestreo aleatorio**: 3 000 planes al azar, quédate con el más barato: tantos
  planes imaginados como CEM.
- **Gradiente**: 20 inicios al azar, 25 pasos de Adam cada uno a través del predictor,
  quédate con el más barato.

Agentes fijos: el **experto** (techo), **movimientos al azar** (suelo), **CEM con
el mundo verdadero como modelo** y la distancia en línea recta como costo,
y **CEM sobre la red sin entrenar** (control).

![Metas alcanzadas por agente y tipo de tarea; una tarea con los planes de CEM y del muestreo aleatorio](figures/plan.png)

| Agente | Misma habitación, 3 semillas | Media | Otra habitación, 3 semillas | Media |
|---|---|---|---|---|
| experto (techo) | | 100% | | 100% |
| CEM, mundo verdadero, costo en línea recta | | 99% | | 49% |
| **CEM**, D = 32 | 26, 23, 29 | **26.0%** | 10, 14, 10 | **11.3%** |
| **muestreo aleatorio**, D = 32 | 74, 67, 69 | **70.0%** | 30, 28, 27 | **28.3%** |
| **gradiente**, D = 32 | 70, 64, 69 | **67.7%** | 34, 22, 22 | **26.0%** |
| CEM, D = 8 | 27, 25, 27 | 26.3% | 2, 1, 2 | 1.7% |
| CEM, D = 192 | 29, 28, 25 | 27.3% | 20, 18, 16 | 18.0% |
| CEM, solo predicción | 0, 0, 0 | 0% | 0, 0, 0 | 0% |
| CEM, red sin entrenar | | 17% | | 0% |
| acciones al azar (suelo) | | 1% | | 0% |
| *seguimiento:* CEM, el plan más barato visto, D = 32, semilla 0 | | 58% | | 18% |
| *seguimiento:* CEM, reajuste a los planes sin recortar, D = 32, semilla 0 | | 43% | | 22% |
| *seguimiento:* CEM, el plan más barato visto, D = 192, semilla 0 | | 55% | | 38% |

Las tres filas de seguimiento se escribieron después de los resultados, para poner a prueba la
explicación de abajo; son de una semilla cada una y no estaban en las expectativas.

Qué muestran las ejecuciones:

- **El modelo planifica, dentro de una habitación.** El muestreo aleatorio sobre el modelo con D = 32
  alcanza el 70.0% de las metas de la misma habitación; los movimientos al azar alcanzan el 1%. El modelo es lo
  bastante bueno para que la búsqueda lo aproveche.
- **CEM, el planificador de LeWM, da el peor resultado de las tres búsquedas**: 26.0% dentro de una
  habitación, frente al 70.0% del muestreo aleatorio con el mismo número de planes imaginados. La sección
  2 da la razón: el costo es plano más allá de unas 30 unidades. Cuando la mayoría de los planes
  cae en esa parte plana, los 30 más baratos se diferencian por ruido, y la media que CEM
  reajusta no apunta a ningún sitio en particular: las ejecuciones de CEM acaban a una mediana de 84 a 92 unidades
  de la meta; las del muestreo aleatorio, a 15. Dos seguimientos, escritos después de los
  resultados, lo respaldan. Devuelve el plan más barato que CEM ha visto en lugar de su
  media final, y CEM alcanza el 58% (semilla 0, desde el 26%). Reajusta la gaussiana a
  los candidatos antes de recortarlos a [-1, 1], como hace stable-worldmodel
  (sección 5), y alcanza el 43%. Recortar primero devuelve los movimientos grandes de cada
  candidato de élite a ±1, así que la media reajustada, y con ella el plan, es
  más corta que los candidatos de élite de los que salió.
- **El descenso de gradiente casi iguala al muestreo aleatorio** (67.7% y 26.0%,
  frente a 70.0% y 28.3%). JEPA-WMs (2025) encontró que los planificadores por gradiente se atascan en
  la navegación 2-D; con 20 inicios al azar, el nuestro no se atascó, aquí.
- **Al otro lado de la pared todos los planificadores sufren, y la culpa es del costo.**
  CEM con un modelo perfecto y el costo en línea recta alcanza el 99% dentro de una
  habitación pero el 49% al otro lado: un plan mueve al agente como mucho 125 unidades por
  eje, y cuando la puerta
  no queda en dirección a la meta, los planes más baratos chocan con la pared. Un costo
  latente tiene el mismo problema. En este grupo de tareas, los fotogramas de la meta están a una media de 170.6
  unidades de camino; el experto, que va primero hacia la puerta, necesita 58
  pasos como máximo.
- **Un latente mejor no mejoró a CEM dentro de una habitación.** D = 192 lee
  la posición casi exactamente, pero CEM sobre él alcanza el 27.3%, como D = 32
  (26.0%) y D = 8 (26.3%). Al otro lado de la pared le va mejor (18.0%, frente al
  11.3% y el 1.7%), y si se guarda el plan más barato alcanza el 38%.
- **Los controles se comportan como deben.** El modelo colapsado (solo predicción) no alcanza
  nada. La red sin entrenar alcanza el 17% dentro de una habitación: unas convoluciones
  aleatorias ya hacen que se parezcan los fotogramas con puntos cercanos, así que una búsqueda
  sobre ellas encuentra una meta próxima de vez en cuando. El entrenamiento lo sube al 70%
  con muestreo aleatorio.

## 4 · De vuelta a la cuadrícula del módulo 25

[`src/grid_terms.py`](python/src/grid_terms.py), con la cuadrícula, los
modelos y el planificador del módulo 25 copiados sin cambios en [`src/grid.py`](python/src/grid.py),
[`src/grid_models.py`](python/src/grid_models.py) y
[`src/grid_plan.py`](python/src/grid_plan.py). El JEPA del módulo 25 (un codificador hacia 32
números; un objetivo EMA, es decir, una copia del codificador promediada lentamente que produce los
objetivos; un predictor que da z más un cambio) aprendió a descartar
al agente. Aquí cada brazo cambia una cosa y mantiene el resto: los datos, los
6 000 pasos, las 300 arenas de prueba, la sonda ridge para el desplazamiento hasta la meta y
el planificador por muestreo aleatorio.

| Brazo | Qué añade al módulo 25 |
|---|---|
| módulo 25 (EMA) | nada: la propia función de entrenamiento del módulo 25 |
| predictor simple | el predictor da el latente siguiente, no z más un cambio |
| + dinámica inversa | una pequeña cabeza debe nombrar la acción a partir de (z, z siguiente) |
| var + cov | sin EMA: un solo codificador en los dos lados, con gradiente; los términos de varianza y covarianza de VICReg |
| var + cov + dinámica inversa | ambos |
| PLDM | var + cov + dinámica inversa + suavidad temporal: el conjunto completo de PLDM |
| SIGReg | sin EMA; SIGReg (256 direcciones) |
| SIGReg + dinámica inversa | ambos |

Pesos, fijados antes de cualquier ejecución: varianza 1, covarianza 0.04, dinámica inversa
1, suavidad 0.1, SIGReg 0.1. La semilla 0 del primer brazo reproduce el módulo 25
exactamente: 11 de 300 metas (3.7%), R² de la casilla del agente −0.015.

![Metas alcanzadas; R² de la sonda de la casilla del agente; el seguimiento con la meta dada](figures/grid.png)

| Brazo | Metas alcanzadas (de 300), 3 semillas | Media | R² de la casilla del agente | R² del desplazamiento hasta la meta | R² del número de muros | Rango efectivo |
|---|---|---|---|---|---|---|
| módulo 25 (EMA) | 3.7, 3.3, 3.3% | 3.4% | −0.02 | 0.00 | 0.47 | 16.0 |
| predictor simple | 6.7, 4.3, 5.0% | 5.3% | −0.03 | −0.01 | 0.65 | 19.9 |
| + dinámica inversa | 6.0, 2.7, 5.7% | 4.8% | **0.97** | 0.50 | 0.66 | 2.3 |
| var + cov | 3.7, 2.3, 4.3% | 3.4% | −0.05 | −0.03 | 0.95 | 22.7 |
| var + cov + dinámica inversa | 4.7, 5.0, 5.7% | 5.1% | **0.95** | 0.49 | 0.70 | 9.5 |
| PLDM: var + cov + dinámica inversa + suavidad | 2.7, 5.3, 6.3% | 4.8% | **0.95** | 0.49 | 0.69 | 10.1 |
| SIGReg | 5.3, 5.0, 5.3% | 5.2% | 0.01 | 0.01 | 0.05 | 22.8 |
| SIGReg + dinámica inversa | 5.3, 5.3, 8.0% | 6.2% | **0.92** | 0.47 | 0.06 | 23.2 |
| acciones al azar (módulo 25) | | 3.7% | | | | |
| el mundo verdadero como modelo (módulo 25) | | 89.0% | | | | |

Los valores de R² son medias de tres semillas, con datos reservados (500 arenas nuevas).

Qué muestran las ejecuciones:

- **La dinámica inversa devuelve al agente a su sitio.** Todos los brazos que la llevan leen la
  casilla del agente con R² de 0.92 a 0.97; todos los que no la llevan, con 0.01 o menos.
  Ni el predictor simple, ni la varianza y la covarianza, ni SIGReg por sí solo
  hacen entrar al agente: los dos primeros reparten, en su lugar, el latente entre los muros
  (R² del número de muros de 0.65 y 0.95); SIGReg por sí solo, no (0.05).
- **Y la planificación no se mueve.** Todos los brazos se quedan entre el 3.4% y el 6.2%, junto a
  las acciones al azar (3.7%). Nuestra expectativa, que la dinámica inversa subiría
  la planificación al 20% o más, falló en todos los brazos.
- **Por qué, en un seguimiento escrito después de los resultados**
  ([`results/grid_followup.json`](results/grid_followup.json)): el planificador
  lee en el latente el *desplazamiento* hasta la meta, así que la meta también debe estar en el
  latente. No está: una sonda lee la casilla de la meta con R² de 0.01 a 0.03 en todos los
  brazos. La meta nunca se mueve dentro de un episodio, así que nada en ninguna de estas
  pérdidas la pide, igual que nada pedía al agente en el módulo 25.
  Volvimos a entrenar los mismos brazos (CPU, mismas semillas: los mismos pesos; cada uno reprodujo
  su tasa de éxito hasta el último dígito) y planificamos con una sonda que lee solo
  al agente, con la casilla de la meta dada desde fuera, como la recibe el planificador
  one-hot: 61.0% con dinámica inversa sobre el JEPA del
  módulo 25 (60.0, 59.3, 63.7), 56.8% con var + cov + dinámica inversa, 57.0%
  con el conjunto completo de PLDM, 49.6% con SIGReg + dinámica inversa, y 12.8% con el
  latente del propio módulo 25. El modelo one-hot del módulo 25 alcanzó el 75.7% con el
  mismo planificador; el mundo verdadero, el 89.0%.

Así que el fallo del módulo 25 tenía dos capas. Su latente descartaba al agente, y el
término de dinámica inversa arregla eso. Su planificador también necesitaba la meta dentro del
mismo latente, y ningún término de aquí la aporta; LeWM y DINO-WM evitan el
problema codificando la meta como un fotograma aparte, como hace la sección 3.

## 5 · Al estilo de la biblioteca: stable-worldmodel

[`src/library.py`](python/src/library.py) ejecuta
[stable-worldmodel](https://arxiv.org/abs/2605.21800) 0.1.1, el sistema de evaluación que los
autores de LeWM publicaron para este tipo de trabajo, y lo compara con el código de arriba.

| Comprobación | Resultado |
|---|---|
| Nuestro `step` frente a `TwoRoomEnv.step`, 50 episodios del experto con ruido | 4 600 pasos, mayor diferencia de posición: **0** unidades |
| Nuestro fotograma de 64 píxeles frente al de 224 píxeles de la biblioteca reducido con el filtro de área de OpenCV, 200 fotogramas | diferencia media por píxel de 0.018 (sobre 1); el 2.7% de los píxeles difiere en más de 0.25 |
| Nuestro `sigreg` frente a `SIGReg`, mismas direcciones aleatorias, 50 lotes | mayor diferencia relativa: **0** |
| Los términos de varianza y covarianza de la sección 4 frente a `VCReg` | mayor diferencia relativa: **0** |
| `CEMSolver` (300, los 30 mejores, 10 rondas, arranque en frío) guiando el modelo D = 32, semilla 0, en `TwoRoomEnv`, 200 tareas | misma habitación **43%**, otra habitación **22%**; el nuestro **26%** y **10%** |

El mundo y las dos pérdidas coinciden hasta el último bit. El planificador no coincidió, y
esperábamos que sí (a menos de 10 puntos). La causa es una línea. Nuestro CEM
recorta cada candidato a [-1, 1] antes de reajustar la gaussiana; la biblioteca
la reajusta a los candidatos tal como salieron y deja que el entorno recorte los movimientos. Ejecuta nuestro
bucle a la manera de la biblioteca (en `plan.py`, `cem_noclip`, escrito después de este
resultado) y alcanza el 43% y el 22%, con el mismo desenlace que la biblioteca en
las 200 tareas, una por una: mismas semillas, mismos números aleatorios, mismo modelo.
Ninguno de los dos está mal, pero la diferencia vale 17 puntos dentro de una habitación.

Para dar una idea de la escala, dos resultados publicados en este tipo de tarea, ninguno de ellos un listón para
esta ejecución: EB-JEPA reporta un 97% de éxito de planificación en su tarea Two Rooms, y
LeWM reporta que PLDM y DINO-WM lo superan en TwoRoom. Ambos usan modelos más grandes,
sus propios datos y sus propias tareas de prueba.

La biblioteca también trae código de modelos para LeWM, PLDM y TD-MPC2, y solvers por gradiente
y MPPI; este módulo no los usó. Entrenar su LeWM
(un ViT-Tiny y un predictor transformer a 224 píxeles) es un trabajo de una GPU y
unas pocas horas, más de lo que permite la protección del portátil.

## Escrito antes de las ejecuciones

[`results/expectations.json`](results/expectations.json) enumera lo que
esperábamos, escrito antes de cualquier ejecución cuyos números aparecen aquí, junto con lo que habíamos
visto hasta entonces: el mundo comprobado frente a la biblioteca, una ejecución piloto de 1 000 pasos de
la receta LeWM, una piloto de los planificadores en 15 tareas de cada tipo, y una prueba
rápida de funcionamiento (smoke test) de los brazos de la cuadrícula. Las ejecuciones piloto se borraron y ninguno de sus números se
reporta como resultado. Nada se cambió después de las ejecuciones, salvo dos
errores de registro en `plan.py`: la fila del experto falló por un campo que faltaba
antes de escribir nada, y la fila de la red sin entrenar tardó 6.0 minutos,
más de lo que permite la protección del portátil, porque reajustaba su sonda; ahora lee la sonda de
`train.json`, y la nueva ejecución dio el mismo desenlace en las 200 tareas. Los
seguimientos de las secciones 3, 4 y 5 se escribieron después de los resultados y están
marcados como tales.

Doce cumplidas, ocho fallidas.

| | Esperado | Medido | Veredicto |
|---|---|---|---|
| E1 | solo predicción colapsa: rango efectivo por debajo de 2, R² de la sonda por debajo de 0.2 | R² de 0.13 a 0.14; rango efectivo de 28.7 a 29.2: colapsó a un punto, algo que el rango no puede ver (la desviación estándar normalizada de 0.02, sí) | fallida (la mitad del rango) |
| E2 | receta LeWM: R² de la sonda ≥ 0.9 y rango efectivo ≥ 20, en todas las semillas | R² 0.77, 0.89, 0.80; rango 30.9 | fallida |
| E3 | D = 8 y D = 192 también llegan a R² ≥ 0.9 | D = 192: 1.00; D = 8: de 0.26 a 0.30 | fallida |
| E4 | el Spearman con la distancia de camino ordena D = 8 > 32 > 192, con D = 8 al menos 0.1 por encima de D = 192 | 0.34, 0.32, 0.41: D = 192 primero | fallida |
| E5 | posición imaginada tras 6 bloques a menos de 1.5 × el error de la sonda en fotogramas reales (D = 32) | 22.2 unidades frente a 22.0 | cumplida |
| E6 | CEM con modelo perfecto: ≥ 95% dentro de una habitación, ≤ 50% al otro lado | 99%, 49% | cumplida |
| E7 | CEM con D = 32: de 10 a 50% dentro, menos del 20% al otro lado | 26.0%, 11.3% | cumplida |
| E8 | el muestreo aleatorio supera a CEM dentro de una habitación por ≥ 20 puntos | 70.0% frente a 26.0% | cumplida |
| E9 | el planificador por gradiente por debajo del muestreo aleatorio en los dos grupos de tareas | 67.7% < 70.0%, 26.0% < 28.3% (semilla 0 al otro lado: 34% > 30%) | cumplida, por poco |
| E10 | solo predicción con CEM ≤ acciones al azar + 5 puntos | 0% en ambos | cumplida |
| E11 | CEM con D = 8 supera a D = 32 entre habitaciones por ≥ 10 puntos | 1.7% frente a 11.3% | fallida |
| E12 | experto 100%; acciones al azar ≤ 10% dentro, ≤ 5% al otro lado | 100%; 1%, 0% | cumplida |
| E13 | cuadrícula, brazo del módulo 25, la semilla 0 reproduce 11 de 300 y R² −0.015 | 11 de 300; −0.0154 | cumplida |
| E14 | cuadrícula, + dinámica inversa: R² del agente ≥ 0.5 y planificación ≥ 20% | 0.97; 4.8% | fallida (la mitad de la planificación) |
| E15 | cuadrícula, predictor simple: R² del agente por debajo de 0.1 | −0.03 | cumplida |
| E16 | cuadrícula, var + cov y PLDM: R² del agente ≥ 0.5, planificación ≥ 20%, PLDM ≥ var + cov | var + cov −0.05; PLDM 0.95; planificación 3.4% y 4.8% | fallida |
| E17 | cuadrícula, SIGReg por sí solo: R² del agente por debajo de 0.3; SIGReg + dinámica inversa ≥ 0.5 | 0.01; 0.92 | cumplida |
| E18 | cuadrícula: ningún brazo llega al 75.7%; el mejor, como mucho al 60% | el mejor, 6.2% | cumplida |
| E19 | nuestros términos SIGReg y VC iguales a los de la biblioteca hasta 1e-5 relativo | diferencia 0 | cumplida |
| E20 | el CEMSolver de la biblioteca a menos de 10 puntos de nuestro CEM | 43% frente a 26%, 22% frente a 10% (explicado en la sección 5) | fallida |

Las expectativas fallidas que cambian lo que enseña el módulo: de E2 a E4 (un mundo 2-D bajo
SIGReg se lee mejor con un D grande, no con uno pequeño), E14 y E16 (un latente que
contiene al agente sigue haciendo fallar a un planificador que necesita también la meta en él), y E20
(una diferencia de una línea en CEM mueve el resultado 17 puntos).

## Ejecútalo

Cada script imprime sus números y escribe su JSON. El orden importa: `plan.py`
y `library.py` cargan los checkpoints que `train.py` escribe en `artifacts/runs/`
(de 18 a 22 MB cada uno, con el estado del optimizador; no están en git). Los pasos largos corren como muchos procesos cortos; las
formas `--all` los ejecutan uno tras otro.

```bash
uv run python src/world.py --figures
```

```bash
uv run python src/train.py --all                 # 12 runs, about 60 minutes on MPS
uv run python src/train.py --summary --figures
```

```bash
uv run python src/plan.py --all                  # 22 rows, about 62 minutes on the CPU
uv run python src/plan.py --followup             # 3 rows written after the results
uv run python src/plan.py --summary --figures
```

`--summary` también redondea los caminos y planes guardados para las figuras a unidades
enteras de la biblioteca (un tercio de píxel), lo que reduce los archivos.

```bash
uv run python src/grid_terms.py --all            # 8 arms, about 8 minutes on the CPU
uv run python src/grid_terms.py --summary --figures
uv run python src/grid_terms.py --followup all && uv run python src/grid_terms.py --followup summary
```

```bash
uv run python src/library.py --checks
uv run python src/library.py --plan              # run until it prints "done"
uv run python src/library.py --summary
```

Vuelve a dibujar todas las figuras a partir de los JSON guardados en el repositorio, sin
cargar ningún modelo:

```bash
uv run python src/figures.py
```

Reescribe el bloque de datos del explorable a partir de los JSON y de
`artifacts/lewm_planner.pt` (el predictor, la sonda y una tabla de 48 × 48 con
las salidas del codificador, 0.65 MB):

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de
ejecutar, y corre en segundos en la CPU.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_world.py`**: escribe el `step` de las dos habitaciones, con borde, pared y
  puerta; cuenta cuántos movimientos al azar detiene la pared. La prueba lo compara
  con `src/tworoom.py` en 100 000 movimientos.
- **(b) `exercise_b_sigreg.py`**: escribe SIGReg y la pérdida de dos términos de LeWM; ordena de mejor a peor
  seis latentes según SIGReg, dos de ellos de un mundo 2-D. La prueba compara ambos
  con `src/lewm.py`.
- **(c) `exercise_c_cem.py`**: escribe el bucle de CEM con el mundo verdadero como
  modelo; ejecútalo en 20 tareas de cada tipo. La prueba compara tus planes con
  `src/plan.py`.

## Pruebas

```bash
uv run pytest
```

Veintiuna pruebas, unos segundos, sin entrenamiento. Comparan nuestras soluciones y
las reglas del mundo con `src/`, cada tramo de ejecución con la protección del portátil, los
resultados guardados en el repositorio entre sí y con el módulo 25; revisan las comprobaciones
de la biblioteca, y que los seguimientos estén marcados como tales y se reproduzcan; y comparan el
explorable con los resultados.

## Para ir más lejos

- Planifica con el latente del modelo D = 192 pero con un costo que conozca la puerta: dale a
  CEM un punto de paso en la puerta cuando la meta está en la otra habitación. Es la
  idea detrás de la planificación jerárquica ([HWM](https://arxiv.org/abs/2604.03208)):
  un modelo más lento propone submetas y el rápido las alcanza.
- Entrena el JEPA de la cuadrícula con la meta dibujada como un fotograma aparte (la
  observación del módulo 25 sin el plano de la meta, y una segunda observación con el agente
  sobre la meta), y luego planifica con el costo de LeWM. Escribe primero qué esperas.
- Dale a CEM un arranque en caliente, como hace por defecto la política de stable-worldmodel: empieza
  cada plan a partir del anterior, desplazado un bloque.
- Haz un barrido del λ de SIGReg con D = 8 y D = 32, tres semillas cada uno, y observa el
  R² de la sonda: ¿un tirón más débil hacia la gaussiana deja que las habitaciones queden en plano?

## Punto de control: ahora deberías poder…

- escribir un mundo, dibujarlo y comprobarlo frente a una biblioteca paso por paso;
- entrenar un modelo del mundo JEPA a partir de píxeles con una pérdida de predicción y SIGReg;
- detectar un latente colapsado y decir qué medidor detecta qué tipo de colapso;
- planificar con CEM, muestreo aleatorio y gradientes, y decir qué necesita cada uno del costo;
- decir por qué un latente que contiene al agente puede aun así hacer fallar a un planificador;
- decir qué arregla el término de dinámica inversa de PLDM, y qué no.

## Siguiente

**La respuesta a la pregunta de este módulo.** Sí, dentro de una habitación: con SIGReg,
el JEPA de píxeles no colapsó con ninguna semilla ni tamaño, y el muestreo aleatorio sobre
él alcanzó el 70.0% de las metas de la misma habitación, aunque al otro lado de la pared todos los
planificadores sufrieron. El fallo del módulo 25 tenía dos capas: el término de dinámica inversa devuelve
al agente al latente, pero su planificador también necesitaba la meta dentro del
mismo latente, y ningún término de aquí la aporta.

**La ruta 9 de un vistazo.** *¿Cómo mejora un aprendiz sin etiquetas: con la
recompensa, con un modelo de su mundo o con un programa que comprueba su trabajo?*
El módulo 24 aprendió únicamente de la recompensa: las tres semillas de REINFORCE alcanzaron un
episodio de CartPole de 500 pasos. El planificador one-hot del módulo 25 alcanzó el 75.7% de las metas,
mientras que su planificador JEPA no lo hizo mejor que las acciones al azar. El verificador del módulo 26
subió pass@1 del 59.1% a cerca del 94–95%, sobre todo por un cambio de estilo.
El módulo 35 encontró que el modelo propone y el verificador se queda con lo que funciona:
sin el verificador, las dos ejecuciones acabaron en puntuaciones NaN. El módulo 36 encontró que
el verificador hizo el grueso del trabajo. Con seis intentos y el error de Lean, el modelo
demostró 5 de 72 enunciados, y once demostraciones de una línea sin ningún modelo
demostraron 62. Un enjambre de uno a ocho agentes acabó con los mismos uno o dos lemas de
29, solo que en menos rondas: la aritmética del tablero de asignaciones (claim board), no que se demostrara más rápido.
Ninguna demostración errónea entró en la biblioteca que custodiaba Lean. La
respuesta de este módulo está más arriba.

Así que la respuesta de la ruta viene en tres partes. Solo con la recompensa (24), el
aprendiz mejoró probando en el propio mundo. Donde un programa comprueba la respuesta
(26, 35, 36), esa comprobación es la señal que hace el trabajo, y se sostuvo incluso
cuando el modelo se equivocaba casi siempre. Donde el aprendiz planifica en un
modelo de su mundo (25 y este módulo), planifica bien solo en la medida en que el
latente de ese modelo contiene lo que lee el planificador: el agente y la meta.

Este es el último módulo del curso. La página siguiente es tuya:
[haz tu propio experimento](../../PROJECT.md), una pregunta pequeña con una
predicción, un control y un resultado. Para saber cómo seguir, mira
[Después del último módulo](../../README.md#after-the-last-module).

## Enlaces

- Maes et al., [LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels](https://arxiv.org/abs/2603.19312) (2026)
- Balestriero y LeCun, [LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics](https://arxiv.org/abs/2511.08544) (2025): SIGReg
- Sobal et al., [Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models](https://arxiv.org/abs/2502.14819) (2025): PLDM
- Terver et al., [What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?](https://arxiv.org/abs/2512.24497) (2025)
- Zhang et al., [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208) (2026): HWM
- Maes et al., [stable-worldmodel: A Platform for Reproducible World Modeling Research and Evaluation](https://arxiv.org/abs/2605.21800) (2026)
- Terver et al., [A Lightweight Library for Energy-Based Joint-Embedding Predictive Architectures](https://arxiv.org/abs/2602.03604) (2026): EB-JEPA
- Zhou et al., [DINO-WM](https://arxiv.org/abs/2411.04983) (2024)
