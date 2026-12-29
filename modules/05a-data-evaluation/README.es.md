<!-- i18n: source=README.md sha256=a06ec1b8bd53 -->
# Laboratorio 05½ — Datos y evaluación: saber si el modelo mejoró

> El entrenamiento te da un número. La evaluación te dice si ese número significa
> algo.

Este laboratorio es un puente entre el **módulo 05** (usar un modelo real) y el
**módulo 06** (ajustar uno). Construyes desde cero un pequeño sistema de
evaluación, antes de que un entrenador o una biblioteca de benchmarks te oculte
las decisiones importantes: la división de los datos, la métrica, el umbral, los
subgrupos y la posibilidad de que la respuesta se haya filtrado en el conjunto de
prueba.

**🕹 Interactivo:** [La evaluación honesta](../../explorables/05a-evaluation-lab.html)
— mueve un umbral de decisión, examina la matriz de confusión e introduce una fuga
de datos para ver una puntuación sospechosamente buena.

**✅ Cuestionario:** [10 preguntas](../../quizzes/05a.html) — ponte a prueba cuando el sistema de evaluación funcione y las pruebas pasen.

---

## Objetivos

Al terminar podrás:

- distinguir un objetivo de entrenamiento de una métrica de evaluación;
- crear divisiones de entrenamiento/validación/prueba deterministas y disjuntas;
- calcular una matriz de confusión, la exactitud, la precisión, la exhaustividad
  (recall), la especificidad y el F1 sin una biblioteca de métricas;
- explicar por qué un umbral de decisión es una decisión de producto, no una
  constante universal;
- medir la calibración en lugar de tomar una probabilidad como una promesa;
- evaluar subgrupos en lugar de fiarte de un solo número global;
- detectar fugas por duplicados exactos antes de presentar un resultado; y
- escribir una ficha de evaluación compacta que haga reproducible un resultado.

## Objetivo frente a métrica

El entrenamiento minimiza un **objetivo de entrenamiento**: un número suave que el
optimizador puede seguir, como la entropía cruzada sobre las probabilidades
predichas. Tú presentas una **métrica de evaluación**: el número que le importa al
usuario, como el F1 en un umbral elegido. Los dos discrepan a menudo. La entropía
cruzada premia cada pequeño cambio de probabilidad; el F1 solo cambia cuando una
predicción cruza el umbral. Una ejecución puede bajar su pérdida y dejar el F1
igual, o incluso empeorarlo.

## Por qué esto va antes del fine-tuning

Un fine-tuning (ajuste fino) puede bajar la pérdida y a la vez empeorar el
comportamiento que te importa. Antes de cambiar pesos, decide:

1. **¿Para qué población es el modelo?**
2. **¿Qué errores tienen costos distintos?**
3. **¿Qué datos pueden influir en las decisiones de entrenamiento?**
4. **¿Qué resultado te convencería de publicarlo, o de parar?**

Usa el conjunto de prueba una sola vez, para responder a la última pregunta. Usa el conjunto
de entrenamiento para ajustar los parámetros, el de validación para tomar
decisiones y el de prueba para la estimación final.

```mermaid
flowchart LR
    A["raw examples"] --> B["group + deduplicate"]
    B --> C["train<br/>fit weights"]
    B --> D["validation<br/>choose threshold"]
    B --> E["test<br/>final estimate"]
    D --> F["frozen decision rule"]
    F --> E
    E --> G["aggregate + slice metrics<br/>with uncertainty"]
```

## La matriz de confusión es la pieza básica

En un clasificador binario, un umbral convierte la probabilidad `p` en una
predicción:

```text
predict positive if p >= threshold
```

Cada ejemplo cae entonces en una de cuatro celdas:

| | Realmente positivo | Realmente negativo |
|---|---:|---:|
| Predicho positivo | verdadero positivo (TP) | falso positivo (FP) |
| Predicho negativo | falso negativo (FN) | verdadero negativo (TN) |

Todas las métricas conocidas son resúmenes de estos cuatro recuentos:

```text
accuracy  = (TP + TN) / N
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 × precision × recall / (precision + recall)
```

La exactitud es útil cuando las clases y los costos de los errores están más o
menos equilibrados. Puede ser francamente engañosa cuando los positivos son raros:
un clasificador que siempre dice "negativo" tiene un 99% de exactitud en un
conjunto de datos con un 1% de positivos.

## Los umbrales expresan costos

`0.5` es una convención, no una ley. Bajar el umbral suele captar más positivos
(mayor exhaustividad) y dar más falsas alarmas (menor precisión).

- Un sistema de cribado puede preferir la exhaustividad: pasar por alto un positivo
  sale caro.
- Una alerta que interrumpe puede preferir la precisión: las falsas alarmas hacen
  daño.
- Un sistema de ranking puede no necesitar ningún umbral global.

Elige el umbral en el conjunto de **validación**, anota la regla y luego evalúa esa
regla congelada en el conjunto de **prueba**.

## Calibración: ¿0.8 significa ocho de cada diez?

Un modelo puede ordenar bien los ejemplos y aun así tener un exceso de confianza.
La calibración pregunta: entre las predicciones con una confianza cercana a `p`,
¿la frecuencia observada también está cerca de `p`?

El error de calibración esperado (ECE) es la diferencia media entre lo seguro que
dice estar el modelo y la frecuencia con la que acierta. El laboratorio lo calcula
en tres pasos:

1. repartir las probabilidades en intervalos de igual anchura;
2. calcular la confianza media y la tasa de positivos observada en cada intervalo
   no vacío;
3. tomar la media de las diferencias absolutas, ponderada por el número de
   ejemplos.

El ECE es un diagnóstico, no un veredicto completo. Su valor cambia según la
división en intervalos y el tamaño de la muestra, así que indica esas elecciones.

## Las métricas globales ocultan los subgrupos

Examina siempre los subgrupos que podrían fallar de forma distinta: dispositivo,
idioma, clase, fuente, periodo o proceso de recogida de datos. Un modelo puede
mejorar en conjunto y a la vez empeorar mucho en un grupo pequeño pero importante.

No uses este análisis para buscar un subgrupo que te favorezca. Define los
subgrupos importantes antes de mirar los resultados finales de prueba.

Los 160 ejemplos del laboratorio son simulados: `make_data`, en `evaluation_lab.py`,
genera al azar cada etiqueta y la probabilidad que un modelo podría darle, y pone uno
de cada cuatro ejemplos en el grupo de poca luz.

**Adivina primero.** Con el umbral en 0.5, este modelo simulado obtiene un F1 de
0.806 en 120 ejemplos con luz de día y de 0.727 en 40 con poca luz. ¿Dirías en tu
informe que lo hace peor con poca luz? Anota sí o no, y tu razón.

Un subgrupo es también una muestra más pequeña, así que su puntuación tiene más
ruido. Ponle un intervalo de confianza antes de interpretar una diferencia. El laboratorio
remuestrea 2 000 veces, con reemplazo, los ejemplos de cada subgrupo (un bootstrap)
y se queda con el 95% central de los valores de F1 (`bootstrap_ci` en
`src/metrics.py`):

| Subgrupo | Ejemplos | Positivos | F1 en 0.5 | Intervalo del 95% |
|---|---:|---:|---:|---|
| daylight (luz de día) | 120 | 71 | 0.806 | 0.722 – 0.872 |
| low-light (poca luz) | 40 | 11 | 0.727 | 0.428 – 0.909 |

La diferencia, 0.0785 antes de redondear, tiene un intervalo de −0.111 a +0.347: incluye el cero.
Cuarenta ejemplos con poca luz no permiten distinguir 0.73 de 0.81. La conclusión
honesta es "todavía no hay indicios de una diferencia; hay que recoger más datos
con poca luz", no "el modelo falla con poca luz". El artículo de Miller,
[*Adding Error Bars to Evals*](https://arxiv.org/abs/2411.00640) (2024), da el
mismo consejo para los benchmarks de modelos de lenguaje: trata las preguntas como
una muestra, indica un error estándar y compara los modelos con diferencias
pareadas.

![Izquierda: precisión, exhaustividad y F1 según el umbral. Derecha: F1 por subgrupo con intervalos bootstrap del 95%.](figures/evaluation_scorecard.png)

## Fuga de datos: el camino más rápido a un avance falso

Los duplicados exactos son el caso fácil. Los casi duplicados, las muestras
múltiples de una misma persona y las fugas temporales son más difíciles. Divide por
la unidad que podría filtrarse: paciente, cliente, documento, conversación o
ventana de tiempo, no a ciegas por fila.

La función incluida comprueba si hay ids exactos repetidos entre conjuntos. En un
proyecto real, calcula también un hash del contenido normalizado y busca casi
duplicados. Lee et al.,
[*Deduplicating Training Data Makes Language Models Better*](https://arxiv.org/abs/2107.06499)
(2021), los encuentran con MinHash, una estimación barata de cuántos n-gramas de
palabras comparten dos textos, e informan de que algunos conjuntos de validación
estándar se solapaban con sus conjuntos de entrenamiento.

## Práctica

Trabaja desde el proyecto de Python del laboratorio:

```bash
cd modules/05a-data-evaluation/python
uv sync --locked
```

Ejecuta el experimento determinista:

```bash
uv run python evaluation_lab.py
```

El script escribe `../figures/evaluation_scorecard.png` y `../results/evaluation_lab.json`.
Muestra tres cosas: las métricas sobre las 160 filas con tres umbrales, para
mostrar qué se gana y qué se pierde con cada uno; el protocolo honesto, una división 112/24/24 con
el umbral elegido en validación (0.43) y el resultado presentado una sola vez en
prueba (F1 0.692, intervalo del 95% 0.444 – 0.867); y la tabla de subgrupos de
arriba. Todos los números de este README salen de ese archivo JSON.

Ejecuta las pruebas:

```bash
uv run pytest -q
```

## Ejercicios

Los esqueletos están en [`python/exercises/`](python/exercises); las respuestas
verificadas están en [`python/solutions/`](python/solutions).
Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada
archivo da su propio comando. Sin `CHECK=exercises`, las pruebas comprueban
nuestras soluciones.

1. **Elección del umbral**: elige el umbral que maximiza el F1 en validación y
   luego presenta su rendimiento en un conjunto de prueba intacto.
2. **Detector de fugas**: encuentra los ids de ejemplos que se repiten entre
   conjuntos y explica por qué quitarlos puede hacer bajar una puntuación que
   parecía buena.
3. **Calibración**: implementa el ECE. Compara dos modelos que predicen las mismas
   clases, primero con cuatro ejemplos, donde el ECE premia la casi certeza, y
   luego con diez, donde castiga el exceso de confianza. Di por qué.

## La ficha de evaluación

Rellena estas siete líneas para cada resultado que presentes. La pérdida
con datos reservados del módulo 06 es el primer resultado que las necesita:

```text
Task:
Data and split unit:
Model/artifact revision:
Decision rule:
Primary metric and important slices:
Leakage checks:
Random seed and command:
```

Es más pequeña que una model card (la ficha descriptiva de un modelo) a propósito.
Es el recibo mínimo de un experimento.

## Punto de control: ahora deberías poder…

- [ ] reconstruir cada métrica binaria a partir de TP, FP, FN y TN;
- [ ] elegir un umbral con los datos de validación sin tocar el conjunto de prueba;
- [ ] explicar la diferencia entre discriminación y calibración;
- [ ] identificar la unidad real que debe quedarse en un solo lado de una división;
- [ ] presentar tanto las métricas globales como las de los subgrupos importantes,
  con intervalos; y
- [ ] producir una ficha de evaluación que otro estudiante pueda reproducir.

## Siguiente

[Módulo 06](../06-fine-tuning/README.md): ahora sabes distinguir una mejora real de
un golpe de suerte. El módulo 06 cambia por primera vez un modelo preentrenado, con
un fine-tuning con LoRA, y pregunta qué cambió y qué no.

## Fuentes

- Stanford CS336 (datos, evaluación y modelado del lenguaje desde cero):
  <https://cs336.stanford.edu/>
- Stanford CRFM HELM (evaluación reproducible y con varias métricas de modelos
  fundacionales):
  <https://crfm.stanford.edu/helm/>
- *Hidden Technical Debt in Machine Learning Systems*:
  <https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems>
- NIST AI Risk Management Framework y Generative AI Profile:
  <https://www.nist.gov/itl/ai-risk-management-framework>
