<!-- i18n: source=README.md sha256=93a56bb0954e -->
# Módulo 34: Los prompts como parámetros

Si los pesos de un modelo se quedan congelados, ¿podemos entrenar en su lugar las
palabras que tiene delante, y se comporta ese entrenamiento como un entrenamiento?

Este módulo trata la instrucción de un prompt como el parámetro de un modelo
congelado. Un Qwen3 pequeño etiqueta preguntas según el tipo de cosa que piden; un
programa fijo puntúa sus respuestas; cuatro optimizadores reescriben la instrucción
para subir esa puntuación en 60 preguntas de entrenamiento, todos con el mismo
presupuesto. Luego las instrucciones elegidas se enfrentan a 800 preguntas que nunca
vieron. Tiene seis secciones:

1. **La tarea, las divisiones y el evaluador**: tipos de pregunta de TREC, un modelo congelado, una puntuación sin nada de suerte.
2. **APE y OPRO a mano**: escribir instrucciones a partir de ejemplos; dejar que el optimizador lea su propio historial de puntuaciones.
3. **Un "gradiente" en texto**: una crítica y una edición al estilo de TextGrad, con el paso deshecho cuando empeora.
4. **Un bucle al estilo de GEPA**: reflexionar sobre unas pocas respuestas, conservar un hijo solo si gana en ellas, sacar los padres de un frente de Pareto.
5. **Qué muestran las ejecuciones**: ganancias en el conjunto reservado con 3 semillas, la brecha de sobreajuste y el balance de las expectativas.
6. **Al estilo de la biblioteca**: la misma tarea en DSPy, ajustada con su optimizador GEPA.

Después, una sección sobre las matemáticas: qué se parece aquí al descenso de gradiente y qué no.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió, o de un registro de ejecución de
[`results/runs/`](results/runs/), con una línea por evento. Lo que esperábamos se
escribió en [`results/expectations.json`](results/expectations.json) antes de las
ejecuciones; las [notas de laboratorio](#notas-de-laboratorio) evalúan cada línea.

Este módulo pertenece a la ruta 8, **Usar bien los modelos**. Léelo después del
[módulo 22](../22-reasoning-at-test-time/README.md), que gastaba más tokens en cada
pregunta con el prompt fijo; aquí lo que se mueve es el prompt. Reutiliza el modelo y
la configuración de MLX del módulo 22, y la lectura de las puntuaciones que un modelo
da al token siguiente, del [módulo 05](../05-transformers-library/README.md).
Luego, el [módulo 21](../21-retrieval-and-memory/README.md) busca un pasaje para que
el modelo lo lea.

**🕹 Interactivo:** [Los prompts como parámetros](../../explorables/34-prompts-as-parameters.html):
cinco diapositivas, una predicción, la repetición evento por evento de cualquiera de las
doce ejecuciones, y cada instrucción elegida con su puntuación de prueba por etiqueta.

**✅ Cuestionario:** [10 preguntas](../../quizzes/34.html): ponte a prueba cuando hayas leído las secciones.

## Objetivos

Al terminar podrás:

- plantear un prompt como un parámetro: un modelo congelado, un evaluador fijo, un conjunto de entrenamiento y uno reservado, un presupuesto;
- escribir APE, OPRO, un paso al estilo de TextGrad y un bucle al estilo de GEPA, cada uno en menos de cien líneas;
- comparar optimizadores con el mismo presupuesto, con varias semillas, en preguntas que la búsqueda nunca vio;
- medir cuánto exagera una puntuación de entrenamiento, y decir por qué una búsqueda de prompts sobreajusta;
- decir qué comparte un "gradiente en texto" con un gradiente y qué le falta;
- ejecutar la misma búsqueda con DSPy.

## Preparación

Una ejecución de un optimizador tarda unos 4 a 12 minutos, cortada en tramos de menos
de cinco minutos; el análisis lee los registros guardados en el repositorio y no
necesita ningún modelo. Qué instalar, los tiempos y la memoria están al principio de
[Ejecútalo](#ejecútalo); dos problemas que corregimos antes de las ejecuciones
definitivas están en las [notas de laboratorio](#notas-de-laboratorio).

## 1 · La tarea, las divisiones y el evaluador

**Dos modelos, dos trabajos.** El modelo de tarea, cuyo prompt ajustamos, es
Qwen3-1.7B con pesos de 4 bits y el modo de pensamiento (thinking) apagado (el modelo
del módulo 22). El optimizador, que escribe y edita instrucciones, es
Qwen3-4B-Instruct-2507 con pesos de 4 bits; no tiene modo de pensamiento. Los dos son
Apache-2.0 y corren en MLX con `mlx-lm`. **No se usó ninguna clave de API**: aquí cada
llamada corre en el Mac, así que las propuestas son las de un modelo de 4B. Los
artículos de abajo reportan resultados con modelos más grandes (las cifras principales
de TextGrad salen de ajustar prompts para GPT-4o, por ejemplo; Yuksekgonul et al., 2024,
resumen); nuestros números dicen qué hacen estos métodos con un optimizador de 4B, no
qué hacen a esa escala.

**Los datos.** TREC (Li y Roth, 2002) clasifica cada pregunta por el tipo de
respuesta que busca, con seis etiquetas generales: abbreviation, entity, description,
human, location, number (abreviatura, entidad, descripción, persona, lugar, número).
"Who wrote Hamlet?" (¿quién escribió Hamlet?) busca una persona; "What is a fjord?"
(¿qué es un fiordo?), una descripción; "How tall is Everest?" (¿cuánto mide el
Everest?), un número. Las etiquetas siguen las reglas propias del conjunto de datos,
que un lector no puede adivinar solo con los nombres: una definición es una
descripción, pero una pregunta que pide un color o un animal busca una entidad. Ese
hueco es lo que una instrucción puede llenar. La ficha del conjunto de datos no indica
ninguna licencia; lo descargamos del Hub y solo guardamos en el repositorio las
preguntas que citan los registros y las instrucciones.

[`src/task.py`](python/src/task.py). El prompt tiene un marco fijo y una sola parte
libre, la instrucción:

```
user:      <instruction>

           Question: <the question>
           Reply with one word: abbreviation, entity, description, human, location or number.
assistant: <think>

           </think>

           ▸ the scorer reads the next token here
```

**El evaluador nunca muestrea.** Lee las puntuaciones que el modelo de tarea da al
token siguiente, toma el primer token de cada etiqueta (con inicial minúscula o
mayúscula) y responde con la etiqueta cuyo token puntúa más alto. La misma instrucción
obtiene siempre la misma puntuación, así que un cambio en la puntuación es un cambio en
la instrucción, no suerte. Las activaciones se calculan en float32: en bfloat16, las
puntuaciones de las etiquetas de una pregunta (log-probabilidades, en nats: unidades de
logaritmo natural) se movían hasta 2.25 según el lote en el que caía (ninguna respuesta
cambió); en float32, hasta 0.15.

**Tres divisiones**, todas sorteadas una sola vez con la semilla 0:

| División | Preguntas | Origen | Reparto de las etiquetas | Quién la ve |
|---|---|---|---|---|
| entrenamiento | 60 | archivo de entrenamiento de TREC | 10 por etiqueta | los optimizadores, como puntuaciones y errores |
| reservado | 300 | archivo de entrenamiento de TREC, otras preguntas | 50 por etiqueta | nadie, hasta el final |
| prueba | 500 | archivo de prueba de TREC | la propia del archivo | nadie, hasta el final |

Entrenamiento menos reservado es el **sobreajuste**: mismo origen, mismo reparto, solo
cambian las preguntas. La prueba añade un cambio de reparto (la prueba de TREC tiene 138
descripciones y 9 abreviaturas) y de origen.

**El presupuesto.** Cada ejecución puede puntuar **2 400 preguntas de entrenamiento**:
40 pasadas completas por las 60, o más pasadas con lotes más pequeños. Una instrucción
repetida se consulta, no se vuelve a puntuar. Cuando se agota el presupuesto, la
ejecución se queda con la instrucción de mejor exactitud de entrenamiento, y solo
entonces la puntúa en el conjunto reservado y en el de prueba.

Dos instrucciones fijas marcan la escala ([`src/baseline.py`](python/src/baseline.py),
[`results/baseline.json`](results/baseline.json)):

| Instrucción | Palabras | entrenamiento | reservado | prueba |
|---|---|---|---|---|
| línea base: "Classify the question by the type of its answer." (clasifica la pregunta por el tipo de su respuesta) | 9 | 60.0% | 55.3% | 49.0% |
| escrita a mano a partir de las definiciones de etiquetas de TREC, antes de cualquier ejecución | 106 | 68.3% | 58.3% | 56.0% |

Todas las ejecuciones parten de la línea base. La línea base ya muestra una brecha de
4.7 puntos entre entrenamiento y reservado: 60 preguntas son pocas, y los dos conjuntos
difieren por azar. La brecha de una ejecución solo cuenta más allá de esa. En la prueba,
la línea base acierta el 97% de las preguntas de número y el 3% de las de descripción:
casi nunca responde "description". Frente a la línea base, la instrucción escrita a mano
gana 77 preguntas de prueba y pierde 42. La prueba exacta de los signos pregunta qué
probabilidad tendría un reparto tan desigual de los desacuerdos si cada uno se decidiera
a cara o cruz: p = 0.0017.

## 2 · APE y OPRO a mano

[`src/optimise.py`](python/src/optimise.py). Los dos usan el modelo optimizador para
escribir instrucciones y el evaluador para juzgarlas; se diferencian en lo que se le
muestra al optimizador.

**APE** (Zhou et al., 2022) trabaja hacia atrás, a partir de ejemplos. Le mostramos al
optimizador seis preguntas de entrenamiento con su etiqueta y le preguntamos qué
instrucción recibió una persona para etiquetarlas así. Eso da 32 instrucciones, cada una
a partir de sus propios seis ejemplos; se puntúan todas. Luego viene la segunda etapa de
APE: pedir reformulaciones de las cuatro mejores, hasta agotar el presupuesto. Nada en
APE lee los errores.

**OPRO** (Yang et al., 2023) le muestra al optimizador su propio historial: las 20
mejores instrucciones hasta el momento, cada una con su exactitud de entrenamiento, de
peor a mejor, más tres preguntas etiquetadas, y le pide una instrucción nueva que supere
a todas. Cuatro propuestas por paso. El historial de puntuaciones hace el papel de una
curva de pérdida que el optimizador puede leer.

| Semilla | APE: entrenamiento | reservado | prueba | OPRO: entrenamiento | reservado | prueba |
|---|---|---|---|---|---|---|
| 0 | 73.3% | 62.3% | 58.0% | 78.3% | 64.0% | 61.4% |
| 1 | 73.3% | 66.0% | 60.2% | 70.0% | 61.3% | 57.8% |
| 2 | 76.7% | 65.3% | 59.8% | 71.7% | 64.3% | 66.8% |
| media ± de | 74.4 ± 1.9 | 64.6 ± 2.0 | 59.3 ± 1.2 | 73.3 ± 4.4 | 63.2 ± 1.6 | 62.0 ± 4.5 |

De [`results/analysis.json`](results/analysis.json); "de" es la desviación estándar
entre las 3 semillas. Los dos superan el 55.3% en el conjunto reservado y el 49.0% en la
prueba de la línea base con todas las semillas, y los dos superan a nuestra instrucción
escrita a mano en el conjunto reservado.

**En qué se fue el presupuesto.** La mejor instrucción de APE apareció tras 420, 2 100 y
2 340 de sus 2 400 preguntas: con dos semillas la ganadora fue una reformulación, de la
segunda etapa. La de OPRO apareció tras 240, 360 y 360, y el último 85% o más de su
presupuesto no encontró nada mejor (figura de abajo, `found_at_calls` en el análisis). El
optimizador seguía proponiendo, pero el historial que leía ya estaba cerca del techo de
lo que podía escribir.

![Mejor exactitud de entrenamiento hasta el momento según el presupuesto gastado, 12 ejecuciones](figures/curves.png)

## 3 · Un "gradiente" en texto

TextGrad (Yuksekgonul et al., 2024) construye una analogía con la retropropagación: la
crítica que un LLM hace de una salida ocupa el lugar de un gradiente, y la edición de un
LLM que sigue esa crítica ocupa el lugar de un paso. Pryzant et al. (2023) aplicaron
antes la misma idea a los prompts, con una búsqueda en haz (beam search) sobre las
ediciones. Nuestro paso, con el mismo espíritu y escrito desde cero:

1. Sortea 12 preguntas de entrenamiento; quédate con las que la instrucción actual falla.
2. **"Gradiente"**: muéstrale al optimizador la instrucción y esos errores
   (pregunta, respuesta del modelo, respuesta correcta); pregúntale qué parte de la
   instrucción los causó y cómo debería cambiar, sin reescribirla.
3. **"Paso"**: muéstrale la instrucción y la crítica; pídele que la reescriba.
4. Puntúa la nueva versión en las 60. **Consérvala solo si la exactitud de
   entrenamiento no baja**; si baja, deshaz el paso.

El paso 4 es nuestro. Sin él, una ejecución es un paseo aleatorio con una deriva de signo
desconocido; con él, el método es un ascenso de colinas (hill climbing) sobre propuestas
que una crítica ha orientado.

| Semilla | entrenamiento | reservado | prueba | palabras |
|---|---|---|---|---|
| 0 | 76.7% | 66.0% | **71.2%** | 152 |
| 1 | 75.0% | 69.0% | 66.4% | 190 |
| 2 | 78.3% | 69.7% | 51.6% | 154 |
| media ± de | 76.7 ± 1.7 | 68.2 ± 2.0 | 63.1 ± 10.2 | 165 |

**La mayoría de los pasos fueron en la dirección equivocada.** Con las 3 semillas, el bucle
dio 117 pasos de edición. Frente a la instrucción de la que partía cada edición, 12
subieron la exactitud de entrenamiento, 4 la dejaron igual (se conservaron, como permite
la regla) y 101 la bajaron y se deshicieron (panel izquierdo de abajo; `raised`, `tied` y
`worse` en el análisis). La comparación no es del todo justa con la crítica: ella vio los
errores cometidos en unas 12 preguntas, y la edición se juzgó con las 60. Aun así, un paso de
gradiente con un tamaño de paso lo bastante pequeño baja la pérdida en el lote del que
salió; la mayoría de estas ediciones ni siquiera ayudó en el conjunto completo.

**Copió preguntas de entrenamiento dentro de la regla.** Las ganadoras tienen de 152 a
190 palabras y ponen preguntas de entrenamiento como ejemplos: de 1 a 2 por ejecución
comparten cinco palabras seguidas con una pregunta de entrenamiento, y ninguna con una
pregunta reservada o de prueba (`quotes` en el análisis). La instrucción de la semilla 0
cita entera "What is a Cartesian Diver?" (¿qué es un ludión?). También le dice al modelo que "Who was the Prophet of Medina?" (¿quién fue el profeta de Medina?)
pide una persona; el conjunto de entrenamiento contiene "Who is the Prophet of Medina ?", con una sola palabra distinta.
Eso es aprenderse los ejemplos, no la regla, y es una de las fuentes de la brecha de más
abajo.

![Izquierda: cada edición al estilo de TextGrad, conservada o deshecha. Derecha: cada hijo al estilo de GEPA en sus 6 preguntas](figures/steps.png)

## 4 · Un bucle al estilo de GEPA

GEPA (Agrawal et al., 2025) añade dos ideas. **Mutación reflexiva**: el optimizador lee
unos pocos casos completos, cada uno con comentarios, y propone una instrucción hija.
**Selección de Pareto**: los padres no son solo los mejores en promedio, sino cualquier
candidata que sea la mejor en al menos una pregunta de entrenamiento, de modo que las
instrucciones que son buenas en cosas distintas siguen todas en juego.

Nuestro bucle, en cada paso:

1. Encuentra el **frente de Pareto**: toda candidata que iguala la mejor puntuación en al
   menos una pregunta de entrenamiento y a la que ninguna otra domina (igual de buena en
   todas, mejor en alguna). Sortea un padre con un peso igual al número de preguntas en
   las que es el mejor, que con puntuaciones de acierto o fallo es su número de
   respuestas correctas.
2. Sortea 6 preguntas de entrenamiento. Muéstrale al optimizador el padre y, para cada
   pregunta, su respuesta y "Right." (correcto) o "Wrong. The correct label is X."
   (incorrecto; la etiqueta correcta es X).
3. El optimizador escribe un hijo. Puntúalo en las mismas 6 (6 de presupuesto).
4. Si acierta más de las 6 que el padre, puntúalo en las 60 (60 de presupuesto) y
   añádelo a la reserva de candidatas. Si no, descártalo.

La prueba barata con un minilote permite al bucle probar muchos más hijos que si cada uno
exigiera una pasada completa. El GEPA original puntúa las candidatas en un conjunto de
Pareto aparte y añade un paso de fusión que combina dos padres; nosotros usamos las 60
preguntas de entrenamiento para los dos papeles y dejamos fuera la fusión.

| Semilla | entrenamiento | reservado | prueba | palabras |
|---|---|---|---|---|
| 0 | 78.3% | 70.3% | 64.4% | 186 |
| 1 | 78.3% | 68.0% | 69.4% | 101 |
| 2 | 80.0% | 69.7% | 53.0% | 153 |
| media ± de | 78.9 ± 1.0 | **69.3 ± 1.2** | 62.3 ± 8.4 | 147 |

El bucle escribió 222 hijos con las 3 semillas; 96 (43%) ganaron en sus 6 preguntas y
pasaron a una pasada completa, así que la reserva de cada ejecución tenía de 31 a 33
instrucciones. En promedio, 14.3 de ellas estaban en el frente de Pareto, cerca del 45% de
la reserva. Con puntuaciones de acierto o fallo, "la mejor en una pregunta" solo significa
"la acierta", así que el peso de un padre es simplemente su número de respuestas
correctas. La búsqueda al estilo de GEPA tiene las mejores medias de entrenamiento y del
conjunto reservado de los cuatro métodos, con la menor variación entre semillas en el
reservado.

## 5 · Qué muestran las ejecuciones

![La instrucción elegida de cada ejecución en las tres divisiones](figures/splits.png)

| | entrenamiento | reservado | prueba | ganancia en prueba sobre la línea base |
|---|---|---|---|---|
| línea base | 60.0% | 55.3% | 49.0% | |
| escrita a mano | 68.3% | 58.3% | 56.0% | +7.0 |
| APE | 74.4 ± 1.9 | 64.6 ± 2.0 | 59.3 ± 1.2 | +10.3 ± 1.2 |
| OPRO | 73.3 ± 4.4 | 63.2 ± 1.6 | 62.0 ± 4.5 | +13.0 ± 4.5 |
| estilo TextGrad | 76.7 ± 1.7 | 68.2 ± 2.0 | 63.1 ± 10.2 | +14.1 ± 10.2 |
| estilo GEPA | 78.9 ± 1.0 | 69.3 ± 1.2 | 62.3 ± 8.4 | +13.3 ± 8.4 |

**El conjunto reservado y el de prueba cuentan historias distintas.** En el reservado, con
el mismo origen y el mismo equilibrio que el entrenamiento, las variaciones entre semillas
son de 1 a 2 puntos, y con todas las semillas los dos métodos que leen errores (estilo
TextGrad, estilo GEPA) superan a los dos que no (APE, OPRO); las medias difieren entre 3.6 y
6.1 puntos. En la prueba, las variaciones del estilo TextGrad y del estilo GEPA suben a entre 8 y 10 puntos, y el
orden se rompe. La causa es el reparto de las etiquetas. La prueba tiene un 28% de preguntas de
descripción y un 23% de número; el entrenamiento y el reservado, un 17% de cada una. La
semilla 2 del estilo TextGrad y la semilla 2 del estilo GEPA puntúan un 69.7% en el
reservado, cerca de lo más alto, pero en la prueba aciertan el 9% y el 25% de las
descripciones y el 34% y el 48% de los números (la línea base: 3% y 97%). Sus ganancias en
prueba sobre la línea base no son significativas (prueba de los signos, p = 0.36 y 0.17);
las de las otras diez ejecuciones sí, con p por debajo de 0.002. Son doce pruebas
estadísticas separadas sin corrección por hacer muchas pruebas; con p por debajo de 0.002, las diez
sobrevivirían a una corrección de Bonferroni para doce (0.05 / 12 ≈ 0.004). Una puntuación
en 60 preguntas equilibradas no puede ver lo que más importa con otro reparto.

**La brecha de sobreajuste.** En promedio por método, las instrucciones elegidas puntúan de
8.4 a 10.1 puntos más en entrenamiento que en el conjunto reservado, frente a 4.7 de la
línea base: de 3.8 a 5.4 puntos más allá de la brecha propia de la línea base (antes de redondear), 4.8 de media
en las 12 ejecuciones. Interpretamos la mayor parte como el costo de elegir la
mejor de 30 a 40 candidatas con 60 preguntas. Una exactitud de entrenamiento cercana al 75%
en 60 preguntas tiene un error estándar de unos 5.6 puntos, así que, entre 40 candidatas de
igual valor real, la que mejor puntúa en entrenamiento tenderá a haber tenido unos puntos de
suerte: la maldición del ganador. Copiar preguntas de entrenamiento en la instrucción se
suma a eso.

![Exactitud en el conjunto reservado frente a la de entrenamiento para cada instrucción elegida](figures/overfit.png)

Antes de las ejecuciones escribimos ocho expectativas: seis se cumplieron y dos fallaron.
Esperábamos que ninguna ejecución llegara al 70% en la prueba, pero la semilla 0 del estilo
TextGrad puntuó un 71.2%. El otro fallo y el balance completo están en las
[notas de laboratorio](#notas-de-laboratorio).

## 6 · Al estilo de la biblioteca: DSPy

[`src/library.py`](python/src/library.py). DSPy (Khattab et al., 2023) describe una llamada
a un modelo como una firma con tipos, aquí `question -> label`, donde la etiqueta es uno de
los seis nombres, y optimiza el texto de la llamada según una métrica. Su optimizador
`dspy.GEPA` implementa el artículo de GEPA. DSPy accede a los modelos por una interfaz HTTP
al estilo de OpenAI, así que el script arranca dos procesos locales de `mlx_lm.server`, con
los mismos dos modelos de antes, y conecta DSPy a ellos. La métrica devuelve la puntuación
y los mismos comentarios que daba nuestro bucle: "Right." o "Wrong. The correct label is X."
Configuración: 600 llamadas a la métrica, un cuarto del presupuesto de nuestras ejecuciones,
para que quepa en una sesión; las 60 preguntas de entrenamiento como conjunto de
entrenamiento y como conjunto de Pareto, igual que en nuestro bucle; semilla 0; una sola
ejecución.

DSPy no usa nuestro evaluador. Envuelve la instrucción en su propio prompt, le pide al
modelo que genere y extrae la etiqueta del texto. Por eso reportamos dos números para lo que
encontró: su propia exactitud, y la de la instrucción encontrada puesta en nuestra plantilla
y nuestro evaluador.

| | Formato propio de DSPy, reservado | Nuestro evaluador: entrenamiento | reservado | prueba |
|---|---|---|---|---|
| instrucción de la línea base | 45.7% | 60.0% | 55.3% | 49.0% |
| instrucción que encontró el GEPA de DSPy | **59.7%** | 46.7% | 47.0% | 52.4% |

De [`results/library_evaluate.json`](results/library_evaluate.json) y
[`results/library_score.json`](results/library_score.json). El GEPA de DSPy creó 9
candidatas en 603 llamadas a la métrica y se quedó con el primer hijo de la línea base,
encontrado tras 69 llamadas; en las 60 preguntas de entrenamiento, en su propio formato,
puntuó un 61.7% frente al 40.0% de la línea base
([`results/library_compile.json`](results/library_compile.json)).

**En su propio marco funcionó**: +14.0 puntos en el conjunto reservado. **En el nuestro,
no**: pierde 8.3 puntos en el reservado y gana 3.4 en la prueba, un reparto de 164
victorias y 147 derrotas (p = 0.36). Lee la instrucción que encontró y verás claro el
motivo. Enumera ocho tipos de respuesta: cuatro etiquetas reales, cuatro inventadas
("place", "date", "quantity", "concept": lugar, fecha, cantidad, concepto), y ni location ni
number. Además, llama entidad a una persona antes de corregirse. Dentro de DSPy, la firma
nombra las seis etiquetas reales y su analizador rechaza cualquier otra respuesta, y ahí la
instrucción aun así sumó 14 puntos; en nuestra plantilla, donde la instrucción es la única
explicación que tiene el modelo de lo que significan las etiquetas, lo despistó. Una instrucción queda ajustada
al marco en el que se puntuó. Es una razón más por la que un prompt es un parámetro de un
programa entero, no un texto portátil, y por la que la comparación del módulo pasa por un
único evaluador fijo.

## Qué se parece al descenso de gradiente y qué no

Escribe el modelo como f(θ, p, x): pesos θ, prompt p, pregunta x. Al entrenar una red, p queda
fijo y se mueve θ. Aquí θ está fijo y se mueve p:

```
p* = argmax over strings p of  (1/60) · Σ  1[ f(θ, p, xᵢ) = yᵢ ]
```

**Lo que se conserva.** Hay una pérdida sobre datos de entrenamiento, un conjunto reservado
que mide cuánto exagera esa pérdida, un presupuesto, semillas y una curva de la mejor
puntuación según el presupuesto gastado. El sobreajuste se comporta como con los pesos:
elegir entre muchas candidatas con las mismas 60 preguntas amplió la brecha entre
entrenamiento y reservado (sección 5). La búsqueda al estilo de GEPA puntúa a los hijos con
6 preguntas cada vez, una estimación barata y ruidosa en el lugar de un minilote. Lee (2026)
defiende que esta capa de texto merece tratarse como algo que se entrena por derecho propio,
y que un texto corto es un parche compacto sobre lo que un modelo preentrenado ya sabe, lo
que lo hace eficiente en muestras cuando los datos escasean; aquí 60 preguntas movieron la
exactitud en el conjunto reservado entre 7.9 y 14.0 puntos, según el método, sin cambiar ningún
peso.

**Lo que no.** Cuatro cosas, todas visibles en las ejecuciones:

1. **No hay derivada.** La exactitud es una función escalonada de una cadena de texto; las
   cadenas no tienen un entorno en el que "un poco más de esta palabra" signifique algo. Un
   gradiente necesita una pérdida que cambie suavemente con el parámetro; aquí el parámetro
   es discreto y la pérdida salta.
2. **Un "gradiente en texto" no tiene tamaño, y su signo no está garantizado.** Un paso de gradiente con
   una tasa de aprendizaje lo bastante pequeña baja la pérdida en su lote, siempre. Nuestras
   críticas, aplicadas como ediciones, bajaron la exactitud de entrenamiento en 101 de 117
   pasos. No hay una tasa de aprendizaje que reducir, y dos críticas no se pueden sumar ni
   escalar.
3. **El optimizador es un muestreador.** Cada "paso" saca una cadena nueva del modelo de 4B, a
   partir de la anterior y de algunos comentarios. Lo que hace subir a los métodos es la
   regla que conserva o descarta lo que sale: la mejor de una reserva (APE, OPRO), deshacer
   si empeora (estilo TextGrad), ganar en el minilote y entonces entrar en la reserva de
   Pareto (estilo GEPA). Eso es búsqueda estocástica, más cercana a la evolución, que
   construye el módulo 35 en la ruta 9, que a los optimizadores del módulo 14.
4. **El parámetro puede guardar los datos.** Los pesos también pueden memorizar, pero un prompt
   puede citar tal cual una pregunta de entrenamiento, y las ejecuciones al estilo de TextGrad
   lo hicieron (sección 3).

Así que la "optimización de prompts" es una búsqueda en un espacio en el que un modelo de
lenguaje hace fácil proponer. La analogía con los gradientes da nombre a las piezas; no trae
las garantías.

## Ejecútalo

```bash
cd modules/34-prompts-as-parameters/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| `mlx-community/Qwen3-1.7B-4bit`, revisión `3b1b1768` | 923 MB | caché de Hugging Face; lo descargó el módulo 22 |
| `mlx-community/Qwen3-4B-Instruct-2507-4bit`, revisión `50d42775` | 2.1 GB | caché de Hugging Face, en la primera ejecución de un optimizador |
| `CogComp/trec`, sus archivos parquet (revisión `65752bf5`, `refs/convert/parquet`) | 0.4 MB | caché de Hugging Face, en la primera ejecución |
| Los registros de ejecución | guardados en el repositorio | `results/runs/` |

**La protección del portátil.** MLX no tiene un límite de memoria como el de torch para MPS
(el watermark), así que los scripts solo miden: el tiempo, el pico de RSS del proceso y el pico de memoria
de Metal de MLX. Una ejecución se detiene tras 3.5 minutos y sigue desde su archivo de estado;
un paso puede tardar un minuto, así que un tramo no llega a cinco.

| Script | Tramos | Minutos por tramo | Minutos por ejecución | Pico de RSS | Pico de Metal |
|---|---|---|---|---|---|
| `src/baseline.py` | 1 | 1.70 | | 1.29 GB | 2.41 GB |
| `src/optimise.py ape`, 3 ejecuciones | 3 | 3.68 a 3.89 | 3.7 a 3.9 | 3.53 GB | 4.54 GB |
| `src/optimise.py opro`, 3 ejecuciones | 6 | 1.14 a 4.07 | 5.2 a 5.5 | 3.53 GB | 7.07 GB |
| `src/optimise.py textgrad`, 3 ejecuciones | 12 | 0.35 a 3.74 | 11.2 a 12.1 | 3.53 GB | 4.67 GB |
| `src/optimise.py gepa`, 3 ejecuciones | 9 | 3.08 a 3.59 | 10.2 a 10.4 | 3.53 GB | 4.67 GB |
| `src/library.py compile`, `evaluate`, `score` | 3 | 5.03, 3.99, 1.30 | | 0.15 GB, 0.15 GB, 1.26 GB | sin medir, sin medir, 2.31 GB |

Del campo `chunks` de cada `results/runs/*.json` y del campo `guard` de los demás archivos de
resultados. El último tramo de una ejecución también puntúa a la ganadora en el conjunto
reservado y en el de prueba, cerca de medio minuto que la tabla no incluye. El pico de OPRO
viene de su prompt largo: veinte instrucciones con sus puntuaciones. La etapa `compile` de DSPy
duró 5.03 minutos, justo por encima de nuestra regla de cinco minutos: el presupuesto de GEPA
corre dentro de una sola llamada a DSPy, que no podemos cortar en tramos. Sus dos servidores de
modelos son procesos aparte, así que la protección no mide su memoria.

Medido en un Apple M5 con 16 GB, MLX 0.32.4, mlx-lm 0.32.2.

Reconstruye todos los números, el balance de las expectativas y las figuras a partir de los
registros guardados en el repositorio, sin ningún modelo (lee TREC de la caché de Hugging Face
para contar las preguntas citadas y puntuar cada etiqueta):

```bash
uv run python src/analyse.py --figures
```

Reescribe el bloque de datos del explorable:

```bash
uv run python src/export_explorable.py
```

La línea base y la instrucción escrita a mano:

```bash
uv run python src/baseline.py
```

Las doce ejecuciones, tramo a tramo (cada método y semilla hasta que imprima
`"remaining": 0`); de una en una, con `src/optimise.py <method> <seed>`:

```bash
caffeinate -ims ./run_all.sh
```

La vía de DSPy, en tres etapas:

```bash
uv run python src/library.py compile
```

```bash
uv run python src/library.py evaluate
```

```bash
uv run python src/library.py score
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar, y
ninguno necesita un modelo.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_pareto.py`**: escribe el frente de Pareto del que la búsqueda al estilo de
  GEPA saca sus padres. La prueba del ejercicio lo compara con `src/optimise.py` en 200 reservas al azar.
- **(b) `exercise_b_sign_test.py`**: escribe la prueba exacta de los signos, que dice si la
  ganancia en prueba de una instrucción es más que suerte. La prueba del ejercicio la compara con
  `results/analysis.json` en todas las ejecuciones.
- **(c) `exercise_c_curve.py`**: reconstruye la curva de la mejor puntuación hasta el momento de
  cada ejecución a partir de su registro, y averigua cuánto presupuesto necesitó la ganadora.

## Pruebas

```bash
uv run pytest
```

54 pruebas, cerca de un segundo. Comprueban nuestras soluciones frente a `src/`, que cada ejecución gastó
su presupuesto y se quedó con la primera de sus mejores, la protección del portátil, que
`results/analysis.json` se recalcula a partir de los archivos guardados en el repositorio, las
divisiones, los datos del explorable y el archivo del cuestionario. Sin ningún modelo.

## Para ir más lejos

- Dale a la búsqueda al estilo de GEPA su propio conjunto de Pareto, separado de las preguntas
  de entrenamiento, como hace el artículo, y mira si se reduce la brecha de sobreajuste.
- Puntúa cada candidata con preguntas nuevas en cada paso (un minilote, como hace SGD) en vez
  de con las mismas 60, y compara la ganancia en el conjunto reservado.
- Cambia el optimizador por el propio modelo de tarea: ¿puede un modelo de 1.7B mejorar su
  propia instrucción?
- Añade ejemplos few-shot (unos pocos ejemplos con su respuesta) al parámetro, como hace MIPROv2 de
  DSPy (Opsahl-Ong et al., 2024), y mira si superan a una instrucción más larga.

## Punto de control: ahora deberías poder…

- decir cuál es el parámetro, qué está congelado y por qué el evaluador no debe tener nada de suerte;
- explicar APE, OPRO, un paso al estilo de TextGrad y un bucle al estilo de GEPA en dos líneas cada uno;
- leer una curva de la mejor puntuación hasta el momento según el presupuesto, y decir por qué solo puede subir;
- decir cuánto exageró la puntuación de entrenamiento, y por qué elegir la mejor de muchas sobreajusta;
- decir qué le falta a un gradiente en texto que un gradiente sí tiene;
- ejecutar el GEPA de DSPy con un modelo local.

## Siguiente

[Módulo 21](../21-retrieval-and-memory/README.md). El módulo 22 gastó más tokens y este módulo
reescribió la instrucción, pero los dos trabajaron solo con lo que el modelo ya sabía; el módulo
21 añade hechos que nunca tuvo, pegando en el prompt un pasaje recuperado.

## Enlaces

- Zhou et al., [Large Language Models Are Human-Level Prompt Engineers](https://arxiv.org/abs/2211.01910) (2022), APE
- Yang et al., [Large Language Models as Optimizers](https://arxiv.org/abs/2309.03409) (2023), OPRO
- Pryzant et al., [Automatic Prompt Optimization with "Gradient Descent" and Beam Search](https://arxiv.org/abs/2305.03495) (2023)
- Yuksekgonul et al., [TextGrad: Automatic "Differentiation" via Text](https://arxiv.org/abs/2406.07496) (2024)
- Agrawal et al., [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) (2025)
- Khattab et al., [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714) (2023)
- Opsahl-Ong et al., [Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs](https://arxiv.org/abs/2406.11695) (2024), MIPROv2
- Lee, [We Should Take Text Optimization More Seriously](https://yoonholee.com/blog/2026/we-should-take-text-optimization-more-seriously/) (2026): el texto que rodea a un modelo como algo que se entrena
- Xia et al., [Regularized Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2609.24972) (2026): la búsqueda en la capa de texto sobreajusta al conjunto en el que evoluciona
- Li y Roth, [Learning Question Classifiers](https://aclanthology.org/C02-1150/) (COLING 2002), los tipos de pregunta de TREC
- MIT MAS.S62, [How to AI an AI for (Almost) Anything](https://mit-mi.github.io/how2ai-course/fall2026/), otoño de 2026: un curso que trata la optimización de prompts; aquí no se ha tomado nada de él
- [CogComp/trec](https://huggingface.co/datasets/CogComp/trec) · [mlx-community/Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) · [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [DSPy](https://dspy.ai/) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notas de laboratorio

### Dos problemas corregidos antes de las ejecuciones

Dos problemas con los que nos topamos, los dos corregidos antes de las ejecuciones de esta
lección. Sin un límite para la caché de búferes de MLX, la primera ejecución de APE creció hasta
12 GB de memoria residente en 20 minutos, porque MLX guardaba en su caché los búferes liberados
para reutilizarlos, y el Mac empezó a usar swap; `common.limit_cache()` la limita a 512 MB. Y con
la pantalla apagada, el Mac entró en un reposo ligero que detuvo una evaluación durante 17
minutos; las ejecuciones de esta lección lo mantuvieron despierto con `caffeinate`. Borramos esas
dos primeras ejecuciones y empezamos de nuevo.

### Balance de las expectativas

Según [`results/expectations.json`](results/expectations.json)
(escrito antes de las ejecuciones) y `expectations` en el análisis: 6 cumplidas, 2 fallidas.

| | Expectativa | Resultado |
|---|---|---|
| E1 | todas las ejecuciones superan a la línea base en la prueba | cumplida, al pie de la letra: las 12 lo hacen, pero 2 por márgenes que caben en el azar (p = 0.36, 0.17) |
| E2 | el mejor método gana al menos 5 puntos en la prueba | cumplida: +14.1 (estilo TextGrad) |
| E3 | la brecha más allá de la de la línea base es de 3 a 10 puntos en promedio | cumplida: 4.8 |
| E4 | el estilo GEPA supera a APE en la prueba por al menos 2 puntos | cumplida: 3.0 |
| E5 | menos de la mitad de los pasos al estilo de TextGrad suben la exactitud de entrenamiento | cumplida: 12 de 117 |
| E6 | al menos dos métodos varían 2 puntos o más entre semillas en la prueba | cumplida: OPRO, estilo TextGrad y estilo GEPA |
| E7 | el GEPA de DSPy queda a 5 puntos o menos de nuestro estilo GEPA en la prueba | fallida: 52.4% frente a 62.3% (sección 6) |
| E8 | ninguna ejecución llega al 70% en la prueba | fallida: la semilla 0 del estilo TextGrad puntúa un 71.2% |
