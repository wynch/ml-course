<!-- i18n: source=README.md sha256=9280f782997f -->
# Módulo 21: Recuperación y memoria

Un modelo de lenguaje sabe lo que guardan sus pesos y lo que le muestra su prompt.
La **recuperación** (retrieval) añade cosas al prompt: busca en un almacén de textos los
pasajes que mejor encajan con la pregunta, pégalos en el prompt y deja que el modelo
responda. Este módulo construye cada pieza a mano y la mide en SQuAD, un conjunto de
preguntas cuyas respuestas están en párrafos conocidos de Wikipedia. Tiene cuatro
secciones:

1. **Embeddings**: un vector por texto, con un modelo pequeño entrenado para eso (MiniLM) y con otro que no lo fue (SmolLM2, con la media de sus estados).
2. **BM25 y un índice invertido, a mano**: con qué frecuencia cada retriever (el programa que busca los pasajes) encuentra el párrafo de una pregunta.
3. **Un bucle RAG**: SmolLM2-360M-Instruct responde 200 preguntas sin pasaje, con el primer pasaje recuperado o con el correcto.
4. **La memoria en los agentes**: dónde puede guardar un agente lo que aprendió, en una tabla.

Cada número de este README sale de un archivo JSON de [`results/`](results/), escrito por
el script que lo midió. En todas las tablas, la fila con el **párrafo de referencia**
("gold paragraph", aquel sobre el que se escribió la pregunta) es el techo: lo mejor que
un retriever podría darle a este lector.

Este módulo pertenece a la ruta 8, **Usar bien los modelos**. Léelo después del
[módulo 34](../34-prompts-as-parameters/README.md); a continuación, el
[módulo 23](../23-compression/README.md) hace un modelo más pequeño.

Los módulos 22 y 34 sacaban más de lo que el modelo ya sabía, gastando tokens y
reescribiendo la instrucción; la recuperación añade hechos que nunca tuvo. Aquí también
cambia el modelo: del Qwen3-1.7B de 4 bits del módulo 22 se vuelve al
SmolLM2-360M-Instruct del módulo 05.

**🕹 Interactivo:** [Recuperación y memoria](../../explorables/21-retrieval-and-memory.html):
escribe una pregunta y mira cómo BM25 y el coseno ordenan 200 párrafos lado a lado, lee
cuánto suma cada palabra a la puntuación de BM25 y ve qué respondió SmolLM2.

**✅ Cuestionario:** [10 preguntas](../../quizzes/21.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- convertir un texto en un vector unitario con un modelo tipo BERT y mean pooling (la media de los estados de los tokens), y buscar por coseno;
- decir por qué la media de los estados de un modelo de lenguaje es un mal vector de búsqueda;
- construir un índice invertido y calcular con él la puntuación BM25, y decir qué hacen el idf, la saturación del tf y la longitud;
- medir un retriever con recall@k (exhaustividad en k) frente a una respuesta correcta conocida;
- conectar la recuperación con la generación, y puntuar las respuestas con la coincidencia exacta y el F1 de SQuAD;
- distinguir qué parte del error de un sistema RAG viene del retriever y qué parte del lector;
- nombrar los lugares donde un agente puede guardar memoria, y lo que cuesta cada uno.

## Preparación

Cada script se ejecuta en un Mac de 16 GB en menos de tres minutos y limita su propia
memoria en la GPU de Apple; puedes leer la lección sin ejecutar nada. Qué instalar, las
licencias, los tiempos de ejecución y la memoria están al principio de
[Ejecútalo](#ejecútalo); cómo se carga MiniLM y una comprobación de que MPS y la CPU
coinciden están en las [notas de laboratorio](#notas-de-laboratorio).

## Los datos

El conjunto de validación de SQuAD tiene 10 570 preguntas. Las escribieron anotadores
contratados en línea mientras leían un párrafo de Wikipedia, y marcaron la respuesta como
un fragmento de ese párrafo; la mayoría de las preguntas llevan dos o tres de esos
fragmentos, de anotadores distintos. Varias preguntas comparten un párrafo, así que el
corpus en el que buscan los retrievers son los 2 067 párrafos distintos, de 48 artículos,
con una longitud mediana de 111 palabras. El **párrafo de referencia** de una pregunta es
el que leyó quien la escribió.

## 1 · Embeddings

Un modelo de **embedding** asigna a cada texto un vector, de modo que los textos de
significado cercano reciben vectores cercanos. Buscar significa entonces: calcular el
embedding de la pregunta, calcular una sola vez el de cada párrafo, y ordenar los párrafos
por **coseno**, el producto escalar de los dos vectores unitarios.

```python
h = model(input_ids, attention_mask).last_hidden_state     # (batch, tokens, d)
m = attention_mask[..., None]
v = (h * m).sum(1) / m.sum(1)                               # mean over real tokens, not padding
v = v / v.norm(dim=-1, keepdim=True)                        # unit length: cosine = dot product
```

`src/embed.py` aplica esta receta con dos modelos a los 2 067 párrafos y las 10 570
preguntas:

| | MiniLM | SmolLM2 mean-pool |
|---|---|---|
| Modelo | all-MiniLM-L6-v2, BERT de 6 capas | SmolLM2-360M-Instruct, decodificador de 32 capas |
| Parámetros | 22.7M | 362M |
| Tamaño del vector | 384 | 960 |
| ¿Entrenado para hacer embeddings? | sí: con unos mil millones de pares de textos relacionados, entre ellos preguntas y respuestas, para acercar los dos textos de cada par (según la model card) | no: para predecir el token siguiente, y luego para conversar |
| Entrada cortada en | 256 tokens (su propio límite): 168 párrafos cortados | 512 tokens: 9 párrafos cortados |
| Coseno mediano, pregunta y su párrafo de referencia | 0.58 | 0.86 |
| Coseno mediano, pregunta y un párrafo al azar | 0.01 | 0.69 |
| El párrafo de referencia supera al elegido al azar | 99.8% de las preguntas | 91.0% |
| El párrafo más cercano a un párrafo es del mismo artículo | 95.9% | 89.2% |

Por azar, el vecino más cercano de un párrafo sería de su mismo artículo el 2.4% de las
veces (48 artículos de tamaño desigual).

![Coseno entre una pregunta y su propio párrafo, frente a uno al azar](figures/embed.png)

La mayoría de las veces, los dos modelos ponen una pregunta más cerca de su propio párrafo
que de uno al azar, y los dos colocan juntos los párrafos de un mismo artículo. La diferencia está en
la dispersión de los cosenos. Los de MiniLM para pares sin relación quedan cerca de cero, y
los pares de referencia se separan con claridad. Los de SmolLM2 se amontonan entre 0.4 y
0.95: todos los pares parecen bastante similares, y los de referencia quedan solo un poco
más arriba. La sección 2 muestra lo que eso cuesta cuando el párrafo correcto tiene que
superar a otros 2 066, y no a uno solo elegido al azar.

Los párrafos más cercanos a cinco párrafos elegidos con un barajado de semilla fija están en
`results/embed.json`, `neighbours`. A simple vista, los tres primeros de MiniLM son del
mismo artículo en los cinco casos; los de SmolLM2, en cuatro, y para un párrafo sobre la
guerra franco-india (French and Indian War) su segundo vecino es un párrafo sobre los
hugonotes.

## 2 · BM25 y un índice invertido, a mano

**BM25** puntúa un párrafo por las palabras que comparte con la consulta, con tres
correcciones. Una palabra que está en la mayoría de los párrafos, como "the", no cuenta casi
nada; una palabra rara cuenta mucho (**idf**). La décima repetición de una palabra suma
menos que la primera (**saturación del tf**, fijada por k1). Y un párrafo largo necesita más
coincidencias para la misma puntuación (**normalización por longitud**, fijada por b):

```
idf(t)  = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))           # df: paragraphs holding t
score   = Σ over t in query  idf(t) · tf·(k1 + 1) / (tf + k1·(1 − b + b·len/avglen))
```

con k1 = 1.5 y b = 0.75, los valores por defecto habituales, sin ajustar aquí. El
tokenizador es sencillo: quita los acentos, pasa a minúsculas y conserva las secuencias de
letras y dígitos. No hay stemming (reducción a la raíz), así que "cat" y "cats" son palabras
distintas, ni lista de palabras vacías (stop words).

Un **índice invertido** guarda, para cada palabra, la lista de párrafos que la contienen y
cuántas veces. Una consulta lee solo las listas de sus propias palabras, en vez de todos los
párrafos. `src/bm25.py` construye uno en 0.11 s:

| | Valor |
|---|---|
| Palabras distintas | 22,918 |
| Entradas (palabra, párrafo) | 167,454 |
| Longitud media de un párrafo | 125.7 tokens |
| idf más bajos | "the" 0.010, "of" 0.047, "and" 0.051 |
| Entradas leídas por consulta, media | 5,404 |
| Tiempo por consulta, con el índice | 0.63 ms |
| Tiempo por consulta, recorriendo todos los párrafos | 2.6 ms (500 preguntas) |
| Mayor diferencia de puntuación, índice frente a recorrido completo | 3.1 × 10⁻⁶ |

Con 2 067 párrafos el índice es solo cuatro veces más rápido, porque palabras como "the" y
"of" tienen listas casi tan largas como el corpus; con millones de documentos la diferencia
puede crecer, y los buscadores también pueden saltarse las listas de las palabras más
comunes. Las puntuaciones no cambian.

**Adivina primero.** BM25 solo cuenta palabras compartidas; MiniLM se entrenó con unos mil
millones de pares de textos relacionados. ¿Cuál pone más a menudo el párrafo de una pregunta
en primer lugar, entre 2 067?

**Recall@k** es la proporción de preguntas cuyo párrafo de
referencia aparece entre los k primeros. Un párrafo que empata en puntuación con el de
referencia cuenta como situado por encima. Hay empates en 29 preguntas con BM25 y en 4 con
SmolLM2, nunca entre los 20 primeros, así que no cambian ningún recall de los de abajo. `src/retrieval.py` lo mide en las 10 570 preguntas:

![Recall@k de BM25 y de los dos cosenos](figures/retrieval.png)

| Retriever | @1 | @5 | @20 | Rango recíproco medio |
|---|---|---|---|---|
| BM25 | 75.5% | 91.0% | 96.1% | 0.824 |
| Coseno de MiniLM | 62.5% | 86.4% | 95.2% | 0.731 |
| Coseno de SmolLM2 mean-pool | 10.6% | 23.2% | 41.0% | 0.175 |
| Párrafo de referencia (techo) | 100% | 100% | 100% | 1 |

El rango recíproco medio es la media de 1 / (puesto del párrafo de referencia); 1 significa
siempre primero.

En el puesto 1 los dos mejores discrepan a menudo: solo BM25 acierta en 2 351 preguntas,
solo MiniLM en 981; los dos en 5 626, ninguno en 1 612.

**Cómo leerlo, con cautela.** Aquí BM25 supera a MiniLM, y eso va en contra de la idea común
de que los vectores densos superan al recuento de palabras. Tres hechos pueden explicarlo en
parte; esta ejecución no pone a prueba ninguno. Quienes escribieron SQuAD leyeron el párrafo
antes de escribir la pregunta, así que sus preguntas quizá compartan con él más palabras que
las de un desconocido; Karpukhin et al. (2020) también encontraron a BM25 por delante de su
retriever denso en SQuAD y dieron esta razón. MiniLM corta 168 párrafos en 256 tokens y
nunca ve el resto. Y la pregunta "qué párrafo" es más estrecha que "qué texto responde a
esto", la tarea para la que se entrenó MiniLM. Además, el recall frente al párrafo de
referencia se queda corto: un segundo párrafo puede contener la respuesta, y la sección 3
encuentra algunos casos así. Otros han visto lo mismo: en los 18 conjuntos de datos de BEIR
(Thakur et al., 2021), BM25 era difícil de superar, y los modelos densos a menudo quedaban
por debajo fuera de los datos con los que se entrenaron. Weller et al. (2025) muestran un
límite del propio método: un solo vector por texto no puede devolver todas las combinaciones
de documentos relevantes, y el tamaño del vector acota cuántas puede devolver.

Los vectores de SmolLM2 son una clave de búsqueda débil. La sección 1 mostró que su párrafo
de referencia supera a un párrafo al azar el 91% de las veces, y sin embargo aquí queda
primero entre 2 067 solo el 10.6% de las veces. Los estados ocultos de un modelo de lenguaje
están hechos para predecir el token siguiente, no para medir el significado por el ángulo.
Se amontonan en un cono estrecho, así que todos los pares se parecen (Ethayarajh, 2019; aquí
una pregunta y un párrafo al azar tienen un coseno mediano de 0.69). Y en un decodificador
cada token ve solo las palabras anteriores, así que la media reúne muchos estados que nunca
vieron el final del texto. Un modelo de embedding es un modelo de lenguaje que se siguió
entrenando, con pares, para este trabajo; LLM2Vec (BehnamGhader et al., 2024) convierte un
decodificador en uno de ellos: deja que cada token vea todo el texto y luego lo entrena con
pares.

## 3 · Un bucle RAG

El **RAG** (retrieval-augmented generation, generación aumentada con recuperación) pone el
pasaje recuperado en el prompt. `src/rag.py` le hace a SmolLM2-360M-Instruct 200 preguntas,
cada una sobre un párrafo distinto (un barajado de los párrafos con semilla fija, y luego
una pregunta de cada uno), de cuatro maneras:

- **sin pasaje**: solo la pregunta;
- **BM25 top-1**: la pregunta y el primer párrafo de BM25 entre los 2 067;
- **MiniLM top-1**: lo mismo con el primer párrafo de MiniLM;
- **párrafo de referencia**: la pregunta y el párrafo sobre el que se escribió.

El prompt pide "a short phrase copied from the passage" (una frase corta copiada del
pasaje), y antes va un ejemplo resuelto, sobre un pueblo inventado, como un turno anterior de
la conversación. Sin él, el modelo respondía con oraciones completas. Elegimos el ejemplo
con seis preguntas ajenas a las 200 y no lo cambiamos después. Decodificación voraz
("greedy"), 32 tokens nuevos como máximo; la respuesta es la primera línea de lo que escribe
el modelo. Cada respuesta se escribe primero en `results/rag_generations.json`; la
puntuación lee solo ese archivo, y `tests/` la recalcula a partir de él.

La **coincidencia exacta** (exact match, EM) y el **F1** son las puntuaciones propias de
SQuAD: pasar a minúsculas, quitar la puntuación y las palabras a, an, the, y luego comparar.
La EM exige que coincida la cadena entera; el F1 cuenta las palabras compartidas, así que
"Time and space" frente a "time or space" obtiene 0.67. Cada respuesta se puntúa frente a
todas las respuestas de referencia, y se conserva la mejor puntuación.

**Adivina primero.** Si le das el párrafo correcto cada vez, ¿en qué proporción de las 200
preguntas dará SmolLM2-360M exactamente la respuesta correcta?

![Coincidencia exacta y F1 en las cuatro condiciones](figures/rag.png)

| Pasaje dado | EM | F1 | Se dio el párrafo de referencia | EM cuando se dio | EM cuando no | Cadena de la respuesta en el pasaje |
|---|---|---|---|---|---|---|
| ninguno | 4.5% | 11.4% | | | | |
| BM25 top-1 | 29.0% | 40.6% | 149 de 200 | 36.9% | 5.9% | 156 de 200 |
| MiniLM top-1 | 26.0% | 37.3% | 129 de 200 | 38.0% | 4.2% | 138 de 200 |
| **párrafo de referencia (techo)** | **37.0%** | **50.9%** | 200 de 200 | 37.0% | | 200 de 200 |

"Cadena de la respuesta en el pasaje" es una búsqueda de subcadena tras la normalización de
SQuAD, así que una respuesta corta como "1" puede contar por casualidad dentro de "1956". Un
error estándar con 200 preguntas es de unos 3.3 puntos de EM. BM25 frente a MiniLM es 29.0%
frente a 26.0%: difieren en 20 preguntas, 13 a favor de BM25 y 7 a favor de MiniLM,
demasiado pocas para decir cuál es mejor. En estas 200 preguntas, el primer párrafo de BM25
fue el de referencia 149 veces (74.5%), cerca de su 75.5% en las 10 570.

Lo que muestra la tabla:

- **El lector pone el techo del sistema.** Con el párrafo correcto cada vez,
  SmolLM2-360M logra un 37% de coincidencia exacta. Un retriever perfecto añadiría 8 puntos sobre BM25 (del 29% al 37%); los otros 63 puntos los pierde el lector.
- **Un pasaje equivocado vale más o menos tan poco como ninguno.** Cuando el primer párrafo no era
  el de referencia, la EM caía al 4–6%, cerca del 4.5% sin pasaje. Siete de los 51 fallos de
  BM25 contenían aun así la cadena de una respuesta.
- **Sin pasaje, el modelo adivina.** A "Where is the Apache Point Observatory located?"
  (¿dónde está el observatorio de Apache Point?) respondió "New Mexico" sin pasaje (F1 de 0.8 frente a "Sunspot, New Mexico") y "Woods
  Hole, Mass" con el párrafo de referencia. Un pasaje ayuda en promedio, no en todas las
  preguntas.
- La EM es estricta: 32 de las 200 respuestas con el párrafo de referencia pasan de ocho
  palabras, y pierden la EM incluso cuando contienen la respuesta. El F1 les da parte de los
  puntos.

Seis respuestas de entre las cuatro condiciones, elegidas con un barajado de semilla fija,
están en `results/rag.json`, `examples`; las 800 están en el explorable.

## 4 · La memoria en los agentes

Un agente que funciona durante muchos pasos, o muchos días, necesita guardar lo que
aprendió. Tiene cuatro lugares donde ponerlo, y este módulo midió solo uno: un almacén
externo en el que se busca con la pregunta, es decir, el RAG. El propio prompt es la memoria
que menos dura; el [módulo 18](../18-beyond-attention/README.md) calcula lo que cuesta
conservarlo (la caché KV). Un resumen continuo, escrito por el modelo y devuelto a su
entrada, cambia detalle por espacio; el ejercicio (c) del módulo 10 construye uno. Escribir
en los pesos, con fine-tuning (módulo 06), es lo que más conserva, pero es lento, es difícil
de deshacer hecho por hecho y no puede citar una fuente. Los almacenes que extraen hechos de
la conversación, los fusionan y los actualizan, como Mem0 (Chhikara et al., 2025), quedan
entre un resumen continuo y un almacén de recuperación.

| Memoria | Dónde vive | La escribe | La lee | Dura | Fallo principal |
|---|---|---|---|---|---|
| Ventana de contexto | el prompt, guardado como caché KV | la conversación | la atención, en cada token | una sesión, hasta la longitud de contexto | se queda sin espacio; el costo crece con la longitud; los hechos en medio de un prompt largo se usan menos (Liu et al., 2023) |
| Resumen continuo | texto en el prompt | el modelo, cada pocos turnos | la atención | mientras se conserve | detalle perdido en cada reescritura |
| Almacén de recuperación | una base de datos de pasajes y sus vectores o su índice | el agente o un pipeline | un retriever, en cada consulta (este módulo) | hasta que se borra | el pasaje equivocado, y el lector se fía de él |
| Pesos | los parámetros del modelo | el fine-tuning | cada pasada hacia delante | hasta que se reentrena | lento, sin fuente que citar, difícil quitar un solo hecho |

## Ejecútalo

```bash
cd modules/21-retrieval-and-memory/python
```

```bash
uv sync
```

| Qué hace falta | Tamaño | Dónde |
|---|---|---|
| Validación de SQuAD v1.1 (`rajpurkar/squad`, revisión `7b6d24c`) | 1.8 MB | caché de Hugging Face, la primera vez que ejecutas cualquier script |
| all-MiniLM-L6-v2 (`sentence-transformers/all-MiniLM-L6-v2`, revisión `1110a24`) | 91 MB (seis archivos del repositorio) | caché de Hugging Face, la primera vez que ejecutas `embed.py` |
| SmolLM2-360M-Instruct | ~700 MB | caché de Hugging Face; el módulo 05 ya lo descargó |
| Vectores de párrafos y preguntas | 40 MB | `~/.cache/huggingface/mlcourse/squad-7b6d24c/`, escritos por `embed.py` |

**Licencias.** SQuAD (Rajpurkar et al., [SQuAD: 100,000+ Questions for
Machine Comprehension of Text](https://arxiv.org/abs/1606.05250), 2016) tiene licencia
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); sus párrafos vienen de
Wikipedia. `results/` y el explorable citan preguntas, respuestas y párrafos de SQuAD (el
explorable incluye 200 párrafos sin cambios); esas citas siguen bajo CC BY-SA 4.0. MiniLM y
SmolLM2 son Apache-2.0.

**La protección del portátil.** Todos los scripts importan `src/common.py` antes que torch.
Ese archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, así que una ejecución que crece demasiado en la GPU de
Apple se detiene con un error en vez de empujar al Mac a usar swap. Cada script registra su
tiempo y su pico de memoria en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver de MPS |
|---|---|---|---|
| `src/embed.py` | 2.76 | 2.65 GB | 2.99 GB |
| `src/retrieval.py` | 0.14 | 1.20 GB | 0 (se ejecuta en la CPU) |
| `src/rag.py` | 1.82 | 2.46 GB | 3.79 GB |

Medido en un Apple M5 con 16 GB, torch 2.14.1. `embed.py` carga MiniLM, lo libera y luego
carga SmolLM2.

Cada script imprime sus números, escribe `results/<name>.json` y, con `--figures`, vuelve a
dibujar su figura. Ejecútalos en orden: `retrieval.py` y `rag.py` leen los vectores que
`embed.py` guarda en caché.

```bash
uv run python src/embed.py --figures
```

```bash
uv run python src/retrieval.py --figures
```

```bash
uv run python src/rag.py --figures
```

`rag.py` reutiliza `results/rag_generations.json` cuando existe y solo vuelve a puntuar;
añade `--regenerate` para ejecutar otra vez el modelo.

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
referencia, en [`solutions/`](solutions/). Cada ejercicio te pide predecir antes de ejecutar.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_bm25.py`**: construye el índice invertido y BM25 con cuatro documentos
  de juguete. La prueba compara tus puntuaciones con `src/bm25.py` y con un recorrido
  completo sin índice.
- **(b) `exercise_b_squad_f1.py`**: escribe la normalización, la coincidencia exacta y el F1
  de SQuAD. La prueba los comprueba en diez casos resueltos a mano.
- **(c) `exercise_c_embed_search.py`**: mean pooling, vectores unitarios y una búsqueda por
  coseno con MiniLM usando solo `transformers`. La prueba compara tus vectores con los que
  guardó `embed.py`.

## Pruebas

```bash
uv run pytest
```

Veinticinco pruebas, menos de 10 segundos cuando MiniLM y SQuAD ya están en caché. Comparan
nuestras soluciones con los scripts y con valores calculados a mano, las respuestas en caché con
la tabla del RAG, los resultados guardados en el repositorio con el presupuesto del portátil,
y el explorable con los resultados.

## Para ir más lejos

- Reordenar (rerank): deja que un cross-encoder lea juntos la pregunta y cada uno de los 20
  primeros párrafos, y reordénalos; un recall@20 por encima del 95% deja margen.
- Búsqueda híbrida: suma las puntuaciones de BM25 y del coseno, cada una escalada a [0, 1];
  los dos aciertan en preguntas distintas (2 351 y 981 más arriba).
- Una prueba más justa de la recuperación densa usa preguntas escritas sin tener el párrafo
  a la vista, como Natural Questions; mira Karpukhin et al. más abajo.

## Punto de control: ahora deberías poder…

- calcular el embedding de un texto con mean pooling y buscar por coseno;
- decir por qué la media de los estados de un modelo de lenguaje busca mal;
- construir un índice invertido, calcular la puntuación BM25 y decir qué hacen el idf, k1 y b;
- leer un recall@k, y decir por qué el recall frente a un solo párrafo de referencia se queda corto;
- repartir el error de un sistema RAG entre retriever y lector con una fila que usa el pasaje de referencia;
- nombrar cuatro lugares donde un agente guarda memoria y cómo falla cada uno.

## Siguiente

[Módulo 23](../23-compression/README.md). Este módulo cierra la primera mitad de la ruta 8,
sacar más de un modelo. El módulo 23 abre la segunda: hacer que un modelo sea más barato de
ejecutar, y medir lo que cuesta cada recorte.

## Enlaces

- Rajpurkar et al., [SQuAD: 100,000+ Questions for Machine Comprehension of Text](https://arxiv.org/abs/1606.05250) (2016)
- Robertson y Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019) (2009)
- Reimers y Gurevych, [Sentence-BERT](https://arxiv.org/abs/1908.10084) (2019)
- Wang et al., [MiniLM](https://arxiv.org/abs/2002.10957) (2020); [model card de all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020)
- Karpukhin et al., [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906) (2020)
- Ethayarajh, [How Contextual are Contextualized Word Representations?](https://arxiv.org/abs/1909.00512) (2019)
- BehnamGhader et al., [LLM2Vec: Large Language Models Are Secretly Powerful Text Encoders](https://arxiv.org/abs/2404.05961) (2024)
- Thakur et al., [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663) (2021)
- Weller et al., [On the Theoretical Limitations of Embedding-Based Retrieval](https://arxiv.org/abs/2508.21038) (2025)
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172) (2023)
- Chhikara et al., [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413) (2025)

## Notas de laboratorio

### Cómo se carga MiniLM

Cargamos MiniLM solo con `transformers` (`AutoModel`), no con el paquete
sentence-transformers, y escribimos nosotros su pooling: el `modules.json` del repositorio
indica mean pooling y luego normalización L2, y `snapshot_download` descarga solo los seis
archivos que leen `AutoModel` y `AutoTokenizer`, no las copias ONNX, OpenVINO y TensorFlow
del repositorio.

### MPS frente a la CPU

MiniLM con ocho párrafos, en MPS y luego en la CPU: diferencia
absoluta máxima de 1.6 × 10⁻⁷ entre los vectores unitarios (en `results/embed.json`,
`mps_vs_cpu`). SmolLM2 con un prompt RAG de 326 tokens: diferencia absoluta máxima en los
logits de 1.3 × 10⁻⁴ (los logits van de −29.8 a 34.5), mismo token top-1 en todas las
posiciones (en `results/rag.json`, `mps_vs_cpu`).
