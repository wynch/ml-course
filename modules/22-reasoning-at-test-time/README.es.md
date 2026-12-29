<!-- i18n: source=README.md sha256=9c1c26a5e5d1 -->
# Módulo 22: Razonar en tiempo de prueba

Un modelo entrenado todavía puede ganar exactitud después del entrenamiento, gastando
más tokens en cada pregunta.

**Ruta 8 · Usar bien los modelos** pregunta: *¿Cómo sacas más de un modelo entrenado, y
cómo haces que sea más barato de ejecutar?* Tiene dos mitades. La primera saca más de un
modelo: este módulo gasta más tokens en cada pregunta; el módulo 34 ajusta las palabras
del prompt; el módulo 21 añade, por recuperación, datos que el modelo nunca tuvo. La
segunda lo abarata: el módulo 23 encoge un modelo entrenado y mide lo que cuesta cada
recorte; el módulo 28 entrena con pocos bits desde el principio y redondea la caché KV.
Léelos en ese orden, 22, 34, 21, 23, 28, que no es el de sus números.

Este módulo mide tres maneras de gastar tokens, y luego lo que añade el entrenamiento,
con los mismos 200 problemas de matemáticas de primaria y el mismo modelo pequeño:

1. **Cadena de pensamiento** (chain of thought): dejar que el modelo escriba sus pasos antes de la respuesta, frente a "solo respuesta".
2. **Autoconsistencia** (self-consistency): muestrear n respuestas y quedarse con la más común, para n = 1 a 8.
3. **Best-of-n** (quedarse con la mejor de n): dejar que el modelo califique sus propias muestras y quedarse con la mejor; exactitud frente a tokens gastados.
4. **Qué añade un entrenamiento al estilo de o1**: un párrafo, sin código.

Cada número de este README sale de un archivo JSON de [`results/`](results/), y cada
exactitud, de un archivo de generaciones en caché de
[`results/generations/`](results/generations/). El análisis nunca ejecuta el modelo; lee
esos archivos.

**Qué números salen del modelo de 4 bits: todos.** Cada respuesta, voto y calificación
sale aquí de `mlx-community/Qwen3-1.7B-4bit`: Qwen3-1.7B con sus pesos redondeados a
4 bits (16 niveles por peso; el [módulo 23](../23-compression/README.md) mide lo que eso
cuesta), ejecutado en MLX, con el modo de pensamiento (thinking mode) apagado. Con pesos
en precisión completa, un modelo más grande o el modo de pensamiento encendido saldrían
otros números. Lee cada cifra como "lo que hizo este modelo de 1.7B a 4 bits", no como
"lo que hace Qwen3".

**🕹 Interactivo:** [Razonar en tiempo de prueba](../../explorables/22-reasoning-at-test-time.html):
recorre las respuestas reales, ocho muestras por problema, desliza n y mira cómo se mueven
el voto y las curvas de exactitud.

**✅ Cuestionario:** [10 preguntas](../../quizzes/22.html): ponte a prueba cuando hayas leído las cuatro secciones.

## Objetivos

Al terminar podrás:

- darle a un modelo de chat ejemplos resueltos en el prompt y leer un número en su respuesta;
- decir qué se gana con la cadena de pensamiento en un benchmark de matemáticas, y qué cuesta en tokens;
- aplicar la autoconsistencia y leer su curva, y decir por qué "alguna de las n es correcta" es su techo;
- usar un modelo como su propio calificador, y decir qué valen sus calificaciones;
- comparar métodos con los mismos tokens en vez de con el mismo n;
- decir qué añade el razonamiento aprendido por refuerzo que el muestreo en tiempo de prueba no puede dar.

## Preparación

Regenerar las respuestas lleva unos 32 minutos en un Mac con chip de Apple, en tramos de
menos de cinco minutos; todo lo demás lee las respuestas en caché y no necesita ningún
modelo. Todos los números de aquí salen de la GPU, con MLX. Qué instalar, los tiempos y la
memoria están al principio de [Ejecútalo](#ejecútalo); una comparación de las salidas de la
GPU y la CPU y una comprobación de reproducibilidad están en las
[notas de laboratorio](#notas-de-laboratorio).

## El prompt

Cada condición le muestra al modelo los mismos 8 ejemplos resueltos, como turnos de chat.
Es el prompt few-shot (con pocos ejemplos) del
[módulo 20](../20-in-context-learning/README.md), con soluciones desarrolladas donde el
módulo 20 tenía etiquetas:

```
user:      Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. ...
assistant: Natalia sold 48/2 = 24 clips in May.
           Natalia sold 48+24 = 72 clips altogether in April and May.
           The answer is 72.
...        (7 more)
user:      Question: <the test problem>
assistant: <think>

           </think>

```

Antes de responder, Qwen3 puede escribir un bloque de razonamiento, que las apps de chat
pliegan, entre `<think>` y `</think>`. Nosotros lo apagamos: `apply_chat_template(...,
enable_thinking=False)` cierra el bloque vacío, así que todo el razonamiento de este módulo
queda a la vista. Los ejemplos pasan por el modelo una sola vez; cada problema reutiliza sus
claves y valores (la caché KV del módulo 07).

**Leer la respuesta.** `gsm8k.extract` toma el número que sigue al último "the answer is"; si
no lo hay, el último número de la respuesta. Escribimos 50 respuestas a mano, con el resultado
que debe dar cada una, antes de ejecutar ninguna generación; las 50 pasan
(`tests/test_extract.py`). El modelo casi siempre ignora el formato de los ejemplos: solo 8 de
las 200 respuestas voraces ponen un número después de "answer is", así que las puntuaciones
descansan en la rama del último número. Las demás terminan en markdown, "**Answer:** $18" o
"\boxed{4}", que es lo que lee la rama del último número.

## 1 · Cadena de pensamiento

Dos condiciones con decodificación voraz (greedy: siempre el token más probable):

- **solo respuesta**: los ejemplos terminan en "The answer is 72.", sin pasos;
- **cadena de pensamiento**: los ejemplos muestran sus pasos; la respuesta puede llegar a 256 tokens.

Los ejemplos de "solo respuesta" no bastaron: en una primera ejecución, las 200 respuestas
se pusieron a razonar de todos modos ("Let's break down the problem…") y agotaron sus
16 tokens. Por eso, en esa condición la respuesta empieza ahora con "The answer is", escrito
por nosotros, y el modelo solo rellena el número.

**Adivina primero.** Solo respuesta, o los pasos primero: ¿cuántos de los 200 problemas
acertará cada una?

![Solo respuesta frente a cadena de pensamiento; longitudes de las cadenas voraces](figures/cot.png)

| Condición | Exactitud | Tokens escritos por problema |
|---|---|---|
| Solo respuesta, empieza con "The answer is" | 15.0% | 13 |
| Cadena de pensamiento, voraz | **61.5%** | 189 |

La cadena de pensamiento acierta en 99 problemas donde "solo respuesta" falla, y falla en 6
donde "solo respuesta" acierta. Es en los pasos donde un modelo de este tamaño hace sus
cuentas: obligado a dar primero un número, no tiene dónde trabajar.

**El tope de tokens.** El modelo escribe un markdown largo (títulos, negritas, LaTeX), así que
57 de las 200 respuestas voraces chocan con el tope de 256 tokens a mitad de la solución (el
pico del panel derecho). Las respuestas terminadas son correctas 116 veces de 143 (81%); las
cortadas, 7 de 57, cuando el último número escrito resulta ser la respuesta. Fijamos el tope
antes de la ejecución y lo mantuvimos; un tope mayor probablemente subiría todas las
exactitudes de este módulo.

## 2 · Autoconsistencia

Wang et al. (2022), [Self-Consistency Improves Chain of Thought
Reasoning](https://arxiv.org/abs/2203.11171): muestrea varias cadenas con una temperatura
mayor que 0, lee la respuesta de cada una y quédate con la más común. Las cadenas erróneas
distintas tienden a acabar en números erróneos distintos, mientras que las correctas
coinciden.

Cada problema recibió 8 muestras a temperatura 0.7, con el mismo prompt. Una respuesta sin
número no vota; un empate va a la respuesta que apareció primero. El resultado cambia según
qué n muestras voten, así que la curva promedia todas las C(8, n) maneras de elegirlas.

**Adivina primero.** ¿Cuántos puntos sumará un voto entre 5 muestras al 61.5% de la
decodificación voraz?

![Exactitud según n: el voto, su techo, una sola muestra](figures/vote.png)

| n | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Voto mayoritario, media sobre los subconjuntos | 61.1% | 61.1% | 64.3% | 66.2% | 67.2% | 68.2% | 68.4% | 69.5% |
| Alguna de las n es correcta (techo) | 61.1% | 69.5% | 73.5% | 75.9% | 77.5% | 78.5% | 79.3% | 80.0% |

La decodificación voraz obtiene un 61.5%. Una muestra a temperatura 0.7 obtiene un 61.1% de media,
y las 8 tiradas van del 58.5% al 65.0%: muestrear, por sí solo, cuesta poco aquí. Dos muestras
no votan mejor que una, porque un empate 1–1 va a la primera. A partir de tres, las ganancias
se reducen, aunque no de manera uniforme: +3.2 puntos de 2 a 3, +1.9 de 3 a 4, y después
alrededor de un punto o menos por muestra (+0.2 de 6 a 7, +1.1 de 7 a 8).

**Una prueba fijada antes de la ejecución.** Escribimos, antes de cualquier generación, que un
voto entre las 5 primeras muestras debería superar a la decodificación voraz por entre 3 y 10
puntos. Obtiene un 69.0% frente a un 61.5%: +7.5 puntos. De los 27 problemas en los que difieren, el
voto gana 21 y pierde 6 (prueba exacta de los signos, p = 0.006). Es un solo modelo, 200
problemas y una sola semilla por problema, y el tope de 256 tokens corta a mitad de la solución
57 respuestas voraces y 465 de las 1 600 muestras, lo que probablemente baja los dos números;
dice que la ganancia es real en este montaje, no cuánto vale en otros.

**El techo.** Un voto solo puede elegir una respuesta que haya dado alguna muestra. En el 80% de
los problemas, al menos una de las 8 muestras es correcta; el voto acierta en el 69.5%. La
diferencia, 10.5 puntos, son respuestas correctas que perdieron el voto. En el otro 20%, ningún
voto ayuda, por muchas muestras que voten. Brown et al. (2024) llaman a este techo **cobertura**
(coverage): a lo largo de cuatro órdenes de magnitud de muestras siguió creciendo, mientras que
los votos mayoritarios y los modelos de recompensa se estancaban.

**El acuerdo como confianza.** La proporción de muestras que respalda la respuesta ganadora dice
hasta qué punto fiarse de ella:

| Grupo más grande entre las 8 | Problemas | Voto correcto |
|---|---|---|
| las 8 coinciden | 83 | 81 |
| 6 o 7 | 34 | 26 |
| 4 o 5 | 33 | 19 |
| 3 o menos | 50 | 13 |

## 3 · Best-of-n con el modelo como su propio calificador

Un **verificador** puntúa cada muestra, y best-of-n se queda con la mejor. Los buenos
resultados usan un verificador aparte y entrenado (Cobbe et al., 2021) o un modelo de recompensa
que califica cada paso (Lightman et al., 2023). Nosotros usamos uno barato: el mismo modelo, al
que se le pregunta en un chat nuevo si una muestra es correcta. Hay una señal aún más barata que
no necesita un segundo prompt: las probabilidades que el modelo da a sus propios tokens mientras
escribe la muestra (Kang et al., 2025; Fu et al., 2025). Nuestras muestras en caché no las
guardan, así que este módulo no puede probarla.

```
Here is a math word problem and a proposed solution.
Problem: ...
Proposed solution: <the sample>
Is the proposed solution correct, including its final answer? Reply with only Yes or No.
```

No leemos ninguna respuesta; leemos las probabilidades de "Yes" y "No" como token siguiente y
tomamos el **log-odds** (logaritmo del cociente de las dos probabilidades), log P(Yes) − log P(No):
cuántas veces más probable es Yes que No, en escala logarítmica. (P(Yes) / (P(Yes) + P(No)) da
el mismo orden, pero se redondea a 1.0 en 602 de las 1 600 muestras.)

El calificador dice Yes a casi todo: "Yes" es su token más probable en 1 587 muestras, "No" en
4. Como juez no sirve. Para ordenar las muestras sí contiene algo de señal: las correctas tienen
un log-odds mediano de 14.6, las erróneas de 10.9, y una muestra correcta al azar queda por
delante de una errónea al azar el 82% de las veces. Esa proporción es el **AUC** (área bajo la
curva ROC): 0.5 es el azar, 1 un orden perfecto; aquí, 0.82.

![Exactitud según los tokens escritos; log-odds del calificador en las muestras correctas y erróneas](figures/cost.png)

| n | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Voto mayoritario | 61.1% | 61.1% | 66.2% | 69.5% |
| Best-of-n, autocorregido | 61.1% | 65.4% | 68.1% | 70.5% |
| Voto ponderado por P(Yes) / (P(Yes) + P(No)) | 61.1% | 65.1% | 67.8% | 70.0% |
| Tokens escritos por problema, muestras 1 a n | 188 | 382 | 762 | 1,517 |

Las tres exactitudes son medias sobre todos los subconjuntos de tamaño n. Best-of-n va por
delante del voto simple en cada n a partir de 2, por 4.3 puntos con n = 2 y 1.0 con n = 8. Con
n = 2 deshace los empates del voto con la calificación. El voto ponderado queda entre los dos.

**Contar tokens.** El panel izquierdo pone todos los métodos en un mismo eje: los tokens que el
modelo escribe por problema. La cadena de pensamiento cuesta unas 14 veces lo que cuesta "solo
respuesta" y suma 46.5 puntos. El siguiente ×8 en tokens, de una cadena a ocho, suma unos 8.
Best-of-n también hace que el modelo lea cada muestra una vez más para calificarla, unos 298
tokens por muestra; leer es más barato que escribir, porque el modelo procesa un prompt en una
sola pasada, pero no es gratis, y el panel izquierdo no lo incluye.

**Qué muestra esto y qué no.** Con este modelo y estos 200 problemas, más tokens en tiempo de
prueba dieron más exactitud, con rendimientos que bajan cuando n crece. No muestra que el orden
de los tres métodos se mantenga en otros casos: con n = 8, las diferencias entre el voto, el voto
ponderado y best-of-n son de 0.5 a 1 punto, 1 a 2 problemas de 200. Un autocalificador cuyo token
más probable es "Yes" en 1 587 de 1 600 muestras (y que pone Yes por encima de No en 1 596)
engañaría a quien leyera su respuesta en lugar de sus probabilidades.

## 4 · Qué añade un entrenamiento al estilo de o1

Todo lo anterior no toca los pesos: el modelo razona como lo dejaron el preentrenamiento y el
ajuste con instrucciones, y nosotros muestreamos en torno a eso. Los modelos de razonamiento
entrenan el razonamiento mismo. DeepSeek-R1 (2025) publica su receta: el modelo escribe cadenas
largas, una regla comprueba la respuesta final (correcta o errónea, como hace nuestra regex) y que
el razonamiento esté entre etiquetas think, y el aprendizaje por refuerzo hace más probables las
cadenas que acaban bien (el módulo 24 construye el aprendizaje por refuerzo desde cero; el módulo
17 trata el aprendizaje a partir de preferencias). En R1-Zero, la versión entrenada solo con
aprendizaje por refuerzo, las cadenas se alargan durante el entrenamiento y empiezan a volver
sobre pasos anteriores, aunque ninguna recompensa ni ningún prompt pide ni una cosa ni la otra. El
propio R1 añade unos miles de ejemplos escritos antes de ese entrenamiento. Después parte
de nuevo del modelo base y lo ajusta con unos 800 000 ejemplos, tres de cada
cuatro de ellos cadenas que escribió su modelo entrenado y que se conservaron porque acababan bien,
y añade recompensas de preferencia en una última ronda de aprendizaje por refuerzo. OpenAI describe
o1 (2024) como entrenado con aprendizaje por refuerzo a gran escala, y da pocos detalles.

Cuánto añade ese entrenamiento es objeto de debate. Yue et al. (2025) encuentran que un modelo
entrenado así resuelve más problemas en un solo intento, pero que su modelo base, sin ese
entrenamiento, resuelve más cuando se le permiten muchos intentos: pass@k con k grande, el techo
"alguna de las n es correcta" de la sección 2. Según esa lectura, el entrenamiento sobre todo hace
más probables las buenas cadenas del modelo base, en vez de enseñarle otras nuevas. Liu et al. (2025)
encuentran que la autocomprobación ya está presente en el modelo base antes del entrenamiento, y que
las cadenas más largas son en parte un artefacto de la regla de entrenamiento. Shao et al. (2025)
hacen subir 21.4 puntos en MATH-500 a un modelo de matemáticas Qwen2.5 con recompensas aleatorias, frente a
29.1 con las verdaderas; otras familias de modelos no mejoraron así, y este módulo usa un modelo
Qwen. Además, una cadena escrita no siempre es lo que llevó a la respuesta (Chen et al., 2025). El
modo de pensamiento de Qwen3, que apagamos, viene de un entrenamiento de ese tipo en sus modelos más
grandes; su informe dice que los pequeños, entre ellos el de 1.7B, lo aprendieron por destilación de
los grandes. Las dos cosas se combinan: un modelo entrenado para razonar todavía puede ganar con
votos y verificadores.

## Ejecútalo

```bash
cd modules/22-reasoning-at-test-time/python
```

```bash
uv sync
```

| Qué hace falta | Tamaño | Dónde |
|---|---|---|
| `mlx-community/Qwen3-1.7B-4bit`, revisión `3b1b1768` | 923 MB | caché de Hugging Face, en la primera ejecución de `generate.py` |
| `openai/gsm8k`, config `main`, revisión `740312ad`: parquet de prueba y de entrenamiento | 0.4 MB + 2.3 MB | caché de Hugging Face, en la primera ejecución de `generate.py` |
| Las generaciones en caché | 1.4 MB | guardadas en el repositorio: `results/generations/` |

GSM8K (Cobbe et al., 2021, licencia MIT) contiene problemas de matemáticas de primaria con
enunciado, cada uno con una solución desarrollada que termina en `#### <number>`. Usamos los
primeros 200 problemas de prueba en el orden del archivo, y los primeros 8 de entrenamiento como
ejemplos resueltos. Qwen3-1.7B tiene licencia Apache-2.0. MLX es la biblioteca de arrays de Apple;
`mlx-lm` ejecuta modelos de lenguaje sobre ella. Este módulo necesita un Mac con chip de Apple para
regenerar las respuestas; el análisis, las figuras, los ejercicios y las pruebas no necesitan ningún
modelo.

**La protección del portátil.** MLX no tiene un tope de memoria como el watermark de MPS en torch,
así que los scripts solo miden: el tiempo transcurrido, el pico de RSS del proceso y el pico de
memoria de Metal según el propio MLX (`mx.get_peak_memory`). La generación se ejecuta en tramos de
cinco minutos como mucho, y cada uno sigue donde se queda su archivo:

| Script | Minutos | Pico de RSS | Pico de Metal |
|---|---|---|---|
| `src/generate.py`, las cuatro etapas, 11 tramos | 31.9 en total, tramo más largo 4.6 | 1.70 GB | 3.95 GB (muestreo, 8 respuestas a la vez) |
| `src/analyse.py` | menos de 0.1 | 0.03 GB | 0 |
| `src/device_check.py` | 3.87 | 1.71 GB | 1.21 GB |

De `results/analysis.json` (`generation_log`) y `results/device_check.json`. El número de tramos
incluye una ejecución de "solo respuesta" que descartamos (la sección 1 dice por qué). Medido en un
Apple M5 con 16 GB, MLX 0.32.4, mlx-lm 0.32.2.

Reconstruye todos los números y figuras a partir de las generaciones en caché, sin modelo:

```bash
uv run python src/analyse.py --figures
```

Vuelve a dibujar las figuras, o reescribe el bloque de datos del explorable:

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

Regenera las respuestas (unos 32 minutos de generación en tramos; borra antes el archivo de una
etapa para empezarla de nuevo, y ejecuta cada etapa hasta que imprima `"remaining": 0`):

```bash
uv run python src/generate.py direct
```

```bash
uv run python src/generate.py greedy
```

```bash
uv run python src/generate.py sample
```

```bash
uv run python src/generate.py verify
```

La comparación de la GPU con la CPU:

```bash
uv run python src/device_check.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar, y ninguno
necesita el modelo: leen los resultados guardados en el repositorio.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_extract.py`**: escribe el lector de respuestas. La prueba lo ejecuta con las 50
  respuestas escritas a mano y con las 1 800 respuestas en caché, y lo compara con `src/gsm8k.py`.
- **(b) `exercise_b_vote.py`**: escribe el voto con su regla de desempate, y su exactitud media sobre
  todos los subconjuntos de n muestras. La prueba compara tu curva con `results/analysis.json`.
- **(c) `exercise_c_best_of_n.py`**: escribe best-of-n y el voto ponderado a partir de las
  calificaciones en caché. Predice primero cuál supera al voto simple con n = 8.

## Pruebas

```bash
uv run pytest
```

64 pruebas, menos de un segundo, sin modelo. Comprueban el lector de respuestas con las 50 respuestas
conocidas, nuestras soluciones frente a `src/`, `results/analysis.json` frente a una nueva lectura de las
generaciones en caché, el presupuesto del portátil y el explorable frente a los resultados.

## Para ir más lejos

- Enciende el modo de pensamiento (`enable_thinking=True`) y sube el tope: las respuestas se vuelven
  mucho más largas, y la exactitud debería moverse. Mantén cada tramo por debajo de cinco minutos.
- Cambia el calificador por otro modelo, o pídele que califique paso a paso.
- Presupuesto forzado (budget forcing; s1, Muennighoff et al., 2025): con el pensamiento encendido,
  corta el bloque en una longitud fija, o añade "Wait" cuando el modelo intente parar, y mira la
  exactitud frente a los tokens.
- Ejecuta el mismo proceso con `mlx-community/Qwen3-4B-Instruct-2507-4bit`, para ver si el voto gana
  menos con un modelo más fuerte.

## Punto de control: ahora deberías poder…

- decir por qué la exactitud de "solo respuesta" es tan baja en un modelo pequeño, y qué cuesta la cadena de pensamiento;
- leer una curva de autoconsistencia y su techo, y decir por qué n = 2 no añade nada con nuestra regla de desempate;
- decir por qué un calificador que responde Yes a todo todavía puede ordenar las muestras;
- comparar métodos de tiempo de prueba con los mismos tokens;
- decir qué le hace un tope fijo de tokens a la puntuación de un modelo que escribe mucho;
- decir qué cambia el razonamiento aprendido por refuerzo que el muestreo no puede cambiar, y por qué se debate cuánto añade.

## Siguiente

[Módulo 34](../34-prompts-as-parameters/README.md). Este módulo dejó fijo el prompt y gastó más
tokens en cada pregunta; el módulo 34 deja fijo el modelo y entrena la propia instrucción.

## Enlaces

- Cobbe et al., [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168) (2021), GSM8K y best-of-n con un verificador entrenado
- Wei et al., [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903) (2022)
- Wang et al., [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171) (2022)
- Lightman et al., [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) (2023)
- Snell et al., [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314) (2024)
- OpenAI, [Learning to Reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/) (2024)
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- Brown et al., [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787) (2024)
- Kang et al., [Scalable Best-of-N Selection for Large Language Models via Self-Certainty](https://arxiv.org/abs/2502.18581) (2025)
- Fu et al., [Deep Think with Confidence](https://arxiv.org/abs/2508.15260) (2025)
- Muennighoff et al., [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) (2025)
- Yue et al., [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (2025)
- Liu et al., [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (2025)
- Shao et al., [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947) (2025)
- Chen et al., [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) (2025)
- Qwen Team, [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (2025)
- [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) · [mlx-community/Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notas de laboratorio

### GPU frente a CPU

Una pasada hacia delante con los primeros 32 tokens del primer problema de
prueba, los mismos tokens en la GPU y en la CPU, con MLX. Tal como el módulo ejecuta el modelo, con
activaciones en bfloat16, los logits difieren hasta en 9.3 (media 1.08; van de −20 a 36.8), y el
token más probable coincide en 17 de 32 posiciones. Convertidos a float32, con los mismos pesos de
4 bits, los dos dispositivos coinciden con un margen de 0.06 y en las 32 posiciones. La ejecución de
la GPU en bfloat16 se queda a menos de 0.85 de su ejecución en float32, también con acuerdo en las 32
posiciones; la que se desvía es la de la CPU en bfloat16 (9.3 respecto a su propia ejecución en
float32). La causa es el kernel de CPU de MLX para el producto de matrices de 4 bits: en una capa, su
error en bfloat16 es igual, hasta cinco decimales, al de un producto en numpy que redondea a bfloat16
cada paso de la suma acumulada (0.352, frente a 0.043 del kernel de GPU). Ese kernel también es lento:
la pasada en CPU en bfloat16 tarda casi cuatro minutos para 32 tokens. Todos los números de este
módulo salen de la GPU. En `results/device_check.json`.

### Reproducir

`generate.py` es determinista con decodificación voraz: borramos las 5 últimas
respuestas de la condición "solo respuesta" y las 3 últimas voraces, lo ejecutamos de nuevo y obtuvimos los mismos
bytes. Las muestras se repiten con la misma versión de MLX, porque el lote de 8 de cada problema tiene
su propia semilla.

### Un lector de respuestas menos estricto

Una comprobación menos estricta que escribimos después de leer las respuestas (el primer número tras el
último "answer") discrepa de la regla en 1 respuesta voraz terminada, donde las dos lecturas son
erróneas; en las 1 600 muestras convertiría 3 erróneas en correctas y 1 correcta en errónea.
