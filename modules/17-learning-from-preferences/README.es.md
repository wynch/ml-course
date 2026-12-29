<!-- i18n: source=README.md sha256=198e6ecb8646 -->
# Módulo 17: Aprender de preferencias

Los módulos 05 y 06 enseñaron a un modelo mostrándole buenas respuestas. Este módulo
enseña, en cambio, a partir de elecciones: un juez ve dos respuestas y dice cuál es mejor.

**Ruta 6 · Señal y memoria** pregunta: *¿Qué puede cambiar además de los datos: la
señal de la que aprende un modelo y la memoria que lleva consigo?* Es más fácil decir
cuál de dos respuestas es mejor que escribir una buena, así que se pueden reunir
elecciones donde las buenas respuestas escasean. Este módulo cambia la señal, que pasa
a ser una elección entre dos respuestas; el módulo 18 cambia la memoria, que pasa a ser
un estado de tamaño fijo que se lleva de token en token en lugar de una caché KV que
crece; el módulo 27 pregunta cuánto puede recordar un estado así, y por qué el campo
pasó del decaimiento a la regla delta.

Este módulo tiene cuatro secciones, cada una con sus números y, salvo la sección 2, una figura:

1. **Bradley-Terry**: puntuaciones a partir de elecciones, primero con elementos inventados y luego como cabeza de recompensa sobre un modelo real.
2. **DPO a mano**: la pérdida, deducida de Bradley-Terry y una penalización KL, y comprobada con TRL.
3. **DPO al estilo de la biblioteca**: TRL + LoRA sobre SmolLM2-360M-Instruct, 200 pasos.
4. **Sesgo de longitud**: en los datos, en la cabeza de recompensa, en DPO.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió.

Este es el primer módulo de la ruta 6, **Señal y memoria**. Después, el
[módulo 18](../18-beyond-attention/README.md) cambia la atención por un estado que se
lleva de token en token.

**🕹 Interactivo:** [Aprender de preferencias](../../explorables/17-learning-from-preferences.html):
arrastra las puntuaciones de los elementos y mira las probabilidades de cada par, mueve β
y observa la pérdida DPO de un par, lee respuestas de antes y después del entrenamiento.

**✅ Cuestionario:** [10 preguntas](../../quizzes/17.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- ajustar puntuaciones de Bradley-Terry a partir de elecciones por pares, y decir cuántas elecciones necesita un ranking;
- entrenar una cabeza de recompensa lineal sobre un modelo congelado y medirla con pares reservados;
- deducir la pérdida DPO a partir de Bradley-Terry y una penalización KL, y calcularla a mano;
- ejecutar DPO con TRL y LoRA, y leer su recompensa implícita, sus registros y sus respuestas;
- decir por qué la longitud de una respuesta puede pasar por calidad, y comprobar si ocurre.

## 1 · Bradley-Terry: puntuaciones a partir de elecciones

Un juez prefiere el elemento i al elemento j con probabilidad

```
P(i beats j) = σ(sᵢ − sⱼ) = 1 / (1 + exp(−(sᵢ − sⱼ)))
```

donde s es una puntuación oculta de cada elemento. Este es el modelo de
**Bradley-Terry** (1952). Solo importan las diferencias entre puntuaciones: suma el mismo
número a todas y ninguna probabilidad cambia. Dada una lista de pares (ganador,
perdedor), las puntuaciones que hacen más probables esas elecciones minimizan

```
loss(s) = mean over pairs of −log σ(s_winner − s_loser)
```

Para un par, el gradiente es −(1 − σ(s_w − s_l)) en la puntuación del ganador y el
opuesto en la del perdedor: una elección que las puntuaciones ya predicen bien empuja
poco.

### 1a · A mano, con elementos inventados

`src/bt_synthetic.py` da puntuaciones ocultas a 12 elementos, simula un juez que sigue la
fórmula sobre pares al azar y luego ajusta las puntuaciones solo a partir de los
resultados, por descenso de gradiente (escrito a mano, solo con numpy), con la media
fijada en cero.

![Bradley-Terry: puntuaciones ajustadas frente a las ocultas, y recuperación según el número de comparaciones](figures/bt_synthetic.png)

Con 1 000 comparaciones, el ajuste ordena los elementos con una τ de Kendall de 0.970
frente al orden oculto (1 es el mismo orden), y el mayor error de puntuación es de 0.28.
Las puntuaciones ajustadas explican las elecciones un poco mejor que las ocultas (pérdida
de 0.4412 frente a 0.4448; con todas las puntuaciones en cero sale log 2 = 0.6931): con
datos finitos, el ajuste también se ajusta al ruido.

Con 20 jueces simulados por tamaño:

| Comparaciones | τ de Kendall (media) | τ (la peor de 20) | RMSE de las puntuaciones | Orden exacto |
|---|---|---|---|---|
| 30 | 0.545 | 0.212 | 3.146 | 0 de 20 |
| 100 | 0.791 | 0.606 | 1.019 | 0 de 20 |
| 300 | 0.894 | 0.788 | 0.416 | 1 de 20 |
| 1,000 | 0.920 | 0.849 | 0.221 | 0 de 20 |
| 3,000 | 0.959 | 0.909 | 0.112 | 4 de 20 |
| 10,000 | 0.985 | 0.939 | 0.065 | 11 de 20 |

El ranking se recupera a grandes rasgos con unos cientos de elecciones, pero el orden
exacto necesita muchas más. Dos de las doce puntuaciones ocultas están a 0.075 una de
otra, y un juez que elige el mejor de esos dos elementos solo el 52% de las veces necesita
miles de comparaciones para que el orden de ese par se asiente. Un elemento que nunca
pierde no tiene una mejor puntuación finita; el pequeño término L2 del ajuste la mantiene
finita, y con 30 comparaciones esas puntuaciones aún se van muy lejos (RMSE 3.1).

### 1b · Una cabeza de recompensa sobre un modelo real

Ahora los elementos son respuestas y el juez es la nota que pone GPT-4 en UltraFeedback.
Un **modelo de recompensa** da a cada respuesta una puntuación r, y Bradley-Terry lo
entrena con pares: pérdida = −log σ(r(elegida) − r(rechazada)).

Los pares vienen de UltraFeedback: cada fila contiene un prompt, una respuesta elegida y
otra rechazada, y la nota de GPT-4 para cada una. La cabeza de recompensa se entrena con
2 000 pares, y todas las secciones evalúan con pares reservados sacados de los mismos 500;
[Preparación](#preparación) dice cómo se escogieron.

`src/reward_head.py` mantiene congelado SmolLM2-360M-Instruct, el modelo que abriste en el
módulo 05. Cada (prompt, respuesta), en la plantilla de chat, pasa por los primeros 18 de
los 32 bloques del modelo; el flujo residual en ese punto, en el último token de la
respuesta, es un vector h de 960 números. "Último token" quiere decir el último token del
turno ya en la plantilla, el salto de línea que sigue a `<|im_end|>`; para entonces el
modelo ha leído la respuesta entera. La recompensa es lineal, r = w · h (después de
estandarizar cada uno de los 960 números). Solo se entrena w: L-BFGS (un optimizador que
usa los últimos gradientes para estimar la curvatura; en un problema convexo y pequeño
como este converge en unos cientos de pasos) sobre la pérdida de Bradley-Terry con una
penalización L2, cuyo peso se eligió entre 10⁻³ y 10³ por validación cruzada de 5
particiones (folds) sobre los pares de entrenamiento (salió 1.0). (La rejilla se amplió una vez,
solo con las particiones de entrenamiento; [notas de laboratorio](#notas-de-laboratorio).)
Elegimos el último token como característica (feature) principal antes de la ejecución; la
media sobre los tokens de la respuesta se reporta al lado.

![Exactitud en los pares reservados, y margen de recompensa frente al cociente de longitudes](figures/reward_head.png)

| Recompensa | Exactitud en datos reservados (500 pares) | Exactitud en entrenamiento |
|---|---|---|
| azar | 0.500 | |
| gana la respuesta más larga (sin modelo) | 0.574 | |
| cabeza sobre el residual del último token (principal) | 0.658 | 0.717 |
| cabeza sobre el residual medio de la respuesta | 0.668 | 0.754 |

Una lectura lineal de la capa intermedia de un modelo congelado de 360 millones de
parámetros, entrenada con 2 000 pares, acierta la elección de GPT-4 en unos dos de cada
tres pares. Supera a "gana la respuesta más larga" por 8 puntos; con 500 pares reservados,
cada exactitud tiene un error estándar de unos 2 puntos. Sus puntuaciones también siguen
la longitud: en las 1 000 respuestas reservadas, la recompensa tiene una correlación de
0.30 con el logaritmo de la longitud de la respuesta, y en los pares cuyas dos respuestas
difieren en longitud, la cabeza coincide con "gana la más larga" el 66% de las veces. La
sección 4 lo desglosa más.

## 2 · DPO, deducido y calculado a mano

RLHF (Christiano et al., [2017](https://arxiv.org/abs/1706.03741); Ouyang et al., 2022, lo
convirtieron en la receta de InstructGPT) entrena un modelo de recompensa como en la
sección 1, y luego entrena el modelo de lenguaje π para obtener una recompensa alta sin
alejarse mucho de una referencia congelada π_ref, normalmente el modelo anterior a este
paso:

```
maximise over π:   E_{y ~ π(·|x)} [ r(x, y) ]  −  β · KL( π(·|x) ‖ π_ref(·|x) )
```

KL(π ‖ π_ref), la divergencia de Kullback-Leibler, es la media, sobre respuestas sacadas de
π, de log π(y|x) − log π_ref(y|x): cero cuando los dos modelos coinciden, mayor cuanto más
se mueve π. β fija cuánto puede moverse π.
El módulo 29 usó una KL respecto al modelo de partida para medir cuánto había movido el
fine-tuning a un modelo; aquí una KL respecto al modelo de partida es una penalización que
mantiene π cerca de π_ref. Este objetivo tiene una solución óptima exacta, conocida antes
de DPO; el paso de DPO (Rafailov et al., 2023) es usarla para cancelar Z(x):

```
π*(y|x) = π_ref(y|x) · exp(r(x, y) / β) / Z(x)
```

Z(x) suma sobre todas las respuestas posibles, así que nadie puede calcularla. Toma el
logaritmo y despeja la recompensa:

```
r(x, y) = β · log( π*(y|x) / π_ref(y|x) ) + β · log Z(x)
```

Mete esto en Bradley-Terry. Solo entra la diferencia de dos recompensas para el mismo
prompt, así que β log Z(x) se cancela:

```
P(y_w beats y_l) = σ( β log π(y_w|x)/π_ref(y_w|x)  −  β log π(y_l|x)/π_ref(y_l|x) )

loss_DPO = −log σ( β [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )
```

Esto es **DPO**: un Bradley-Terry en el que la puntuación de una respuesta, la **recompensa
implícita**, es β por su log-cociente, y el modelo que se entrena es el modelo de
recompensa. Sin modelo de recompensa aparte, sin muestreo durante el entrenamiento.
log π(y|x) es la suma de las log-probabilidades de los tokens de la respuesta. Cuando π es
igual a π_ref, todos los log-cocientes son 0 y todas las pérdidas son log 2.

`src/dpo_by_hand.py` construye el `DPOTrainer` de TRL sobre SmolLM2-360M-Instruct con un
adaptador LoRA, como hace la sección 3. La referencia de TRL es el mismo modelo con el
adaptador apagado. Un adaptador nuevo no cambia nada (sus matrices B empiezan en cero), así
que el script llena B con números aleatorios pequeños. Las dos matrices del adaptador
tienen semilla fija (0), así que otra ejecución da los mismos números. Luego calcula la
pérdida de ocho pares reservados dos veces: a mano, a partir de los logits del modelo en una
docena de líneas de torch, y con el `compute_loss` de TRL.

| Ocho pares reservados, β 0.1 | A mano | TRL 1.14.2 |
|---|---|---|
| pérdida | 0.725244 | 0.725241 |
| recompensa implícita media, elegida | −0.07829 | −0.07829 |
| recompensa implícita media, rechazada | −0.02228 | −0.02228 |
| exactitud de la recompensa | 0.25 | 0.25 |
| media de log π(elegida) | −281.01366 | −281.01360 |

Los dos coinciden en la pérdida con una diferencia de 2 × 10⁻⁶, antes de redondear. El adaptador aleatorio
prefiere, por casualidad, la respuesta rechazada en seis de los ocho pares, así que la pérdida queda
por encima de log 2; eso no importa para la comprobación. Con el adaptador apagado, la
pérdida de cada par es 0.693147, log 2. TRL cuenta como tokens de la respuesta todo lo que
sigue a la plantilla del prompt, así que `<|im_end|>` y el salto de línea posterior forman
parte de la respuesta; la versión a mano hace lo mismo. TRL procesó los ocho pares en cuatro
lotes de dos: con los ocho a la vez hacían falta 2 GB por cada copia de los logits, por
encima del tope de MPS.

## 3 · DPO con TRL y LoRA

`src/dpo_train.py` entrena SmolLM2-360M-Instruct con el `DPOTrainer` de TRL y un adaptador
LoRA de rango 16 en cada proyección de la atención y del MLP, como hace el módulo 06 para el
SFT: 8 683 520 parámetros entrenables, el 2.3% de los 370 504 640 del modelo envuelto.
β 0.1, tasa de aprendizaje 5 × 10⁻⁵, planificación coseno, 10 pasos de warmup, un par por
lote y 4 lotes por paso, fp32 en MPS.

Dos configuraciones comparten todos los ajustes menos el presupuesto:

| Configuración | Pasos | Pares vistos | Pares reservados | Prompts reservados | Minutos |
|---|---|---|---|---|---|
| preview | 40 | 160 | 100 | 16 | 3.27 |
| full | 200 | 800 | 200 | 32 | 13.58 |

El entrenamiento usa solo los pares de DPO cuyo prompt y respuesta caben en 384 tokens
(1 459 de 2 717): con pares más largos, incluso de uno en uno se superaba el tope de 5.92 GB
de MPS, y cada paso tardaba demasiado para el presupuesto de 15 minutos. Los pares
reservados mantienen el límite de 640 tokens. El recorte cambia de qué aprende DPO: en los
1 459 pares cortos la respuesta elegida es la más larga solo el 50.7% de las veces (mediana
de 75 tokens frente a 76), mientras que en los pares reservados lo es el 57% (148 frente a
122.5). Los pares de entrenamiento casi no llevan señal de "gana la más larga", y DPO se
entrena con respuestas cortas pero se evalúa con otras más largas. Las dos configuraciones
leen los primeros pares reservados; los prompts de generación salen del final de la lista
reservada, así que no se solapan.

![DPO, configuración full: pérdida, recompensas implícitas, exactitud en datos reservados](figures/dpo_full.png)

Antes de entrenar, la política es la referencia, así que todas las recompensas implícitas
son 0 y la exactitud no está definida: la métrica de TRL cuenta un empate como fallo y
reporta 0. La línea base útil es la preferencia del propio modelo de referencia,
log π_ref(elegida) frente a log π_ref(rechazada).

| Pares reservados | preview (100) | full (200) |
|---|---|---|
| la log-probabilidad de la referencia prefiere la elegida (antes) | 0.47 | 0.47 |
| lo mismo, por token | 0.55 | 0.53 |
| la recompensa implícita prefiere la elegida (después) | 0.56 | 0.585 |
| gana la respuesta más larga | 0.55 | 0.558 |
| cambio medio de log π, respuestas elegidas | +0.23 nats | −0.05 nats |
| cambio medio de log π, respuestas rechazadas | +0.22 nats | −0.48 nats |

Tras 200 pasos, la recompensa implícita acierta la respuesta elegida en el 58.5% de 200
pares reservados; con 200 pares, un error estándar son unos 3.5 puntos, así que está por
encima del azar, pero no por mucho, y la preview de 40 pasos (56%) no se puede distinguir
del azar. La pérdida de entrenamiento, registrada cada 5 pasos, estuvo por debajo de log 2
en 34 de 40 puntos, entre 0.638 y 0.727, y su media en los últimos 100 pasos fue de 0.677.
En la ejecución full, el modelo llegó ahí sobre todo haciendo menos probables las
respuestas rechazadas: su log-probabilidad bajó 0.48 nats de media, y la de las elegidas,
0.05. Que bajen las dos es común; Razin et al.
([2024](https://arxiv.org/abs/2410.08847)) lo llaman likelihood displacement
(desplazamiento de la verosimilitud) y muestran que puede llevar probabilidad a respuestas del
significado opuesto. La pérdida solo pide que la brecha crezca.

**Las respuestas.** Con 32 prompts reservados, decodificación voraz (greedy) y un máximo de
160 tokens nuevos, antes y después de la ejecución full:

| Respuestas, 32 prompts | Antes | Después |
|---|---|---|
| media de tokens | 103.1 | 98.0 |
| mediana de tokens | 118 | 135.5 |
| cortadas a los 160 tokens | 15 | 15 |
| perplejidad según la referencia (mediana) | 1.946 | 1.899 |
| perplejidad según la referencia (media) | 1.949 | 1.980 |

La cabeza de recompensa de la sección 1 prefiere la respuesta nueva en el 39% de los 32
prompts (los empates cuentan la mitad). Siete respuestas son idénticas antes y después; tres
se alargaron y nueve se acortaron. Las otras 13 cambiaron, pero llegaron al límite de 160
tokens las dos veces, así que su longitud no puede mostrar un cambio
(`results/dpo_full.json`, `samples`). La perplejidad según la referencia dice lo probables
que le parecen al modelo antiguo las respuestas nuevas, no lo fluidas que son; una respuesta
puede alejarse de la referencia y leerse igual de bien. Apenas se movió: la mediana bajó un
poco, la media subió un poco. La cabeza de recompensa de la sección 1 prefirió la respuesta
antigua más a menudo que la nueva. Esa cabeza es un juez débil (0.658 en pares reservados) y
en parte un juez de longitud, así que esto dice poco sobre la calidad en un sentido o en
otro.

Dos respuestas que cambiaron (texto completo en `results/dpo_full.json`):

| Prompt (recortado) | Antes | Después |
|---|---|---|
| una tarea de correferencia ("identify the shortest continuous text span…") | 108 tokens que explican la resolución de correferencias | `The question should be "What should be unnecessary?"` (10 tokens) |
| un correo a "Michael" sobre ofertas de precios de HexaChem | 76 tokens, una respuesta corta que le pregunta por sus necesidades | 120 tokens, el mismo comienzo más un párrafo sobre refinar el producto |

**Es una demostración, no una medición.** Una ejecución por configuración, una semilla, una
tasa de aprendizaje elegida antes de la ejecución y nunca afinada, 200 pares reservados, 32
prompts leídos a ojo, y un juez (la cabeza de recompensa) que es débil y se apoya en la
longitud. Muestra qué son los números de DPO y cómo leerlos, no lo bien que funciona DPO.
Una comparación medida necesita varias semillas, un barrido de la tasa de aprendizaje,
muchos más prompts, un juez más fuerte que el modelo y una expectativa escrita antes de la
ejecución.

## 4 · Sesgo de longitud

En UltraFeedback, la respuesta elegida tiende a ser la más larga. Un modelo que aprende
"más larga es mejor" puntúa bien sin aprender nada sobre la calidad. `src/length_bias.py`
busca esto en tres sitios; no carga ningún modelo.

![La longitud en los datos, y la exactitud desglosada por cuál de las respuestas es más larga](figures/length_bias.png)

**En los datos.** En los 7 904 pares leídos de un solo turno y sin empate (antes del filtro
de 640 tokens), la respuesta elegida tiene más palabras en el 54.7% de los pares (mediana de
151 palabras frente a 122). El desequilibrio es menor cuando las dos notas de GPT-4 están
cerca:

| Diferencia de notas | Pares | La elegida es más larga | Mediana del cociente de longitudes |
|---|---|---|---|
| hasta 1 | 3,415 | 51.4% | 1.03 |
| de 1 a 2 | 1,870 | 59.1% | 1.16 |
| de 2 a 3 | 864 | 57.2% | 1.20 |
| más de 3 | 1,755 | 55.4% | 1.22 |

**Una recompensa que solo ve la longitud.** Entrena r = w · log(tokens) con la misma pérdida
y los mismos 2 000 pares: w sale positivo (0.149) y la exactitud en datos reservados es
0.574, la misma que la de "gana la respuesta más larga". La cabeza de 960 características
añade 8 puntos a eso (ejercicio (c)).

**Exactitud desglosada por cuál de las respuestas es más larga**, en los pares reservados
cuyas dos respuestas difieren en longitud:

| Pares reservados | La elegida es más larga | La elegida es más corta |
|---|---|---|
| cabeza de recompensa (500 pares: 285 y 211) | 0.775 | 0.502 |
| log-probabilidad de la referencia, antes de DPO (200 pares: 111 y 88) | 0.144 | 0.875 |
| recompensa implícita de DPO, tras la ejecución full (los mismos 200) | 0.613 | 0.545 |

La cabeza de recompensa acierta tres de cada cuatro veces cuando la respuesta elegida es la
más larga, y está en el nivel del azar cuando es la más corta. Mucho de lo que aprendió puede
ser longitud, o cosas que vienen con la longitud.

La log-probabilidad del modelo de referencia se inclina hacia el otro lado, y con fuerza:
una suma de log-probabilidades baja con cada token, así que la respuesta más corta casi
siempre recibe la más alta. Por eso su exactitud global (0.47) queda cerca del azar. DPO
compara log-cocientes, así que este tirón se cancela entre π y π_ref al comienzo del
entrenamiento, y solo ahí. En cuanto π se mueve, un cambio del log-cociente por token se
suma sobre los tokens de la respuesta, así que una respuesta más larga recibe una recompensa
implícita mayor del mismo signo; por eso SimPO divide por la longitud. La preview de 40
pasos muestra la inclinación con claridad: su recompensa implícita acierta la respuesta
elegida en 0.745 de los 55 pares en los que la elegida es más larga, y en 0.333 de los 45 en
los que es más corta. Tras la ejecución full la brecha es menor (0.613 frente a 0.545), y
con 111 y 88 pares está dentro del ruido. El recorte de la sección 3 a pares de menos de 384
tokens también importa aquí: en esos pares de entrenamiento la respuesta elegida es más
larga solo el 50.7% de las veces, así que esta ejecución tenía poca señal de longitud que
aprender.

**En las respuestas.** Con 32 prompts, las respuestas de la ejecución full no se alargaron
en promedio: la media pasó de 103.1 a 98.0 tokens, aunque la mediana subió, 118 → 135.5, y 15 de 32 llegan al límite de 160 tokens
tanto antes como después, lo que oculta cualquier crecimiento más allá. Que los pares de
entrenamiento sean cortos y equilibrados en longitud es una razón para no esperar
crecimiento aquí. En las ejecuciones publicadas, la longitud suele crecer con un
entrenamiento DPO más largo; 200 pasos pequeños con esta tasa de aprendizaje no lo
mostraron. Park et al. (2024) añaden un término de longitud a la pérdida DPO por este
motivo; la opción `ld_alpha` de TRL (LD-DPO) es otro remedio.

## Preparación

```bash
cd modules/17-learning-from-preferences/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| SmolLM2-360M-Instruct | ~700 MB | caché de Hugging Face; el módulo 05 ya lo descargó |
| `trl-lib/ultrafeedback_binarized`, 8 grupos de filas de entrenamiento y el archivo de prueba, de 1 solo grupo de filas | 18.8 MB leídos de 133 MB de Parquet | `~/.cache/huggingface/mlcourse/`, en la primera ejecución de `src/data.py` |

**Los datos.** [`trl-lib/ultrafeedback_binarized`](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)
(revisión `47124cb`, sin licencia que aceptar con un clic) es la versión reformateada por TRL de
[`HuggingFaceH4/ultrafeedback_binarized`](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized),
que tiene licencia MIT y está construido a partir de [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback)
(MIT). La ficha de TRL no nombra ni licencia ni fuente; el nombre, las columnas y los
recuentos (62 135 + 1 000 pares frente a los 61 135 + 2 000 de H4) apuntan a H4. Los scripts
descargan los pares a tu caché; el módulo no incluye ninguno, salvo los 32 prompts citados
en `results/` y en el explorable. Cada fila contiene un prompt, una respuesta elegida y otra
rechazada, y la nota de GPT-4 para cada una. `src/data.py` abre los archivos Parquet por
HTTP y lee solo los grupos de filas (row groups) que necesita, como hace el módulo 11 con
wikitext. Aquí un grupo de filas contiene 1 000 pares, así que 2 000 pares de entrenamiento
necesitan más de uno: el script lee 8 grupos de entrenamiento y el archivo de prueba,
18.8 MB en total.

Conserva los pares de un solo turno cuyas dos respuestas difieren, cuyas dos notas difieren
(1 096 de 9 000 pares son empates, en los que la "elegida" es arbitraria) y cuyo prompt y
respuesta caben en 640 tokens de la plantilla de chat de SmolLM2. Quedan 4 717 pares de
entrenamiento y 594 de prueba. Las divisiones:

| División | Pares | De | La usa |
|---|---|---|---|
| entrenamiento de la recompensa | 2,000 | entrenamiento | la cabeza de recompensa de la sección 1; el ejercicio (c) |
| entrenamiento de DPO | 2,717 (1,459 de menos de 384 tokens) | entrenamiento, el resto | la sección 3 |
| reservados | 500 | prueba | las secciones 1 a 4 |

Cómo está hecha la protección de la memoria, las versiones fijadas de las herramientas y la
comprobación de MPS frente a la CPU están en las [notas de laboratorio](#notas-de-laboratorio).

Cada script registra su tiempo y su pico de memoria (el RSS del proceso según `getrusage`, y
`torch.mps.driver_allocated_memory()`) en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver MPS |
|---|---|---|---|
| `src/bt_synthetic.py` | 0.17 | 0.22 GB | 0 (corre en la CPU) |
| `src/reward_head.py` | 3.93 | 2.68 GB | 3.45 GB |
| `src/dpo_by_hand.py` | 0.25 | 2.49 GB | 3.72 GB |
| `src/dpo_train.py --config preview` | 3.27 | 2.58 GB | 4.92 GB |
| `src/dpo_train.py --config full` | 13.58 | 4.57 GB | 5.09 GB |
| `src/length_bias.py` | 0.00 | 0.62 GB | 0 (sin modelo) |

Medido en un Apple M5 con 16 GB, torch 2.14.1. La configuración full de DPO es el único
script de aquí que puede pasar de 5 minutos; la configuración preview es su sustituta de 5
minutos, con todos los ajustes iguales menos el presupuesto.

## Ejecútalo

Cada script imprime sus números, escribe `results/<name>.json` y, con `--figures`, vuelve a
dibujar su figura. Descarga primero los pares (sin modelo, 18.8 MB):

```bash
uv run python src/data.py
```

```bash
uv run python src/bt_synthetic.py --figures
```

```bash
uv run python src/reward_head.py --figures
```

```bash
uv run python src/dpo_by_hand.py
```

```bash
uv run python src/dpo_train.py --config preview --figures
```

La configuración full tarda unos 14 minutos:

```bash
uv run python src/dpo_train.py --config full --figures
```

`length_bias.py` lee los resultados de los scripts anteriores:

```bash
uv run python src/length_bias.py --figures
```

Vuelve a dibujar todas las figuras a partir de los JSON guardados en el repositorio, sin
cargar ningún modelo:

```bash
uv run python src/figures.py
```

Reescribe el bloque de datos del explorable a partir de los JSON:

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada ejercicio te pide que predigas antes de ejecutar.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_bt.py`**: escribe el gradiente de Bradley-Terry y el ajuste; recupera
  doce puntuaciones ocultas a partir de 30 y de 1 000 elecciones simuladas. Corre en la CPU
  en un segundo.
- **(b) `exercise_b_dpo_loss.py`**: escribe la log-probabilidad de la respuesta a partir de
  los logits, y la pérdida DPO a partir de cuatro sumas; ejecútalo con el lote que guardó la
  sección 2 y compara con el número de TRL.
- **(c) `exercise_c_length_reward.py`**: una recompensa con una sola característica, el
  logaritmo de la longitud de la respuesta; entrénala con los 2 000 pares y evalúa los 500
  reservados. Necesita los pares en caché, pero ningún modelo.

## Pruebas

```bash
uv run pytest
```

Diecisiete pruebas, menos de 5 segundos. Comparan nuestras soluciones con los scripts y con el
lote de TRL guardado, los resultados guardados en el repositorio con el presupuesto del
portátil, y el explorable con los resultados. Ninguna prueba carga un modelo.

## Para ir más lejos

- **Modelos de recompensa a gran escala.** [RewardBench 2](https://arxiv.org/abs/2506.01937)
  (Malik et al., 2025) ordena de mejor a peor modelos de recompensa publicados; puntúan en él unos 20
  puntos menos que en el primer RewardBench, y las puntuaciones que da siguen de cerca los
  resultados de best-of-N (quedarse con la mejor de N respuestas) y de PPO. El
  `RewardTrainer` de TRL entrena uno sobre un modelo entero, no una cabeza sobre un modelo
  congelado.
- **Bradley-Terry es una opción entre otras.** Sun, Shen y Ton
  ([2024](https://arxiv.org/abs/2411.04991)) muestran que un modelo de recompensa solo
  necesita conservar bien el orden de las respuestas, y que un simple clasificador binario
  sirve igual de bien.
- **Reward hacking (explotar la recompensa).** Entrena a fondo una política contra una
  recompensa aproximada, como la cabeza de la sección 1, y esa aproximación sigue subiendo
  mientras la puntuación de un juez más fuerte primero sube y luego baja: Gao, Schulman y
  Hilton, [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (2022).
- **Otras pérdidas.** El `DPOConfig(loss_type=…)` de TRL incluye IPO, que pone un tope a
  cuánto se empuja el margen, y otras; [KTO](https://arxiv.org/abs/2402.01306) solo necesita
  un "buena" o "mala" por respuesta, no pares;
  [ORPO](https://arxiv.org/abs/2403.07691) y [SimPO](https://arxiv.org/abs/2405.14734)
  prescinden del modelo de referencia.
- **Métodos online.** DPO se entrena con pares fijos, aquí escritos por otros modelos. En
  cambio, PPO, como en RLHF, y GRPO muestrean respuestas del modelo actual durante el
  entrenamiento y las puntúan; TRL tiene `GRPOTrainer`. Tajwar et al.
  ([2024](https://arxiv.org/abs/2404.14367)) observan que muestrear del modelo actual, y
  bajar la verosimilitud de las malas respuestas, supera a los objetivos offline. Desde
  DeepSeek-R1 ([2025](https://arxiv.org/abs/2501.12948)), allí donde un programa puede
  comprobar la respuesta (matemáticas, código), el aprendizaje por refuerzo contra ese verificador ha
  sustituido en gran medida a los pares de preferencias para entrenar el razonamiento. El
  [módulo 24](../24-reinforcement-learning/README.md) construye el gradiente de política en
  el que se apoyan estos métodos; el módulo 06 señala hacia los dos.

## Punto de control: ahora deberías poder…

- ajustar puntuaciones de Bradley-Terry y decir por qué solo se identifican las diferencias;
- decir cuántas elecciones necesita un ranking, y por qué los elementos cercanos necesitan más;
- entrenar y medir una cabeza de recompensa, y compararla con una línea base de longitud;
- deducir la pérdida DPO a partir del objetivo regularizado con KL, y decir por qué desaparece Z(x);
- calcular la pérdida DPO a mano y obtener el mismo número que una biblioteca;
- leer la exactitud de la recompensa implícita de DPO, y decir por qué no está definida en el paso 0;
- comprobar si un resultado sobre preferencias tiene sesgo de longitud.

## Siguiente

[Módulo 18](../18-beyond-attention/README.md). Este módulo cambió la señal de la que aprende
un modelo; el módulo 18 cambia la memoria que lleva consigo, de una caché KV que crece con el
contexto a un estado de tamaño fijo.

## Enlaces

- Bradley y Terry, *Rank analysis of incomplete block designs* (Biometrika, 1952)
- Christiano et al., [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741) (2017), el origen de RLHF
- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022), la receta de InstructGPT
- Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) (2023)
- Cui et al., [UltraFeedback](https://arxiv.org/abs/2310.01377) (2023)
- Park et al., [Disentangling Length from Quality in Direct Preference Optimization](https://arxiv.org/abs/2403.19159) (2024)
- Razin et al., [Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization](https://arxiv.org/abs/2410.08847) (2024)
- [DPOTrainer de TRL](https://huggingface.co/docs/trl/dpo_trainer) · [PEFT](https://huggingface.co/docs/peft)

## Notas de laboratorio

### La rejilla de la cabeza de recompensa

La primera ejecución usó una rejilla más estrecha y eligió su borde, así que ampliamos la
rejilla una vez y volvimos a ejecutar: una decisión tomada después de ver resultados, aunque
con las particiones de entrenamiento, nunca con los pares reservados.

### La parada anticipada

Parar antes la pasada hacia delante es exacto: el residual que lee el hook en el bloque 18 es igual al
`hidden_states[18]` de una pasada hacia delante completa, hasta el último dígito, en una
respuesta de prueba.

### La protección del portátil

Cada script importa `src/common.py` antes que torch. Ese
archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`:
la GPU de Apple puede tomar como mucho 5.92 GB en este Mac de 16 GB, y una ejecución que lo
supera se detiene con un error en vez de empujar al Mac a usar el swap.

### Herramientas

El proyecto uv del módulo fija TRL 1.14.2 y PEFT 0.21.2, junto a
transformers 5.20.1. TRL 1.15.0 falló en este Mac: su trainer de DPO llama a un kernel
fusionado de log-probabilidades que necesita Triton, que PyTorch solo distribuye en Linux.
La 1.14.2 tiene un camino en PyTorch puro.

### MPS frente a CPU

Una pasada hacia delante de SmolLM2 sobre un prompt y una respuesta
reservados (503 tokens), en MPS y luego en la CPU: diferencia absoluta máxima en los logits
de 1.05 × 10⁻⁴ (los logits van de −29.8 a 32.8), el mismo token top-1 en cada posición. El
residual de la capa 18 difiere como mucho en 0.0078, en valores de hasta 22 883 de magnitud.
En `results/reward_head.json`, `mps_vs_cpu`.
