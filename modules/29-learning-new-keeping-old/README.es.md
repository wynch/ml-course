<!-- i18n: source=README.md sha256=05e3d40c66ae -->
# Módulo 29: Aprender algo nuevo sin perder lo viejo

Cuando un modelo pequeño aprende una tarea nueva, ¿qué olvida, y hay un solo
número que prediga cuánto?

El módulo 06 hizo el fine-tuning (ajuste fino) de un modelo de chat y solo miró la
tarea nueva. Este módulo mira el otro lado: lo que el modelo hacía bien antes. Un
modelo pequeño aprende Shakespeare, luego aprende un segundo texto, y medimos cuánto
pierde del primero, de seis maneras, con 3 semillas cada una. Tiene cinco secciones,
cada una con una figura y sus números al lado:

1. **El modelo de partida y el texto nuevo**: el char-GPT del módulo 04, entrenado solo con Shakespeare; el texto nuevo son las soluciones de matemáticas desarrolladas de GSM8K.
2. **Cuatro formas de aprender el texto nuevo**: fine-tuning completo, LoRA, replay (repetición) del texto viejo y autodestilación hacia el modelo de partida.
3. **¿Predice un solo número el olvido?** La divergencia KL respecto al modelo de partida, medida en el texto nuevo y en el viejo.
4. **Perder la capacidad de aprender**: una red se enfrenta a 800 tareas seguidas; la retropropagación simple frente a continual backprop.
5. **Al estilo de la biblioteca**: el LoRA de PEFT sobre SmolLM2-360M-Instruct, una sonda de olvido fija de 500 ejemplos, y adónde va la memoria de un paso de entrenamiento.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió; el único número tomado del módulo 04 nombra su
archivo. Lo que esperábamos quedó escrito en
[`results/expectations.json`](results/expectations.json) antes de las ejecuciones de
las secciones 2 a 5; cada sección dice cuántas expectativas se cumplieron, y las
evaluaciones están en las [notas de laboratorio](#notas-de-laboratorio).

Para la pregunta de la ruta 5, este módulo mide uno de los costos del
entrenamiento: lo que un modelo pierde de lo que ya sabía.

Este es el cuarto módulo de la ruta 5, **Cómo funciona el aprendizaje**. En esa ruta
va después del [módulo 16](../16-self-supervised-and-jepa/README.md), y usa el
char-GPT del [módulo 04](../04-attention-transformer/README.md), el LoRA del
[módulo 06](../06-fine-tuning/README.md), la red de FashionMNIST del
[módulo 02](../02-neural-networks/README.md) y la idea del
[módulo 14](../14-how-training-finds-a-solution/README.md) de ver el entrenamiento
como un camino por el espacio de pesos. El [módulo 17](../17-learning-from-preferences/README.md),
que abre la ruta siguiente, usará la misma KL como penalización.
Después, el [módulo 30](../30-learning-without-a-backward-pass/README.md) pregunta
cuánta memoria cuesta la retropropagación.

**🕹 Interactivo:** [Aprender algo nuevo sin perder lo viejo](../../explorables/29-learning-new-keeping-old.html):
un diagrama de dispersión con todas las ejecuciones, el olvido frente a la medida que elijas; lee
lo que escribe cada modelo después de entrenar; mira cómo la retropropagación simple
pierde la capacidad de aprender; desglosa la memoria de un paso de LoRA.

**✅ Cuestionario:** [10 preguntas](../../quizzes/29.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- medir el olvido como la subida de la pérdida con datos reservados en la tarea vieja;
- medir cuánto se movió un modelo con la KL directa desde el modelo de partida, KL(start ‖ model), y decir sobre qué entradas la mediste;
- escribir LoRA a mano y decir por qué aprende menos y olvida menos;
- comparar métodos con la misma puntuación en la tarea nueva, no solo al final;
- decir cuándo un solo número predice el olvido, y cuándo no;
- distinguir el olvido de la pérdida de plasticidad, y decir qué hace continual backprop;
- desglosar la memoria de un paso de entrenamiento con LoRA en pesos, gradientes, estado del optimizador y activaciones.

## Preparación

Necesitas Tiny Shakespeare, del módulo 04, y FashionMNIST, del módulo 02; GSM8K y
SQuAD, que se descargan una sola vez; la sección 5 añade SmolLM2-360M-Instruct y
smoltalk. Cada script limita su propia memoria, y puedes leer la lección sin ejecutar
nada. Las ejecuciones más largas van en tramos de unos cuatro minutos. Qué descargar,
los tiempos y el pico de memoria están al principio de [Ejecútalo](#ejecútalo); cómo
funciona el límite está en las [notas de laboratorio](#notas-de-laboratorio).

## 1 · El modelo de partida y el texto nuevo

[`src/data.py`](python/src/data.py) contiene los dos textos.

| | Texto viejo (A) | Texto nuevo (B) |
|---|---|---|
| Qué es | tiny Shakespeare, el corpus del módulo 04 | los problemas de matemáticas de primaria de GSM8K con sus soluciones desarrolladas, como `Q: …\nA: …` |
| Caracteres de entrenamiento | 1,003,855 (el primer 90%) | 3,968,039 (el archivo de entrenamiento de GSM8K) |
| Caracteres reservados | 111,539 (el último 10%) | 714,561 (el archivo de prueba de GSM8K) |

GSM8K escribe sus cuentas como `16 - 3 - 4 = <<16-3-4=9>>9` y termina cada respuesta
con `#### 18`. Los dígitos, `=`, `<<`, `$` y `#` nunca aparecen en Shakespeare:
26 de los 91 caracteres del vocabulario compartido solo aparecen en el texto nuevo.
Unos pocos caracteres tipográficos se convierten a ASCII (`’` en `'`, `×` en `*`).

[`src/forget.py`](python/src/forget.py) `start` entrena el char-GPT del módulo 04
([`src/gpt.py`](python/src/gpt.py), copiado sin cambios) con los ajustes del módulo
04: 3 capas, anchura 128, contexto de 128 caracteres, 5 000 pasos de AdamW de 64
ventanas, tasa 3 × 10⁻⁴ con warmup y bajada en coseno. Un solo cambio: dropout 0,
para que el modelo en modo de entrenamiento y en modo de evaluación sea la misma
función, y todas las pérdidas y KL de más abajo comparen cosas iguales. El modelo
tiene 623 104 pesos. Solo ve Shakespeare.

![La pérdida con datos reservados del modelo de partida en Shakespeare y en las soluciones de GSM8K durante el entrenamiento](figures/start.png)

Aquí una pérdida es la entropía cruzada en **nats por carácter**: la media, sobre los
caracteres, de −ln p(el verdadero carácter siguiente), con el logaritmo natural. Una
pérdida de 1.667 significa que el modelo da al carácter verdadero una probabilidad de
e^−1.667 ≈ 0.19, como media geométrica.

Todas las ejecuciones de las secciones 2 y 3 se evalúan con las mismas ventanas
fijas: 128 ventanas de 128 caracteres de cada texto reservado, 16 384 caracteres
predichos en cada uno.

| Modelo de partida, tras 5,000 pasos | Nats por carácter |
|---|---|
| Shakespeare, reservado | 1.667 |
| Soluciones de GSM8K, reservadas | 4.565 |

El modelo del módulo 04, con dropout 0.1, terminó en 1.725 (su `results/train_summary.json`). Su
pérdida en GSM8K baja al principio (letras comunes y espacios) y luego sube de 3.33 en
el paso 250 a 4.57: cuanto más Shakespeare aprende, peor predice el texto nuevo.

## 2 · Cuatro formas de aprender el texto nuevo

Cada brazo del experimento parte del mismo modelo y da 600 pasos de AdamW de 32
ventanas del texto nuevo (2.5 millones de caracteres, menos de una pasada), con un
warmup de 20 pasos, sin weight decay y con los gradientes recortados a 1. Cada 25
pasos mide cuatro números en las ventanas fijas:

- la **pérdida en el texto nuevo**, y la **ganancia**: su valor en el paso 0 menos el actual;
- el **olvido**: la pérdida actual en Shakespeare menos la del paso 0, en nats por carácter;
- la **KL en el texto nuevo** y la **KL en el texto viejo**: la media, sobre las
  posiciones, de KL(start ‖ model) = Σ p_start(c) (log p_start(c) − log p_model(c)),
  cuánto se alejaron las predicciones del carácter siguiente de las del modelo de
  partida. Es la KL directa que miden Shenfeld et al. (2025), sobre entradas de la
  tarea nueva.

Los seis brazos:

| Brazo | Qué se entrena | Tasa | Particularidad |
|---|---|---|---|
| **full** | los 623,104 pesos | 10⁻³ | ninguna |
| **full_slow** | todos los pesos | 10⁻⁴ | ninguna |
| **lora4** | 24,576 pesos de LoRA, rango 4 | 3 × 10⁻³ | el resto, congelado |
| **lora32** | 196,608 pesos de LoRA, rango 32 | 3 × 10⁻³ | el resto, congelado |
| **replay** | todos los pesos | 10⁻³ | 8 de cada 32 ventanas son de Shakespeare |
| **distill** | todos los pesos | 10⁻³ | objetivo = ½ el verdadero carácter siguiente + ½ la predicción del modelo de partida |

**LoRA** ([`src/lora.py`](python/src/lora.py)) envuelve cada una de las cuatro capas
lineales de un bloque (entrada y salida de la atención, subida y bajada del MLP):
y = Wx + b + (α/r)·B(Ax), con W y b congelados, A pequeña y aleatoria y B en cero, así
que el modelo empieza sin cambios. Los embeddings también quedan congelados, de modo
que los 26 caracteres nuevos conservan los vectores que les dio el modelo de partida.
A este tamaño LoRA no es pequeño: con rango 32 entrena una cantidad de pesos igual al
31.6% de los del modelo entero.

La **autodestilación** mezcla aquí el objetivo: la mitad es el carácter verdadero en
one-hot (1 en el carácter correcto, 0 en los demás), la otra mitad es la predicción del
propio modelo de partida para esa posición. Su pérdida es la mitad de la entropía
cruzada habitual más la mitad de KL(start ‖ model) en el texto nuevo, salvo una
constante: la entropía cruzada y la KL con el mismo peso
(`tests/test_solutions.py` comprueba los dos extremos de la mezcla). Penaliza, en el
texto de entrenamiento, el mismo número que mide la sección 3. No es SDFT (Shenfeld
et al., 2026), donde el maestro es el modelo al que se le muestra una demostración en
su contexto y el alumno aprende de sus propias muestras: un char-GPT de este tamaño
apenas tiene aprendizaje en contexto.

![Pérdida en el texto nuevo, olvido, y uno frente a otro, cada 25 pasos](figures/forgetting.png)

| Tras 600 pasos, media de 3 semillas (mínimo–máximo) | pérdida en el texto nuevo | olvido | KL en el texto nuevo | KL en el texto viejo |
|---|---|---|---|---|
| full | 1.495 (1.489–1.503) | 1.238 (1.212–1.270) | 2.433 | 1.402 |
| full_slow | 1.655 (1.653–1.656) | 0.791 (0.776–0.800) | 1.636 | 0.912 |
| lora4 | 1.940 (1.928–1.959) | 0.724 (0.678–0.757) | 1.172 | 0.823 |
| lora32 | 1.764 (1.746–1.781) | 0.921 (0.916–0.924) | 1.450 | 1.056 |
| replay | 1.546 (1.534–1.559) | **0.255** (0.247–0.263) | 2.161 | 0.385 |
| distill | 1.830 (1.826–1.837) | 0.481 (0.454–0.501) | **0.415** | 0.607 |

Lo que muestran las ejecuciones:

- **El olvido es rápido.** En el paso 25, el fine-tuning completo ya ha perdido 1.229
  nats por carácter en Shakespeare, casi todo su 1.238 final. Nuestra primera medición
  llega después de 25 pasos, así que no podemos decir cómo se reparte entre los
  primeros. El warmup alcanzó la tasa completa en el paso 20.
- **LoRA aprende menos y olvida menos**, como encontraron Biderman et al. (2024) en
  modelos grandes: los dos brazos de LoRA terminan con una pérdida mayor en el texto
  nuevo y con menos olvido que el brazo full (tasa 10⁻³). Pero lee el punto siguiente.
- **Con la misma ganancia, un fine-tuning completo lento supera a LoRA.** Lee la curva de
  cada ejecución en la misma pérdida en el texto nuevo, 1.940 (el final del peor brazo,
  lora4; una semilla de lora4 nunca llegó a ella). El olvido en ese punto: full 1.151,
  lora32 0.811, lora4 0.715, full_slow **0.667**, distill 0.510, replay **0.377**.
  Buena parte del "olvida menos" de LoRA es aquí "aprende menos"; una tasa menor para
  todos los pesos lo hace igual de bien.
- **Replay es lo que mejor conserva el texto viejo.** Un cuarto de cada lote sacado de
  Shakespeare baja el olvido a 0.255, un quinto del de full, a cambio de una pérdida en
  el texto nuevo 0.052 peor. Su olvido llega pronto al máximo (0.482 en el paso 25) y
  luego baja mientras sigue aprendiendo GSM8K.
- **Las muestras dicen lo mismo.** Al pedirle que continúe `ROMEO:`, el modelo full
  escribe "In together addet of the tstave 2 car times of total from the have
  2 pounds the cost…": palabras de GSM8K en lugar de las de Shakespeare. El modelo
  destilado todavía escribe "Tells is thicke that they of the beal…" y corta las
  líneas como en verso (todo sale de `results/forget.json`, semilla 0).

## 3 · ¿Predice un solo número el olvido?

Shenfeld et al. (2025), en "RL's Razor", ajustaron modelos de lenguaje y políticas de
robots con aprendizaje supervisado y con aprendizaje por refuerzo, y encontraron que un
solo número, medido únicamente en la tarea nueva, predice cuánto olvida cada uno: la KL
directa desde el modelo base sobre entradas de la tarea nueva. Si eso se cumple aquí,
los seis brazos deberían alinearse en una sola curva de olvido frente a KL en el texto
nuevo.

La **correlación de rangos de Spearman** pregunta si un número pone las ejecuciones en
el mismo orden que su olvido: ordena las ejecuciones según cada uno y calcula la
correlación ordinaria entre las dos listas de puestos. Vale 1 cuando los órdenes
coinciden del todo y 0 cuando no tienen relación, y no le importa si la curva es recta.

![Olvido frente a la KL en el texto nuevo y en el texto viejo, todas las ejecuciones cada 25 pasos](figures/one_number.png)

| Correlación de rangos de Spearman con el olvido | 18 puntos finales | 432 puntos (todas las ejecuciones, cada 25 pasos después del 0) |
|---|---|---|
| KL en el texto nuevo | **0.35** | 0.36 |
| KL en el texto viejo | **0.998** | 0.998 |
| ganancia en el texto nuevo | 0.31 | |
| KL en el texto nuevo, sin replay (15 ejecuciones) | 0.85 | |
| KL en el texto nuevo, solo full, full_slow, lora4 y lora32 (12 ejecuciones; elegidas después de las ejecuciones) | 0.73 | |

Lo que muestran las ejecuciones:

- **La KL en el texto nuevo no predice el olvido entre estos métodos.** Dos brazos
  rompen la regla, en direcciones opuestas. Replay se mueve mucho en el texto nuevo (KL
  2.16, cerca del 2.43 de full) y aun así es el que menos olvida: con su misma KL, el
  fine-tuning completo había olvidado 1.175; replay, 0.255. La autodestilación es la que
  menos se mueve en el texto nuevo (KL 0.415, un sexto de la de full), porque su pérdida
  penaliza ese número, y aun así olvida 0.481, más que replay.
- **Sin esos dos, la regla se cumple a grandes rasgos** (Spearman 0.73 en las 12
  ejecuciones simples; elegimos ese subconjunto después de ver el gráfico, así que es
  una descripción, no una prueba).
- **La KL en el texto viejo predice el olvido casi a la perfección** (0.998). Es casi
  una tautología: el olvido es la pérdida en Shakespeare, y la KL en Shakespeare mide
  cuánto se movieron las predicciones en Shakespeare. Necesita datos viejos, justo lo
  que la KL de la tarea nueva debía ahorrar.

Por qué escapa replay: la KL en el texto nuevo mide cuánto se movió el modelo
*donde vive la tarea nueva*. Replay le deja moverse ahí tanto como el fine-tuning
completo y lo sujeta en Shakespeare, así que los dos lugares se separan. La
autodestilación hace lo contrario: fija las predicciones en las ventanas de GSM8K a las
del modelo de partida, pero nada en su pérdida mira a Shakespeare, así que los pesos
todavía pueden desplazarse de maneras que hacen daño ahí. Aquí la KL de la tarea nueva es
una guía aceptable solo cuando nada en el entrenamiento mira a propósito a ninguno de
los dos lugares. Eso encaja con el alcance que declaran los propios Shenfeld et al.
(comparan SFT con RL, y ninguno de los dos vuelve a usar datos viejos). Replay es el
tipo de caso que habla en contra de la regla: un método con KL alta y poco olvido.

Escribimos ocho expectativas antes de estas ejecuciones
([notas de laboratorio](#notas-de-laboratorio)); siete se cumplieron. La que falló es la
pregunta del módulo. Esperábamos que la KL en el texto nuevo ordenara las 18
ejecuciones finales con un Spearman de al menos 0.7, y dio 0.35. Esperábamos que replay
rompiera la regla; no esperábamos que la autodestilación también la rompiera, en el
sentido contrario.

**Lo que esto muestra, y lo que no.** Un modelo pequeño, un par de textos, una tasa por
brazo, 3 semillas. Muestra, con todos los números nuestros, que replay y una
penalización KL en la tarea nueva rompen, cada uno por su lado, una ordenación por la KL
de la tarea nueva, y que el menor olvido de LoRA es en parte menor aprendizaje. No pone
a prueba RL frente a SFT, la comparación que hicieron Shenfeld et al., y no dice nada
sobre modelos con miles de millones de pesos. La sección 5 examina la misma pregunta en
un modelo de chat de verdad.

## 4 · Perder la capacidad de aprender

Olvidar es perder lo que sabías. Dohare et al. (2024) mostraron un segundo fallo en las
redes que siguen aprendiendo: pierden la capacidad misma de aprender.
[`src/plasticity.py`](python/src/plasticity.py) lo pone a prueba a escala de portátil:

- una red 784 → 256 → 256 → 10 con ReLU (la del módulo 02, con una capa más);
- 800 tareas seguidas; cada tarea es FashionMNIST con sus 784 píxeles barajados por una
  nueva permutación aleatoria, así que cada tarea necesita pesos de entrada nuevos;
- cada tarea: 6 000 imágenes de entrenamiento vistas una vez en lotes de 32 (188
  pasos), sin reiniciar nunca la red entre tareas;
- **exactitud en línea**: la proporción de las imágenes de entrenamiento de una tarea
  que la red clasifica bien justo antes de aprender de ellas, la medida que usan Dohare
  et al.

Cuatro brazos, 3 semillas cada uno:

| Brazo | Optimizador | Particularidad |
|---|---|---|
| **backprop** | Adam, tasa 10⁻³ | ninguna |
| **cbp** | Adam, tasa 10⁻³ | continual backprop |
| **sgd** | SGD simple, tasa 0.1 | ninguna |
| **fresh** | Adam, tasa 10⁻³ | una red nueva para cada tarea, 40 tareas: el nivel que alcanzaría una red que nunca envejeciera |

**Continual backprop** (retropropagación continua) lleva una puntuación de cada
unidad oculta, en media móvil: la media de su |activación| multiplicada por la suma de los |pesos| que la
llevan a la capa siguiente. En cada paso, cada capa acumula una deuda de 10⁻⁴ de reemplazo por
unidad; cuando la deuda llega a un reemplazo entero, la unidad con la puntuación más
baja entre las de más de 100 pasos recibe pesos de entrada nuevos y pesos de salida en
cero (para que la salida de la red no dé un salto), y sus momentos de Adam se ponen a
cero. En 800 tareas eso suma 7 700 reemplazos, 15 veces las 512 unidades ocultas.

![Exactitud en línea a lo largo de 800 tareas; unidades muertas; rango efectivo de la última capa oculta](figures/plasticity.png)

| 3 semillas | Tareas 1–50 | Tareas 751–800 | Caída | Unidades muertas en la tarea 800 | Rango efectivo en la tarea 800 | Media del valor absoluto de los pesos en la tarea 800 |
|---|---|---|---|---|---|---|
| backprop (Adam) | 70.8% | 65.6% | **5.2 puntos** | 62.7% | 6.3 | 0.237 |
| continual backprop (Adam) | 71.2% | 70.3% | 0.9 puntos | 23.5% | 32.6 | 0.181 |
| backprop (SGD simple) | 69.5% | 68.5% | 1.0 punto | 33.4% | 37.6 | 0.119 |
| red nueva en cada tarea | 74.0% (40 tareas) | | | 7.4% (tarea 40) | 55.3 (tarea 40) | 0.053 (tarea 40) |

Una **unidad muerta** no se activa nunca en 1 000 imágenes de prueba de la tarea: ReLU
da 0, así que no deja pasar gradiente y la unidad no puede volver. El **rango efectivo**
cuenta cuántas direcciones usan de verdad los 1 000 vectores de características de la
última capa oculta (la exponencial de la entropía de sus valores singulares
normalizados).

Lo que muestran las ejecuciones:

- **La retropropagación simple con Adam pierde la capacidad de aprender.** Cada tarea
  nueva sale peor que la anterior: 70.8% en las primeras 50, 65.6% en las últimas 50, en
  las 3 semillas (caídas de 5.2 a 5.3 puntos). Una red nueva llega al 74.0% en el mismo
  tipo de tarea. La red no ha olvidado nada que necesite: todas las tareas son nuevas.
  Ha perdido los medios para aprender.
- **Los indicios coinciden.** En la tarea 800, el 62.7% de sus unidades ocultas están
  muertas, sus características abarcan unas 6 direcciones en lugar de las 57 que tenían
  tras la primera tarea, y sus pesos son 4.5 veces mayores.
- **Continual backprop conserva esa capacidad.** De 71.2% a 70.3%, menos de un punto, con una
  cuarta parte de sus unidades muertas y un rango de 33. No alcanza el 74.0% de la red
  nueva.
- **El optimizador importa.** SGD simple perdió 1.0 punto en las mismas 800 tareas,
  desde un inicio más bajo (69.5%).

Escribimos cinco expectativas antes de estas ejecuciones, después de cuatro ejecuciones
piloto de 400 tareas que les dieron forma. Las cinco se cumplieron, una por poco:
continual backprop cayó 0.9 puntos frente a un criterio de 1
([notas de laboratorio](#notas-de-laboratorio)).

**Lo que esto muestra, y lo que no.** Una red pequeña, 800 tareas, un solo ajuste de
cada optimizador. Muestra la pérdida de plasticidad y su remedio en un portátil en unos
minutos. No muestra que un modelo de lenguaje ajustado una sola vez, como en las
secciones 2 y 5, pierda plasticidad: una tarea nueva no son 800. Importa para un modelo
que sigue aprendiendo durante mucho tiempo, que sería el caso del aprendizaje en el
propio dispositivo.

## 5 · Al estilo de la biblioteca

[`src/library.py`](python/src/library.py) hace la pregunta de la sección 3 a un modelo
de chat de verdad. El LoRA de PEFT (alpha = 2r, en todas las matrices de la atención y
del MLP) entrena SmolLM2-360M-Instruct, el modelo de chat de los módulos 05 y 06, en
bfloat16 en la GPU, para que escriba las soluciones desarrolladas de GSM8K: el turno del
usuario es la pregunta, el turno del asistente es la solución, y solo los tokens de la
solución cuentan en la pérdida. Son 300 pasos de AdamW de 4 chats (en 2 microlotes de
2), con gradient checkpointing: la pasada hacia delante guarda solo la entrada de cada
capa y la pasada hacia atrás recalcula el resto, así que gasta tiempo para ahorrar
memoria (medido más abajo). Cada brazo se mide en los pasos 0, 50, 100, 200 y 300 sobre
conjuntos fijos:

| Conjunto | Ejemplos | Tokens evaluados | Mide |
|---|---|---|---|
| tarea nueva | 200 chats de prueba de GSM8K | 25,054 | pérdida en la solución, por token; KL(start ‖ model) en los mismos tokens |
| sonda, mitad 1 | 250 preguntas de validación de SQuAD con su párrafo; la respuesta del asistente es la primera respuesta de referencia | 1,747 | pérdida en la respuesta |
| sonda, mitad 2 | 250 respuestas del asistente de los chats de prueba everyday-conversations de smoltalk, con el chat que las precede | 7,327 | pérdida en la respuesta |

La **pérdida de la sonda** es la media de las pérdidas por token de sus dos mitades, y
el **olvido** es lo que ha subido desde el paso 0. El modelo de partida es la misma red
con el adaptador apagado, así que la KL no necesita una segunda copia en memoria.

| Brazo | Rango de LoRA | Tasa | Entrena | Particularidad |
|---|---|---|---|---|
| lora8_gentle | 8 | 10⁻⁴ | 4,341,760 pesos | ninguna |
| lora8 | 8 | 10⁻³ | 4,341,760 | ninguna |
| lora64 | 64 | 10⁻³ | 34,734,080 | ninguna |
| lora8_replay | 8 | 10⁻³ | 4,341,760 | 1 de los 4 chats de cada paso es un chat de entrenamiento de smoltalk |

Una ejecución por brazo, una semilla: las sumas de MPS en bfloat16 no se repiten hasta
el último dígito, así que lee como ruido las diferencias de unas pocas centésimas.

![Pérdida en GSM8K durante el entrenamiento; subida de la sonda frente a la KL en GSM8K; la memoria de un paso de LoRA](figures/library.png)

| Tras 300 pasos | Pérdida en GSM8K (inicio 0.928) | Subida de la sonda | mitad SQuAD | mitad chat | KL en GSM8K | KL en la sonda |
|---|---|---|---|---|---|---|
| lora8_gentle | 0.583 | 0.039 | +0.031 | +0.047 | 0.341 | 0.056 |
| lora8 | 0.557 | 0.457 | +0.846 | +0.068 | 0.478 | 0.261 |
| lora64 | 0.616 | **1.324** | +2.134 | +0.513 | 0.632 | 0.943 |
| lora8_replay | 0.567 | 0.248 | +0.498 | −0.002 | 0.465 | 0.146 |

| Spearman con la subida de la sonda, 16 puntos (4 brazos × pasos 50 a 300) | |
|---|---|
| KL en GSM8K | **0.92** |
| KL en la sonda | 0.997 |
| KL en GSM8K, sin replay (12 puntos) | 0.97 |

Lo que muestran las ejecuciones:

- **Los cuatro aprenden GSM8K más o menos igual** (pérdida de 0.557 a 0.616), pero
  olvidan de forma muy distinta: desde 0.039 con tasa 10⁻⁴ hasta 1.324 con rango 64. El
  rango 64 es, de los tres con tasa 10⁻³, el que menos aprende y el que más olvida.
- **Aquí la KL en la tarea nueva sí ordena el olvido** (Spearman 0.92 en 16 puntos). A
  diferencia de la sección 3, estos cuatro brazos son actualizaciones simples, salvo un
  brazo de replay suave: el caso en el que el char-GPT también se alineaba.
- **Replay ayuda, menos que en la sección 2.** Un chat de cada cuatro bajó el olvido de
  0.457 a 0.248, con una pérdida en GSM8K 0.010 peor. Su mitad chat no se movió; su
  mitad SQuAD aun así subió 0.498. Los datos de replay eran chat, así que protegieron el
  chat.
- **La mayor parte de la subida está en la mitad SQuAD.** Sus respuestas de referencia
  son unas pocas palabras, mientras que las de GSM8K son largas soluciones
  desarrolladas; parte de la subida puede ser que el modelo quiera decir más, no que
  sepa menos. No lo pusimos a prueba.
- **El brazo gentle primero mejora la sonda** (0.965 en el paso 50, desde 1.065) y luego
  pierde lo ganado.

Escribimos cuatro expectativas antes de estas ejecuciones; tres se cumplieron.
Esperábamos que replay bajara el olvido a menos de la mitad del de lora8. Llegó a 0.248
frente a 0.457, algo más de la mitad ([notas de laboratorio](#notas-de-laboratorio)).

**Adónde va la memoria.** `library.py memory` cronometra un paso de LoRA de rango 8 con
2 chats de GSM8K de 132 tokens y desglosa la memoria de la GPU
(`results/library_memory.json`; aquí, en los picos de la sección "Ejecútalo" y en las notas de laboratorio, MB son 2²⁰
bytes y GB, 2³⁰):

| Parte | Tamaño |
|---|---|
| Pesos base, bfloat16, congelados (361,821,120 pesos) | 690 MB |
| Pesos de LoRA, float32 | 17 MB |
| Gradientes de LoRA | 17 MB |
| Estado de Adam (dos números por peso de LoRA) | 33 MB |
| Activaciones guardadas para la pasada hacia atrás | **730 MB** |
| Lo mismo, con gradient checkpointing | 43 MB |

LoRA hace pequeños los gradientes y el estado del optimizador; entonces las activaciones
cuestan más que el modelo congelado. El gradient checkpointing guarda solo la entrada de
cada capa y recalcula el resto durante la pasada hacia atrás: 43 MB en lugar de 730, con
un paso 1.35 veces más lento (0.525 s frente a 0.39 s). Un primer intento con 4 chats por
paso superó el límite que la protección fija para la GPU, así que el entrenamiento va en 2 microlotes con
checkpointing ([notas de laboratorio](#notas-de-laboratorio)). El fine-tuning completo en
float32 con Adam necesitaría 16 bytes por peso para pesos, gradientes y estado, 5.39 GB
antes de cualquier activación; no lo ejecutamos. Song et al. (2025, MeBP) ajustan modelos
de 500 a 4 000 millones de parámetros con menos de 1 GB en un iPhone 15 Pro Max atacando
esos mismos dos costos.

La sección 2 hizo a mano lo que PEFT hace aquí: congelar la base, envolver las capas
lineales y entrenar solo A y B. PEFT añade las tareas de gestión: guardar y cargar adaptadores,
apagarlos (`disable_adapter()`, que usa la KL) y elegir las capas por su nombre.

## Ejecútalo

```bash
cd modules/29-learning-new-keeping-old/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| Tiny Shakespeare | 1.1 MB | `corpus/`, copiado del módulo 04 |
| `openai/gsm8k`, revisión `740312ad` | 2.7 MB | caché de Hugging Face; descárgalo una vez, más abajo |
| `zalando-datasets/fashion_mnist`, revisión `531be5e2` | 30 MB | caché de Hugging Face; lo descargó el módulo 02 |
| `rajpurkar/squad` validación, revisión `7b6d24c4` | 1.8 MB | caché de Hugging Face; descárgalo una vez, más abajo; solo para la sección 5 |
| `HuggingFaceTB/smoltalk` everyday-conversations, revisión `5feaf2fd` | menos de 3 MB | caché de Hugging Face; lo descargó el módulo 06; solo para la sección 5 |
| `HuggingFaceTB/SmolLM2-360M-Instruct`, revisión `a10cc151` | ~700 MB | caché de Hugging Face; lo descargó el módulo 05, o descarga esta revisión una vez, más abajo; solo para la sección 5 |

Todos los scripts leen la caché con `HF_HUB_OFFLINE=1`; no se descarga nada. GSM8K y
SQuAD se usan por primera vez en los módulos 22 y 21, que vienen después en el orden de
lectura, así que descárgalos una vez desde esta carpeta, en las revisiones que fijan los
scripts:

```bash
uv run hf download openai/gsm8k main/train-00000-of-00001.parquet main/test-00000-of-00001.parquet --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866
```

```bash
uv run hf download rajpurkar/squad plain_text/validation-00000-of-00001.parquet --repo-type dataset --revision 7b6d24c440a36b6815f21b70d25016731768db1f
```

La sección 5 también fija la revisión del modelo. Esto la descarga sin las copias ONNX
del repositorio, que ningún script lee; si el módulo 05 ya te dejó esta revisión, queda
poco o nada por descargar:

```bash
uv run hf download HuggingFaceTB/SmolLM2-360M-Instruct --revision a10cc1512eabd3dde888204e902eca88bddb4951 --exclude "onnx/*"
```

Las secciones 1 a 4 corren en la CPU. Las ejecuciones de más de unos minutos van en
tramos de unos cuatro minutos, y cada uno sigue donde se detuvo el anterior. Cada script
registra su tiempo y su pico de memoria en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver MPS |
|---|---|---|---|
| `src/forget.py start` (4 tramos) | 12.51 en total | 0.85 GB | 0 (CPU) |
| `src/forget.py run`, una ejecución de 600 pasos (18 ejecuciones) | de 0.62 a 1.38 | 0.71 GB como máximo | 0 (CPU) |
| `src/plasticity.py`, una ejecución de 800 tareas (9 ejecuciones; tramos de 4 minutos) | de 0.13 a 4.74 en total | 0.76 GB como máximo | 0 (CPU) |
| `src/library.py memory` | 0.13 | 0.63 GB | 2.54 GB |
| `src/library.py train`, 10 tramos de unos 4 minutos | 40.9 de entrenamiento en total | 0.93 GB como máximo | 2.95 GB como máximo |

Medido en un Apple M5 con 16 GB, Python 3.12, torch 2.14.1, PEFT 0.21.2, mientras otros
trabajos compartían la máquina; la mayor parte de la variación en los minutos es esa
carga. Todas las ejecuciones tienen semilla fija.

Reconstruye el modelo de partida, todas las ejecuciones y todos los números (unos 60
minutos de ejecuciones en la CPU, en tramos de unos cuatro minutos, más unos 45 minutos
en la GPU):

```bash
uv run python src/forget.py start
```

Repítelo hasta que imprima `start: done`. Luego, las 18 ejecuciones; repite hasta que
imprima `remaining: 0`:

```bash
uv run python src/forget.py run --all
```

Las ejecuciones de plasticidad, de la misma manera:

```bash
uv run python src/plasticity.py
```

Al estilo de la biblioteca: una medición de memoria y luego los cuatro brazos de LoRA
(repite `train` hasta que imprima `remaining: 0`):

```bash
uv run python src/library.py memory
```

```bash
uv run python src/library.py train
```

Evalúa todas las expectativas y vuelve a dibujar:

```bash
uv run python src/analyse.py --figures
```

Vuelve a dibujar las figuras, o reescribe el bloque de datos del explorable, a partir de
los JSON guardados en el repositorio y sin ningún modelo:

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_kl.py`**: escribe la KL directa y la medida del olvido; comprueba que
  la KL no es simétrica; luego ajusta el modelo de partida durante 50 pasos con el texto
  nuevo y mide las dos KL y el olvido (unos 10 segundos; necesita
  `artifacts/start.pt`).
- **(b) `exercise_b_lora.py`**: escribe la pasada hacia delante de LoRA, su matriz
  fusionada y su número de pesos. Predice primero cuántos pesos entrenan el rango 4 y el
  rango 32 en el char-GPT, y qué proporción del modelo es eso.
- **(c) `exercise_c_cbp.py`**: escribe la utilidad de continual backprop (la puntuación
  de cada unidad) y su elección de las unidades que reemplaza. Predice primero cuántos
  reemplazos hace una capa de 256 unidades en 800 tareas.

## Pruebas

```bash
uv run pytest
```

34 pruebas, unos segundos, sin entrenamiento. Comprueban los textos y el vocabulario,
LoRA (sin cambios al inicio, número de pesos), la KL y la pérdida de destilación frente a
sus fórmulas, nuestras soluciones frente a `src/`, los resúmenes frente a las ejecuciones, el
presupuesto del portátil, y el explorable frente a los resultados.

## Para ir más lejos

- Registra cada uno de los primeros 25 pasos y mira cómo empieza el olvido.
- Replay al 5% y al 50%: ¿qué cantidad mínima de datos viejos basta?
- Deja que LoRA entrene los embeddings de los 26 caracteres nuevos (el
  `modules_to_save` de PEFT) y mira si eso cierra la diferencia con el fine-tuning
  completo.
- Destila con ventanas de Shakespeare en lugar de ventanas de GSM8K: el modelo de partida
  como maestro allí donde vive la tarea vieja. Escribe primero dónde debería caer en el
  gráfico de la KL.
- Añade L2 hacia los pesos de partida, o shrink-and-perturb (encoger los pesos y sumarles
  ruido), a la prueba de plasticidad; Dohare et al. reportan que las dos cosas ayudan.

## Punto de control: ahora deberías poder…

- medir el olvido y la KL directa respecto al modelo de partida, y decir en qué texto se midió cada uno;
- escribir LoRA a mano y contar sus pesos;
- comparar métodos con la misma puntuación en la tarea nueva;
- decir por qué replay y una penalización KL en la tarea nueva rompen, cada uno por su lado, una ordenación por la KL de la tarea nueva;
- distinguir el olvido de la pérdida de plasticidad, y leer las unidades muertas y el rango efectivo;
- decir adónde va la memoria de un paso de LoRA, y qué se gana con gradient checkpointing.

## Siguiente

[Módulo 30](../30-learning-without-a-backward-pass/README.md). La sección 5 encontró que
las activaciones guardadas para la pasada hacia atrás cuestan más que el modelo
congelado; el módulo 30 pregunta cuánta memoria cuesta la retropropagación, y qué
devuelven las reglas locales y las que solo van hacia delante.

## Enlaces

- Biderman et al., [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) (2024)
- Shenfeld, Pari y Agrawal, [RL's Razor: Why Online Reinforcement Learning Forgets Less](https://arxiv.org/abs/2509.04259) (2025)
- Shenfeld et al., [Self-Distillation Enables Continual Learning](https://arxiv.org/abs/2601.19897) (2026), SDFT
- Lin et al., [Continual Learning via Sparse Memory Finetuning](https://arxiv.org/abs/2510.15103) (2025)
- Dohare et al., [Maintaining Plasticity in Deep Continual Learning](https://arxiv.org/abs/2306.13812) (2023; Nature 2024), continual backprop
- Sun et al., [How new data permeates LLM knowledge and how to dilute it](https://arxiv.org/abs/2504.09522) (2025)
- Song et al., [Memory-Efficient Backpropagation for Fine-Tuning LLMs on Resource-Constrained Mobile Devices](https://arxiv.org/abs/2510.03425) (2025), MeBP
- [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/lora) · [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k)

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, y fija torch en 4 hilos de CPU. Los tiempos y el
pico de memoria están al principio de [Ejecútalo](#ejecútalo).

### Sección 3: lo que esperábamos

**Escrito antes de las ejecuciones** ([`results/expectations.json`](results/expectations.json),
evaluado en `results/forget.json` → `expectations_met`). Habíamos visto la curva del
modelo de partida hasta el paso 3 214, y nada de las secciones 2 y 3.

| | Expectativa | Resultado |
|---|---|---|
| E1 | full olvida al menos 0.5 nats por carácter | cumplida: 1.238 |
| E2 | los dos brazos de LoRA: mayor pérdida en el texto nuevo y menos olvido que full, en todas las semillas | cumplida |
| E3 | replay: menos de un tercio del olvido de full, pérdida en el texto nuevo a menos de 0.1 | cumplida: 0.255 frente a 1.238; diferencia 0.052 |
| E4 | distill olvida menos que full | cumplida: 0.481 |
| E5 | Spearman(olvido, KL en el texto nuevo) ≥ 0.7 en 18 puntos finales | **fallida**: 0.35 |
| E6 | la KL en el texto viejo ordena mejor el olvido | cumplida: 0.998 frente a 0.35 |
| E7 | replay olvida menos de la mitad de lo que olvida full con la misma KL en el texto nuevo | cumplida: 0.255 frente a 1.175 |
| E8 | con la misma pérdida en el texto nuevo, replay es el que menos olvida | cumplida: 0.377 |

No se cambió nada después de las ejecuciones. E5 es la pregunta del módulo, y aquí la
respuesta es no: un solo número en la tarea nueva no ordenó seis métodos. E7 decía dónde
esperábamos que fallara; no esperábamos que la autodestilación fallara también, en el
sentido contrario.

### Sección 4: un valor que falta

Falta un valor del rango efectivo: backprop, semilla 1, tarea 480 dio NaN; la figura y las
medias lo omiten, y `health()` ahora se protege contra ese caso.

### Sección 4: lo que esperábamos

**Escrito antes de las ejecuciones** (`results/plasticity.json` →
`expectations_met`). Antes de escribirlas hicimos cuatro ejecuciones piloto de 400
tareas, con una semilla, y luego las borramos: SGD y Adam, con y sin continual backprop.
La exactitud en línea de Adam cayó unos 2 puntos y sus unidades muertas llegaron al 62%;
SGD perdió alrededor de 1 punto. Elegimos Adam y 800 tareas a partir de esas ejecuciones piloto, así
que estas expectativas son conjeturas informadas, no a ciegas.

| | Expectativa | Resultado |
|---|---|---|
| P1 | backprop (Adam) cae al menos 3 puntos | cumplida: 5.2 |
| P2 | continual backprop cae 1 punto como máximo | cumplida por poco: 0.9 |
| P3 | unidades muertas: backprop más del 50%, continual backprop menos del 30% | cumplida: 62.7% y 23.5% |
| P4 | SGD simple pierde menos que Adam | cumplida: 1.0 frente a 5.2 |
| P5 | una red nueva supera las últimas 50 tareas de backprop por al menos 3 puntos | cumplida: 74.0% frente a 65.6% |

### Sección 5: lo que esperábamos, y una ejecución descartada

**Escrito antes de las ejecuciones** (`results/library.json` → `expectations_met`):

| | Expectativa | Resultado |
|---|---|---|
| L1 | todos los brazos bajan la pérdida en GSM8K; la sonda sube en los tres brazos simples, más con 10⁻³ que con 10⁻⁴ | cumplida: 0.457 frente a 0.039 |
| L2 | Spearman(subida de la sonda, KL en GSM8K) ≥ 0.7 en 16 puntos | cumplida: 0.92 |
| L3 | el rango 64 olvida más que el rango 8 con la misma tasa | cumplida: 1.324 frente a 0.457 |
| L4 | replay olvida menos de la mitad que lora8, con la pérdida en GSM8K a menos de 0.05 | **fallida**: 0.248 frente a 0.457, algo más de la mitad; la diferencia de pérdida, 0.010, cumplida |

No se cambió nada después de las ejecuciones. Una primera ejecución completa de esta
sección se descartó: retenía memoria de la GPU que ya no usaba y superó el límite de 4 GB
de la protección, y su brazo de replay se detuvo con un error en un chat de smoltalk que
termina en un turno del usuario. Sus tres brazos terminados se conservan en
`results/library_first_try.json`; olvidaron más o menos lo mismo que en la repetición
(0.040, 0.489 y 1.250 frente a 0.039, 0.457 y 1.324).

### Sección 5: el primer intento de memoria

Un primer intento con 4 chats de 218 tokens guardó 2 572 MB para la pasada hacia atrás y
llegó a un pico de 4.44 GB en la GPU (`results/library_memory_batch4.json`), por encima
del límite de la protección; por eso el entrenamiento va en 2 microlotes con
checkpointing.
