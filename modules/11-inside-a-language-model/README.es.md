<!-- i18n: source=README.md sha256=92977dc34d6a -->
# Módulo 11: Dentro de un modelo de lenguaje

Los módulos 04 a 10, y el 33, construyeron modelos y los usaron. Este abre uno
mientras se ejecuta y pregunta qué contiene.

**Ruta 4 · Mirar por dentro** pregunta: *Cuando una herramienta dice que una unidad del modelo significa
algo, ¿cómo sabes que es verdad?* Lees el interior de un modelo para depurarlo
y para saber cuándo fiarte de él. Este módulo lee neuronas sueltas con hooks,
sondas y patching; el módulo 12 pregunta si las neuronas son la unidad correcta y
prueba con diccionarios dispersos; el módulo 13 aplica las mismas herramientas a
modelos de visión y a una JEPA, donde dos mediciones previstas fallaron; el
módulo 32 construye un modelo cuyas unidades verdaderas se conocen y evalúa las
herramientas con él.

Aquí empieza la segunda parte del curso, y el método cambia. Desde ahora cada
lección es un pequeño experimento que corre en un portátil. Cuando puede, una
lección escribe sus expectativas antes de las ejecuciones, lee cada resultado
frente a un control y conserva los fallos. La vía Zig se queda en la primera parte.

Este módulo recorre cinco herramientas, cada una con un modelo real y con una
figura o una salida impresa y sus números al lado:

1. **Hooks**: leer y editar una neurona del GPT de caracteres del módulo 04 con PyTorch puro.
2. **Una sonda lineal**: ¿en qué capa de SmolLM2-360M, el modelo que abriste en el módulo 05, se puede leer el sentimiento?
3. **Patching de activaciones**: ¿dónde guarda SmolLM2 "Eiffel Tower" hasta que dice Paris?
4. **Polos de las neuronas**: a qué responden tres neuronas de SmolLM2, en los dos signos.
5. **Cableado**: qué escrituras alimentan una de esas neuronas, y qué neuronas posteriores la leen.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió.

**🕹 Interactivo:** [Dentro de un modelo de lenguaje](../../explorables/11-inside-a-language-model.html):
explora las tres neuronas polo a polo, y pasa el cursor sobre la curva de la sonda y
sobre el mapa de calor del patching.

**✅ Cuestionario:** [10 preguntas](../../quizzes/11.html): ponte a prueba cuando hayas ejecutado los cuatro primeros scripts.

## Objetivos

Al terminar podrás:

- escribir un forward hook que lea la salida de un módulo, y otro que la edite;
- extraer el flujo residual en cada capa y ajustar una sonda por capa;
- explicar por qué una sonda necesita un control con pesos aleatorios;
- insertar una activación limpia en una ejecución corrupta y leer el mapa de calor;
- leer una neurona de un MLP por sus contextos principales, en su polo positivo y en el negativo;
- descomponer de forma exacta las entradas gate y up de una neurona en las escrituras que las alimentan;
- decir qué puede mostrar y qué no cada una de estas herramientas.

## Preparación

Necesitas el GPT de caracteres del módulo 04 y SmolLM2-360M del módulo 05; las
primeras ejecuciones descargan SST-2 y un trozo de wikitext-103. Cada script limita
su memoria de GPU y se detiene con un error en vez de llevar el Mac a usar swap.
Puedes leer la lección sin ejecutar nada. Qué instalar y descargar, los tiempos y la
memoria están en [Ejecútalo](#ejecútalo); cómo está hecha la protección, las
comprobaciones de nnsight y cuatro trampas de nnsight están en las
[notas de laboratorio](#notas-de-laboratorio).

## 1 · Hooks, desde cero

Un forward hook es una función que PyTorch llama justo después de que se ejecute un
módulo. Ve la entrada y la salida del módulo. Si no devuelve nada, solo lee. Si
devuelve un tensor, ese tensor sustituye a la salida, y el resto de la red sigue con
el valor editado. Bibliotecas como nnsight y TransformerLens se apoyan en este
mecanismo.

```python
def hook(module, inputs, output):
    seen.append(F.gelu(output)[0, :, neuron])     # read: return nothing
handle = model.blocks[1].mlp.fc.register_forward_hook(hook)
model(ids[None])
handle.remove()                                    # or it fires on every later call
```

`src/hooks.py` carga el GPT de caracteres que entrenó el módulo 04, desde su archivo
de pesos guardado en el repositorio. Registra las 1 536 neuronas de los MLP
(3 bloques × 512) sobre 20 000 caracteres del conjunto de validación, con el que
el modelo nunca se entrenó. Luego elige una neurona con una regla explícita: aquella
cuyo valor sigue más de cerca "este carácter es un espacio".

La ganadora es la **neurona 139 del bloque 1**: r de Pearson = 0.967. Su valor medio
es 1.822 en los espacios y −0.082 en el resto. A lo largo de un pasaje que el modelo
no ha visto, se activa en cada espacio y se queda cerca de cero en las letras:

![La neurona del espacio a lo largo de un pasaje de Shakespeare, y la pérdida cuando se pone a cero](figures/hook_neuron.png)

**Editar.** Un segundo hook pone la neurona a cero (GELU(0) = 0, así que pone a cero
la preactivación). Pérdida en el carácter siguiente, en nats, sobre los mismos 20 000
caracteres:

| | Después de un espacio (3,038 caracteres) | En el resto (16,961 caracteres) |
|---|---|---|
| Intacto | 3.046 | 1.443 |
| Neurona 139 a cero | 3.068 | 1.445 |
| Las 10 neuronas que más siguen el espacio, a cero (r ≥ 0.83) | 3.122 | 1.456 |

La neurona se lee con claridad, pero quitarla apenas hace daño. Quitar las diez que
siguen el espacio daña poco más: la pérdida en la primera letra de una palabra pasa
de 3.046 a 3.122 nats, y en el resto de 1.443 a 1.456. Así que el modelo también tiene
que marcar el comienzo de las palabras de alguna otra forma; esta ejecución no dice
dónde. Una neurona que explica un patrón no es lo mismo que una neurona que el modelo
necesita.

## 2 · Una sonda lineal, capa por capa

Una sonda pregunta si un dato es *linealmente legible* en el flujo residual de una
capa: ¿puede una línea recta separar los casos en ese espacio de 960 dimensiones?
`src/probe.py` le da a SmolLM2-360M frases de reseñas de cine de SST-2, guarda el
vector residual del último token después de cada bloque y ajusta una regresión
logística por capa (2 000 frases de entrenamiento, 872 reservadas, características
estandarizadas, C = 0.1).

Dos controles:

- **La capa 0**, los embeddings de los tokens antes de que se ejecute ningún bloque.
  El último token suele ser un punto o una palabra, así que esto muestra cuánto revela
  ese único token.
- **La misma arquitectura con pesos aleatorios** (semilla 0). Una sonda puede
  encontrar patrones en cualquier proyección aleatoria grande de las palabras. Si
  acertara mucho aquí, una puntuación alta en el modelo entrenado nos hablaría de la
  sonda, no del modelo.

El control con pesos aleatorios es honesto pero débil: un transformer profundo recién
inicializado al azar mezcla mal los tokens, así que 58% es un listón bajo. Un control más
fuerte es una regresión logística sobre la bolsa de palabras (bag of words) de la
propia frase; ese es el listón que las capas de un modelo deberían superar. Este
módulo no la ejecuta.

![Exactitud de la sonda por capa, modelo entrenado frente a pesos aleatorios](figures/probe_by_layer.png)

| | Exactitud |
|---|---|
| Responder siempre la clase mayoritaria | 50.9% |
| Capa 0 (embeddings) | 51.5% |
| Pesos aleatorios, mejor capa (capa 1) | 58.0% |
| Entrenado, capa 9 | 76.4% |
| Entrenado, capa 11 | 69.7% |
| Entrenado, capa 16 | 83.6% |
| **Entrenado, meseta desde la capa 18** | **87.4%** |
| Entrenado, la mejor (capa 20) | 88.3% |
| Entrenado, última capa (32) | 86.5% |

La regla de la meseta, fijada antes de leer la curva: la primera capa a un punto o
menos de la mejor. El sentimiento llega en dos tiempos: una primera subida hasta 76.4%
en la capa 9, una bajada y luego un salto entre las capas 15 y 17. Desde la capa 18, la
curva se mantiene entre 86.0% y 88.3%. La curva de los pesos aleatorios sigue plana,
entre 51.7% y 58.0% a cualquier profundidad.

Una sonda muestra que la información *está ahí*, en una forma que una recta puede leer.
No muestra que el modelo la *use*. El patching interviene, y por eso se acerca más; la
sección 3 dice hasta dónde.

## 3 · Patching de activaciones

Dos prompts que solo difieren en el monumento, ambos de 10 tokens:

| | Prompt | Token siguiente |
|---|---|---|
| limpio | `The Eiffel Tower is located in the city of` | ` Paris` |
| corrupto | `The Colosseum is located in the city of` | ` Rome` |

El monumento ocupa las posiciones 1 a 3 en los dos (` E`, `iffel`, ` Tower` frente a
` Col`, `osse`, `um`). `src/patching.py` ejecuta una vez el prompt limpio y guarda su
flujo residual. Luego vuelve a ejecutar el prompt corrupto 330 veces, y cada vez pega un
vector limpio en una celda (capa, posición). La métrica es la diferencia de logits
LD = logit(` Paris`) − logit(` Rome`), escalada para que 0 sea la ejecución corrupta
(LD = −12.20) y 1 la limpia (LD = +15.43).

![Mapa de calor del patching, capa por posición](figures/patching_heatmap.png)

El mapa de calor muestra dos lugares:

- **En el monumento, de las primeras capas a las intermedias.** Insertar la posición 2
  (`iffel`) recupera 0.919 de la respuesta en la capa 3 (recuadro continuo). Las
  posiciones del monumento recuperan al menos la mitad de la respuesta desde los
  embeddings hasta la capa 26.
- **En el último token, tarde.** En ` of`, el patching recupera como mucho 0.004 hasta
  la capa 24, 0.061 en la capa 25 y 0.11 en la capa 26; luego, 0.792 en la capa 27
  (recuadro discontinuo) y 1.0 en la capa 32.

Así que el modelo guarda "Eiffel Tower" en los tokens del monumento durante la mayor
parte de su profundidad, y lo mueve a la última posición en la capa 27. El logit lens del
módulo 05 también encontró que ` Paris` llega al puesto n.º 1 en la capa 27. Dos métodos,
una misma capa.

Las posiciones intermedias (de ` is` a ` city`) nunca pasan de 0.08: el modelo no deja
ahí el monumento.

Lee el mapa de calor por lo que pone a prueba. Esta ejecución pega lo limpio en lo
corrupto, y eso pregunta si una celda *basta* para traer Paris de vuelta. Lo inverso,
pegar lo corrupto en lo limpio, pregunta si el modelo *necesita* esa celda. Las dos
respuestas pueden no coincidir (Heimersheim y Nanda,
[How to use and interpret activation patching](https://arxiv.org/abs/2404.15255)).
Además, un par de prompts es un ejemplo, no una regla.

## 4 · Polos de las neuronas

En el MLP SwiGLU de SmolLM2, el valor de una neurona es

```
value = silu(gate_proj(x)) * up_proj(x)        # what down_proj reads; 2,560 per layer
```

Puede ser grande y positivo o grande y negativo, así que cada neurona tiene dos
**polos**. El ensayo de Goodfire [Neural networks are already
clean](https://already-clean.goodfire.com/) (Cammarata, 2026) lee las neuronas así, polo
a polo, y reporta que cerca del 90% de los polos de Qwen3-32B hacen una tarea principal.
`src/poles.py` muestra el método con tres neuronas.

Pasa por SmolLM2 los primeros 999 936 tokens de wikitext-103 (3 906 filas de 256 tokens)
y guarda, para cada neurona de las capas 4, 16 y 28, los contextos principales de cada
signo, uno por fila. Aquí las capas se cuentan desde 0, como en
`model.model.layers[i]`: `L28/N1308` es la neurona 1 308 de `layers[28].mlp`.

**Cómo se eligieron las tres.** No a mano. En cada una de las tres capas, se conservan
las neuronas con los dos polos vivos (valor máximo de al menos el 1% de la mediana de los
máximos de la capa para ese signo), y luego se sortea una con
`numpy.random.default_rng(0)`. Las 2 560 neuronas pasaron el filtro en todas las capas,
así que el sorteo fue sobre la capa entera.

![Contextos principales en los dos polos de tres neuronas](figures/neuron_poles.png)

Lo que muestran los diez contextos de cada polo, leídos a mano:

| Neurona | Polo + | Polo − |
|---|---|---|
| L4/N2177 (máx. +2.82 / −2.73) | el guion entre fechas o números de una lista (`1895 –`), y trozos de palabra como `Cour·ant` | el segundo trozo de un nombre (`Ing·mar`, `Eas·ley`) y `State Department` (tres de diez) |
| L16/N1630 (máx. +3.12 / −6.19) | sobre todo una preposición justo después de *is* o *were* (`is on`, `were of`, `was at`) | el verbo o `which` después de una parte de un total (`7 of them coming`, `one third of which`, `most of which relate`) |
| L28/N1308 (máx. +16.06 / −18.07) | mezcla: `explorer` después de una nacionalidad, `hath`, `power of`, un espacio antes de un número | sobre todo la primera palabra de un nombre o de un lugar, a menudo después de una preposición o una coma (`of Edward`, `Charles`, `Mount`, `Princess`, `Uncle`) |

A ojo, algunos polos parecen una sola tarea; otros parecen dos o una mezcla. En L28/N1308
el polo positivo es una mezcla y el negativo se lee con claridad; quien leyera solo el
lado positivo no lo vería. En los 60 contextos principales `silu(gate)` es positivo, así
que en ellos el signo de `up_proj` decide el polo. La "doble negación" del ensayo (los dos
negativos, producto positivo) no aparece entre ellos.

**Lo que encontró un estudio más grande.** El artículo técnico del ensayo, [Neurons as an Interpretable
Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis)
(Tigges et al., Goodfire, 2026-11-10), estudia otro modelo con otra medida. En
Qwen3.6-35B-A3B, un modelo de mezcla de expertos (mixture of experts), agrupa las tareas
de cada polo en modos según las neuronas que lo impulsan (la sección 5 muestra ese
cableado en SmolLM2). El 47% de los polos tiene un solo modo, y el 69% tiene un modo que
causa al menos el 90% del daño cuando el polo se pone a cero; el 69% incluye al 47%.
Ninguno de los dos números se compara directamente con el 90% del ensayo. Las activaciones
del percentil 99.9 en adelante cargan con el 73% de ese daño. En esas activaciones, un
modelo que recibe una descripción corta de cada polo adivina sus valores, y lo que adivina
repara el 73% del daño que repararían unas respuestas perfectas: un segundo 73%, sin
relación con el primero. Los límites: un solo modelo, los modos los juzga un modelo de
lenguaje, la página no menciona ningún código y ningún grupo externo ha comprobado aún el
resultado.

**Es una demostración, no una medición.** Tres neuronas y el ojo de un lector no prueban
nada sobre las otras 81 917. Una medición pide más: 100 neuronas, los dos polos, un
etiquetador comprobado frente a un control y una expectativa escrita antes de la
ejecución. Ese es otro experimento, fuera de este curso; este módulo no lo ejecuta.

## 5 · Una neurona, dos tareas: quién la alimenta, quién la lee

La sección 4 leía las neuronas por el texto en el que se activan. El artículo de Goodfire
las lee por su cableado: qué neuronas anteriores impulsan una activación y qué neuronas
posteriores la recogen. La pregunta que responde: una neurona siempre escribe la misma
dirección, así que, cuando tiene dos tareas, ¿cómo las distingue el resto del modelo?

**El mecanismo, según el artículo.** Una neurona posterior (un "lector") es a su vez
`silu(gate) * up`. Puede recibir la primera neurona por su entrada up mientras su gate (la
compuerta) atiende al contexto. Entonces se activa solo cuando la primera neurona se
activa *y* se cumple su propio contexto. En el caso del artículo, la neurona L18_E219_N55
de Qwen3.6-35B-A3B se activa con textos de cirugía oral y con textos marinos. Los dos
grupos de lectores reciben N55 por su entrada up; unas neuronas de contexto, que el
artículo llama cebadores (primers), alimentan sus gates y deciden qué grupo la lee (Tigges
et al., 2026, "How models disambiguate heterogeneous meanings: two circuit case
studies"). Las dos tareas de una misma neurona se distinguen por quién la lee, y con qué
gate.

Unos números puestos a mano lo concretan. N vale 2.0 en los dos contextos. El up de cada
lector es N; su gate vale +2 cuando su cebador está activo y −2 cuando no:

| Contexto | N | Lector marino `silu(gate) * up` | Lector dental |
|---|---|---|---|
| marino | 2.0 | silu(+2) × 2 = **+3.523** | silu(−2) × 2 = −0.477 |
| dental | 2.0 | −0.477 | **+3.523** |
| marino, N en silencio | 0.0 | 0.000 | 0.000 |

La escritura de N es la misma en las dos primeras filas; los gates eligen al lector.

**Quién alimenta a una neurona es aritmética.** SmolLM2-360M es un modelo Llama, y su MLP
también lleva compuerta: `src/wiring.py` comprueba en los pesos cargados que cada MLP
tiene `gate_proj`, `up_proj`, `down_proj` y una SiLU, sin sesgos. La entrada del MLP de
una capa es `RMSNorm(h)`, y `h`, el flujo residual en ese token, es una simple suma: el
embedding del token, la salida de cada capa de atención hasta ahí y el valor de cada
neurona anterior multiplicado por su columna de `down_proj`. RMSNorm divide `h` por su media cuadrática
y escala cada coordenada con un peso fijo. Toma ese divisor en su valor real y las
entradas gate y up son lineales en `h`, así que cada una se descompone en un término por
escritura:

```
z_gate = sum over writes w of  (gate_proj[n] * norm.weight / rms(h)) . w
```

Es una identidad, no una estimación: el script verifica que los términos suman el valor
del propio modelo, con un margen de 10⁻⁴. El artículo hace lo mismo, con su
"RMSNorm scale held at its actual value" (la escala de RMSNorm fijada en su valor real;
"Identifying Computational Functions From Subcircuits"). Hay dos cosas que no te da. Si quitaras una escritura, `rms(h)`
cambiaría, así que un término no es "lo que haría quitar esa escritura". Y un término de
atención es la salida de un bloque; quién alimenta a la atención no es lineal.

**Quién la lee es una estimación.** Hacia delante, el script toma la escritura de la
neurona, `value * down_proj[:, n]`, la pasa por la normalización de cada capa posterior
(congelada en su valor real) y estima a primer orden el cambio de cada neurona posterior.
Eso cubre solo el camino directo; los bloques intermedios también transmiten la escritura.
Por eso después pone la neurona a cero en ese token, vuelve a ejecutar y compara.

La neurona es L4/N2177, de la sección 4. Su polo + se activaba en el guion entre dos
fechas y en trozos de palabra como `Cour·ant`. El script corta dos de esos contextos en el
token de la activación (más cortos que las filas de 256 tokens de la sección 4, así que
los valores difieren un poco: +1.488 frente a +1.71, +2.140 frente a +2.26).

```bash
cd modules/11-inside-a-language-model/python
uv run python src/wiring.py
```

Lo que deberías ver (CPU, 7 segundos; recortado):

```
[date dash] '... ( 21 December 1895 –': L4/N2177 = +1.488 (silu(gate) +0.581 x up +2.562)
  gate +0.833 = embedding -0.003 + attention +0.786 + neurons +0.050   (error 6.0e-07)
  up   +2.562 = embedding -0.028 + attention +0.892 + neurons +1.698   (error 5.9e-07)
       biggest neuron terms: L3/N1023 +0.225, L0/N957 +0.119, L0/N765 +0.101, ...

[word piece] ' James Endrst of the Hartford Courant': L4/N2177 = +2.140 (silu(gate) +2.359 x up +0.907)
  gate +2.545 = embedding -0.013 + attention +0.644 + neurons +1.913   (error 1.6e-06)
       biggest neuron terms: L0/N1168 +0.391, L2/N173 +0.231, L3/N2332 +0.204, ...
  up   +0.907 = embedding +0.027 + attention +0.823 + neurons +0.058   (error 1.1e-06)

shared, of the top 20:
  date dash | word piece: gate feeders 0, up feeders 0, readers 4
readers that hear N on their up lane in every context (date dash | word piece):
  L5/N2062   up gets -0.242 | -0.292   silu(gate) -0.154 | +0.276   effect -0.018 | -0.213   zeroed for real -0.005 | -0.168
             effect via up +0.037 | -0.081   via gate -0.055 | -0.133   N moves its gate input for real +0.132 | +0.169
  L13/N2308  up gets -0.238 | -0.278   silu(gate) +1.617 | -0.245   effect -0.479 | +0.070   zeroed for real +0.088 | +0.014
             effect via up -0.385 | +0.068   via gate -0.094 | +0.001   N moves its gate input for real -0.004 | +0.029
first-order estimate against zeroing, top 10 readers x 2 contexts: median relative error 80%, worst 646%; same sign 16/20
  readers in layer 5 (n=4): median 20%; later layers (n=16): median 114%
```

Cuatro cosas que leer ahí:

- **Las partes suman el total.** Cada descomposición coincide con el valor del modelo con
  un error de alrededor de 10⁻⁶.
- **Dos contextos, dos grupos de neuronas que alimentan.** En el guion, la neurona se
  activa por su entrada up (2.562), alimentada sobre todo por neuronas anteriores
  (+1.698); el gate está apenas abierto (0.581). En `ant`, el trabajo lo hace el gate
  (2.359), alimentado por neuronas anteriores (+1.913), y la atención fija la mayor parte
  de la entrada up. Entre las 20 neuronas que más alimentan cada vía no hay ninguna común
  a los dos contextos.
- **Un lector, dos contextos.** L5/N2062 recibe de N2177 más o menos la misma señal por su
  entrada up en los dos contextos (−0.242 y −0.292). Su gate, fijado sobre todo por el
  resto del contexto, es un poco negativo en el guion (silu −0.154) y está abierto en
  `ant` (+0.276). Pon N2177 a cero de verdad y L5/N2062 se mueve −0.005 en el guion y
  −0.168 en `ant`. Se parece al mecanismo del artículo, con una diferencia: N2177 también
  alimenta el gate de este lector (ponerla a cero mueve esa entrada +0.132 y +0.169), y en
  `ant` la estimación hace pasar más efecto por el gate (−0.133) que por up (−0.081). En
  el guion los dos caminos se cancelan. Es, entonces, un lector que oye a la neurona en un
  contexto y no en el otro, pero no un reparto limpio de "up viene de la neurona, gate
  viene del contexto".
- **La estimación de los lectores puede fallar.** Para los lectores de la capa siguiente,
  la estimación del camino directo se desvía del cambio real, en mediana, un 20%. Para
  los más lejanos el desvío mediano es del 114%, y 4 de 20 tienen el signo equivocado:
  L13/N2308 parece un segundo caso limpio (−0.479 frente a +0.070) hasta que el cambio
  real resulta ser +0.088. El artículo usa la misma estimación de primer orden para sus
  lectores ("Methods: Subcircuit and Mode Methods"), y esta comprobación, con una sola
  neurona, no dice nada de lo bien que funciona allí.

**Ejercicio.** Entre los otros contextos principales de este polo, en la sección 4, están
`Dayton[ (]` y `Raj B·under`. Añade uno a `CONTEXTS` y `FIRES_ON`, cortado en el token de
la activación. Antes de ejecutarlo, predice: ¿la neurona se activa por su gate, como
`ant`, o por su entrada up, como el guion? ¿Su lista de neuronas que alimentan el gate
comparte alguna con uno de los dos? Luego vuelve a ejecutar y comprueba: el script imprime
las coincidencias para cada par de contextos.

**Límites.**

- El artículo muestra el mecanismo en dos casos de estudio. Dice que estos "do not
  establish how prevalent these mechanisms are" (no establecen cuán frecuentes son estos
  mecanismos; "Summary: Neurons as Atomic Units of Computation"). Este script añade un caso parcial, no una frecuencia.
- El método del artículo se apoya en modelos de lenguaje: Claude Opus 5.5 pone nombre a los
  subcircuitos y los agrupa en modos, y un segundo modelo simula
  ("Identifying Computational Functions From Subcircuits"; "Simulation").
- Publica datos y etiquetas, y no menciona ningún código.
- Nuestro modelo no es el suyo. SmolLM2-360M es denso, con 32 capas y 2 560 neuronas por
  capa. Qwen3.6-35B-A3B es una mezcla de expertos con 40 capas, 256 expertos de 512
  neuronas por capa, un peso del router en cada neurona y una RMSNorm que escala por
  `1 + weight`. Las sumas de aquí tienen la misma forma; los números no se trasladan.
- Dos contextos y una neurona, tomados del sorteo de la sección 4, no buscados por ser un
  buen ejemplo. L5/N2062 salió de una clasificación que imprime el script; nada la
  comprobó con otro texto.

## El logit lens

El módulo 05 ya construyó el logit lens: pasa el flujo residual de cada capa por la
normalización final y la cabeza de salida, y lee qué predeciría. Encontró que ` Paris`
llega al puesto n.º 1 en la capa 27 con el mismo prompt de la sección 3. Mira el
[módulo 05](../05-transformers-library/README.md) y su
[explorable](../../explorables/05-transformer-anatomy.html), panel 3. Este módulo no lo
reconstruye.

## Ejecútalo

```bash
cd modules/11-inside-a-language-model/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| El GPT de caracteres entrenado en el módulo 04 | 2.5 MB | guardado en el repositorio: `../04-attention-transformer/artifacts/` |
| SmolLM2-360M-Instruct | ~700 MB | caché de Hugging Face; el módulo 05 ya lo descargó |
| SST-2 (`stanfordnlp/sst2`) | ~3 MB de descarga, 5.3 MB en caché | caché de conjuntos de datos de Hugging Face, en la primera ejecución de `probe.py` |
| wikitext-103, primer millón de tokens | ~2.6 MB leídos de un archivo de 157 MB | `~/.cache/huggingface/mlcourse/`, en la primera ejecución de `poles.py` |

El archivo de entrenamiento de Wikitext son 157 MB de Parquet, cortados en grupos de filas
(row groups) de 1 000 filas. `src/corpus.py` lo abre por HTTP y lee grupos de filas hasta
tener un millón de tokens: 15 grupos de filas, 9 678 líneas de texto, unos 2.6 MB del archivo.

Tiempo y pico de memoria de cada script:

| Script | Minutos | Pico de RSS | Pico del driver de MPS |
|---|---|---|---|
| `src/hooks.py` | 0.02 | 0.61 GB | 0 (corre en la CPU) |
| `src/probe.py` | 1.3 | 2.61 GB | 2.48 GB |
| `src/patching.py` | 0.12 | 2.51 GB | 2.46 GB |
| `src/poles.py` | 4.2 | 3.13 GB | 3.46 GB |
| `src/wiring.py` | 0.12 | 1.97 GB | 0 (corre en la CPU) |

Medido en un Apple M5 con 16 GB, torch 2.14.1. Ningún script tiene dos modelos grandes en
memoria a la vez: `probe.py` libera el modelo entrenado antes de construir el aleatorio.

Cada script imprime sus números y escribe `results/<name>.json`; con `--figures`, los
cuatro scripts que dibujan una figura la vuelven a dibujar.

```bash
uv run python src/hooks.py --figures
```

```bash
uv run python src/probe.py --figures
```

```bash
uv run python src/patching.py --figures
```

```bash
uv run python src/poles.py --figures
```

```bash
uv run python src/wiring.py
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
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_hooks.py`**: escribe el hook de lectura y un *pre*-hook de edición que
  multiplica una neurona por k, en el GPT de caracteres del módulo 04. Corre en la CPU en
  un segundo.
- **(b) `exercise_b_plain_probe.py`**: extrae los vectores residuales de la sonda con
  simples llamadas a `register_forward_hook`, sin nnsight, y escribe la regla de la
  meseta. La prueba compara tus vectores con los de nnsight.
- **(c) `exercise_c_patch_cell.py`**: haz el patching de una celda (capa, posición) con dos
  hooks y normaliza la diferencia de logits. La prueba compara tres celdas con el mapa de
  calor.

## Pruebas

```bash
uv run pytest
```

Dieciséis pruebas, menos de 15 segundos cuando SmolLM2 ya está en caché. Comprueban nuestras
soluciones contra los scripts, los resultados guardados en el repositorio contra los
límites para el portátil, y el explorable contra los resultados.

## Para ir más lejos

Hay modelos abiertos más grandes que vienen con colecciones públicas de autoencoders
dispersos, que leen características (features) en lugar de neuronas en bruto (el [módulo 12](../12-features-and-dictionaries/README.md) los explica). Cada uno
exige aceptar una licencia con un clic en el Hub de Hugging Face, así que este módulo no
trae código para ellos. [Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-pt)
con [Gemma Scope 2](https://huggingface.co/google/gemma-scope-2), y
[Gemma 2 2B](https://huggingface.co/google/gemma-2-2b) con
[Gemma Scope](https://huggingface.co/google/gemma-scope), son los dos con los que empezar. [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B)
es la misma receta que SmolLM2, en más grande. [Neuronpedia](https://www.neuronpedia.org)
te deja explorar neuronas y características de estos modelos en un navegador.
[ARENA, capítulo 1](https://learn.arena.education/) (interpretabilidad de transformers)
trabaja a fondo los hooks, las sondas, el patching y los circuitos. Para el campo en su
conjunto, lee la página de investigación del curso
[Interpretability](../../research/interp.html), y Sharkey et al.,
[Open Problems in Mechanistic Interpretability](https://arxiv.org/abs/2501.16496)
(2025), un mapa de lo que sigue abierto. Una advertencia antes del módulo 12: con sondas
dispersas (sparse probing), los autoencoders dispersos no superaron de forma fiable a
líneas base simples como una sonda sobre las activaciones en bruto (Kantamneni et al.,
[Are Sparse Autoencoders Useful?](https://arxiv.org/abs/2502.16681), 2025),
lo que respalda la postura de este módulo: "una demostración, no una medición".

## Punto de control: ahora deberías poder…

- registrar, usar y quitar un forward hook y un pre-hook, para leer y para editar;
- decir por qué una neurona que sigue un patrón puede ser, aun así, una que el modelo apenas necesita;
- ajustar una sonda por capa y nombrar la capa en la que la exactitud llega a su meseta;
- explicar qué descarta el control con pesos aleatorios;
- leer un mapa de calor de patching: dónde está la información y cuándo se mueve;
- leer una neurona SwiGLU en sus dos polos, y decir por qué tres neuronas no prueban nada;
- decir por qué "quién alimenta a esta neurona" es una suma exacta, mientras que "quién la lee" es una estimación.

## Siguiente

[Módulo 12](../12-features-and-dictionaries/README.md). La sección 4 encontró neuronas
cuyos polos se leen como una sola tarea y otras que se leen como dos o como una mezcla, y
tres neuronas no prueban nada; el módulo 12 pregunta si una neurona es siquiera la unidad
correcta que leer.

## Enlaces

- [Documentación de nnsight](https://nnsight.net)
- [`register_forward_hook` de PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_forward_hook)
- Meng et al., [Locating and Editing Factual Associations in GPT](https://arxiv.org/abs/2202.05262) (2022), el origen del rastreo causal (causal tracing)
- Belinkov, [Probing Classifiers: Promises, Shortcomings, and Advances](https://arxiv.org/abs/2102.12452) (2021)
- Cammarata, [Neural networks are already clean](https://already-clean.goodfire.com/) (Goodfire, 2026)
- [Model card de SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que
torch. Ese archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5`: la GPU de Apple puede
tomar como mucho la mitad del conjunto de trabajo que recomienda Metal, un tope de 5.92 GB en este
Mac de 16 GB. Una ejecución que lo supera se detiene con un error en vez de llevar el Mac
a usar swap. Torch también necesita que la marca baja esté por debajo de la alta, así que
fija `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`. Cada script registra su pico de memoria (el RSS
del proceso con `getrusage`, y `torch.mps.driver_allocated_memory()`) y su tiempo en su
archivo de resultados; la tabla está en [Ejecútalo](#ejecútalo).

### nnsight 0.8: comprobaciones y trampas

**Herramientas.** Las secciones sobre SmolLM2 usan [nnsight](https://nnsight.net) 0.8.
Funcionó con estas versiones (torch 2.14.1, transformers 5.20.1). Dos comprobaciones antes
de fiarse de él, ambas en `results/patching.json`:

- la pasada hacia delante trazada por nnsight frente a la pasada simple de Hugging Face:
  diferencia absoluta máxima en los logits, 0.0;
- una pasada hacia delante en MPS frente a los mismos pesos en la CPU: diferencia absoluta
  máxima en los logits, 1.5 × 10⁻⁴ (los logits van de −22.9 a 22.0), y el mismo token top-1
  en todas las posiciones.

Cuatro cosas de nnsight 0.8 que aquí costaron tiempo:

- `LanguageModel("repo id", device_map="mps")` necesita `accelerate`. Cargamos el modelo
  con `transformers` y lo envolvemos: `TransformersModel(model, tokenizer=tok)`.
- Lee los puntos en el orden en que el modelo los ejecuta. Pedir la entrada del MLP de la
  capa 5 después de la salida de la capa 5 lanza `OutOfOrderError`.
- Solo sobreviven al bloque `with` los nombres asignados en su nivel superior y marcados con
  `.save()`. Construye un solo tensor (`torch.stack(...)`) y guarda ese.
- `tracer.stop()` se salta el resto de la pasada hacia delante lanzando una excepción. Su
  traceback mantiene vivos todos los marcos de esa pasada. En nuestra primera ejecución de
  `poles.py`, la memoria de MPS creció cerca de 1 GB por lote y llegó al tope; un
  `gc.collect()` después de cada lote lo arregló.
