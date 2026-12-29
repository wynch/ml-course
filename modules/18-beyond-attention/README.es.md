<!-- i18n: source=README.md sha256=c44e7b032f79 -->
# Módulo 18: Más allá de la atención

El módulo 17 cambiaba la señal de la que aprende un modelo. Este módulo cambia lo
otro por lo que pregunta la ruta 6: la memoria que un modelo lleva consigo.

El módulo 04 construyó un GPT, y el módulo 07 le dio una caché KV. Para escribir cada
token nuevo, ese GPT lee una clave y un valor por cada token anterior, así que su
memoria crece con el contexto. Este módulo construye modelos que, en su lugar, llevan
un **estado** de tamaño fijo de un token al siguiente, y los compara con el GPT
diminuto con los mismos datos. Tiene cinco secciones, cada una con una figura y sus
números al lado:

1. **Una GRU**, una red recurrente con compuertas, del tamaño del GPT diminuto.
2. **Una recurrencia lineal diagonal, y luego una selectiva**, en PyTorch puro. Las dos son modelos de espacio de estados (state-space models, SSM) al estilo de Mamba: una capa que lleva un estado de tamaño fijo y lo actualiza con una regla lineal en cada token.
3. **GPT, GRU y SSM con el mismo presupuesto**: la pérdida de validación tras el mismo tiempo de entrenamiento, y luego la memoria y la velocidad por token generado hasta 4 096 tokens.
4. **Al estilo de la biblioteca**: Mamba-130M frente a GPT-2 small con transformers, y un párrafo sobre RWKV, Hyena y los híbridos.
5. **Ventanas deslizantes**: atención que conserva solo los últimos w tokens, capas locales y globales, hasta dónde sigue llegando una pila y qué ahorra la ventana.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió.

Este es el segundo módulo de la ruta 6, **Señal y memoria**. Después, el
[módulo 27](../27-memory-as-a-matrix/README.md) pregunta cuánto puede recordar un
estado de tamaño fijo, y por qué el campo pasó del decaimiento a la regla delta.

**🕹 Interactivo:** [Más allá de la atención](../../explorables/18-beyond-attention.html):
haz avanzar token a token una caché KV y dos estados recurrentes, y maneja una recurrencia
de dos estados con sus decaimientos y su compuerta.

**✅ Cuestionario:** [10 preguntas](../../quizzes/18.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- escribir a mano un paso de GRU y decir qué hace su compuerta de actualización;
- escribir una recurrencia lineal diagonal y mostrar que es una convolución;
- decir qué hace selectiva a una recurrencia, y por qué eso descarta la convolución;
- entrenar una recurrencia en paralelo y ejecutarla token a token, y comprobar que las dos formas dan la misma salida;
- contar lo que un GPT y un modelo recurrente guardan entre tokens, y medirlo;
- ejecutar Mamba con transformers sin sus kernels de CUDA, y decir cuáles de sus números siguen significando algo;
- construir una máscara de ventana deslizante, calcular hasta dónde llega una pila de ventanas y contar la caché KV que guarda una mezcla local/global.

## 1 · Una GRU del tamaño del GPT diminuto

**Una sola receta.** Todos los modelos de las secciones 1 a 3 se entrenan igual
(`src/train.py`): AdamW con una tasa de aprendizaje máxima de 10⁻³, 100 pasos de
warmup, decaimiento coseno hasta el 10%, weight decay (decaimiento de pesos) de 0.1,
lotes de 64 ventanas de 128 caracteres, sin dropout. La receta no se ajusta para cada
modelo. Cada pérdida de validación es la media sobre los mismos 100 lotes del
conjunto de validación del módulo 04.

Una red recurrente lee un carácter a la vez y guarda un vector h. La GRU (Cho et al.,
2014) añade dos compuertas; cada una es una sigmoide de la entrada y de h:

```
r = σ(W_ir x + W_hr h + b_r)          reset: how much of h the candidate may read
z = σ(W_iz x + W_hz h + b_z)          update: how much of h to keep
n = tanh(W_in x + r ⊙ (W_hn h + b_hn)) candidate
h ← (1 − z) ⊙ n + z ⊙ h
```

Cuando z está cerca de 1 en un canal, ese canal conserva su valor de un paso a otro.
El ejercicio (a) escribe esto a mano y lo compara con `nn.GRU`.

`src/gru.py` construye dos capas GRU de anchura 224, un embedding y una cabeza que
comparte sus pesos: 619 808 parámetros, frente a los 619 776 del GPT diminuto. Entre
tokens guarda 2 × 224 = 448 floats.

![Una GRU en tiny-shakespeare: pérdida a lo largo de 1 000 pasos, frente al GPT del módulo 04](figures/gru.png)

| | Parámetros | Entrenamiento | Pérdida de validación (nats) |
|---|---|---|---|
| GRU | 619,808 | 1,000 pasos, 59.9 s | 1.833 |
| GPT del módulo 04 guardado en el repositorio | 619,776 | 5,000 pasos, tasa máxima 3 × 10⁻⁴, dropout 0.1 | 1.722 |

El GPT se entrenó cinco veces más tiempo con otra receta, así que esto es una vara de
medir, no una comparación de igual a igual. La comparación de igual a igual es la
sección 3. Tras 1 000 pasos, la GRU escribe nombres de personajes, saltos de línea y
palabras que parecen inglés:

```
ROMEO:
Threar this wiselt it Hand expace,
And gelst than of to giventy here hath thin being some one myself for
```

## 2 · Una recurrencia lineal diagonal, y luego una selectiva

Los dos modelos de esta sección son cinco bloques con el mismo armazón, al estilo de
Mamba (Gu y Dao, 2023): una proyección a dos flujos de anchura E, una convolución causal
corta, **la recurrencia**, una compuerta y una proyección de vuelta. Solo cambia la
recurrencia.

**Diagonal y fija.** Cada uno de los E canales guarda N = 16 números, cada uno con su
propio decaimiento:

```
h_t = exp(Δ·A) ⊙ h_{t−1} + Δ·B·x_t      A < 0, so every decay is in (0, 1)
y_t = Σ_n C ⊙ h_t
```

Δ > 0 es un tamaño de paso aprendido: un Δ grande olvida rápido y escribe mucho de la
entrada; un Δ pequeño conserva. El término de entrada Δ·B·x es la elección simple de
Mamba; S4D usa uno algo distinto (retenedor de orden cero, zero-order hold).

Δ, A, B y C se aprenden, pero son los mismos en cada paso. Desenrolla el bucle y verás
que y es una suma ponderada fija de las entradas pasadas: y_t = Σ_k K[k]·x_{t−k} con
K[k] = Σ_n C·B·Δ·exp(k·Δ·A). Eso es una convolución, así que el entrenamiento la
calcula como tal, en paralelo sobre las 128 posiciones; la generación ejecuta el bucle,
token a token. Es la familia S4D (Gu et al., 2022). El ejercicio (c) deduce el núcleo y
comprueba las dos formas.

**Selectiva.** Ahora calcula Δ, B y C a partir de cada entrada. El decaimiento del paso
t depende de x_t, así que la capa puede decidir, token a token, si escribe la entrada
en su estado o conserva lo que tiene. Ya no hay un núcleo único que la describa, y la
convolución desaparece. Mamba-1 da a cada canal y a cada estado su propio decaimiento.
Su forma matricial necesita entonces una matriz (T × T) por canal y por estado, aquí
4 480, y la alternativa rápida, un scan paralelo, necesita un kernel a medida; en
PyTorch puro solo queda un bucle sobre t, demasiado lento para entrenar aquí. Usamos en
su lugar la forma de Mamba-2 (Dao y Gu, 2024): un decaimiento por cabeza y por paso,
con los E canales repartidos en 8 cabezas. Desenrollada, la salida es una matriz
(T × T) aplicada a las entradas, causal y con decaimiento:

```
y_t = Σ_{s ≤ t} (C_t · B_s) · exp(Σ_{r=s+1..t} log a_r) · Δ_s x_s
```

El entrenamiento calcula esa matriz; la generación ejecuta el bucle con un estado
(P × N) por cabeza, donde P = E / 8 = 35 canales por cabeza. El ejercicio (b) escribe
el bucle y lo compara con la matriz.

`src/ssm.py` entrena los dos modelos durante 1 000 pasos, como la GRU. En ambos, el
bucle token a token da los mismos logits que la forma paralela, con una diferencia de
hasta 7.3 × 10⁻⁶ (fija) y 7.9 × 10⁻⁶ (selectiva).

![Pérdida de validación de las dos recurrencias y de la GRU a lo largo de 1 000 pasos](figures/ssm.png)

| | Parámetros | Anchura d, canales E | Estado entre tokens | ms por paso | Pérdida de validación |
|---|---|---|---|---|---|
| Recurrencia lineal diagonal | 605,484 | 132, 264 | 25,080 floats | 97.5 | 1.541 |
| Recurrencia selectiva | 635,260 | 140, 280 | 26,600 floats | 121.5 | 1.524 |
| GRU (sección 1) | 619,808 | | 448 floats | 59.9 | 1.833 |

Las anchuras difieren para que cada modelo quede a menos de un 3% de los 619 776
parámetros del GPT. Las dos recurrencias terminan muy por debajo de la GRU tras los
mismos 1 000 pasos, y por debajo del GPT del módulo 04 tras sus 5 000. Eso es una sola
semilla y una ejecución corta; con caracteres, los modelos recurrentes y de espacio de
estados suelen aprender más rápido por paso al principio, y esta ejecución no puede
decir si la ventaja dura. La selectividad gana aquí 0.017 nats. Es una ejecución de
cada uno; no entrenamos otras semillas, así que no podemos decir cuánto de esa
diferencia es ruido. Además, puede que el texto por caracteres necesite la selección
menos que las tareas hechas para necesitarla, como recordar un token muy anterior. La
sección 2 del explorable construye una de esas tareas con dos estados.

## 3 · GPT, GRU y SSM con el mismo presupuesto

**Entrenar durante el mismo tiempo.** `src/compare.py --budget 60` entrena cada modelo
desde cero durante 60 segundos de entrenamiento en este Mac, sin contar la evaluación.
La planificación coseno sigue el tiempo transcurrido, así que cada modelo recorre una
planificación completa. El GPT es la arquitectura del módulo 04, **reentrenada aquí**
con el mismo presupuesto y la misma receta; los pesos del módulo 04 guardados en el
repositorio se evalúan con los mismos lotes solo como referencia.

**Adivina primero.** El GPT, la GRU y el SSM selectivo se entrenan 60 segundos cada
uno. ¿Cuál termina con la pérdida de validación más baja?

![Pérdida de validación según los segundos de entrenamiento, 60 s cada uno](figures/compare.png)

| | Pasos en 60 s | ms por paso | Tokens de entrenamiento por s | Pérdida de validación |
|---|---|---|---|---|
| GPT | 1,965 | 30.5 | 268,201 | 1.629 |
| GRU | 1,147 | 52.3 | 156,525 | 1.808 |
| SSM selectivo | 505 | 119.0 | 68,848 | 1.575 |
| GPT del módulo 04 guardado en el repositorio | 5,000 | | | 1.722 |

El GPT da cuatro veces más pasos que el SSM, y aun así el SSM termina más abajo: en
esta ejecución aprende más por paso con estos datos. Una pérdida menor que la de un GPT
también puede significar que un modelo ve los caracteres que debe predecir, así que lo
comprobamos: en modo de entrenamiento, cambiar los caracteres a partir de la posición t
deja igual cada logit anterior a t, en los cuatro modelos, y los objetivos son las
entradas desplazadas una posición (`tests/test_solutions.py`). Las muestras del SSM se
leen como sugiere su pérdida. El GPT reentrenado también termina por debajo del propio
GPT del módulo 04, en dos quintas partes de los pasos; puede que lo explique la tasa de
aprendizaje más alta o la falta de dropout, pero no probamos ninguna de las dos cosas.

**Qué mide igualar el tiempo transcurrido.** Qué modelo aprende más en esta máquina en
este tiempo. Premia lo que corre rápido aquí, y eso depende de los kernels que PyTorch
tiene para la GPU de Apple, no solo de la idea. A nuestro SSM se le va el tiempo en una
matriz (T × T) por cabeza y en pequeños pasos elemento a elemento; la atención del GPT
corre como unos pocos productos de matrices grandes. Un presupuesto, una semilla, una
receta: **es una demostración, no una medición.** Una medición barrería el presupuesto
y la tasa de aprendizaje para cada modelo y repetiría cada ejecución con varias
semillas.

**Qué guarda cada modelo entre tokens.** `src/decode.py` hace avanzar cada modelo por
4 096 tokens, con lote 1, y cuenta los floats que guarda después de cada uno, a partir
de los propios tensores. Los modelos están sin entrenar (los pesos no cambian ni la
memoria ni el tiempo), y el GPT recibe 4 096 posiciones aprendidas en vez de 128 para
poder llegar tan lejos.

![Memoria entre tokens, y tiempo por token en la CPU y en MPS](figures/decode.png)

| Guardado después de… | 256 tokens | 1,024 tokens | 4,096 tokens |
|---|---|---|---|
| GPT, caché KV: 2 × 3 capas × 128 floats por token | 786,432 B | 3,145,728 B | 12,582,912 B |
| Estado de la GRU | 1,792 B | 1,792 B | 1,792 B |
| Estado del SSM selectivo | 106,400 B | 106,400 B | 106,400 B |

El GPT añade 768 floats (3 072 B) por token y supera el estado fijo del SSM a los 35
tokens. En MPS, la memoria asignada creció en 786 944, 3 146 240 y 12 583 424 bytes
para el GPT, unos cientos de bytes por encima del recuento, y en 113 152 bytes para el
SSM, lo mismo en los tres puntos: el asignador de memoria redondea cada tensor hacia
arriba.

| Tokens nuevos por segundo | 256 tokens | 1,024 tokens | 4,096 tokens |
|---|---|---|---|
| GPT, CPU | 4,525 | 3,195 | 1,707 |
| GRU, CPU | 25,641 | 25,641 | 23,256 |
| SSM selectivo, CPU | 4,587 | 4,546 | 4,673 |
| GPT, MPS | 379 | 406 | 245 |
| GRU, MPS | 5,181 | 5,076 | 5,000 |
| SSM selectivo, MPS | 1,739 | 2,370 | 2,283 |

Cada cifra es la media sobre los 64 tokens anteriores a ese punto. En la CPU, el GPT se
frena a medida que crece su caché, porque cada token la lee entera; las dos
recurrencias se mantienen planas. Con lote 1 y modelos tan pequeños, la GPU de Apple
se queda esperando por el costo de lanzar cada operación, así que todos los modelos son
más lentos en MPS que en la CPU, y los tiempos de MPS dan saltos (figura, derecha). Lee la tendencia
en la CPU. Otros trabajos compartían el Mac durante estas ejecuciones, así que toda
velocidad es aquí aproximada; los recuentos de bytes son exactos.

## 4 · Al estilo de la biblioteca: Mamba-130M frente a GPT-2 small

[`state-spaces/mamba-130m-hf`](https://huggingface.co/state-spaces/mamba-130m-hf)
(129 135 360 parámetros, 24 capas) y GPT-2 small (124 439 808 parámetros, 12 capas) se
cargan con las mismas dos líneas:

```python
model = AutoModelForCausalLM.from_pretrained("state-spaces/mamba-130m-hf", dtype=torch.float32)
out = model.generate(ids, max_new_tokens=48, do_sample=False)
```

La vía rápida de Mamba necesita dos paquetes de CUDA, `mamba-ssm` y `causal-conv1d`.
Sin ellos, transformers lo avisa y recurre a PyTorch puro: el scan selectivo se vuelve
un bucle de Python sobre los tokens. Esa es la vía de aquí. **La vía de Mamba corrió en
MPS** (GPU del Apple M5), a 135.1 tokens nuevos por segundo tras un contexto de 960
tokens. **Estas velocidades miden el bucle de reserva en este Mac, no Mamba tal como
corre en una GPU con CUDA y sus kernels.** Otros trabajos compartían el Mac, así que son
aproximadas incluso para esta vía. Los números de memoria no dependen de los kernels, y
son válidos.

![Tamaño de la caché y tokens nuevos por segundo tras 256 y 960 tokens de contexto](figures/hf_compare.png)

| | Tras 256 tokens | Tras 960 tokens |
|---|---|---|
| Caché de GPT-2 | 18,874,368 B | 70,778,880 B |
| Caché de Mamba | 2,949,120 B | 2,949,120 B |
| GPT-2, tokens nuevos por s (MPS) | 123.3 | 114.7 |
| Mamba, tokens nuevos por s (MPS, bucle de reserva) | 136.7 | 135.1 |
| GPT-2, tiempo de lectura del contexto | 0.03 s | 0.09 s |
| Mamba, tiempo de lectura del contexto (bucle de reserva) | 0.20 s | 0.71 s |

GPT-2 guarda 2 × 12 capas × 768 floats = 73 728 B por token. Mamba guarda 24 capas ×
1 536 canales × (16 estados + 4 entradas de la convolución) floats, 2.9 MB, sea cual sea
el contexto (transformers guarda la ventana entera de la convolución, de 4; nuestros
bloques guardan solo las 3 entradas anteriores). El contexto es de 960, no de 1 024,
porque GPT-2 solo tiene 1 024 posiciones y el script genera 33 tokens más. La caché de
GPT-2 iguala el estado de Mamba a los 40 tokens y lo supera a los 41. La lectura del
contexto muestra lo que cuesta el bucle de reserva: GPT-2 lee 960 tokens en una sola
pasada en paralelo; el bucle los lee uno por uno.

Las dos respuestas a "The old castle on the hill was", con decodificación voraz (greedy)
(48 tokens, recortadas):

| Modelo | Respuesta |
|---|---|
| GPT-2 | a great place to live. It was a place where the people lived, where the people worked, where the people were educated, where the people were educated. … |
| Mamba-130M | a great place to visit. It was a very old building, with a great hall and a great staircase. The old castle was built in the thirteenth century, and was destroyed by the Romans in the reign of Augustus. … |

Los dos escriben con fluidez a este tamaño; GPT-2 se repite, y Mamba da una fecha falsa
con toda seguridad. Dos respuestas no demuestran nada sobre qué modelo es mejor.

**RWKV, Hyena y los híbridos.** Otros diseños llegan al mismo equilibrio por otros
caminos. [RWKV](https://arxiv.org/abs/2305.13048) (Peng et al., 2023; este es RWKV-4)
reescribe la atención como una suma acumulada ponderada con un decaimiento aprendido por
canal, así que se entrena en paralelo como un transformer y genera como una red
recurrente (RNN) con un estado fijo. [Hyena](https://arxiv.org/abs/2302.10866) (Poli et
al., 2023) sustituye la atención por convoluciones largas, cuyos filtros genera una red
pequeña, intercaladas con compuertas; las calcula con FFT. Los híbridos mezclan los dos
tipos de capa: [Griffin](https://arxiv.org/abs/2402.19427) (De et al., 2024) alterna una
recurrencia lineal con compuertas y atención sobre una ventana local, y
[Jamba](https://arxiv.org/abs/2403.19887) (Lieber et al., 2024) pone una capa de
atención cada pocas capas Mamba. La razón es la última línea de "En qué fijarse" en el
explorable: un estado fijo es un resumen, y unas pocas capas de atención devuelven la
búsqueda exacta que hace falta para copiar o recordar. Jelassi et al. lo demuestran para
la copia ([Repeat After
Me](https://arxiv.org/abs/2402.01032), 2024): un transformer de dos capas puede copiar
cadenas de longitud exponencial; un modelo con un estado fijo, no. El artículo de
Mamba-2 formaliza el vínculo: una recurrencia selectiva con un decaimiento por cabeza es
una forma de atención enmascarada, la matriz de la sección 2.

**El seguimiento de estado** (state tracking) es la otra cara: seguir una cuenta, o una
serie de intercambios, a lo largo del texto; la paridad es el caso más simple. Una
recurrencia parece hecha para eso, pero Merrill et al. ([The Illusion of
State](https://arxiv.org/abs/2404.08819), 2024) muestran que los SSM como Mamba, igual
que los transformers, no pueden componer permutaciones, y Grazzi et al. ([Negative
Eigenvalues](https://arxiv.org/abs/2411.12537), 2024) que una recurrencia lineal cuyos
decaimientos están todos en (0, 1), como los nuestros, no puede resolver la paridad;
permitir valores negativos lo arregla.

**Desde 2024: la regla delta.** El estado de Mamba-2 hace decaer a la vez todo lo que
guarda. Gated DeltaNet (Yang, Kautz y Hatamizadeh,
[arXiv 2412.06464](https://arxiv.org/abs/2412.06464), 2024) trata el estado como una
memoria que va de claves a valores y añade una edición dirigida: antes de escribir el
valor v bajo la clave k, resta lo que el estado ya devuelve para k. RWKV-7 "Goose"
(Peng et al., [arXiv 2503.14456](https://arxiv.org/abs/2503.14456), 2025) generaliza la
misma regla con compuertas por canal y tasas de escritura aprendidas; sus autores
muestran que puede seguir el estado y reconocer todos los lenguajes regulares, algo de lo
que no se cree capaz a un transformer de profundidad fija. Mamba-3 (Lahoti et al.,
[arXiv 2603.15569](https://arxiv.org/abs/2603.15569), 2026) se queda con los
decaimientos pero hace que el estado tome valores complejos, para el seguimiento de
estado, y reporta la perplejidad de Mamba-2 con la mitad de su estado.

**Híbridos en producción.** En 2025 el híbrido se volvió un diseño de producción.
Nemotron-H ([arXiv 2504.03624](https://arxiv.org/abs/2504.03624)) sustituye la mayoría
de las capas de atención por capas Mamba y reporta una inferencia hasta 3× más rápida
que la de transformers de tamaño similar. Falcon-H1
([arXiv 2507.22448](https://arxiv.org/abs/2507.22448)) ejecuta atención y un SSM lado a
lado en cada capa. Kimi Linear ([arXiv 2510.26692](https://arxiv.org/abs/2510.26692))
mezcla Kimi Delta Attention, una regla delta con compuerta, con atención, y reporta
hasta un 75% menos de caché KV y hasta 6× la velocidad de decodificación con un contexto
de 1 millón de tokens. LFM2 ([arXiv 2511.23404](https://arxiv.org/abs/2511.23404))
combina convoluciones cortas con compuerta y unas pocas capas de atención para
teléfonos y portátiles, y reporta un prellenado y una decodificación en CPU hasta 2× más
rápidos que los de modelos de tamaño similar.

## 5 · Ventanas deslizantes: atención con una caché con tope

Este módulo pregunta qué hacer con una memoria que crece con el contexto. Guardarla
entera es la respuesta del GPT; un estado de tamaño fijo, en las secciones 1 a 4, es la
segunda; una caché con tope es la tercera.

Las secciones 1 a 4 sustituían la atención. Esta sección la conserva y limita hasta
dónde mira hacia atrás. La atención causal completa puntúa cada token frente a todos los
anteriores: una secuencia de T tokens cuesta unas T²/2 puntuaciones por capa y por
cabeza, y la caché KV crece en una clave y un valor por token en cada capa. Una
**ventana deslizante** (sliding window) de w deja que cada token lea solo su propia
posición y los w − 1 tokens anteriores. Las puntuaciones cuestan entonces cerca de T·w, y la
caché deja de crecer al llegar a w tokens por capa: Mistral 7B la guarda en un búfer
circular (rolling buffer), en la casilla i mod w.

**Hasta dónde sigue llegando una pila.** Una capa con ventana ve w − 1 tokens hacia
atrás. La capa siguiente lee salidas que ya veían, cada una, w − 1 hacia atrás, así que
una pila de L capas con ventana alcanza L·(w − 1). La ficha de Mistral 7B da 32 capas
con una ventana de 4 096, un alcance de unos 131K tokens. El alcance es una cota
superior: un token lejano tiene que pasar, capa a capa, por los tokens intermedios, y en
cada salto comparte el vector del token intermedio con todo lo demás que este lleva.

**Capas locales y globales.** La mayoría de los modelos recientes mezclan capas con
ventana ("locales") con unas pocas completas ("globales"). Las capas completas conservan
la búsqueda exacta a cualquier distancia; las locales mantienen bajo el costo. Según las
fichas del explorador de arquitecturas:

| Modelo | Locales : globales | Ventana | Fuente |
|---|---|---|---|
| [Mistral 7B](../../explorables/05b-architecture-explorer.html#m=mistral-7b) | las 32, locales | 4,096 | [artículo](https://arxiv.org/abs/2310.06825), Tabla 1 |
| [Gemma 2 9B](../../explorables/05b-architecture-explorer.html#m=gemma-2-9b) | 1 : 1 (21 + 21) | 4,096 | config |
| [Gemma 3 27B](../../explorables/05b-architecture-explorer.html#m=gemma-3-27b) | 5 : 1 (52 + 10) | 1,024 | [artículo](https://arxiv.org/abs/2503.19786), §1–2 |
| [gpt-oss-120b](../../explorables/05b-architecture-explorer.html#m=gpt-oss-120b) | 1 : 1 (18 + 18) | 128 | [model card](https://arxiv.org/abs/2508.10925), §2.2 |
| [Inkling 2 Small](../../explorables/05b-architecture-explorer.html#m=inkling-2-small) | 5 : 1 (40 + 8) | 1,024 | [config](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/main/config.json) |
| [Llama 4 Maverick](../../explorables/05b-architecture-explorer.html#m=llama-4-maverick) | 3 : 1 (36 + 12) | fragmentos de 8,192 | [config](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/blob/main/config.json) |

Las capas locales de Llama 4 van **por fragmentos** (chunked), no con ventana deslizante:
la secuencia se corta en bloques fijos de 8 192 y cada token lee solo su propio bloque,
así que el primer token de un bloque no ve nada anterior, y el último ve 8 191 tokens.
Sus 12 capas globales, además, prescinden de las posiciones rotatorias (NoPE).

El informe de Gemma 3 (sección 5.2) da la razón de su mezcla. En sus ablaciones, pasar
del 1 : 1 de Gemma 2 a 5 : 1 tuvo "minimal impact on perplexity" (un impacto mínimo en
la perplejidad). En su comparación de memoria, un modelo con solo capas globales gasta
un 60% de memoria extra en su caché KV; con la mezcla que etiqueta como "1:3" y ventanas
de 1 024, eso baja a menos del 15%. El ejercicio (d) cuenta la caché a partir de las
fichas: con 131 072 tokens, Gemma 3 guarda el 16.8% de lo que guardaría una pila con
todas las capas globales, e Inkling 2 Small, el 17.3%.

**El experimento.** `src/window.py` construye el GPT del módulo 04 con
`models.make_gpt`, como hace la sección 3, y sobrescribe la máscara causal de cada
bloque con su ventana. Nada más cambia: todos los brazos tienen 619 776 parámetros, y
todos conservan las posiciones absolutas aprendidas del módulo 04, un vector para cada
uno de los 128 lugares. La ventana oculta claves; no cambia cómo un token sabe dónde
está. Seis brazos, cada uno entrenado con la receta de este módulo durante 1 000 pasos
(la duración de las secciones 1 y 2), con dos semillas:

| Brazo | Ventanas, capas 1–3 | Alcance de la pila |
|---|---|---|
| full | todo, todo, todo | el contexto entero |
| w64 | 64, 64, 64 | 189 |
| w32 | 32, 32, 32 | 93 |
| w16 | 16, 16, 16 | 45 |
| w8 | 8, 8, 8 | 21 |
| mix8 | 8, 8, todo | el contexto entero |

Tres mediciones. La pérdida de validación con los mismos 100 lotes que en las secciones
1 a 3. La pérdida en cada una de las 128 posiciones de una ventana de texto: un carácter en la
posición t tiene t caracteres anteriores que puede usar, así que la curva muestra cuánto
contexto usa cada brazo. Y una **tarea de copia**, entrenada desde cero para cada
brazo: 48 letras al azar, una barra y luego las mismas 48 letras. Cada letra de la
segunda mitad es la que está 48 posiciones atrás, así que un modelo tiene que alcanzar
48 tokens; solo se puntúa la segunda mitad, y el nivel del azar es ln 26 = 3.26 nats.

`src/window_cost.py` mide después lo que ahorra la ventana, en copias sin entrenar con
4 096 posiciones: la caché KV y el tiempo por token al generar 4 096 tokens en la CPU, con
una ventana de 64 guardada como búfer circular, en las tres capas (w64) o en las dos primeras (mix64); y un paso de entrenamiento con
secuencias de 512 a 4 096 tokens en la GPU de Apple, con la ventana calculada de dos
formas. Como máscara sobre la matriz de puntuaciones T × T completa, que es como entrena
`window.py`, cuesta lo mismo que la atención completa. La forma **en bandas** (banded)
corta la secuencia en bloques de w y deja que cada bloque lea solo a sí mismo y al
anterior: 2w claves por consulta en vez de T. Da la misma salida que la máscara (una
prueba lo comprueba).

**Adivina primero.** Antes de leer la predicción de abajo: tras 1 000 pasos, ¿cuál
termina con la pérdida de validación más baja, la atención completa o una ventana de 8?

**Predicción**, escrita antes de la ejecución:

1. Pérdida de validación: full, w64 y w32 a menos de 0.02 entre sí; w16, 0.02–0.05 peor; w8, 0.05–0.15 peor; mix8 a menos de 0.02 de full.
2. Pérdida por posición: full sigue bajando hasta la posición 127; los brazos con ventana se aplanan más allá de su alcance.
3. Copia a 48 posiciones: full, w64 y mix8 por debajo de 0.1 nats. w8 y w16, cuyas pilas alcanzan 21 y 45, en el nivel del azar. w32, que alcanza 93 solo si pasa cada letra por un token intermedio, falla: por encima de 2 nats tras 1 000 pasos.
4. Costo: la caché con ventana se detiene en 2 × 3 × 128 × 64 floats; la de mix64 crece a un tercio del ritmo de la de full. El tiempo por token generado se mantiene plano con la ventana y sube con la atención completa. Con 4 096 tokens, la ventana como máscara le cuesta a un paso de entrenamiento lo mismo que la atención completa, y la forma en bandas es al menos 5 veces más rápida y más pequeña.

![Pérdida de validación de seis brazos, pérdida por posición y la tarea de copia](figures/window.png)

| Brazo | Semilla 0 | Semilla 1 | Media | Pérdida de copia | Copia correcta |
|---|---|---|---|---|---|
| full | 1.847 | 1.861 | 1.854 | 0.001 | 100% |
| w64 | 1.821 | 1.847 | 1.834 | 0.000 | 100% |
| w32 | 1.817 | 1.841 | 1.829 | 0.047 | 99.2% |
| w16 | 1.789 | 1.755 | 1.772 | 3.258 | 3.8% |
| w8 | 1.672 | 1.677 | 1.675 | 3.258 | 3.8% |
| mix8 | 1.674 | 1.670 | 1.672 | 0.001 | 100% |

Pérdida de validación en nats en tiny-shakespeare tras 1 000 pasos; pérdida de copia en
nats sobre la segunda mitad, y la proporción de sus letras que el modelo acierta. Todos
los brazos tardaron 30–32 ms por paso: la máscara cuesta lo mismo sea cual sea w. Dos
semillas más de full, w8 y mix8, añadidas en la revisión (`window.py --checks`,
`results/window_checks.json`), dieron 1.857 y 1.835 para full, 1.676 y 1.672 para w8, y
1.691 y 1.677 para mix8: en cuatro semillas, w8 queda de 0.16 a 0.18 por debajo de full.

Cuanto más pequeña es la ventana, más baja es la pérdida tras 1 000 pasos: w8 termina
0.18 nats por debajo de full. La pérdida por posición de todos los brazos se aplana
hacia la posición 30, también la de la atención completa, así que en esta ejecución
ningún brazo usa contexto mucho más allá de 30 caracteres. En la tarea de copia, w8 y w16
nunca salen del nivel del azar (3.8% es 1 de 26), y su alcance dice que no pueden; w32
la aprende gracias al salto extra, más despacio que los demás (figura, derecha).

**Una ventaja inicial, no una ventaja duradera.** Como el resultado contradecía la
predicción, añadimos una comprobación después de la ejecución principal
(`window.py --long`): full frente a w8 durante 4 000 pasos, semilla 0, con la misma
receta estirada hasta la ejecución más larga. La revisión la repitió con las semillas 0,
1 y 2 y registró también la pérdida de entrenamiento (`window.py --checks`):

![Full frente a w8 a lo largo de 4 000 pasos, tres semillas: pérdida de validación y de entrenamiento, y la diferencia entre ambos brazos](figures/window_long.png)

| 4,000 pasos | Validación, semillas 0 / 1 / 2 | Entrenamiento, al final | Posiciones 32–63 | 96–127 |
|---|---|---|---|---|
| full | 1.544 / 1.539 / 1.531 | 1.27–1.30 | 1.50–1.52 | 1.52 |
| w8 | 1.567 / 1.571 / 1.561 | 1.17 | 1.54–1.55 | 1.55–1.56 |

Con todas las semillas, w8 va por delante en validación por 0.22–0.24 nats en el paso
400 y por 0.11–0.12 en el paso 1 000; las curvas se cruzan entre los pasos 2 800 y 3 400,
y en el 4 000 la atención completa está 0.023–0.032 por debajo. (La primera ejecución con
`--long` dio 1.538 y 1.567 con la semilla 0; las repeticiones en la GPU de Apple
difieren en hasta 0.006).

La pérdida de entrenamiento cuenta una historia distinta de la de validación. La de w8
se mantiene más baja hasta el final, por unos 0.1 nats; su pérdida de validación toca fondo
entre los pasos 2 400 y 3 200 y luego sube, mientras que la de la atención completa sigue
bajando. Tiny-shakespeare tiene cerca de 1 millón de caracteres de texto de
entrenamiento, y 4 000 pasos de 64 × 128 lo leen más de 30 veces. Así que la atención
completa termina por delante porque w8 sobreajusta antes, no porque la atención completa
haya aprendido a usar más contexto: su pérdida por posición sigue plana más allá de la
posición 30, más o menos.

Nuestra lectura, que aquí no probamos: con posiciones absolutas aprendidas, la atención
completa empieza sin ninguna noción de "cerca", y tiene que aprender de los datos que
los últimos caracteres llevan la mayor parte de la señal. Una ventana trae eso
incorporado. Las posiciones que codifican la distancia (rotatorias, ALiBi) le dan a la
atención completa parte de ese sesgo desde el principio, así que con ellas la ventaja
inicial puede ser menor.

![Caché KV y tiempo por token generado con una ventana de 64, y un paso de entrenamiento según la longitud de la secuencia](figures/window_cost.png)

| Generación, CPU | 256 tokens | 1,024 tokens | 4,096 tokens |
|---|---|---|---|
| full: floats guardados | 196,608 | 786,432 | 3,145,728 |
| w64: floats guardados | 49,152 | 49,152 | 49,152 |
| mix64: floats guardados | 98,304 | 294,912 | 1,081,344 |
| full: tokens por s | 4,717 | 3,077 | 1,761 |
| w64: tokens por s | 5,319 | 5,319 | 4,975 |
| mix64: tokens por s | 5,128 | 3,774 | 3,279 |

| Un paso de entrenamiento, MPS | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|
| full: ms | 7.5 | 12.6 | 41.8 | 162.2 |
| ventana de 64 como máscara: ms | 4.1 | 12.8 | 42.9 | 162.6 |
| ventana de 64, en bandas: ms | 3.4 | 5.3 | 9.5 | 18.2 |
| full: MB asignados por la pasada hacia delante | 26.6 | 80.0 | 267.0 | 962.3 |
| en bandas: MB asignados por la pasada hacia delante | 18.2 | 36.4 | 72.8 | 145.5 |

La memoria es lo que ganó el asignador de la GPU entre el principio y el final de la
pasada hacia delante: las activaciones que leerá la pasada hacia atrás. La ventana como
máscara asigna exactamente lo mismo que la atención completa. Los tiempos son la mediana
de cinco pasadas mientras otros programas compartían el Mac. Los 7.5 ms de la atención
completa con 512 no son el trabajo (la ventana como máscara, que hace el mismo trabajo,
tardó 4.1): la atención completa se mide primero, y en una repetición durante la
revisión pasó lo mismo, 9.4 frente a 4.0, así que probablemente es un costo de arranque
que la primera pasada cronometrada no absorbe. La repetición coincidió con todos los demás tiempos con
menos de un 3% de diferencia y con todos los recuentos de bytes exactamente; los
recuentos de bytes y de floats son exactos.

**Balance de las expectativas.**

1. **Fallida.** A los 1 000 pasos el orden es el inverso del predicho: cuanto más pequeña es la ventana, más baja es la pérdida, y mix8 iguala a w8, no a full; full, w8 y mix8 mantienen ese orden con cuatro semillas. A los 4 000 pasos la atención completa está 0.023–0.032 por debajo en validación con tres semillas, pero w8 sigue más abajo en pérdida de entrenamiento, así que esa ventaja tardía viene de que w8 sobreajusta antes el corpus pequeño.
2. **Fallida para la atención completa.** Su pérdida por posición se aplana hacia la posición 30, como la de los demás; no sigue bajando, ni a los 1 000 pasos ni a los 4 000.
3. **Cumplida salvo por w32.** full, w64 y mix8 copian a la perfección; w8 y w16 se quedan en el nivel del azar. w32 aprende a copiar con dos saltos, hasta el 99.2%. Su alcance lo respalda: una ventana de 32 ve 31 hacia atrás; dos ven 62. En la repetición de la revisión (99.4%), apagar la atención de la capa 1 o de la capa 2 lo hace caer al 4.7% y al 3.3%, el nivel del azar; apagar la capa 3 deja un 59%. (La atención completa también usa sus dos primeras capas para la copia, así que la ablación por sí sola no demuestra el salto; el alcance, sí).
4. **Cumplida.** La caché de w64 se detiene en 49 152 floats; la de mix64 termina en el 34% de la de full; la generación baja de 4 717 a 1 761 tokens por segundo con la atención completa y se mantiene cerca de 5 000 con la ventana. Con 4 096 tokens la máscara cuesta lo mismo que la atención completa, y la forma en bandas es 8.9 veces más rápida y asigna 6.6 veces menos memoria.

**Lo que esto dice y lo que no.** Con Shakespeare por caracteres, la mayor parte de lo
que aprende un modelo de 3 capas en unos miles de pasos está en las últimas decenas de
caracteres. Ahí, una ventana pequeña es una ventaja inicial; con un corpus tan pequeño,
una ejecución más larga termina con la atención completa por delante en texto reservado,
por 0.023–0.032 nats, mientras que la ventana sigue ajustándose mejor al texto de
entrenamiento. El texto real a escala real tiene dependencias de miles de tokens, y por
eso todos los modelos recientes de la tabla, salvo Mistral 7B, conservan algunas capas
globales, como hace mix8; la tarea de copia muestra lo que aporta esa única capa global.
Un modelo de caracteres de 3 capas no es Gemma 3. Nuestras ejecuciones coinciden en la
dirección con la elección de los laboratorios, capas locales mezcladas con unas pocas
globales, pero ni confirman ni refutan sus proporciones ni sus ventanas.

## Preparación

```bash
cd modules/18-beyond-attention/python
```

```bash
uv sync
```

| Qué hace falta | Tamaño | Dónde |
|---|---|---|
| El corpus y el GPT entrenado del módulo 04 | 1.1 MB de texto, 2.5 MB de pesos | en el repositorio: `../04-attention-transformer/corpus/` y `artifacts/` |
| GPT-2 small (`gpt2`) | 548 MB | caché de Hugging Face; el módulo 12 ya lo descargó |
| Mamba-130M (`state-spaces/mamba-130m-hf`, revisión `1e76775f`) | 517 MB de pesos, 2.1 MB de tokenizador | caché de Hugging Face, en la primera ejecución de `hf_compare.py` |

La model card de `mamba-130m-hf` no indica ninguna licencia. El checkpoint original,
[`state-spaces/mamba-130m`](https://huggingface.co/state-spaces/mamba-130m),
y el [código de Mamba](https://github.com/state-spaces/mamba) son Apache-2.0.

Cómo está hecha la protección de memoria y la comprobación de MPS frente a la CPU están
en las [notas de laboratorio](#notas-de-laboratorio).

Cada script registra su tiempo y su pico de memoria (el RSS del proceso según
`getrusage`, y `torch.mps.driver_allocated_memory()`) en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver MPS |
|---|---|---|---|
| `src/gru.py` | 1.13 | 0.51 GB | 1.16 GB |
| `src/ssm.py` | 4.08 | 0.52 GB | 1.14 GB |
| `src/compare.py` | 3.34 | 0.57 GB | 1.16 GB |
| `src/decode.py` | 0.31 | 0.63 GB | 1.09 GB |
| `src/hf_compare.py` | 0.13 | 1.13 GB | 1.10 GB |
| `src/window.py` | 8.95 | 0.45 GB | 1.06 GB |
| `src/window.py --long` | 4.34 | 0.49 GB | 1.06 GB |
| `src/window_cost.py` | 0.13 | 0.73 GB | 1.07 GB |
| `src/window.py --checks` (revisión) | 18.03 | 0.48 GB | 1.07 GB |

Medido en un Apple M5 con 16 GB, torch 2.14.1, transformers 5.20.1, mientras otros
trabajos compartían el Mac. Los tiempos llevan ese ruido; los recuentos de memoria, no.

## Ejecútalo

Cada script imprime sus números, escribe `results/<name>.json` y, con `--figures`,
vuelve a dibujar su figura. Ejecuta `gru.py` antes que `ssm.py`, cuya figura lee los
resultados de la GRU.

```bash
uv run python src/gru.py --figures
```

```bash
uv run python src/ssm.py --figures
```

```bash
uv run python src/compare.py --budget 60 --figures
```

```bash
uv run python src/decode.py --figures
```

```bash
uv run python src/hf_compare.py --figures
```

```bash
uv run python src/window.py --figures
```

```bash
uv run python src/window.py --long --figures
```

```bash
uv run python src/window_cost.py --figures
```

```bash
uv run python src/window.py --checks
```

`window.py` tarda unos 9 minutos, `--long` unos 4 más y `--checks` (las semillas de la
revisión, los pares de 4 000 pasos y la ablación de la copia) unos 18, en la GPU de
Apple; toma antes el bloqueo compartido de la GPU si otros trabajos usan el Mac.

Prueba `--budget 30` o `--budget 120` con `compare.py`: el orden de los tres puede
cambiar con el presupuesto. Cada modelo se entrena durante todo el presupuesto, así que el
script tarda algo más de tres presupuestos.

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
Los cuatro corren en la CPU en uno o dos segundos.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_gru_cell.py`**: un paso de GRU a mano, a partir de los pesos
  empaquetados de `nn.GRU`; la prueba lo compara con `nn.GRU` y con la GRU de la
  sección 1.
- **(b) `exercise_b_scan.py`**: la recurrencia selectiva como un bucle sobre t; la
  prueba la compara con la forma matricial de `src/models.py`.
- **(c) `exercise_c_lti_kernel.py`**: el núcleo de una recurrencia diagonal fija y su
  convolución causal; la prueba compara ambos con la recurrencia. Después, da a los
  decaimientos un valor nuevo en cada paso: el núcleo fijo falla, e incluso el mejor
  núcleo que comparten las dos secuencias, ajustado por mínimos cuadrados, falla por
  mucho más que el error de redondeo del caso fijo. (Una sola secuencia siempre tiene un
  núcleo que se le ajusta exactamente; lo que falla es compartir un núcleo entre
  entradas).
- **(d) `exercise_d_window.py`**: la máscara de ventana deslizante, el alcance de una pila de ventanas y la proporción de la caché KV que guardan Gemma 3 27B e Inkling 2 Small con 131 072 tokens, contada a partir de sus fichas. La prueba los compara con `src/window.py` y con las fichas.

## Pruebas

```bash
uv run pytest
```

Treinta y cinco pruebas, menos de 10 segundos, sin descargas. Comprueban nuestras soluciones
frente al código del módulo, que el bucle token a token de cada modelo coincide con su
forma paralela, que la forma paralela de ningún modelo ve un token posterior, los
recuentos de parámetros y los tamaños de los estados, los resultados guardados en el
repositorio frente al presupuesto del portátil, y el explorable frente a los resultados;
para la sección 5, que ningún brazo ve un token posterior, que una ventana de w
alcanza w − 1 tokens hacia atrás y no más, que una pila oculta exactamente los tokens
que quedan fuera de su alcance, que la forma en bandas y la caché circular coinciden con
la máscara, y los resultados de las ventanas guardados en el repositorio.

## Punto de control: ahora deberías poder…

- escribir un paso de GRU y decir qué hace un z cercano a 1;
- mostrar que una recurrencia lineal fija es una convolución, y decir por qué una selectiva no lo es;
- entrenar una recurrencia en paralelo y generar con ella como un bucle;
- contar la caché KV de un GPT y el estado de un modelo recurrente, para cualquier contexto;
- decir qué mide igualar el tiempo transcurrido, y a qué favorece;
- ejecutar Mamba sin sus kernels, y decir qué números siguen siendo válidos;
- decir qué ahorra una ventana, hasta dónde sigue llegando una pila de ventanas y por qué los modelos conservan unas pocas capas globales.

## Siguiente

[Módulo 27](../27-memory-as-a-matrix/README.md). Los modelos recurrentes de aquí llevan
un estado de tamaño fijo; el módulo 27 pregunta cuánto puede recordar un estado así, y
por qué el campo pasó del decaimiento a la regla delta.

## Enlaces

- Cho et al., [Learning Phrase Representations using RNN Encoder-Decoder](https://arxiv.org/abs/1406.1078) (2014), la GRU
- Gu et al., [On the Parameterization and Initialization of Diagonal State Space Models](https://arxiv.org/abs/2206.11893) (2022), S4D
- Gu y Dao, [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) (2023)
- Dao y Gu, [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (2024), Mamba-2
- Peng et al., [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048) (2023)
- Poli et al., [Hyena Hierarchy](https://arxiv.org/abs/2302.10866) (2023)
- De et al., [Griffin](https://arxiv.org/abs/2402.19427) (2024)
- Lieber et al., [Jamba](https://arxiv.org/abs/2403.19887) (2024)
- Jelassi et al., [Repeat After Me: Transformers are Better than State Space Models at Copying](https://arxiv.org/abs/2402.01032) (2024)
- Merrill et al., [The Illusion of State in State-Space Models](https://arxiv.org/abs/2404.08819) (2024)
- Grazzi et al., [Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues](https://arxiv.org/abs/2411.12537) (2024)
- Yang, Kautz y Hatamizadeh, [Gated Delta Networks](https://arxiv.org/abs/2412.06464) (2024)
- Peng et al., [RWKV-7 "Goose"](https://arxiv.org/abs/2503.14456) (2025)
- Lahoti et al., [Mamba-3](https://arxiv.org/abs/2603.15569) (2026)
- NVIDIA, [Nemotron-H](https://arxiv.org/abs/2504.03624) (2025) · Zuo et al., [Falcon-H1](https://arxiv.org/abs/2507.22448) (2025) · Kimi Team, [Kimi Linear](https://arxiv.org/abs/2510.26692) (2025) · Amini et al., [LFM2](https://arxiv.org/abs/2511.23404) (2025)
- Beltagy, Peters y Cohan, [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150) (2020)
- Jiang et al., [Mistral 7B](https://arxiv.org/abs/2310.06825) (2023), ventana deslizante y caché circular
- Gemma Team, [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) (2025), sección 5.2 sobre la proporción local:global
- [Explorador de arquitecturas de LLM](../../explorables/05b-architecture-explorer.html#m=gemma-3-27b): las capas locales y globales de cada modelo, dibujadas a partir de su config
- [`state-spaces/mamba-130m-hf`](https://huggingface.co/state-spaces/mamba-130m-hf) · [documentación de Mamba en transformers](https://huggingface.co/docs/transformers/model_doc/mamba)

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que
torch. Ese archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, así que la GPU de Apple puede tomar como mucho la
mitad del conjunto de trabajo que recomienda Metal, 5.92 GB en este Mac de 16 GB, y una
ejecución que crece más allá se detiene con un error en vez de empujar al Mac a usar
swap.

### MPS frente a la CPU

Una pasada hacia delante sobre "The old castle on the hill was
a place where", en MPS y luego en la CPU. GPT-2: diferencia absoluta máxima en los
logits de 3.4 × 10⁻⁴ (los logits van de −138.9 a −31.9). Mamba-130M: 3.7 × 10⁻⁴ (de
−82.4 a 56.3). Los dos dan el mismo token top-1 en cada posición. En
`results/hf_compare.json`, `mps_vs_cpu`.
