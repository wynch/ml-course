<!-- i18n: source=README.md sha256=dd0da9c1b01f -->
# Módulo 33: Texto por eliminación de ruido

El módulo 09 dibujaba imágenes quitando ruido paso a paso. El módulo 04 escribía
texto carácter a carácter, de izquierda a derecha. Este módulo hace una pregunta:

> **¿Puede un modelo escribir texto desenmascarando en vez de ir de izquierda a
> derecha, y cuándo es mejor?**

Toma el pequeño modelo de caracteres del módulo 04, le quita la máscara causal y lo
entrena como modelo de difusión enmascarada: esconde una parte al azar de los
caracteres tras un token [MASK] y aprende a adivinarlos. Un gemelo autorregresivo,
la misma red entrenada como en el módulo 04, es la vara de medir en todo el
módulo. Seis secciones, cada una con una figura y sus números al lado:

1. **Del ruido a una espiral**: flow matching frente a DDPM en la espiral 2D del módulo 09, el puente de las imágenes al texto.
2. **Un modelo de difusión enmascarada**: la pérdida, las verosimilitudes con datos reservados, cuatro formas de puntuar un mismo modelo y cómo rellenar un hueco.
3. **Escribir por pasos**: una línea de 128 caracteres en 1 a 128 pasos, revelando al azar o primero lo más seguro.
4. **Difusión por bloques con caché KV**: de izquierda a derecha entre bloques, eliminando ruido dentro de cada uno. Una caché KV guarda las claves y los valores de las posiciones terminadas para que los pasos siguientes no tengan que recalcularlos (módulo 07).
5. **La prueba de los datos repetidos**: los dos objetivos con 100 000 caracteres, vistos hasta 800 veces.
6. **Al estilo de la biblioteca**: el paquete `flow_matching` de Meta y el muestreador de LLaDA frente a nuestro código.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió. Lo que esperábamos, escrito antes de las
ejecuciones, está en [`results/expectations.json`](results/expectations.json); las
[notas de laboratorio](#notas-de-laboratorio) lo evalúan. Las lecciones de la
segunda parte trabajan así cuando pueden, y esta ya lo hace: primero las
expectativas, el gemelo como control, y los fallos a la vista.

Este módulo pertenece a la ruta 3, **Panorama**. Se apoya en el
[módulo 04](../04-attention-transformer/README.md) (el GPT de caracteres, su corpus
y su receta) y en el [módulo 09](../09-diffusion/README.md) (la difusión, la
espiral, DDPM); léelo después del módulo 09. Luego, el
[módulo 10](../10-agents/README.md) pone un modelo de lenguaje en un bucle donde
sus salidas son acciones.

**🕹 Interactivo:** [Texto por eliminación de ruido](../../explorables/33-text-by-denoising.html):
mira cómo una línea grabada se desenmascara paso a paso, desliza el número de pasos,
reproduce una línea con difusión por bloques y lee las curvas de datos repetidos.

**✅ Cuestionario:** [10 preguntas](../../quizzes/33.html): ponte a prueba cuando hayas leído las seis secciones.

## Objetivos

Al terminar podrás:

- decir qué aprende a predecir la regresión de flow matching, y por qué un solo paso de muestreo cae en el promedio;
- convertir un transformer autorregresivo en un modelo de difusión enmascarada, y escribir su pérdida;
- decir por qué la pérdida de difusión es una cota, y puntuar un modelo de forma exacta en un orden fijo;
- muestrear una línea en cualquier número de pasos, y decir qué efecto tiene en ella la regla de revelado;
- construir el patrón de atención de la difusión por bloques y su caché KV, y decir qué ahorra cada uno;
- leer una curva de datos repetidos y decir cuándo la difusión supera al orden de izquierda a derecha, y cuándo no.

## Preparación

No hay nada que descargar del Hub. Cada script se limita solo para caber en un
portátil: el asignador de memoria de la GPU tiene un tope de 3.55 GB, por debajo del
presupuesto de 4 GB del módulo, y el entrenamiento corre en procesos de 270 segundos
como máximo que guardan y siguen en un proceso nuevo. Puedes leer la lección sin
ejecutar nada. [Ejecútalo](#ejecútalo) da el tiempo y la memoria de cada script; las
[notas de laboratorio](#notas-de-laboratorio) cuentan cómo está hecha esta
protección.

## 1 · Del ruido a una espiral

El módulo 09 entrenó un MLP pequeño para predecir el ruido de un punto ruidoso
(DDPM). **Flow matching** (emparejamiento de flujos; Lipman et al., 2022) entrena la
misma red con un objetivo más simple. Toma un punto de ruido x₀ y un punto de datos
x₁, pon x_t = (1 − t)x₀ + t·x₁ en la recta que los une y entrena la red, por
regresión, para que prediga la dirección de esa recta:

```python
def fm_target(x0, x1, t):
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    return xt, x1 - x0          # the velocity the network learns at (xt, t)
```

El muestreo parte del ruido y sigue la velocidad aprendida con pasos de Euler desde
t = 0 hasta 1. [`src/flow2d.py`](python/src/flow2d.py) copia la espiral, el MLP y el
embedding temporal del módulo 09, con un cambio: aquí DDPM usa la planificación
coseno del ejercicio (b) del módulo 09, en tiempo continuo. Entrena los dos modelos
durante 4 000 pasos de Adam con los mismos datos, la misma tasa y la misma semilla, y
muestrea cada uno desde los mismos 4 000 puntos de ruido. DDPM se muestrea de dos
formas: con el muestreador estocástico (ancestral) del módulo 09 y con el
determinista de DDIM (DDIM: la misma red entrenada, muestreada sin ruido nuevo en
cada paso). La puntuación es la distancia de Wasserstein-1 por proyecciones (sliced
Wasserstein-1) a 4 000 puntos reservados de la espiral (media, sobre 64 direcciones,
de la diferencia entre las proyecciones ordenadas); dos muestras de la espiral están
a 0.013 una de otra, y el propio ruido, a 0.253.

![Muestras a 1, 4 y 64 pasos; distancia según los pasos; seis trayectorias de muestreo](figures/flow.png)

| Pasos | 1 | 2 | 4 | 8 | 16 | 64 | 200 |
|---|---|---|---|---|---|---|---|
| Flow matching, Euler | 0.790 | 0.434 | **0.127** | 0.072 | 0.062 | 0.060 | 0.061 |
| DDPM, ancestral | 2.107 | 0.598 | 0.362 | 0.170 | 0.098 | 0.072 | 0.065 |
| DDPM, DDIM | 2.107 | 0.651 | 0.580 | 0.428 | 0.272 | 0.173 | 0.158 |

**Un solo paso cae en el promedio.** En t = 0, la velocidad que minimiza el error
cuadrático es E[x₁] − x₀, así que un solo paso de Euler manda todos los puntos a la
media de los datos: la nube de flow matching a un paso tiene una dispersión
(desviación estándar por eje, promediada sobre los dos ejes) de 0.13, frente a 1 en
los datos. La sección 3 encuentra lo mismo en el texto. El paso único de DDPM es
peor: en el nivel de ruido 1 la planificación coseno no conserva nada de señal, así
que su estimación de los datos divide por casi cero y cae en ±3, donde DDIM la
recorta (las
[notas de laboratorio](#sección-1-después-de-la-primera-ejecución) dicen por qué está
ahí ese recorte).

**Menos pasos.** Flow matching llega a 0.127 en 4 pasos, mientras que el muestreador
ancestral necesita entre 8 y 16 y DDIM no lo consigue ni en 200. Dos fallos: flow
matching se estanca en 0.060, sin bajar a los 0.04 a 0.05 que esperábamos; y sus
trayectorias no son rectas (longitud de la trayectoria entre distancia de extremo a extremo: 1.81 a
64 pasos, frente a 1.41 de DDIM). Cada par de entrenamiento está unido por una recta,
pero la red aprende el promedio de todos los pares que pasan por un punto, y ese campo
se curva.

**De los puntos a los caracteres.** En el texto no hay una recta entre "the" y el
ruido. La difusión enmascarada cambia la recta por una moneda para cada carácter: en
el tiempo t, cada carácter se ha convertido en [MASK] con probabilidad t. El flow
matching discreto (Gat et al., 2024) llama a esto un camino de mezcla (mixture path),
y la sección 6 comprueba que la biblioteca de Meta calcula la misma pérdida.

## 2 · Un modelo de difusión enmascarada

[`src/model.py`](python/src/model.py) copia el GPT del módulo 04 (3 capas, 4
cabezas, anchura 128, contexto 128, dropout 0.1, embeddings compartidos; 619 904
parámetros con la fila de [MASK]) y cambia tres cosas: la máscara causal es un
interruptor, el vocabulario gana una fila [MASK] que la cabeza nunca predice, y la
pasada hacia delante acepta un patrón de atención, unas posiciones y una caché KV. El
propio código del modelo de LLaDA hace ese mismo primer cambio y nada más
(`is_causal=False`, con el comentario "MDM set causal to False").

[`src/diffusion.py`](python/src/diffusion.py) contiene el proceso y la pérdida, tal
como la escribe LLaDA (su Ec. 3):

```python
def mdm_loss(model, x0, t):
    xt, masked = mask_line(x0, t, model.cfg.mask_id)     # each character -> [MASK] with probability t
    ce = F.cross_entropy(model(xt).transpose(1, 2), x0, reduction="none")
    return ((ce * masked) / t[:, None]).sum(1).div(x0.size(1)).mean()
```

El peso 1/t importa. Con él, la esperanza de la pérdida sobre t es una cota superior
de la log-verosimilitud negativa de la línea (la ELBO, de *evidence lower bound*: una
cota inferior de la log-verosimilitud, y por tanto una cota superior de su negativo),
en nats por carácter, la misma unidad que la pérdida autorregresiva. MaskGIT, un
modelo de imágenes que rellena tokens de imagen enmascarados, quitó el peso y perdió
ese vínculo (LLaDA, Sección 2.1). Como es una cota, toda comparación de aquí en
adelante con la pérdida exacta del gemelo autorregresivo está sesgada en contra de la
difusión.

[`src/train.py`](python/src/train.py) entrena los dos con la receta del módulo 04:
5 000 pasos de AdamW con 64 ventanas de 128 caracteres, tasa 3e-4 con warmup y
decaimiento coseno. El gemelo `ar` reproduce el módulo 04: 1.748 nats por carácter en
256 bloques reservados, frente a 1.725 del módulo 04 en ventanas al azar. (El primer
carácter de un bloque no tiene contexto, así que el gemelo lo puntúa con las
frecuencias de caracteres del texto de entrenamiento; todos los demás números son
predicciones suyas.) Una tercera ejecución, `mdm6x`, es el modelo de difusión con
30 000 pasos, seis veces el cómputo; la añadimos después de ver el resultado de
`mdm`, con su expectativa escrita antes.

![Pérdida de entrenamiento; verosimilitud con datos reservados de siete formas; relleno de un hueco de 16 caracteres](figures/likelihood.png)

| Modelo | NLL por carácter con datos reservados (nats) |
|---|---|
| ar, exacta | **1.748** |
| mdm, cota (ELBO; con una segunda semilla de máscaras: 2.558) | 2.562 |
| mdm, exacta de izquierda a derecha | 2.521 |
| mdm, exacta de derecha a izquierda | 2.493 |
| mdm, exacta en un orden al azar por bloque | 2.557 |
| mdm6x, cota | 2.060 |
| mdm6x, exacta de izquierda a derecha | 2.061 |
| unigrama (solo frecuencias de caracteres) | 3.358 |

**A igual cómputo, la difusión queda muy por detrás.** La diferencia es de 0.81 nats
por carácter, más que los 0.15 a 0.6 que esperábamos. Con seis veces el
entrenamiento se cierra el 62% (2.060), y la curva seguía bajando. Los estudios grandes sitúan en 16
veces el cómputo que un modelo de difusión necesita para igualar a uno autorregresivo
cuando se puntúa con la ELBO; Wang et al. (2026) lo bajan a 12.8 veces con puntuación
exacta, y a entre 3.0 y 7.8 veces con difusión por bloques y un
codificador-decodificador. Este modelo de juguete necesitó más de 6 veces.

**Puntuar un mismo modelo de cuatro formas.** Un modelo de difusión enmascarada que
revela los caracteres de uno en uno en un orden fijo define una distribución de
probabilidad válida, así que se puede puntuar de forma exacta en ese orden
(`ordered_nll`). En un orden al azar la puntuación exacta es 2.557, a un pelo de los
2.562 de la cota: la cota es el promedio de esa puntuación sobre los órdenes. Por eso
un orden fijo concreto puede caer a cualquiera de los dos lados de la cota; en la
sección 5, el de izquierda a derecha cae por encima. De izquierda a derecha es un poco
mejor (2.521), y de derecha a izquierda, mejor aún (2.493). El modelo no tiene una
dirección preferida, y eso es lo que muestra la prueba de inversión de LLaDA: completa
el verso anterior de un poema más o menos igual de bien que el siguiente.

**Rellenar un hueco.** En cada bloque reservado escondimos los caracteres 56 a 71 y
los rellenamos con decodificación voraz ("greedy"). Los modelos de difusión ven los
dos lados; el gemelo, que solo puede continuar texto, ve el izquierdo.

| Quién rellena los caracteres 56-71 | Caracteres acertados | Carácter 71 (el último) |
|---|---|---|
| ar, solo el lado izquierdo | **0.144** | 0.070 |
| mdm, ambos lados | 0.117 | 0.281 |
| mdm6x, ambos lados | **0.144** | 0.375 |
| mdm6x, solo el lado izquierdo (56-127 escondidos) | 0.107 | 0.062 |

Esperábamos que el lado derecho ganara por 10 puntos. Empata: un modelo de 0.6 millones de
parámetros llena el centro de un hueco de 16 caracteres con palabras comodín ("you you
you"), desde cualquiera de los dos lados. El lado derecho sí ayuda donde puede, al
final del hueco: 0.375 frente a 0.062 sin él (panel derecho). Una comprobación que
añadimos después de estos resultados: esconder un solo carácter (la posición 63) y
adivinarlo. mdm6x, que ve los dos lados, acierta el 73.4%; el gemelo, que ve el
izquierdo, el 53.9%; `mdm`, el 42.2%.

## 3 · Escribir por pasos

[`sample_mdm`](python/src/diffusion.py) parte de 128 tokens [MASK]. En cada paso
adivina a la vez todos los caracteres escondidos y se queda con k de esas
predicciones; el resto sigue escondido. k es 128 dividido por el número de pasos. Con
cuáles k se queda es la regla:

- **al azar** ("random"): k posiciones escondidas al azar. Con un carácter por paso, esto muestrea la distribución propia del modelo en un orden al azar.
- **por confianza** ("confidence"): las k predicciones a las que el modelo da la probabilidad más alta. LLaDA lo llama reenmascarado de baja confianza (low-confidence remasking: vuelve a esconder lo menos seguro); MaskGIT lo usó con imágenes.

[`src/sample.py`](python/src/sample.py) escribe 64 líneas a temperatura 1 para cada
configuración y las puntúa de tres formas: la **puntuación de palabras** (proporción de
palabras completas que aparecen en el texto de entrenamiento), la **NLL del juez** (la
NLL por carácter que el gemelo da a la línea) y los **4-gramas distintos** (repetición).

![Puntuación de palabras, NLL del juez y 4-gramas distintos según los pasos, con las dos reglas y los dos modelos](figures/steps.png)

| mdm6x | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| al azar: puntuación de palabras | 0.13 | 0.25 | 0.29 | 0.34 | 0.39 | 0.41 | 0.44 | 0.42 |
| al azar: NLL del juez | 5.81 | 4.42 | 3.61 | 3.24 | 3.04 | 2.85 | 2.79 | 2.75 |
| por confianza: puntuación de palabras | 0.13 | 0.28 | 0.53 | 0.69 | 0.76 | 0.82 | 0.89 | 0.95 |
| por confianza: 4-gramas distintos | 0.97 | 0.74 | 0.50 | 0.35 | 0.28 | 0.21 | 0.15 | 0.10 |

Como referencia, las muestras del propio gemelo: puntuación de palabras 0.74, NLL del
juez 1.59, 4-gramas distintos 0.59; el texto reservado: 0.94, 1.73, 0.56.

**Un paso: cada carácter por su cuenta.** Con un solo paso, cada carácter se adivina a
partir de una línea toda en [MASK], con independencia de los demás, así que la línea
son frecuencias de caracteres y nada más (puntuación de palabras 0.13, NLL del juez
5.8), igual que el paso único de la sección 1 caía en la media:

```
 \noe aedwe.ttEresSel u  b nn e\n eit r s  maa ce foe, whrreo lnlwlb\nahRaiko okddr ...
```

**Más pasos, más acuerdo.** Con 8 pasos al azar, unos 16 caracteres por paso:

```
ounds kng in he hisgsighfrthe annind ceug\nhe all restought,\nAme, amow,\n\nAndinkshands; wherpend ...
```

y con 128, de uno en uno:

```
 tit obody waides,\nAnd for'd seantled ses,\nWe graver takinkex to machonght, all f\nI ldake bof im ...
```

**La regla por confianza compra palabras a cambio de repetición.** De 4 pasos en
adelante supera a la regla al azar en puntuación de palabras por 0.24 a 0.52 antes de redondear (`mdm`: de 0.13 a 0.43). Pero
elige primero las predicciones más seguras, y a este tamaño las más seguras son "the" y
"you": con 128 pasos sus líneas llegan a una puntuación de palabras de 0.95, por encima
de la del gemelo, pero solo el 10% de sus 4-gramas son distintos (en las líneas del
gemelo, el 59%):

```
are in the the you your your you you you you yould be of to me you is youre, if you you with ...
```

LLaDA observa el mismo intercambio con 8 mil millones de parámetros: el reenmascarado de baja
confianza supera al reenmascarado al azar en todos los benchmarks (GSM8K, problemas de
matemáticas de primaria: 70.0 frente a 21.3, su Tabla 9), y sus autores sugieren que
funciona como el muestreo recocido (annealed sampling) que usan los modelos
autorregresivos, y reduce la diversidad. Ninguna de las dos reglas iguala las líneas del
propio gemelo en las tres medidas. Con el modelo entrenado con el mismo cómputo que el gemelo (`mdm`), las
líneas en orden al azar nunca pasan de una puntuación de palabras de 0.19.

**Costo.** Cada paso es una pasada sobre las 128 posiciones, así que 128 pasos cuestan
128 pasadas sobre la línea, frente a las 127 pasadas del gemelo, cada una sobre una
sola posición nueva gracias a su caché KV. La sección 4 cierra parte de esa diferencia.

## 4 · Difusión por bloques con caché KV

Una línea de difusión se puede escribir por bloques: de izquierda a derecha entre
bloques, eliminando ruido dentro de cada uno (Arriola et al., 2025). Un bloque se ve a
sí mismo y a los bloques terminados que lo preceden. Los bloques de 1 devuelven un
modelo autorregresivo; un único bloque de 128 es el modelo de la sección 2. Dos
ejecuciones, `bd4` y `bd16`, entrenan la misma red para bloques de 4 y de 16 caracteres
con la misma receta.

El entrenamiento ve todos los bloques a la vez: recibe la línea ruidosa y la línea
limpia una junto a otra, 256 posiciones, bajo un único patrón de atención
([`block_mask`](python/src/diffusion.py), ejercicio c):

```
noisy block b -> noisy block b, clean blocks before b
clean block b -> clean blocks up to b
clean         -> never the noisy half
```

Cada bloque saca su propia tasa de enmascaramiento. El muestreo funciona entonces como
en un modelo autorregresivo con caché: elimina el ruido del bloque b mientras este
atiende a las claves y los valores en caché de los bloques 0 a b − 1, y luego pasa el
bloque terminado una vez más por la red para guardar sus propias claves y valores. Los
bloques terminados no cambian nunca, así que sus claves y valores siguen siendo
válidos; en la difusión enmascarada simple nada es definitivo hasta el final, así que
nada se puede guardar en caché.

![Cota según la longitud del bloque; posiciones procesadas por línea; tiempo transcurrido y puntuación de palabras](figures/block.png)

| Modelo | Cota con datos reservados (nats/carácter) |
|---|---|
| ar (bloques de 1, exacta) | 1.748 |
| bd4 | 2.148 |
| bd16 | 2.373 |
| mdm (un bloque de 128) | 2.562 |

Bloques más pequeños, cota más ajustada: el mismo orden que en el estudio de escala de
Wang et al. (con un codificador-decodificador, su brecha de cómputo baja de 7.8 veces
con bloques de 32 a 3.0 con bloques de 4).

| Un carácter por paso, 64 líneas, primero lo más seguro | Llamadas a la red | Posiciones procesadas | Segundos | Puntuación de palabras |
|---|---|---|---|---|
| ar, con caché | 127 | 127 | 0.24 | 0.74 |
| ar, sin caché | 127 | 8,128 | 0.45 | 0.74 |
| bd4, con caché | 160 | 640 | 0.25 | 0.52 |
| bd4, sin caché | 128 | 8,448 | 0.53 | 0.52 |
| bd16, con caché | 136 | 2,176 | 0.33 | 0.56 |
| bd16, sin caché | 128 | 9,216 | 0.59 | 0.56 |
| mdm | 128 | 16,384 | 1.10 | 0.62 |

Con caché y sin ella, los modelos por bloques escribieron los mismos caracteres en
todas las posiciones, a partir de los mismos sorteos aleatorios. La caché divide las
posiciones procesadas por entre 4 y 13; el tiempo transcurrido baja menos (bd16: 0.33 s frente
a 1.10 s de mdm, 3.3 veces), porque esta red es tan pequeña que gran parte del tiempo
depende del número de llamadas, no de su tamaño. Una expectativa falló: las líneas de
bd16 no superaron a las de mdm en puntuación de palabras (0.56 frente a 0.62), aunque
repiten menos (4-gramas distintos: 0.28 frente a 0.08, en
[`results/block.json`](results/block.json)).

## 5 · La prueba de los datos repetidos

Prabhudesai et al. (2025) y Ni et al. (2025) encontraron que, cuando los datos únicos
escasean y hay que verlos una y otra vez, la difusión enmascarada adelanta al
entrenamiento autorregresivo: las máscaras al azar entrenan con muchos órdenes del
mismo texto, un aumento de datos incorporado, así que sobreajusta más tarde. Prabhudesai
et al. usaron de 25 a 100 millones de tokens únicos y modelos de 7 millones a 2.5 mil millones de
parámetros; con 100 millones de tokens, la difusión alcanzó su mejor pérdida en 500
épocas, y el modelo autorregresivo, en 50. Aquí: la misma red de 0.6 millones de parámetros, los dos
objetivos, con los primeros 100 000 caracteres del conjunto de entrenamiento, tres
semillas cada uno, puntuados en cada época marcada con los 256 bloques reservados;
después, una vez con el conjunto de entrenamiento entero. Tasa 1e-3, constante tras
el warmup, para que una sola ejecución dé todas las marcas. Una tercera variante,
autorregresiva, usa dropout 0.3, la respuesta habitual al sobreajuste.

![Puntuación con datos reservados según las épocas, con 100 000 caracteres y con el conjunto de entrenamiento entero](figures/repeat.png)

| 100 000 caracteres, media de 3 semillas | 1 | 4 | 16 | 32 | 64 | 128 | 200 |
|---|---|---|---|---|---|---|---|
| ar, dropout 0.1 (exacta) | 3.744 | 2.894 | 2.569 | 2.421 | **2.287** | 2.333 | 2.538 |
| ar, dropout 0.3 (exacta) | 3.754 | 2.920 | 2.600 | 2.544 | 2.434 | 2.361 | 2.346 |
| mdm (cota) | 3.773 | 3.380 | 3.362 | 3.333 | 3.025 | 2.648 | **2.498** |
| mdm (exacta de izquierda a derecha) | 3.774 | 3.390 | 3.376 | 3.357 | 3.047 | 2.679 | 2.556 |

**Qué pasó.** El gemelo alcanza su mejor valor en la época 64 (2.287) y luego
sobreajusta: en la época 200 su pérdida con su propio texto es 0.93 y con datos
reservados, 2.538. El modelo de difusión se queda cerca del nivel del unigrama (3.36)
durante 30 épocas, luego baja, y en la 200 sigue bajando. En la época 200 su cota
(2.498) está por debajo del 2.538 del gemelo: un cruce a igual número de épocas. No es
una victoria. El gemelo detenido en su mejor época sigue 0.21 nats por delante, y el
gemelo con dropout 0.3 va 0.15 por delante a las 200 épocas (2.346).

**Seguir entrenando.** Como la curva de difusión aún bajaba, llevamos la semilla 0
hasta 800 épocas, con su expectativa escrita antes: 2.395 en la 400 y 2.339 en la 800,
todavía bajando, todavía 0.05 por encima del mejor valor del gemelo. Así que a este
tamaño la respuesta es "todavía no": la difusión sigue mejorando con las repeticiones
mucho después de que el gemelo pare, pero en 800 épocas no alcanza el mejor valor del
gemelo. Los artículos encontraron que el cruce llega antes en modelos más grandes; un
modelo de 0.6 millones de parámetros que necesita 30 épocas para salir del nivel del unigrama está lejos de
eso.

**Con el conjunto de entrenamiento entero** (1 003 855 caracteres, una semilla, 64
épocas), ninguno sobreajusta y el gemelo va por delante en todas las marcas: 1.544
frente a 2.143 en la época 64.

## 6 · Al estilo de la biblioteca

**`flow_matching`, de Meta.** El paquete que acompaña a la guía de 2024 de Lipman et al.
tiene los dos tipos de flujo que este módulo construye a mano.
[`src/library.py`](python/src/library.py) compara cada uno con el nuestro:

| Comprobación | Resultado |
|---|---|
| `AffineProbPath` + `CondOTScheduler` frente a `fm_target` (512 pares) | x_t y velocidad iguales, diferencia 0 |
| `ODESolver`, Euler, 16 pasos, frente a `sample_fm` | diferencia 0 |
| `MixtureDiscreteProbPath` (origen todo en [MASK], planificación lineal) + `MixturePathGeneralizedKL` frente a nuestra pérdida, 128 líneas | 2.60456 en ambas; mayor diferencia relativa 2.4 × 10⁻⁷ |
| lo mismo, sin copiar tal cual los caracteres no enmascarados | 5.52 |
| `MixtureDiscreteEulerSolver` con `mdm`, 128 pasos: puntuación de palabras | 0.140 (la nuestra, regla al azar: 0.152) |

Dos detalles importan. El tiempo de la biblioteca corre al revés (t = 1 son los datos),
así que su 1/(1 − t) es nuestro 1/t. Y su pérdida tiene un término adicional en las
posiciones que no están enmascaradas; solo se anula si el modelo copia tal cual esos
caracteres con probabilidad 1 (arrastre, "carry-over", como en MDLM, el modelo de lenguaje de
difusión enmascarada de Sahoo et al.). Nuestro modelo no predice en las posiciones sin
enmascarar, así que el envoltorio las copia; sin eso, la pérdida de la biblioteca da
5.52 en vez de 2.60.

**El muestreador de LLaDA.** LLaDA publica su muestreador como `generate()` en
[github.com/ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA), leído en el commit
`9182493`. El repositorio no tiene licencia, así que volvimos a teclear la función
(`llada_generate`, sin sus opciones exclusivas del chat) en vez de copiarla. Con los
mismos sorteos aleatorios escribe los mismos caracteres que nuestro muestreador por
confianza, con 16 y con 128 pasos. Su opción `block_length` ejecuta el modelo de
difusión simple bloque a bloque, sin entrenarlo para bloques (LLaDA lo llama
reenmascarado semiautorregresivo). Con `mdm`, bloques de 16, 128 pasos: puntuación de
palabras 0.48 y 4-gramas distintos 0.28, frente a 0.60 y 0.08 con un solo bloque (0.62 en la sección 4, otra ejecución); el
`bd16` entrenado obtiene 0.56 y 0.28.

El propio LLaDA, con 8 mil millones de parámetros, necesita unos 16 GB en bfloat16, cuatro veces el presupuesto de
este módulo; en la caché local no hay ningún modelo pequeño de difusión enmascarada,
así que la sección de la biblioteca corre con nuestros propios modelos.

## Lo que falló

Cada expectativa se escribió antes de su ejecución; veintiuna se cumplieron y diez
fallaron. La evaluación completa, y lo que cambió después de las ejecuciones, están en
las [notas de laboratorio](#notas-de-laboratorio).

Los fallos que cambian lo que enseña el módulo, numerados como en la evaluación: E6 y
E11 (a este tamaño, a igual cómputo, el modelo de difusión acaba escribiendo cosas que
no son palabras; hace falta seis veces ese cómputo para que escriba palabras), E9 (ver
los dos lados solo ayuda en los bordes del hueco) y E31 (el cruce de los datos repetidos
se da a igual número de épocas, pero no frente a un gemelo detenido en su mejor punto).

## Ejecútalo

```bash
cd modules/33-text-by-denoising/python
```

```bash
uv sync
```

El corpus es el tiny-shakespeare del módulo 04 (1 115 394 caracteres, 65 distintos),
copiado en [`corpus/`](corpus/). `uv sync` instala `flow_matching` 1.0.10 de Meta desde
PyPI para la sección 6 (licencia CC BY-NC; importa `tqdm` sin declararlo, así que el
proyecto lo añade).

Cada proceso registra su tiempo y su pico de memoria en [`results/guards.jsonl`](results/guards.jsonl):

| Script | Procesos | El más largo | Total | Pico de RSS | Pico del driver MPS |
|---|---|---|---|---|---|
| `src/flow2d.py` | 1 | 0.15 min | 0.15 min | 0.32 GB | 0 (CPU) |
| `src/train.py --main`: ar, mdm | 2 | 3.99 min | 7.0 min | 0.51 GB | 1.09 GB |
| `src/train.py --main`: bd4, bd16 | 7 | 4.53 min | 27.3 min | 0.50 GB | 2.07 GB |
| `src/train.py --main`: mdm6x | 7 | 4.53 min | 28.5 min | 0.50 GB | 1.09 GB |
| `src/train.py --repeat`, 100 000 caracteres (9 ejecuciones) | 9 | 3.45 min | 27.0 min | 0.50 GB | 1.09 GB |
| `src/train.py --repeat`, conjunto de entrenamiento entero (2 ejecuciones) | 4 | 4.53 min | 17.1 min | 0.51 GB | 1.09 GB |
| `src/train.py --repeat`, 800 épocas (1 ejecución) | 3 | 4.53 min | 10.8 min | 0.50 GB | 1.09 GB |
| `src/evaluate.py` | 1 | 0.50 min | 0.50 min | 0.45 GB | 3.06 GB |
| `src/sample.py` | 1 | 0.29 min | 0.29 min | 0.55 GB | 1.06 GB |
| `src/block.py` | 1 | 0.30 min | 0.30 min | 0.73 GB | 1.14 GB |
| `src/library.py` | 1 | 0.58 min | 0.58 min | 0.64 GB | 0 (CPU) |

Medido en un Apple M5 con 16 GB, Python 3.12, torch 2.14.1, mientras otros trabajos
compartían la máquina. El entrenamiento en MPS no se repite bit a bit; las partes en
CPU, sí.

Cada script imprime sus números y escribe su JSON. El orden importa: los scripts que
miden cargan los checkpoints que `train.py` escribe en `artifacts/runs/` (7.5 MB cada
uno con el estado del optimizador; no están en git) o, si faltan, las copias de 16 bits
guardadas en el repositorio, en `artifacts/models.pt` (6.3 MB). Las ejecuciones largas
se hacen en muchos procesos cortos, uno tras otro.

```bash
uv run python src/flow2d.py                      # section 1, 10 seconds on the CPU
```

```bash
uv run python src/train.py --main                # ar, mdm, bd4, bd16, mdm6x: about 65 minutes on MPS
uv run python src/train.py --repeat              # 12 runs: about 55 minutes on MPS
uv run python src/train.py --export              # artifacts/models.pt
```

```bash
uv run python src/evaluate.py                    # section 2
uv run python src/sample.py                      # section 3
uv run python src/block.py                       # section 4
uv run python src/repeat.py                      # section 5, from results/runs/
uv run python src/library.py                     # section 6, on the CPU
```

Vuelve a dibujar todas las figuras a partir de los JSON guardados en el repositorio, sin
cargar ningún modelo, y reescribe el bloque de datos del explorable:

```bash
uv run python src/figures.py
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar,
y corre en segundos en la CPU.
Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada
archivo da su propio comando. Sin `CHECK=exercises`, las pruebas comprueban
nuestras soluciones.

- **(a) `exercise_a_masked_loss.py`**: escribe el proceso de enmascaramiento y la
  pérdida ponderada por 1/t; predice la pérdida de un modelo sin entrenar con tres
  tasas de enmascaramiento. La prueba compara ambos con `src/diffusion.py`.
- **(b) `exercise_b_unmask.py`**: escribe un paso de desenmascarado, primero lo más
  seguro o de izquierda a derecha, y la planificación del revelado. La prueba los
  compara con el muestreador.
- **(c) `exercise_c_block_mask.py`**: escribe el patrón de atención de la difusión por
  bloques sobre [noisy ; clean] (ruidosa ; limpia); cuenta los pares que pueden atender
  con bloques de 1, 4, 16 y 128. La prueba lo compara con `src/diffusion.py`.

## Pruebas

```bash
uv run pytest
```

Treinta y nueve pruebas, unos segundos, sin entrenar nada. Comprueban las soluciones
contra `src/`; que los bloques de 128 dan la difusión enmascarada simple y los de 1, un
modelo causal; que las cachés KV no cambian ningún carácter; cada proceso contra la
protección del portátil; los resultados guardados en el repositorio, unos contra otros;
las comprobaciones de la biblioteca; y el explorable contra los resultados.

## Para ir más lejos

- Sigue entrenando `mdm6x`: la curva de la sección 2 aún bajaba a los 30 000 pasos.
  ¿Dónde se estabiliza la diferencia con el gemelo?
- Muestrea con la regla por confianza a temperatura 0.8 y 1.2 y mira cómo la puntuación
  de palabras y los 4-gramas se intercambian los papeles.
- Puntúa los modelos por bloques de forma exacta en su propio orden, bloque a bloque,
  como hacen Wang et al. (2026), y compara con su cota.
- Ejecuta la prueba de los datos repetidos a un tamaño en el que los artículos vieron el
  cruce: el mismo código con `n_layer=6, d_model=256` (unos 5 millones de parámetros) respeta
  la protección del portátil si se reparte en más tramos. Escribe antes lo que esperas.

## Punto de control: ahora deberías poder…

- decir qué aprende a predecir la regresión de flow matching, y qué da un solo paso de cualquiera de estos muestreadores;
- escribir la pérdida de la difusión enmascarada, y decir por qué es una cota y la del gemelo no;
- puntuar un modelo de difusión enmascarada de forma exacta en un orden fijo;
- decir qué compra la regla por confianza y qué cuesta;
- dibujar el patrón de atención de la difusión por bloques y decir por qué sus bloques terminados se pueden guardar en caché;
- leer una curva de datos repetidos, y decir qué significó aquí "la difusión supera al modelo autorregresivo", y qué no.

## Siguiente

El [módulo 10](../10-agents/README.md) cierra la ruta 3 y la primera parte. Este módulo
y los dos anteriores cambiaron lo que el modelo lee o escribe; el módulo 10 cambia lo
que hace con su salida: actúa.

## Enlaces

- Nie et al., [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (2025): LLaDA
- Arriola et al., [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573) (2025)
- Prabhudesai et al., [Diffusion Beats Autoregressive in Data-Constrained Settings](https://arxiv.org/abs/2507.15857) (2025)
- Ni et al., [Diffusion Language Models are Super Data Learners](https://arxiv.org/abs/2511.03276) (2025)
- Wang et al., [Revisiting the 16x Pretraining Compute Gap between Diffusion and Autoregressive Language Models](https://arxiv.org/abs/2610.17590) (2026)
- Lipman et al., [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) (2024); [flow_matching en PyPI](https://pypi.org/project/flow-matching/)
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) (2022)
- Gat et al., [Discrete Flow Matching](https://arxiv.org/abs/2407.15595) (2024)
- Sahoo et al., [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) (2024): MDLM, arrastre (carry-over)
- Shi et al., [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329) (2024)
- Austin et al., [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) (2021): D3PM
- Chang et al., [MaskGIT: Masked Generative Image Transformer](https://arxiv.org/abs/2202.04200) (2022)
- Zheng et al., [Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling](https://arxiv.org/abs/2409.02908) (2024): por qué el muestreador sortea en float64

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3` y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.2`, lo que pone al asignador de memoria de la GPU un
tope de 3.55 GB, por debajo del presupuesto de 4 GB del módulo, y fija torch en 4 hilos.
El entrenamiento corre en la GPU (MPS) en procesos de 270 segundos de entrenamiento como
máximo; una ejecución se guarda y sigue en un proceso nuevo.

### Sección 1, después de la primera ejecución

Después de la primera ejecución entraron dos arreglos, los dos en DDIM: la estimación de
los datos se recorta a ±3, y la estimación del ruido se recalcula a partir de la
recortada. Sin ellos DDIM divergía (puntos en 10⁸).

### Escrito antes de las ejecuciones

[`results/expectations.json`](results/expectations.json) recoge lo que esperábamos,
escrito antes de cualquier ejecución cuyos números aparezcan aquí, junto con lo que
habíamos visto hasta entonces: una prueba rápida (smoke test) de los muestreadores con
redes sin entrenar, y un piloto de 200 pasos de tres objetivos (borrado; no damos sus resultados).
Dos grupos se añadieron más tarde, cada uno antes de su propia ejecución, y el archivo lo
dice: E29 y E30, después del resultado de `mdm`, para `mdm6x`; E31, después de las
ejecuciones de 200 épocas, para la de 800 épocas. Después de las ejecuciones cambiamos
dos cosas en la sección 1 (el recorte de DDIM y el muestreador ancestral, añadido junto a
DDIM), añadimos la comprobación de un solo carácter de la sección 2 y arreglamos un
descuido de registro en `train.py`: la media de la pérdida sobre 50 pasos no pasaba
de un tramo a otro, así que los registros guardados en el repositorio tienen una media
corta por tramo, que `figures.py` descarta. Ningún modelo ni ninguna medición cambió.

Veintiuna cumplidas, diez fallidas. Las filas E9 a E13 miden `mdm`, no `mdm6x`.

| | Esperado | Medido | Veredicto |
|---|---|---|---|
| E1 | un paso colapsa hacia el centro: dispersión menor que 0.3, W1 mayor que 0.3 (los dos muestreadores) | flow matching: 0.13, 0.79; DDIM: dispersión 1.88, puntos en el recorte de ±3 | fallida (la mitad de DDIM) |
| E2 | W1 de flow matching menor que 0.05 a 16 pasos, menor que 0.04 a 64 | 0.062, 0.060 | fallida |
| E3 | a 4 pasos flow matching supera a DDIM | 0.127 frente a 0.580 | cumplida |
| E4 | las trayectorias de flow matching, más rectas que las de DDIM, por debajo de 1.2 | 1.81 frente a 1.41 | fallida |
| E5 | el gemelo, a menos de 0.08 del 1.725 del módulo 04 | 1.748 | cumplida |
| E6 | cota de la difusión, de 0.15 a 0.6 por encima del gemelo | 0.81 por encima | fallida |
| E7 | de izquierda a derecha por debajo de la cota; de derecha a izquierda a menos de 0.1 de izquierda a derecha | 2.521 < 2.562; 2.493 | cumplida |
| E8 | el orden al azar, a menos de 0.05 de la cota | 2.557 frente a 2.562 | cumplida |
| E9 | con ambos lados supera al gemelo por 10 puntos en el hueco; solo con el izquierdo, a menos de 5 | 0.117 frente a 0.144; 0.095 | fallida |
| E10 | un paso: puntuación de palabras menor que 0.3, NLL del juez mayor que 3 | 0.13, 5.74 | cumplida |
| E11 | la puntuación de palabras sube con los pasos; al azar con 128, a menos de 0.1 de las líneas del gemelo | mdm al azar, plano entre 0.13 y 0.19; 0.16 frente a 0.74 | fallida |
| E12 | de 4 a 16 pasos, la regla por confianza supera a la regla al azar por 0.1 | +0.13, +0.28, +0.28 | cumplida |
| E13 | a 128 pasos, la regla por confianza repite más que la regla al azar | 4-gramas distintos: 0.08 frente a 0.88 | cumplida |
| E14 | la cota ordena ar < bd4 < bd16 < mdm | 1.748 < 2.148 < 2.373 < 2.562 | cumplida |
| E15 | con caché y sin caché coinciden en el 99% de las posiciones | 100% | cumplida |
| E16 | bd16 con caché, al menos el doble de rápido que mdm | 0.33 s frente a 1.10 s | cumplida |
| E17 | la puntuación de palabras de bd16, al menos la de mdm | 0.56 frente a 0.62 | fallida |
| E18 | 100 000 caracteres: el mejor valor del gemelo antes de la época 32, con una subida de 0.2 hasta la 200 | el mejor en la 64; subida de 0.25 | fallida (la mitad sobre el momento) |
| E19 | la cota de la difusión se mantiene a menos de 0.03 de su valor más bajo hasta la época 64 (entendido como: nunca 0.03 por encima de su mejor valor hasta entonces) | nunca subió | cumplida |
| E20 | en la época 200, la cota de la difusión por debajo del gemelo | 2.498 frente a 2.538 | cumplida |
| E21 | el mejor valor del gemelo, 0.05 por debajo del mejor de la difusión | 2.287 frente a 2.498 | cumplida |
| E22 | dropout 0.3: mejor valor más bajo que con dropout 0.1, subida menor | 2.346 frente a 2.287; sin subida | fallida (la primera mitad) |
| E23 | conjunto de entrenamiento entero: ningún cruce hasta la época 64 | el gemelo por delante en todas las marcas | cumplida |
| E24 | la pérdida de la biblioteca es igual a la nuestra con arrastre y distinta sin él | 2.4 × 10⁻⁷; 5.52 frente a 2.60 | cumplida |
| E25 | el muestreador de la biblioteca, a menos de 0.05 del nuestro a 128 pasos | 0.140 frente a 0.152 | cumplida |
| E26 | el muestreador de LLaDA tecleado de nuevo es igual al nuestro | iguales a 16 y a 128 pasos | cumplida |
| E27 | mdm semiautorregresivo de LLaDA, 0.03 por debajo del bd16 entrenado | 0.48 frente a 0.56 | cumplida |
| E28 | el camino y el solver de Euler de la biblioteca son iguales a los nuestros | diferencia 0 | cumplida |
| E29 | cota de mdm6x, 2.15 como máximo | 2.060 | cumplida |
| E30 | líneas de mdm6x en orden al azar a 128 pasos: puntuación de palabras de al menos 0.4 | 0.42 | cumplida |
| E31 | 800 épocas con 100 000 caracteres: la difusión por debajo del mejor valor del gemelo | 2.339 frente a 2.287 | fallida |
