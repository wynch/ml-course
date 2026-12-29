<!-- i18n: source=README.md sha256=212f7bda30c9 -->
# Módulo 28: Menos bits, desde el entrenamiento

El módulo 23 redondeó los pesos de un modelo entrenado a 8 y a 4 bits, y lo pagó en
perplejidad. Este módulo hace dos preguntas más difíciles sobre los bits:

**La pregunta.** Con un tamaño de archivo fijo, ¿entrenar con muy pocos bits supera a
redondear un modelo float? ¿Y en qué punto se rompe la caché KV?

Tiene cuatro secciones, cada una con una figura y sus números al lado:

1. **Ternario, desde el entrenamiento**: el char-GPT del módulo 04 con todos los pesos de los bloques en {−1, 0, 1} durante el entrenamiento (BitLinear), frente a modelos float redondeados a 4 y a 2 bits, con el mismo tamaño de archivo.
2. **La conversión a bf16 al exportar**: cómo el archivo de un modelo ternario puede diferir del modelo que se entrenó, y cómo una conversión puede deshacer un fine-tuning (ajuste fino).
3. **La caché KV a mano**: las claves y los valores de SmolLM2-360M redondeados a 8, 4, 3 y 2 bits, con dos disposiciones, con y sin rotación.
4. **Al estilo de la biblioteca**: la caché cuantizada de mlx-lm, con su perplejidad, su tamaño y su velocidad junto a los de la versión a mano.

Cada número de este README sale de un archivo JSON de [`results/`](results/), escrito por
el script que lo midió. Antes de cualquier ejecución escribimos lo que esperábamos;
[Lo que esperábamos y lo que pasó](#lo-que-esperábamos-y-lo-que-pasó) hace el balance de
cada predicción.

Este es el quinto módulo de la ruta 8, **Usar bien los modelos**. Léelo después del
[módulo 23](../23-compression/README.md). A continuación, el
[módulo 24](../24-reinforcement-learning/README.md) empieza la ruta 9 con el aprendizaje
por refuerzo.

**🕹 Interactivo:** [Menos bits, desde el entrenamiento](../../explorables/28-fewer-bits-trained-in.html):
repite las ejecuciones con el mismo tamaño de archivo; mueve un peso latente a través del
umbral ternario y observa la conversión a bf16; redondea las claves guardadas en la caché de
un modelo real con los bits y la disposición que elijas y observa el precipicio.

**✅ Cuestionario:** [10 preguntas](../../quizzes/28.html): ponte a prueba cuando hayas leído las cuatro secciones.

## Objetivos

Al terminar podrás:

- escribir BitLinear: pesos ternarios con absmean (la media de los valores absolutos), entradas de 8 bits y el gradiente straight-through;
- contar los bytes de un modelo y comparar modelos con el mismo tamaño de archivo, no con el mismo número de parámetros;
- decir por qué una comparación justa ajusta la forma y la tasa de cada brazo, y puntúa con texto que no intervino en ninguna elección;
- decir cómo una conversión a bf16 al exportar puede cambiar los códigos de un modelo ternario;
- cuantizar una caché KV por token y por canal, y decir qué les hace una rotación de Hadamard a los valores atípicos;
- usar la caché cuantizada de mlx-lm y comprobarla con tu propia regla.

## Preparación

La sección 1 entrena 89 modelos pequeños, alrededor de una hora y media de entrenamiento en
un Mac de 16 GB, en tramos de 4.5 minutos como máximo que se pausan y se reanudan; cada uno
de los demás scripts tarda uno o dos minutos. Puedes leer la lección sin ejecutar nada. Qué
instalar, los tiempos de ejecución y la memoria están al principio de
[Ejecútalo](#ejecútalo); las semillas, en las [notas de laboratorio](#notas-de-laboratorio).

La sección 1 lee wikitext como lo hace el módulo 19. Ahí un token es un carácter; el
vocabulario son todos los caracteres vistos al menos 10 veces en la parte de entrenamiento
(316), más un id para los menos frecuentes: 317. Los últimos 200 000 caracteres se reservan y se
cortan en dos mitades de 100 000: la mitad de **ajuste** (tune) elige formas y tasas, y la
mitad de **medición** (report) puntúa a los ganadores. Ninguna elección mira la mitad de
medición.

## 1 · Ternario, desde el entrenamiento, frente a floats redondeados después

El módulo 23 redondeó los pesos después del entrenamiento. BitNet b1.58 (Ma et al.,
[arXiv:2402.17764](https://arxiv.org/abs/2402.17764), 2024) entrena con el redondeo ya
puesto. Cada capa lineal de los bloques se convierte en una **BitLinear**
(`src/bitlinear.py`):

```
weights      g = mean |W| over the matrix;  code = clamp(round(W / g), −1, 1);  W′ = code · g
inputs       per token: s = 127 / max |x|;   x′ = clamp(round(x · s), −128, 127) / s
forward      y = x′ W′ᵀ + b
backward     as if both roundings were the identity
```

La última línea es el **estimador straight-through** ("de paso directo"; Bengio et al.,
[arXiv:1308.3432](https://arxiv.org/abs/1308.3432), 2013): `round` tiene gradiente cero en
casi todas partes, así que la pasada hacia atrás lo salta y el gradiente llega a unos pesos
**latentes** en float, que el optimizador conserva. Al archivo solo van los códigos y una
escala por matriz. Tres códigos necesitan log₂ 3 = 1.58 bits, de ahí "b1.58"; cinco códigos
caben en un byte (3⁵ = 243 ≤ 256), así que contamos 1.6 bits por peso. El ejercicio (a)
muestra por qué importa el entrenamiento: el char-GPT entrenado del módulo 04, redondeado a
ternario después del entrenamiento, pasa de 1.69 a 4.34 nats.

**Cuatro brazos, dos presupuestos.** Todos los modelos son de la clase char-GPT del módulo 04
(cabezas de 32 canales), entrenados durante 1 000 pasos de 32 × 128 caracteres, 4 096 000
caracteres en total, con AdamW, warmup y decaimiento coseno. Un archivo contiene:

| Brazo | Pesos de los bloques | Todo lo demás |
|---|---|---|
| ternario, desde el entrenamiento | 1.6 bits, una escala de 16 bits por matriz | 16 bits |
| float, redondeado a 4 bits | 4 bits + una escala y un sesgo de 16 bits por grupo de 32 = 5 bits | 16 bits |
| float, redondeado a 2 bits | 2 + 1 = 3 bits | 16 bits |
| float, guardado en 16 bits | 16 bits | 16 bits |

"Todo lo demás" son los embeddings de tokens y de posiciones, las LayerNorm y los sesgos. Los
brazos redondeados usan la regla afín del módulo 23 (la de MLX) después del entrenamiento, y
solo en los pesos; el brazo ternario también redondea sus activaciones a 8 bits, una
desventaja que los brazos redondeados no tienen. Los grupos de 32, no de 64, permiten que la
anchura sea cualquier múltiplo de 32.

Cada brazo recibe tres formas (la más profunda, una intermedia y una de un solo bloque,
ancha) cuyo archivo queda a menos de un 10% del presupuesto, 0.5 MB o 1.5 MB (aquí MB
significa 10⁶ bytes). Así, con 0.5 MB el brazo ternario ejecuta 288 × 1, 160 × 5 y 128 × 10
(anchura × bloques), mientras que el brazo de 4 bits ejecuta 192 × 1, 128 × 3 y 96 × 6.
Veldanda ([arXiv:2609.29397](https://arxiv.org/abs/2609.29397), 2026) mostró que en modelos
tan pequeños la forma de la línea base puede decidir por sí sola el veredicto, así que todos
los brazos siguen el mismo protocolo, escrito antes de cualquier ejecución:

1. la forma intermedia con las tasas 1e-3, 3e-3 y 1e-2, semilla 0, y un paso más allá si la mejor está en un extremo;
2. las otras dos formas con la mejor tasa, semilla 0;
3. la mejor forma y la mejor tasa con las semillas 1 y 2.

Las elecciones usan la mitad de ajuste; las tablas dan los resultados en la mitad de medición,
media ± desviación estándar de las tres semillas.

![Pérdida con datos reservados según el tamaño del archivo, cuatro brazos, antes y después del seguimiento](figures/matched.png)

**Tal como se fijó de antemano:**

| Presupuesto | Brazo | Forma, tasa | Archivo | Caracteres por parámetro | Pérdida (nats por carácter) |
|---|---|---|---|---|---|
| 0.5 MB | ternario | 288 × 1, 1e-2 | 464,034 B | 3.6 | **1.723** ± 0.041 |
| | 4 bits | 128 × 3, 1e-2 | 493,056 B | 6.3 | 1.728 ± 0.016 |
| | 2 bits | 128 × 5, 1e-2 | 499,712 B | 3.9 | 1.949 ± 0.030 |
| | 16 bits | 96 × 2, 1e-2 | 533,184 B | 15.4 | 1.779 ± 0.008 |
| 1.5 MB | ternario | 608 × 1, 3e-3 | 1,446,562 B | 0.9 | **1.617** ± 0.007 |
| | 4 bits | 160 × 7, 1e-2 | 1,516,160 B | 1.8 | 1.785 ± 0.037 |
| | 2 bits | 480 × 1, 3e-3 | 1,478,400 B | 1.4 | 1.692 ± 0.015 |
| | 16 bits | 224 × 1, 3e-3 | 1,410,304 B | 5.8 | 1.672 ± 0.006 |

Hay dos cosas en esta tabla que no cuadran. Al brazo de 4 bits le va peor con 1.5 MB (1.785)
que con 0.5 MB (1.728). Y cuatro de los ocho ganadores tienen un solo bloque, pero el
protocolo ajustó la tasa solo en la forma intermedia, así que se ejecutaron con una tasa
elegida para otra forma. En la celda de 4 bits con 1.5 MB, la forma de un bloque (384 × 1) se
ejecutó con 1e-2 y dio 2.399.

**Seguimiento, no fijado de antemano.** Lo escribimos después de ver la tabla anterior:
`src/followup.py` le da a la forma de un bloque de cada celda su propia tasa (con la misma
rejilla y la misma regla), y luego las semillas 1 y 2 con su mejor tasa. Cada celda se queda
con el ganador, de los dos, que tenga la pérdida más baja en la mitad de ajuste.

| Presupuesto | Brazo | Ganador | Forma, tasa | Pérdida | Cambio |
|---|---|---|---|---|---|
| 0.5 MB | ternario | sin cambios | 288 × 1, 1e-2 | 1.723 ± 0.041 | |
| | 4 bits | un bloque | 192 × 1, 3e-3 | **1.718** ± 0.006 | −0.010 |
| | 2 bits | un bloque | 256 × 1, 3e-3 | 1.759 ± 0.007 | −0.190 |
| | 16 bits | sin cambios | 96 × 2, 1e-2 | 1.779 ± 0.008 | |
| 1.5 MB | ternario | sin cambios | 608 × 1, 3e-3 | **1.617** ± 0.007 | |
| | 4 bits | un bloque | 384 × 1, 3e-3 | 1.648 ± 0.005 | −0.137 |
| | 2 bits | un bloque | 480 × 1, 1e-3 | 1.695 ± 0.009 | +0.004 |
| | 16 bits | sin cambios | 224 × 1, 3e-3 | 1.672 ± 0.006 | |

(El ganador de 2 bits con 1.5 MB pasó a 1e-3, que superó a 3e-3 en la mitad de ajuste por
0.002 con la semilla 0 y luego quedó 0.004 peor en la mitad de medición. Los cambios de aquí, y los costos
de abajo, se calculan antes de redondear las pérdidas.)

Lo que le costó el redondeo a cada modelo float, el mismo modelo antes y después (mitad de
medición, media de tres semillas):

| Presupuesto | Brazo (ganador del seguimiento) | Antes de redondear | Después | Costo |
|---|---|---|---|---|
| 0.5 MB | 4 bits | 1.713 | 1.718 | 0.006 |
| | 2 bits | 1.661 | 1.759 | 0.098 |
| 1.5 MB | 4 bits | 1.646 | 1.648 | 0.002 |
| | 2 bits | 1.634 | 1.695 | 0.061 |

Lo que esto muestra:

- **Con 1.5 MB el modelo ternario gana con los dos protocolos**: por 0.031 nats frente al
  mejor float redondeado (4 bits), 0.055 frente al float de 16 bits y 0.078 frente a 2 bits.
  La ventaja sobre 4 bits con el protocolo fijado de antemano, 0.168, se debía sobre todo a
  una línea base mal ajustada: darle a una sola forma su propia tasa le quitó 0.137.
- **Con 0.5 MB, ternario y 4 bits empatan.** Después del seguimiento, 4 bits va por delante
  por 0.005, pero las tres semillas del brazo ternario van de 1.688 a 1.768. Volver a
  entrenar la semilla 0 en la GPU dio 1.704, frente a 1.688 la primera vez
  (`results/export.json`, `base`): el entrenamiento en MPS no es exactamente repetible, así
  que parte de esa variación viene del hardware, no de la semilla.
- **Redondear a 4 bits después del entrenamiento es casi gratis** aquí (de 0.002 a 0.007
  nats); **redondear a 2 bits no lo es** (de 0.03 a 0.19). El modelo float del brazo de 2
  bits con 0.5 MB era el mejor modelo de la celda antes de redondear (1.661), y el redondeo
  le costó 0.098.
- **La forma y la tasa importan más que el formato.** Con la tasa ajustada, las tres formas
  de una celda abarcan de 0.18 a 0.65 nats, más que cualquier diferencia entre los ganadores
  de los brazos después del seguimiento (0.08 como máximo).

Lo que no muestra. Estos modelos ven de 0.9 a 15 caracteres por parámetro, muchos menos que
los modelos reales; Ouyang et al. ([arXiv:2411.17691](https://arxiv.org/abs/2411.17691),
2024) encontraron que usar pocos bits perjudica más cuanto más se entrena un modelo, y
ParetoQ (Liu et al., [arXiv:2502.02631](https://arxiv.org/abs/2502.02631), 2025) encuentra un
cambio entre 2 y 3 bits: con 3 bits o más, el entrenamiento mantiene el modelo cerca del
modelo float; con 2 o menos, sus representaciones cambian mucho. Un corpus, un número de
pasos, dos presupuestos, tres semillas. La forma más profunda nunca tuvo su propia tasa. Los
brazos redondeados conservan activaciones en float. Medimos la pérdida, no la velocidad: para
ejecutarse rápido, un archivo de 1.6 bits necesita un kernel que desempaquete los códigos,
como el código de CPU y GPU publicado con el modelo abierto BitNet b1.58 2B4T
([arXiv:2504.12285](https://arxiv.org/abs/2504.12285), 2025).

## 2 · La conversión a bf16 al exportar

El archivo de un modelo ternario contiene códigos, no latentes. Sahai et al.
([arXiv:2610.07853](https://arxiv.org/abs/2610.07853), 2026) encontraron que las herramientas
de exportación de BitNet b1.58 2B4T, Falcon-E y BitCPM convierten los latentes a **bf16**
antes de sacar los códigos. bf16 es un float de 16 bits con el intervalo de float32 pero solo
8 bits significativos. Un latente apenas por encima del umbral 0.5 · g puede caer justo en
él, y `round` envía una mitad exacta al vecino par, 0. En sus checkpoints, entre el 0.83 y el
1.77% de los códigos no coinciden; después de un fine-tuning con una tasa baja, la conversión
deshizo la mayor parte (la exactitud en GSM8K, los problemas de matemáticas escolares del
módulo 22, pasó del 58.79% al 0.78% en Falcon-E-1B).

Nuestros modelos ternarios, exportados de las dos maneras (`src/matched.py`, todas las
ejecuciones ternarias):

| Modelo | Códigos | Cambiados por la conversión a bf16 | Justo en el umbral en bf16 | Cambio en la pérdida |
|---|---|---|---|---|
| 0.5 MB, tres semillas | 995,328 | de 1,255 a 1,566 (de 0.13 a 0.16%) | de 2,530 a 3,051 | menos de 0.001 |
| 1.5 MB, tres semillas | 4,435,968 | de 5,420 a 6,028 (de 0.12 a 0.14%) | de 10,318 a 10,422 | menos de 0.001 |

Después de un entrenamiento normal, la conversión cambia poco. Luego `src/export.py` ajusta
el modelo ternario de 0.5 MB con tiny-shakespeare, un texto que nunca vio, durante 200 pasos
con cuatro tasas constantes (AdamW, sin weight decay, el decaimiento de pesos), y exporta dos
veces.

![Parte de los cambios de código del fine-tuning que deshace la conversión a bf16, y lo que ganó el fine-tuning según la exportación](figures/export.png)

| Tasa | Códigos cambiados (exportación fp32) | Deshechos por la exportación bf16 | Desplazamiento de los latentes, mediana (pasos de bf16) | Pérdida en Shakespeare, exportación fp32 | exportación bf16 |
|---|---|---|---|---|---|
| (antes) | | | | 3.346 | 3.349 |
| 1e-6 | 1,614 | 629 (39.0%) | 0.33 | 3.228 | 3.237 |
| 1e-5 | 10,916 | 766 (7.0%) | 2.6 | 2.754 | 2.754 |
| 1e-4 | 45,751 | 389 (0.9%) | 12.3 | 2.041 | 2.041 |
| 1e-3 | 128,019 | 667 (0.5%) | 38.7 | 1.807 | 1.806 |

Cuanto menor es la tasa, mayor es la parte deshecha: con 1e-6 el latente mediano se mueve un
tercio de un paso de bf16, y la conversión revierte el 39% de los cambios de código. La
pérdida apenas lo nota (3.228 frente a 3.237): en este modelo pequeño los embeddings, las
normalizaciones y los sesgos siguen en float y absorben gran parte de lo que gana el
fine-tuning. En los modelos de Sahai et al. casi todos los pesos son códigos ternarios, y
quizá por eso ellos vieron un colapso y nosotros no; no lo probamos. El arreglo que ellos
probaron es simple: escribir los códigos que calcula el cuantizador del entrenamiento, a
partir de los latentes en fp32.

## 3 · La caché KV a mano

El módulo 07 midió lo que un modelo guarda por cada token pasado: una clave y un valor por
capa y por cabeza de clave. SmolLM2-360M tiene 32 capas y 5 cabezas de clave de 64 canales:
32 × 2 × 5 × 64 × 2 bytes = 40 960 bytes por token en bf16, unos 335 millones de bytes con
8 192 tokens, casi la mitad de los 724 MB de los pesos. Redondear la caché reduce eso.

`src/kvquant.py` escribe una caché que redondea lo que guarda el modelo, con la regla afín
del módulo 23 en grupos de 64, escrita de nuevo con operaciones de MLX (una prueba la compara
con `mx.quantize` bit a bit con 2, 3, 4 y 8 bits). Dos disposiciones:

- **por token**: un grupo son los 64 canales de un token en una cabeza;
- **por canal**: un grupo son 64 tokens de un canal.

KIVI (Liu et al., [arXiv:2402.02750](https://arxiv.org/abs/2402.02750), 2024) redondea las
claves por canal y los valores por token, porque las claves llevan unos pocos canales
grandes. La tercera opción es una **rotación**: multiplicar las claves y los valores por una
matriz ortogonal R de 64 × 64 antes de redondear, y por Rᵀ después. Las puntuaciones de
atención no cambian, porque (qR)(kR)ᵀ = qkᵀ, pero cada canal de kR mezcla los 64 canales de k,
así que un canal grande se reparte entre todos. Usamos una matriz de Hadamard aleatoria
(entradas ±1 / 8, filas multiplicadas por signos aleatorios), como hace QuaRot (Ashkboos et
al., [arXiv:2404.00456](https://arxiv.org/abs/2404.00456), 2024).

Los pesos no se tocan; los valores van siempre por token; la perplejidad es la del módulo 23
(32 736 tokens). Cada consulta atiende a claves y valores redondeados, incluidos los suyos,
lo que es más estricto que KIVI, que conserva los tokens recientes con precisión completa.

![Perplejidad según los bits en cuatro configuraciones, y los canales de una cabeza de clave antes y después de la rotación](figures/kv_hand.png)

| Bits | Claves por canal | por canal, con rotación | Claves por token | por token, con rotación |
|---|---|---|---|---|
| 16 (intacto) | 16.08 | | | |
| 8 | 16.08 | 16.08 | 16.10 | 16.08 |
| 4 | 16.36 | 16.30 | 17.14 | 16.45 |
| 3 | 17.57 | 17.32 | 24.50 | 18.51 |
| 2 | 44.45 | 101.93 | 562.46 | 65.07 |

- 8 bits no cuestan nada; 4 bits cuestan un 2% por canal y un 7% por token.
- **El precipicio está entre 3 y 2 bits** en todas las configuraciones: con 2 bits la
  perplejidad es 2.8 veces la del modelo intacto en el mejor caso, y 35 veces en el peor.
- Sin la rotación, las claves por canal superan a las claves por token con cualquier número
  de bits.
- La rotación ayuda mucho a las claves por token (de 562 a 65 con 2 bits), y un poco a las
  claves por canal con 3 y 4 bits. Con 2 bits **perjudica** a las claves por canal (de 44 a
  102). No lo esperábamos. Una conjetura, sin probar: por canal, los canales grandes ya
  tienen su propia escala, y la rotación reparte los valores grandes de cada token entre
  todos los canales, así que los picos de un token a otro caen ahora en el grupo de cada
  canal.
- En 11 de las 32 capas, alguna cabeza de clave tiene un canal cuyo mayor |k| es al menos 5
  veces el del canal mediano (8.64 como máximo, capa 0). Después de la rotación, la peor
  proporción es 2.04 (capa 29).

TurboQuant (Zandieh et al., [arXiv:2504.19874](https://arxiv.org/abs/2504.19874), 2025)
también rota, luego usa un cuantizador escalar ajustado a la distribución rotada, y reporta
que no hay pérdida de calidad con 3.5 bits por canal. SPECTRA (Zhang et al.,
[arXiv:2608.07915](https://arxiv.org/abs/2608.07915), 2026) pone nombre al precipicio de los
2 bits y reparte los bits de forma desigual después de su propia rotación.

## 4 · Al estilo de la biblioteca: la caché cuantizada de mlx-lm

mlx-lm trae una caché que guarda enteros:

```python
from mlx_lm.models.cache import QuantizedKVCache
cache = [QuantizedKVCache(group_size=64, bits=4) for _ in model.layers]
logits = model(tokens, cache=cache)
# or, when generating: stream_generate(model, tok, prompt, kv_bits=4, kv_group_size=64)
```

Cuantiza las claves y los valores por token con `mx.quantize` y calcula la atención con
`mx.quantized_matmul`, sin reconstruir los floats. Es la disposición por token de la sección
3 sin rotación, así que las dos deberían coincidir; la diferencia viene de la aritmética de
los kernels. (Una trampa: mlx-lm envía por este camino de enteros cualquier objeto de caché
con un atributo `bits`, así que nuestra caché hecha a mano llama a su campo `n_bits`.)

![Perplejidad de la biblioteca frente a la versión a mano, y tamaño de la caché según el contexto](figures/kv_mlx.png)

| Caché | A mano | mlx-lm | Bytes con 1,024 / 4,096 / 8,192 tokens |
|---|---|---|---|
| bf16 | 16.083 | 16.083 | 40.0 / 160.0 / 320.0 MiB |
| 8 bits | 16.099 | 16.099 | 21.3 / 85.0 / 170.0 MiB |
| 4 bits | 17.136 | 17.143 | 11.3 / 45.0 / 90.0 MiB |
| 3 bits | 24.500 | 24.431 | |
| 2 bits | 562.46 | 574.67 | 6.3 / 25.0 / 50.0 MiB |

Los bytes son el `nbytes` de cada caché después de un prompt de esa longitud (1 MiB = 2²⁰
bytes; la figura escribe "MB"). Una caché de 4 bits guarda 4 bits más una escala y un sesgo en bf16 por cada 64
valores: 4.5 / 16 = 0.28 de los bytes de bf16, exactamente lo que indica `nbytes`.

Las dos columnas coinciden con una diferencia del 0.04% con 4 bits y del 0.3% con 3; con 2
bits difieren en un 2.2%, donde pequeñas diferencias aritméticas mueven una perplejidad
que ya se ha disparado.

Velocidad, después de un prompt de 4 096 tokens, 64 tokens con decodificación voraz
("greedy"), mediana de tres: caché bf16, 72.1 tokens por segundo; 8 bits, 67.4; 4 bits, 68.9.
Con 4 096 tokens la caché (160 MiB) es pequeña al lado de los pesos, así que una caché más
pequeña ahorra poca lectura; lo que se gana es memoria, que deja sitio a contextos más largos
o a más peticiones. Una de las ejecuciones de 4 bits marcó 124.4, frente a 67.5 y 68.9 en las
otras; la máquina estaba compartida, así que toma las velocidades como aproximadas.

## Lo que esperábamos y lo que pasó

Escrito el 2026-10-19, antes de cualquier ejecución de los cuatro scripts (P1 a P6 evalúan el
protocolo fijado de antemano; el seguimiento cambia P1 y P2 como se indica):

| | Expectativa | Resultado | |
|---|---|---|---|
| P1 | ternario supera a 2 bits por ≥ 0.10 nats con los dos presupuestos | 0.226 con 0.5 MB, 0.075 con 1.5 MB (seguimiento: 0.036, 0.078) | fallida |
| P2 | ternario supera a 4 bits por ≥ 0.02 con los dos presupuestos | 0.005 con 0.5 MB, 0.168 con 1.5 MB (seguimiento: −0.005, 0.031) | fallida |
| P3 | ternario supera a 16 bits con los dos presupuestos | por 0.056 y 0.055 | cumplida |
| P4 | redondear cuesta < 0.03 con 4 bits y > 0.30 con 2 bits | de 0.004 a 0.007 con 4 bits; de 0.034 a 0.191 con 2 bits | fallida (la mitad de los 2 bits) |
| P5 | con la tasa ajustada, las formas abarcan ≥ 0.05 nats en al menos la mitad de las celdas | de 0.18 a 0.65 en las ocho | cumplida |
| P6 | la mejor tasa del ternario ≥ la del brazo de 16 bits con los dos presupuestos | iguales en los dos (1e-2, 3e-3) | cumplida, por empate |
| P7 | la conversión a bf16 cambia < 0.5% de los códigos y mueve la pérdida < 0.005 | de 0.12 a 0.16%; menos de 0.001 | cumplida |
| P8 | la conversión deshace > 50% de los cambios de código de un fine-tuning con 1e-6, < 10% con 1e-4 | 39.0% y 0.9% | fallida |
| P9 | KV por canal: con 8 bits, menos de un 1% de diferencia; con 4 bits, menos de un 5% | 0.01% y 1.7% | cumplida |
| P10 | con 2 bits, sin rotación, la perplejidad crece a más del doble con las dos disposiciones | 2.8 y 35 veces | cumplida |
| P11 | las claves por canal superan a las claves por token con 4, 3 y 2 bits | sí en los tres casos | cumplida |
| P12 | la rotación baja la perplejidad por token con 3 y 2 bits y reduce la brecha | de 24.5 a 18.5, de 562 a 65 | cumplida |
| P13 | alguna capa ≥ 5× antes de la rotación; < 2× en todas las capas después | 8.64 antes; 2.04 en la capa 29 después | fallida, por poco |
| P14 | mlx-lm difiere menos de un 0.5% de la regla a mano con cualquier número de bits | 0.0, 0.04, 0.3, 2.2% | fallida con 2 bits |
| P15 | caché de 4 bits = 0.28 de los bytes de bf16 | 0.28125 con las tres longitudes | cumplida |
| P16 | la velocidad de decodificación con la caché de 4 bits difiere menos de un 20% de la de bf16 | 4% más lenta | cumplida |

Diez cumplidas, seis fallidas. No esperábamos que el punto débil fuera el protocolo fijado de
antemano, ni que la rotación perjudicara a las claves por canal con 2 bits.

## Ejecútalo

```bash
cd modules/28-fewer-bits-trained-in/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| El código y los pesos entrenados del char-GPT del módulo 04 | 2.5 MB | guardados en el repositorio: `../04-attention-transformer/` |
| wikitext-103, primeros 20 000 000 de caracteres | unos 12 MB leídos de un archivo de 157 MB | `~/.cache/huggingface/mlcourse/`; se reutiliza si un módulo anterior guardó en la caché un trozo más largo del mismo archivo (en este Mac hay uno de 21.5 millones de caracteres) |
| SmolLM2-360M-Instruct (solo el tokenizador) | unos pocos MB | caché de Hugging Face; el módulo 05 ya lo descargó |
| `mlx-community/SmolLM2-360M-Instruct` (bf16, disposición de MLX) | 724 MB | caché de Hugging Face; el módulo 23 ya lo descargó |
| wikitext-103, primeros 2 grupos de filas (row groups) | 0.37 MB | `~/.cache/huggingface/mlcourse/`; los módulos 11, 12 y 23 ya los descargaron |

**La protección del portátil.** Todos los scripts importan `src/common.py` antes que torch. Ese
archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`:
la GPU de Apple puede tomar como mucho 5.92 GB en este Mac de 16 GB, y una ejecución que
supera ese tope se detiene con un error en lugar de empujar el Mac al swap. MLX no tiene un
tope así, por lo que los scripts de MLX solo miden. La sección 1 entrena 89 modelos;
`src/matched.py` entrena 4.5 minutos como máximo por llamada, luego pausa la ejecución en
curso (modelo, optimizador y paso guardados fuera del repositorio) y termina; la siguiente
llamada la reanuda. Una prueba comprueba, en la CPU, que una ejecución pausada y reanudada
termina con los mismos pesos que una sin interrupciones.

| Script | Minutos | Pico de RSS | Pico de GPU |
|---|---|---|---|
| `src/matched.py`, 61 ejecuciones en 17 tramos | 65.8 en total, tramo más largo 4.22 | 0.69 GB | 2.21 GB (driver de MPS) |
| `src/followup.py`, 28 ejecuciones más en 8 tramos | 25.5 en total, tramo más largo 4.10 | 0.63 GB | 2.21 GB (driver de MPS) |
| `src/export.py` | 1.07, más alrededor de 1 para entrenar una vez su modelo base (queda en caché) | 0.63 GB | 1.07 GB (driver de MPS) |
| `src/kv_hand.py` | 1.37 | 1.17 GB | 2.03 GB (pico propio de MLX) |
| `src/kv_mlx.py` | 1.38 | 1.23 GB | 2.14 GB (pico propio de MLX) |

De los campos `guard` y `chunks` de cada archivo de resultados.

Medido en un Apple M5 con 16 GB, torch 2.14.1, MLX 0.32.4, mlx-lm 0.32.2, mientras otros
trabajos compartían la máquina.

Cada script imprime sus números, escribe `results/<name>.json` y, con `--figures`, vuelve a
dibujar su figura. `matched.py` y `followup.py` se ejecutan en tramos de 4.5 minutos como
máximo: vuelve a llamar a cada uno hasta que imprima `done` (unos 66 y 26 minutos de
entrenamiento en un M5). `export.py` necesita `matched.json`; `kv_mlx.py` necesita
`kv_hand.json`.

```bash
uv run python src/matched.py
```

```bash
uv run python src/followup.py
```

```bash
uv run python src/export.py --figures
```

```bash
uv run python src/kv_hand.py --figures
```

```bash
uv run python src/kv_mlx.py --figures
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
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar, y
todos se ejecutan en la CPU en segundos.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_bitlinear.py`**: escribe los códigos ternarios con absmean y el truco
  straight-through; comprueba el gradiente; redondea a ternario el char-GPT entrenado del
  módulo 04, después del entrenamiento, y mira cuánto cuesta. La prueba compara tus códigos
  con `src/bitlinear.py`.
- **(b) `exercise_b_bytes.py`**: cuenta los bytes de un modelo en cada brazo y encuentra la
  anchura que llena 1.5 MB. La prueba compara tu recuento con `src/matched.py` y con los
  parámetros reales del modelo.
- **(c) `exercise_c_kv_layout.py`**: construye una matriz de Hadamard; redondea claves
  inventadas con dos canales grandes, por token y por canal, con y sin la rotación. La prueba
  comprueba las disposiciones y la rotación.

## Pruebas

```bash
uv run pytest
```

Veintiuna pruebas, menos de 10 segundos. Comparan nuestras soluciones con los scripts, la regla KV
a mano con `mx.quantize` bit a bit, una ejecución pausada y reanudada con una sin
interrupciones, los resultados guardados en el repositorio con el presupuesto del portátil y
el protocolo, y el explorable con los resultados.

## Para ir más lejos

- ParetoQ (Liu et al., [arXiv:2502.02631](https://arxiv.org/abs/2502.02631), 2025) compara
  1, 1.58, 2, 3 y 4 bits con una sola receta de entrenamiento, hasta miles de millones de
  parámetros.
- BitNet (Wang et al., [arXiv:2310.11453](https://arxiv.org/abs/2310.11453), 2023) introdujo
  BitLinear con pesos de 1 bit; b1.58 añadió el cero.
- Ejecuta la sección 1 durante más tiempo: 20 o 200 caracteres por parámetro, donde Ouyang et
  al. predicen que usar pocos bits pierde más. Antes, fija de antemano el cruce que esperas.
- Ajusta el modelo ternario con 1e-6 y con los embeddings, las normalizaciones y los sesgos
  congelados, para que solo puedan moverse los códigos, y exporta de las dos maneras.
- Rota las claves por canal solo en las capas cuya proporción de valores atípicos supera 5, y
  mira si desaparece la pérdida de calidad con 2 bits de la sección 3.

## Punto de control: ahora deberías poder…

- escribir BitLinear y decir por qué necesita el estimador straight-through;
- contar en bytes el archivo de un modelo, y decir por qué "1.58 bits" es una afirmación sobre el almacenamiento;
- decir por qué una comparación con el mismo tamaño ajusta la forma y la tasa de cada brazo;
- decir cómo una conversión a bf16 puede cambiar un código ternario, y cuándo importa;
- redondear una caché KV por token y por canal, y decir qué hace una rotación;
- comprobar la caché cuantizada de una biblioteca con tu propia regla.

## Siguiente

**La respuesta a la pregunta de este módulo.** Con 1.5 MB, el modelo que es ternario desde el
entrenamiento superó al mejor float redondeado (4 bits) por 0.031 nats; con 0.5 MB los dos
empataron; y en estos modelos pequeños redondear a 4 bits después del entrenamiento fue casi
gratis. La caché KV se rompe entre 3 y 2 bits, en todas las configuraciones.

**La ruta 8 de un vistazo.** *¿Cómo sacas más de un modelo entrenado, y cómo haces que sea más
barato de ejecutar?* El módulo 22 encontró que más tokens en tiempo de prueba daban más
exactitud, del 61.5% con una sola cadena voraz al 69.5% con un voto entre ocho muestras, con
rendimientos que bajan a medida que crece n. El módulo 34 encontró que las instrucciones
ajustadas ganaban de media entre 10.3 y 14.1 puntos en el conjunto de prueba, y que
puntuaban entre 8.4 y 10.1 puntos más alto en el de entrenamiento que en datos reservados. El
módulo 21 encontró que el lector le pone el techo al sistema: con el párrafo correcto cada
vez, SmolLM2 llega a un 37% de coincidencia exacta. El módulo 23 encontró que int8 reduce los
bytes a la mitad por 0.04 de perplejidad, mientras que 4 bits por fila la aumentan a más del
doble. La respuesta de este módulo está más arriba.

Así que, para sacar más de un modelo entrenado: gasta tokens en cada pregunta, ajusta las
palabras que van delante de ella, o dale el pasaje que le falta. Cada opción tiene un techo:
el voto solo puede elegir una respuesta que haya dado alguna muestra, el prompt ajustado
se sobrevalora en las preguntas con las que se ajustó, y el lector limita lo que puede añadir
la recuperación. Para que sea más barato: redondea los pesos a 8 bits casi gratis, o a 4 bits
en grupos por un costo que puedes medir; los pesos que son ternarios desde el entrenamiento
igualaron o superaron a un float redondeado con el mismo tamaño de archivo; y no redondees la
caché KV por debajo de 3 bits.

El [módulo 24](../24-reinforcement-learning/README.md) abre la ruta 9, que pregunta cómo
mejora un aprendiz sin etiquetas: con la recompensa, con un modelo de su mundo o con un
programa que comprueba su trabajo.

## Enlaces

- Ma et al., [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) (2024) · [BitNet b1.58 2B4T Technical Report](https://arxiv.org/abs/2504.12285) (2025)
- Wang et al., [BitNet: Scaling 1-bit Transformers for Large Language Models](https://arxiv.org/abs/2310.11453) (2023)
- Bengio, Léonard, Courville, [Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432) (2013)
- Liu et al., [ParetoQ: Improving Scaling Laws in Extremely Low-bit LLM Quantization](https://arxiv.org/abs/2502.02631) (2025)
- Veldanda, [Baseline Shape Decides the Verdict](https://arxiv.org/abs/2609.29397) (2026)
- Sahai, Raj, Srivastava, [Lost in the bf16 Cast](https://arxiv.org/abs/2610.07853) (2026)
- Ouyang et al., [Low-Bit Quantization Favors Undertrained LLMs](https://arxiv.org/abs/2411.17691) (2024)
- Liu et al., [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) (2024)
- Ashkboos et al., [QuaRot](https://arxiv.org/abs/2404.00456) (2024) · Zandieh et al., [TurboQuant](https://arxiv.org/abs/2504.19874) (2025) · Zhang et al., [SPECTRA](https://arxiv.org/abs/2608.07915) (2026)
- [MLX](https://github.com/ml-explore/mlx) · [mlx-lm](https://github.com/ml-explore/mlx-lm) · [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

## Notas de laboratorio

### Semillas

`train.py` llama a `seed_all(seed)` (Python, NumPy, torch) antes de construir
cada modelo; sus lotes salen de `torch.Generator().manual_seed(1000 + seed)`, así que dos
brazos con la misma semilla leen los mismos caracteres en el mismo orden. La rotación de la
sección 3 saca sus signos de NumPy con la semilla 0. La generación es voraz.
