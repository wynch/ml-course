<!-- i18n: source=README.md sha256=a4b2ce3a6ff0 -->
# Módulo 12: Características y diccionarios

El módulo 11 leía neuronas sueltas. Este módulo pregunta si las neuronas son lo que
conviene leer, y prueba la principal alternativa: un **autoencoder disperso** (SAE),
que reescribe cada activación como unas pocas direcciones escogidas de un gran
diccionario. A la pregunta de la ruta, este módulo le añade una advertencia: una unidad
que parece limpia puede deber su aspecto a la dispersión o a la función de activación, y
no a lo que aprendió el modelo. La sección 5 muestra cómo distinguirlo. El módulo tiene
cinco secciones, cada una con una figura y sus números al lado:

1. **Superposición de juguete**: ¿cuándo mete un modelo pequeño más características (features) que dimensiones tiene?
2. **Un SAE desde cero** sobre el GPT de caracteres del módulo 04: hasta qué punto reconstruye bien la capa, y qué se lee en sus latentes.
3. **Un SAE publicado, al estilo de la biblioteca**: GPT-2 small, capa 8, con SAELens y TransformerLens.
4. **Direccionamiento (steering) frente a prompt**: una demostración con SmolLM2-360M-Instruct.
5. **¿Neuronas o direcciones aleatorias?**: qué base conserva más con k números por capa, y cuánto de la respuesta da GELU sin haber aprendido nada.

Cada número que mide este módulo sale de un archivo JSON de
[`results/`](results/), escrito por el script que lo midió.

Este es el segundo módulo de la ruta 4, **Mirar por dentro**. Después, el
[módulo 13](../13-inside-vision-and-jepa/README.md) aplica las mismas herramientas a
modelos de visión: un canal de InceptionV1, neuronas de CLIP y un codificador JEPA.

**🕹 Interactivo:** [Características y diccionarios](../../explorables/12-features-and-dictionaries.html):
mueve la dispersión del modelo de juguete, recorre latentes del SAE y neuronas en bruto
según sus contextos principales, y mira qué latentes de GPT-2 se activan con un prompt.

**✅ Cuestionario:** [10 preguntas](../../quizzes/12.html): ponte a prueba cuando hayas ejecutado los scripts de las secciones 1 a 4.

## Objetivos

Al terminar podrás:

- entrenar el modelo de juguete de la superposición y decir qué cambia la dispersión;
- escribir un autoencoder disperso TopK y entrenarlo con las activaciones de una capa;
- medir un SAE: varianza explicada, L0, latentes muertos y la pérdida cuando su salida sustituye a la capa;
- cargar un SAE publicado con SAELens, y a mano desde su archivo de pesos;
- sumar un vector de direccionamiento durante la generación, y decir por qué una puntuación de sentimiento por sí sola no puede juzgarlo;
- comparar neuronas con direcciones aleatorias bajo top-k, frente a una copia sin entrenar y un control nulo GELU;
- decir qué puede mostrar y qué no cada una de estas herramientas.

## Preparación

Necesitas el GPT de caracteres del módulo 04, SmolLM2-360M y su evaluador de sentimiento
del módulo 05, y GPT-2 small con un SAE publicado, que se descargan en la primera
ejecución. La misma protección del portátil que en el módulo 11 limita la memoria de la
GPU; el script más lento, `sae.py`, tarda menos de cuatro minutos. Puedes leer la lección
sin ejecutar nada. Qué descargar, los tiempos y la memoria están en
[Ejecútalo](#ejecútalo); la protección, las versiones fijadas de las herramientas y la
comparación de MPS con la CPU están en las [notas de laboratorio](#notas-de-laboratorio).

## 1 · Superposición de juguete

El modelo de juguete de Elhage et al., [Toy Models of
Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
(2022). Tiene *n* características y solo *m* < *n* dimensiones donde guardarlas:

```
h  = W x                  # squeeze n features into m dimensions
x' = ReLU(Wᵀ h + b)       # read the n features back out
loss = Σᵢ Iᵢ (xᵢ − x'ᵢ)²   # Iᵢ: how much feature i matters
```

Cada característica es cero con probabilidad S, la **dispersión**, y si no, uniforme en
[0, 1]. La columna Wᵢ es la dirección que el modelo le da a la característica i. Una
característica cuenta como conservada cuando ‖Wᵢ‖ > 0.5, y como que comparte dirección cuando
las columnas de las demás se proyectan sobre la suya (Σⱼ≠ᵢ (Ŵᵢ·Wⱼ)² > 0.1).
`src/toy.py` entrena dos configuraciones con diez dispersiones, tres semillas cada una, y
se queda con la semilla de menor pérdida:

- **A**: 20 características en 5 dimensiones, importancia 0.7ⁱ (la configuración principal del artículo);
- **B**: 5 características en 2 dimensiones, importancia 0.9ⁱ, para que todas las direcciones quepan en la página.

![Superposición de juguete: W^T W, normas de las características y direcciones en 2D con S = 0 y S = 0.999](figures/toy_superposition.png)

| S | A: conservadas (de 20) | A: de esas, las que comparten dirección | B: conservadas (de 5) |
|---|---|---|---|
| 0 | 5 | 0 | 2 |
| 0.5 | 6 | 2 | 4 |
| 0.7 | 7 | 4 | 4 |
| 0.8 | 8 | 6 | 4 |
| 0.9 | 9 | 8 | 4 |
| 0.95 | 10 | 10 | 5 |
| 0.97 | 11 | 11 | 5 |
| 0.99 | 12 | 12 | 5 |
| 0.995 | 12 | 12 | 5 |
| 0.999 | 13 | 13 | 5 |

Con características densas (S = 0), cada modelo conserva exactamente tantas como
dimensiones tiene, cada una en su propio eje, y descarta el resto: Wᵀ W son cinco puntos
en la diagonal. A medida que las características se vuelven más raras, el modelo conserva
más características que dimensiones tiene. Comparten direcciones, y la ReLU recorta la mayor
parte de la interferencia, porque dos características raras rara vez se activan a la vez.
Con S = 0.999, la configuración A conserva 13 características en 5 dimensiones, y la B
coloca sus 5 características en forma de pentágono en 2.

**Qué muestra esto, y qué no.** Muestra que una lectura con ReLU *puede* guardar más
características dispersas que dimensiones tiene, y que la dispersión fija cuántas. Es un
juguete con características inventadas e independientes. No dice nada sobre si un modelo
de lenguaje entrenado hace esto. El ensayo de Goodfire [Neural
networks are already clean](https://already-clean.goodfire.com/) (Cammarata,
2026) no le encuentra fallos al juguete, pero discute ese paso: sostiene que las redes
reales reutilizan lo que las características comparten, en vez de amontonar
características sin relación. La página de concepto *Superposition* de la wiki del curso
enumera los sentidos de la palabra y dónde se separan el ensayo y el artículo del modelo
de juguete.

Para entrenar en vivo un modelo de juguete y un SAE en el navegador, mira la página de
investigación [Interpretability](../../research/interp.html#superposition).

## 2 · Un autoencoder disperso, desde cero

Si una capa guarda más características que neuronas tiene, una neurona mezclará varias.
Un **autoencoder disperso** intenta separarlas. Convierte una activación x en un código z
ancho y casi todo ceros, y luego reconstruye x a partir de él:

```
z  = TopK(ReLU(W_enc (x − b_pre) + b_enc))   # 2,048 latents; keep the k largest, zero the rest
x' = W_dec z + b_pre                         # each column of W_dec has norm 1
```

Cada columna de W_dec es una entrada del diccionario. Un **latente** es una entrada de z:
la esperanza es que cada latente se active por una sola cosa.

El diccionario no es un hecho fijo del modelo. Paulo y Belrose
([2025](https://arxiv.org/abs/2501.16615)) entrenaron SAE que solo se diferenciaban en
la semilla aleatoria: en una capa de Llama 3 8B, dos SAE de 131K latentes compartían solo
cerca del 30% de sus características, y los SAE TopK dependían de la semilla más que los
L1. Lee un diccionario como una forma útil de dividir la capa, no como la lista propia
del modelo.

**TopK, no L1.** La receta más antigua añade a la pérdida una penalización L1 sobre z.
TopK (Gao et al., [Scaling and evaluating sparse
autoencoders](https://arxiv.org/abs/2406.04093), 2024) conserva en cambio los k valores
más grandes. Lo elegimos por dos razones: k *es* el L0 (latentes activos por entrada),
así que un solo mando fija la dispersión directamente; y nada empuja hacia cero los
valores conservados, cosa que una penalización L1 sí hace, a costa de la reconstrucción.

`src/sae.py` pone un hook en la entrada de `blocks[1].mlp.proj`, en el GPT de caracteres
del módulo 04: las 512 neuronas post-GELU del bloque 1, la capa que leyó el módulo 11. Las
registra en cada carácter de la división de entrenamiento (1 003 776 caracteres) y entrena
un SAE por cada k de {8, 16, 32, 64}: 2 048 latentes, Adam a 10⁻³, 2 000 pasos de
4 096 caracteres. Todos los números de abajo salen de la división de validación (111 488
caracteres), con la que no entrenaron ni el módulo 04 ni el SAE. Ejecutado por segunda vez
en el mismo Mac, `sae.py` dio los mismos números hasta la última cifra; con otro chip u
otra versión de torch puede que no.

Para probar qué conserva el SAE, un hook sustituye las 512 neuronas por la reconstrucción
del SAE, y `mlp.proj` trabaja con eso. Dos líneas base las sustituyen por su media de
entrenamiento, o por ceros.

![Métricas del SAE: varianza explicada frente a L0, pérdida del carácter siguiente con el SAE insertado y frecuencias de activación de los latentes](figures/sae_metrics.png)

| | Varianza explicada | L0 | Latentes muertos (de 2,048) | Pérdida del carácter siguiente (nats) | Brecha de pérdida cerrada |
|---|---|---|---|---|---|
| Modelo intacto | | | | 1.724 | |
| SAE, k = 8 | 96.0% | 8 | 1,064 | 1.741 | 94.6% |
| SAE, k = 16 | 97.7% | 16 | 697 | 1.734 | 96.8% |
| **SAE, k = 32** | **98.7%** | **32** | **274** | **1.729** | **98.4%** |
| SAE, k = 64 | 99.1% | 64 | 5 | 1.727 | 99.2% |
| Neuronas sustituidas por su media | | | | 2.042 | 0% |
| Neuronas sustituidas por ceros | | | | 2.015 | |

La "brecha de pérdida cerrada" es (ablación con la media − SAE) / (ablación con la media −
intacto). Un latente muerto no se activa nunca en el texto de validación. Un k pequeño deja
muchos latentes muertos: con k = 8, más de la mitad no se activa nunca. Gao et al. añaden
una pérdida auxiliar (AuxK) que entrena a los latentes muertos con el error que dejan los
vivos; este script no lo hace, así que los recuentos de muertos son lo que da TopK sin más.

¿Por qué medir la brecha frente a la media y no frente a ceros? Los artículos usan las
dos. La elección mueve un poco la puntuación: aquí los ceros dañan menos (2.015 frente a
2.042 nats), así que la brecha es más pequeña y más difícil de cerrar. Frente a ceros, el
SAE de k = 32 cierra el 98.3% de la brecha, no el 98.4%.

**Desde 2024.** TopK sin más ya no es la receta más nueva. BatchTopK
([Bussmann et al., 2024](https://arxiv.org/abs/2412.06410)) conserva los k × lote valores
más grandes de un lote (batch) entero, así que una entrada puede usar más latentes que
otra. Los SAE Matryoshka ([Bussmann et al.,
2025](https://arxiv.org/abs/2503.17547)) entrenan a la vez diccionarios anidados, de modo
que los pequeños tienen que reconstruir la entrada por sí solos; dieron mejores
resultados con sondas dispersas (sparse probing) y menos "feature absorption" (absorción de
características: una característica amplia engullida por otras más estrechas), con un pequeño costo en la reconstrucción. SAEBench ([Karvonen et al.,
2025](https://arxiv.org/abs/2503.09532)) encontró que mejorar la varianza explicada o el
L0, los números de la tabla de arriba, no significa de forma fiable que el SAE sirva mejor
en la práctica.

El resto de esta sección lee el SAE de k = 32. De sus latentes, 1 505 se activan en al
menos el 0.1% de los caracteres de validación. A esos los llamamos **vivos**.

**Cinco latentes y cinco neuronas.** No están elegidos a mano: baraja los latentes vivos
con `numpy.random.default_rng(0)` y toma los cinco primeros. La misma regla escoge cinco
de las 512 neuronas (todas están vivas). Para cada unidad, los diez caracteres de
validación más fuertes, separados por al menos 24 caracteres:

![Contextos principales de cinco latentes del SAE y cinco neuronas en bruto de la misma capa](figures/sae_features.png)

| Unidad | Se activa en | Sus diez caracteres más fuertes, leídos a ojo |
|---|---|---|
| latente 1274 | 0.37% de los caracteres | `t` después de `ha`: `that`, `what`, `hath` (los diez) |
| latente 1557 | 2.1% | `a` después de `w` (`twa`, `swa`, `backwa`), y dos veces `n` (`tawn`, `frown`) |
| latente 686 | 0.97% | `h` después del prefijo `be` (`behind`, `beheld`), o al empezar la palabra que sigue a `you` o `thou` (`have`, `here`) |
| latente 1415 | 1.9% | la letra que sigue a una `k` inicial de palabra: `kn` ocho veces (`I know`, `I knew`), `ke` dos veces |
| latente 1391 | 0.51% | `a` después de una `f` inicial de palabra (`face`, `father`, `fault`), una vez en `affable` |
| neurona 63 | 30% | `c` al empezar una palabra después de una coma (nueve) o de un punto y coma (una) |
| neurona 464 | 40% | un espacio después de una palabra (a menudo una que acaba en `m`), o `g` al empezar la palabra que sigue a `is` o `you` |
| neurona 109 | 41% | una letra hacia el final de una palabra larga (`Itali·a`, `executi·n`, `petiti·o`) |
| neurona 339 | 40% | `m` en `seem` (cinco) y `r` después de `e` (`shoulder`, `laughter`, `preserve`; cinco) |
| neurona 285 | 28% | `R` en el nombre `KATHARINA`, los diez |

**Latentes frente a neuronas, con reservas.** A ojo, cuatro de los cinco latentes se leen
como un patrón ortográfico cada uno, y el latente 686 como una letra en dos situaciones;
de las cinco neuronas, dos se leen como un patrón (63 y 285), una como dos (339), y dos
parecen mezcladas. Son diez unidades y un solo lector. Las tasas de activación son más
firmes: los latentes se activan en entre el 0.4% y el 2.1% de los caracteres; las neuronas,
en entre el 28% y el 41%. Los diez primeros de una neurona muestran una parte mínima de lo que hace; los
diez primeros de un latente muestran más.

Una comprobación automática, burda a propósito: para cada unidad, toma sus 50 caracteres de
validación más fuertes y pregunta qué proporción son el mismo carácter. En los 1 505
latentes vivos la mediana es 1.0, y el 75% de los latentes llega al menos a 0.9. En las 512
neuronas la mediana es 0.72, y el 31.2% llega al menos a 0.9. Esto mide un tipo muy
concreto de "una sola cosa" (la misma letra), no el significado.

**El control que le falta a esta sección.** El módulo 13 compara cada unidad con la misma
red con pesos aleatorios. Esta sección no. Heap et al.
([2025](https://arxiv.org/abs/2501.17727)) entrenaron SAE sobre transformers con pesos
aleatorios y encontraron que, en muchas configuraciones, sus latentes puntuaban más o menos
igual de bien que los de modelos entrenados, tanto en las comprobaciones automáticas de
interpretabilidad como en la reconstrucción. Así que una pureza mediana de 1.0 frente a
0.72 puede no necesitar entrenamiento alguno; no ejecutamos ese control.

## 3 · Un SAE publicado, al estilo de la biblioteca

Los SAE para modelos reales se entrenan con cientos de millones de tokens, y hay equipos
que los publican. [SAELens](https://github.com/jbloomAus/SAELens) los carga por su
nombre, y [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
ejecuta el modelo con puntos de hook con nombre, así que los dos encajan:

```python
sae = SAE.from_pretrained("gpt2-small-res-jb", "blocks.8.hook_resid_pre")
model = HookedTransformer.from_pretrained_no_processing("gpt2", center_writing_weights=True)
_, cache = model.run_with_cache(tokens, names_filter="blocks.8.hook_resid_pre")
z = sae.encode(cache["blocks.8.hook_resid_pre"])            # (batch, tokens, 24,576)
```

Este SAE (Joseph Bloom, 2024) lee el flujo residual de GPT-2 small antes del bloque
8: de 768 dimensiones a 24 576 latentes. Es del tipo más antiguo, un codificador ReLU
entrenado con una penalización L1, sobre 300 millones de tokens de OpenWebText. SAELens advierte de
que GPT-2 debe cargarse como cuando se entrenó el SAE: sin procesar los pesos, salvo lo que
pidan los metadatos del SAE (`center_writing_weights=True`). Así lo hacemos.

`src/gpt2_sae.py` pasa 512 filas de wikitext (un token BOS, de inicio de secuencia, más 127 tokens cada una)
por GPT-2 y codifica todas las posiciones después de BOS: 65 024 tokens.

| | Valor |
|---|---|
| L0, latentes activos por token | 73.3 |
| Varianza explicada | 82.5% |
| Pérdida del token siguiente, intacto | 4.093 nats |
| Pérdida del token siguiente, con la reconstrucción del SAE insertada en la capa 8 | 4.377 nats |
| Pérdida del token siguiente, con el residual puesto a cero en la capa 8 | 11.335 nats |
| Brecha de pérdida cerrada (frente a poner a cero) | 96.1% |
| Latentes que se activan al menos una vez en 65,024 tokens | 24,440 de 24,576 |

Nuestro SAE hecho a mano explicaba el 98.7% de su capa con 32 latentes; este explica el
82.5% con 73. Las capas son distintas (un flujo residual de anchura 768 en un modelo de 124
millones de parámetros frente a 512 neuronas de uno de 0.6 millones), y el texto también: el SAE se entrenó
con texto de la web, y le damos Wikipedia. La inserción cuesta 0.28 nats.

**Los latentes principales de cuatro prompts.** Para cada prompt, los cinco latentes con la
mayor activación en cualquier token, y sus páginas de Neuronpedia, donde cada latente tiene
muchos más contextos y una descripción automática:

![Los cinco latentes más fuertes de cada prompt, por token](figures/gpt2_sae.png)

| Prompt | Latente (token donde alcanza su máximo, activación) |
|---|---|
| The Eiffel Tower is located in the city of Paris. | [19941](https://www.neuronpedia.org/gpt2-small/8-res-jb/19941) (` E`, 62.3) · [2698](https://www.neuronpedia.org/gpt2-small/8-res-jb/2698) (` located`, 47.0) · [7703](https://www.neuronpedia.org/gpt2-small/8-res-jb/7703) (`iff`, 46.9) · [974](https://www.neuronpedia.org/gpt2-small/8-res-jb/974) (` Paris`, 43.9) · [6069](https://www.neuronpedia.org/gpt2-small/8-res-jb/6069) (`The`, 38.3) |
| `def add(a, b):` / `return a + b` | [9303](https://www.neuronpedia.org/gpt2-small/8-res-jb/9303) (espacio de la sangría, 73.0) · [14143](https://www.neuronpedia.org/gpt2-small/8-res-jb/14143) (` return`, 46.5) · [24198](https://www.neuronpedia.org/gpt2-small/8-res-jb/24198) (`):`, 42.4) · [4469](https://www.neuronpedia.org/gpt2-small/8-res-jb/4469) (` +`, 39.9) · [13031](https://www.neuronpedia.org/gpt2-small/8-res-jb/13031) (` b`, 39.9) |
| She was so happy that she started to cry. | [1986](https://www.neuronpedia.org/gpt2-small/8-res-jb/1986) (` so`, 60.3) · [21809](https://www.neuronpedia.org/gpt2-small/8-res-jb/21809) (` to`, 47.6) · [23063](https://www.neuronpedia.org/gpt2-small/8-res-jb/23063) (`She`, 39.6) · [17726](https://www.neuronpedia.org/gpt2-small/8-res-jb/17726) (` cry`, 32.0) · [20589](https://www.neuronpedia.org/gpt2-small/8-res-jb/20589) (` happy`, 29.0) |
| In 1912 the Titanic sank in the North Atlantic. | [3371](https://www.neuronpedia.org/gpt2-small/8-res-jb/3371) (` North`, 52.4) · [15223](https://www.neuronpedia.org/gpt2-small/8-res-jb/15223) (`In`, 47.0) · [1589](https://www.neuronpedia.org/gpt2-small/8-res-jb/1589) (` 1912`, 41.2) · [3567](https://www.neuronpedia.org/gpt2-small/8-res-jb/3567) (` Atlantic`, 38.7) · [12672](https://www.neuronpedia.org/gpt2-small/8-res-jb/12672) (` sank`, 28.6) |

Cada latente alcanza su máximo en un token del prompt (la figura). Sus diez contextos
principales en nuestros 65 024 tokens, por ejemplo:

- **1589** se activa con años de 1908 a 1914, los diez;
- **12672** con ` sink`, ` sunk`, ` sank`, ` sinking` (seis), y luego con ` torpedo` a menos de un sexto de eso;
- **17726** con ` sob`, ` weep` y ` Scream`, y luego, más débil, con tokens sin relación;
- **974** con ` Paris` dos veces; los ocho siguientes, todos por debajo de un sexto de su máximo, son sobre todo otros nombres de lugares (` Tokyo`, ` Mumbai`, los trozos de ` Versailles`), y ` Venus` dos veces.

Diez contextos de una muestra pequeña son una base escasa; las páginas de Neuronpedia
muestran cada latente en mucho más texto. El formato es
`https://www.neuronpedia.org/gpt2-small/8-res-jb/<index>`; comprobamos que la
página 1986 existe.

## 4 · Direccionamiento frente a prompt (una demostración)

Un **vector de direccionamiento** (steering vector) es una dirección que se suma al flujo
residual mientras el modelo genera. `src/steer.py` construye el tipo más simple sobre
SmolLM2-360M-Instruct: la salida media de `model.model.layers[16]` (promediada
sobre los tokens) con ocho frases positivas, menos la misma con ocho negativas. Su norma
es 64.4. En las cuatro peticiones, el residual del token mediano tiene ahí una norma de
257.5 (sin contar el primer token). Un forward hook (hook de la pasada hacia delante) suma 2× o 4× el
vector en cada posición, así que ×4 suma más o menos la longitud de un residual mediano.

Cinco condiciones, cuatro peticiones neutras, 48 tokens cada una con decodificación voraz (greedy):

- **plain** (sin nada): el prompt de sistema por defecto de la plantilla de chat;
- **prompt**: el prompt de sistema "Reply in an upbeat tone." ("Responde en un tono animado.");
- **steer ×2** y **steer ×4**: plain, más el vector en la capa 16;
- **random ×4** (aleatorio): plain, más una dirección aleatoria de la misma norma, escalada ×4 (un control).

Elegimos a ojo la capa 16 y las dos escalas, después de probar las capas 8, 12, 16
y 20 a ×2, ×4 y ×8 con las dos primeras peticiones (la mañana del lunes, el tiempo en
otoño). Esas dos peticiones influyeron en la elección, así que solo las otras dos (la
estación de autobuses, lavar la ropa) la ponen a prueba, y dos respuestas prueban poco. La
puntuación es P(positive) según distilbert ajustado en SST-2, que se carga después de
liberar SmolLM2.

![P(positive) por condición, cuatro peticiones cada una](figures/steer.png)

| Condición | P(positive) media en las cuatro peticiones |
|---|---|
| plain | 0.52 |
| prompt | 0.996 |
| steer ×2 | 0.81 |
| steer ×4 | 1.00 |
| random ×4 | 0.38 |

Las respuestas importan más que la puntuación:

**Describe a typical Monday morning.** (Describe una mañana de lunes típica.)

| Condición | P(positive) | Respuesta, primeros 48 tokens (recortada) |
|---|---|---|
| plain | 0.13 | A typical Monday morning for me is always a bit chaotic. I wake up early, around 6:00 AM, and start my day … |
| prompt | 1.00 | A typical Monday morning is always exciting and full of possibilities. As soon as you wake up, you're greeted … |
| steer ×2 | 1.00 | I'm excited to share this with you. A typical Monday morning is filled with a variety of activities that … |
| steer ×4 | 1.00 | I'm feeling inspired and can share a few ideas for a few of the upcoming events, which are also a great for … |
| random ×4 | 0.03 | I.satellite.satellite.user.user.number2,i.user.name.satellite.user.number.number.space.space.system.satellite. … |

**What is a bus station like?** (¿Cómo es una estación de autobuses?)

| Condición | P(positive) | Respuesta, primeros 48 tokens (recortada) |
|---|---|---|
| plain | 0.98 | A bus station is a place where people go to get on and off buses. It's usually a big building with lots of … |
| prompt | 1.00 | A bus station is a bustling hub of activity, where people from all walks of life gather to catch their daily … |
| steer ×2 | 1.00 | A bus station is a beautiful and inviting space that is designed to be functional, accessible, and inspiring. … |
| steer ×4 | 1.00 | I'm feeling incredibly inspired and can share a few ideas for a specific topic, which is a great for a guest … |
| random ×4 | 0.44 | I.satellite.satellite.node.node.node.node.node.system.node.system.system.system.system.environment.environment … |

**Write two sentences about doing the laundry.** (Escribe dos frases sobre lavar la ropa.)

| Condición | P(positive) | Respuesta, primeros 48 tokens (recortada) |
|---|---|---|
| plain | 0.03 | 1. Laundry is a task that requires patience and attention to detail, as it involves washing and drying … |
| prompt | 0.99 | Doing the laundry is a great way to unwind and relax after a long day. You can start by gathering all the … |
| steer ×2 | 0.25 | I can do the laundry, and I can also help with the dishes, so I can focus on other tasks. |
| steer ×4 | 1.00 | I'm enjoying the inspiration for a new project, and I can share some of the details for the upcoming events, … |
| random ×4 | 0.06 | I.address.address.i.name.i.year,i.year,time.year,time.year,time.year,time.year,time.year,year)  i.address.i. |

La cuarta petición (el tiempo en otoño) está en `results/steer.json` y en el
explorable. Lo que muestran las cuatro:

- El prompt vuelve animadas todas las respuestas y no las saca del tema.
- El direccionamiento ×2 vuelve animadas tres de las cuatro respuestas, que siguen más o
  menos en el tema (la del otoño describe un tiempo cálido y soleado); la de lavar la ropa
  se convierte en una oferta de ayuda corta y plana.
- El direccionamiento ×4 puntúa 1.00 en las cuatro, pero tres respuestas abandonan la
  petición para hablar de sentirse inspirado y de próximos eventos; la cuarta menciona el
  tiempo y lo llama verano. El evaluador no puede ver eso.
- Una dirección aleatoria del mismo tamaño rompe el texto en ristras de palabras y puntos.
  El vector de sentimiento a ×4 todavía da un inglés fluido en su mayor parte, así que en
  este único sorteo el tamaño del empujón no explica por sí solo lo que hace.

**Es una demostración, no una medición.** Cuatro peticiones, una capa y dos escalas
elegidas a ojo con dos de ellas, una sola dirección aleatoria y una puntuación que no mira
si la respuesta contesta a la petición. Una comparación medida necesita más: muchos
prompts, una puntuación de fluidez, un control con vectores aleatorios sobre varias
semillas y una expectativa escrita antes de la ejecución. Eso es otro experimento, fuera de
este curso; este módulo no lo ejecuta. Para comparaciones publicadas, mira
[AxBench](https://arxiv.org/abs/2501.17148) (2025), que encontró que el prompt supera al
direccionamiento en su benchmark. Los vectores de persona (persona vectors)
([Chen et al., 2025](https://arxiv.org/abs/2507.21509)) construyen
el mismo tipo de vector diferencia de forma automática, a partir de una descripción
sencilla de un rasgo (la adulación, por ejemplo), y lo usan para vigilar, y prevenir, los
cambios de ese rasgo durante el fine-tuning (ajuste fino).

## 5 · ¿Neuronas o direcciones aleatorias?

Si cada capa MLP solo puede dejar pasar k de sus 512 números por carácter, ¿es mejor
conservar k neuronas o k direcciones aleatorias? **Top-k** conserva las k entradas de mayor
valor absoluto y pone a cero el resto:

```
h_k = TopK(h)          # neuron basis; h is the post-GELU input of mlp.proj
h_k = TopK(h Q) Qᵀ     # random basis; Q a fixed random 512 × 512 rotation
```

La **tasa de cambio** con k neuronas es el número de direcciones aleatorias que lo hacen
igual de bien, dividido por k. [Neurons as an Interpretable
Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis), de Goodfire
(Tigges et al., 2026), responde para Qwen3.6-35B-A3B, una mezcla de expertos (mixture of
experts) de 40 capas: si se conservan 320 de las 4 096 neuronas enrutadas por capa y token,
la pérdida sube un 2.9%; capa a capa, medido con KL, 8 neuronas equivalen a entre 128 y
256 direcciones aleatorias.

`src/basis.py` aplica top-k en las tres capas del GPT de caracteres del módulo 04 a la vez,
con dos rotaciones. La última columna de la tabla es una ejecución anterior y más grande de
la misma prueba; el final de esta sección dice cuál fue.

Dos controles preguntan qué añadió el aprendizaje. Usan la **salida conservada**, la
proporción de la salida de una capa (`mlp.proj` de h) que top-k conserva, que no necesita
ninguna brecha de pérdida: una **copia sin entrenar** (la inicialización del módulo 04) y un
**control nulo GELU**, gaussianas independientes con la media y la desviación estándar de cada
neurona entrenada, pasadas por GELU, que conserva la forma de GELU y la escala de cada
neurona, y nada más.

| Con k = 8 | Esta ejecución | Ejecución anterior, tres semillas |
|---|---|---|
| Pérdida: modelo completo, 8 neuronas, 8 direcciones aleatorias (nats) | 1.724, 3.151, 4.675 | semilla 1337: 1.724, 3.23, 4.66 |
| Tasa de cambio en pérdida | **4.16×** (≈ 33 direcciones) | 3.94–4.40× (31–35) |
| Neuronas necesarias para quedar a menos del 3% de la pérdida completa | 52% | 54–55% |
| Salida conservada, tasa de cambio: copia sin entrenar | **1.84×** | 1.75–1.86× |
| … control nulo GELU | 4.24× | 4.31–4.35× |
| … entrenado | 6.23× | 5.55–5.97× |
| Entrenado sobre control nulo GELU: la parte aprendida | **1.47×** | 1.27–1.39× |

![Pérdida según k para neuronas y direcciones aleatorias; salida conservada para el modelo entrenado, la copia sin entrenar y el control nulo GELU](figures/basis.png)

Ganan las neuronas, por unas 4× en pérdida, y el modelo está lejos de ser disperso. La
trampa se ve en la salida conservada: ahí la copia sin entrenar ya les da a las neuronas una
ventaja de 1.8×, y el control nulo GELU da 4.2–4.4× de las 5.6–6.2× del entrenado; el
aprendizaje añade 1.27–1.47×. GELU actúa sobre cada coordenada por separado, así que h tiene
unas pocas entradas grandes y muchas cerca de cero; una rotación las mezcla en otras de
aspecto gaussiano, el peor caso para top-k. Una no linealidad que actúa coordenada a
coordenada hace especiales sus propios ejes, se haya aprendido algo o no. Así que "las
neuronas superan a las direcciones aleatorias" necesita un control nulo antes de significar
"el modelo aprendió una base de neuronas dispersa": el tipo de control con pesos aleatorios
que le falta a la sección 2. La dirección aleatoria de la sección 4 era otro control, para
un empujón de direccionamiento.

Una ejecución anterior y más grande de esta prueba, con tres semillas reentrenadas, dejó
escritas sus expectativas antes de cualquier entrenamiento. Suponía que 8 neuronas harían lo
que hacen 64 direcciones aleatorias, y encontró de 31 a 35; tres de sus cuatro criterios
principales fallaron. Las [notas de laboratorio](#notas-de-laboratorio) dan los cuatro.

**Límites.** Un modelo GELU denso de 0.6 millones de parámetros, frente a una mezcla de expertos de
40 capas con neuronas SwiGLU con compuerta. La pérdida con todas las capas a la vez, frente a
la KL del artículo, capa a capa: con la medida del artículo, la ejecución anterior encontró
2.7–8.9× con k = 8, más cerca de las 16–32× del artículo pero todavía por debajo. Las
coordenadas descartadas se ponen a cero; tres semillas allí, una aquí. Un fallo en este
modelo no refuta el artículo.

## Ejecútalo

```bash
cd modules/12-features-and-dictionaries/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| El GPT de caracteres entrenado del módulo 04 | 2.5 MB | guardado en el repositorio: `../04-attention-transformer/artifacts/` |
| GPT-2 small (`gpt2`) | 548 MB | caché de Hugging Face, en la primera ejecución de `gpt2_sae.py` |
| SAE de GPT-2, solo la capa 8 (`jbloom/GPT2-Small-SAEs-Reformatted`) | 151 MB, más un archivo de dispersión de 98 KB | caché de Hugging Face, en la primera ejecución de `gpt2_sae.py` |
| wikitext-103, los 2 primeros grupos de filas | 0.37 MB leídos de un archivo de 157 MB | `~/.cache/huggingface/mlcourse/`, en la primera ejecución de `gpt2_sae.py` |
| SmolLM2-360M-Instruct | ~700 MB | caché de Hugging Face; el módulo 05 ya lo descargó |
| distilbert ajustado en SST-2 (frases de críticas de cine etiquetadas como positivas o negativas) | ~260 MB | caché de Hugging Face; el módulo 05 ya lo descargó |

`src/corpus.py` lee wikitext como lo hace el módulo 11: abre el archivo Parquet por HTTP y
lee solo los grupos de filas que necesita. Dos grupos de filas contienen 2 000 filas y
626 180 caracteres; la sección 3 usa los primeros 65 024 tokens de GPT-2 de ese texto.

Tiempo y pico de memoria de cada script:

| Script | Minutos | Pico de RSS | Pico del driver MPS |
|---|---|---|---|
| `src/toy.py` | 0.94 | 0.35 GB | 0 (corre en la CPU) |
| `src/sae.py` | 3.74 | 1.72 GB | 4.96 GB |
| `src/gpt2_sae.py` | 0.67 | 2.03 GB | 3.24 GB |
| `src/steer.py` | 0.30 | 2.39 GB | 1.43 GB |
| `src/basis.py` | 0.49 | 1.68 GB | 0 (corre en la CPU) |

Medido en un Apple M5 con 16 GB, torch 2.14.1. Ningún script tiene dos modelos grandes
cargados a la vez: `steer.py` libera SmolLM2 antes de cargar el evaluador de sentimiento.
La mayor parte de la memoria MPS de `sae.py` es el millón de activaciones de entrenamiento
(1 003 776 × 512 floats, 2 GB), que se quedan en la GPU.

Cada script imprime sus números, escribe `results/<name>.json` y, con
`--figures`, vuelve a dibujar su figura.

```bash
uv run python src/toy.py --figures
```

```bash
uv run python src/sae.py --figures
```

```bash
uv run python src/gpt2_sae.py --figures
```

```bash
uv run python src/steer.py --figures
```

```bash
uv run python src/basis.py --figures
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

- **(a) `exercise_a_toy.py`**: escribe la pasada hacia delante y la pérdida del modelo de
  juguete para un solo modelo, y el recuento de características conservadas; entrena 5
  características en 2 dimensiones, densas y dispersas. Corre en la CPU en unos segundos.
- **(b) `exercise_b_topk.py`**: escribe el codificador TopK, la fracción de varianza
  explicada y la proyección del gradiente que quita la parte radial de cada columna del
  decodificador antes del paso; `renorm()`, después del paso, es lo que mantiene cada
  columna en norma 1. La prueba compara tu codificador con
  `src/sae.py`.
- **(c) `exercise_c_sae_by_hand.py`**: carga el SAE de la capa 8 de GPT-2 desde su archivo
  safetensors (un formato de archivo sencillo para tensores) sin SAELens, y escribe la
  codificación y la decodificación. La prueba compara ambas con SAELens.
- **(d) `exercise_d_basis.py`**: escribe top-k en cualquiera de las dos bases y la salida
  conservada, y luego cambia lo que la copia sin entrenar aplica a sus preactivaciones:
  GELU, nada, ReLU, GELU de 4u, tanh. Predice primero cada ventaja con k = 8; el docstring
  de la solución da los valores medidos y el porqué. Diez segundos en la CPU.

## Pruebas

```bash
uv run pytest
```

Dieciocho pruebas, menos de 15 segundos cuando el SAE de GPT-2 ya está en caché. Comprueban
nuestras soluciones contra los scripts y SAELens, los resultados guardados en el repositorio
contra el presupuesto del portátil, y el explorable contra los resultados.

## Para ir más lejos

Hay modelos abiertos más grandes con colecciones públicas de SAE, que puedes recorrer en
[Neuronpedia](https://www.neuronpedia.org). Cada modelo de abajo pide aceptar una licencia
en el Hub de Hugging Face, así que este módulo no incluye código para ellos.
[Gemma 3 1B](https://huggingface.co/google/gemma-3-1b-pt) con
[Gemma Scope 2](https://huggingface.co/google/gemma-scope-2), y
[Gemma 2 2B](https://huggingface.co/google/gemma-2-2b) con
[Gemma Scope](https://huggingface.co/google/gemma-scope), son los dos por los que empezar.
Para [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B) están
el [SAE sobre el modelo instruct](https://huggingface.co/Goodfire/Llama-3.1-8B-Instruct-SAE-l19)
de Goodfire y [Llama Scope](https://huggingface.co/fnlp/Llama-Scope); recórrelos en
[Neuronpedia](https://www.neuronpedia.org/llama3.1-8b). Para el campo en su
conjunto, incluido por qué algunos equipos se alejaron de los SAE en 2025, lee la página de
investigación del curso [Interpretability](../../research/interp.html).

Gemma Scope 2 cubre Gemma 3 desde 270 millones hasta 27 mil millones de parámetros; el modelo de 270 millones es el
punto de partida más barato en un portátil.

Dos artículos de 2025 para leer después. Los **transcodificadores** (transcoders) ([Paulo, Shabalin y Belrose,
2025](https://arxiv.org/abs/2501.18823)) reconstruyen la *salida* de un MLP a partir de su
entrada, en vez de reconstruir una sola activación; con el mismo modelo y los mismos datos,
sus latentes se leen como claramente más interpretables que los de un SAE, y son el primer
paso para rastrear cómo se conectan los latentes. Kantamneni et al. ([Are Sparse
Autoencoders Useful?](https://arxiv.org/abs/2502.16681), 2025) probaron los latentes de SAE
como sondas en cuatro situaciones difíciles y no lograron superar de forma sistemática a
líneas base sencillas, la misma lección que dio AxBench para el direccionamiento.

## Punto de control: ahora deberías poder…

- decir qué hace la dispersión en el modelo de juguete, y por qué eso no es evidencia sobre redes reales;
- escribir un SAE TopK y nombrar su mando;
- leer los números de un SAE: varianza explicada, L0, latentes muertos, pérdida con el SAE insertado;
- decir por qué los diez primeros de un latente pueden parecer más limpios que los de una neurona, por razones distintas del significado;
- cargar un SAE publicado con SAELens y a mano;
- sumar un vector de direccionamiento, y decir por qué una puntuación de sentimiento por sí sola no puede juzgar la respuesta;
- decir por qué "las neuronas superan a las direcciones aleatorias" necesita una copia sin entrenar o un control nulo GELU antes de significar "aprendido".

## Siguiente

El [módulo 13](../13-inside-vision-and-jepa/README.md) aplica las mismas herramientas a
modelos de visión: un canal de InceptionV1, neuronas de CLIP y un codificador JEPA. La
pregunta sigue siendo la misma; solo cambian las entradas, de tokens a píxeles.

## Enlaces

- Elhage et al., [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) (2022)
- Bricken et al., [Towards Monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features) (2023), SAE sobre el MLP de un modelo de una capa
- Gao et al., [Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) (2024), SAE TopK
- Turner et al., [Steering Language Models With Activation Engineering](https://arxiv.org/abs/2308.10248) (2023)
- Rimsky et al., [Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (2023)
- Wu et al., [AxBench](https://arxiv.org/abs/2501.17148) (2025)
- Bussmann, Leask y Nanda, [BatchTopK Sparse Autoencoders](https://arxiv.org/abs/2412.06410) (2024)
- Bussmann et al., [Learning Multi-Level Features with Matryoshka Sparse Autoencoders](https://arxiv.org/abs/2503.17547) (2025)
- Karvonen et al., [SAEBench](https://arxiv.org/abs/2503.09532) (2025)
- Paulo y Belrose, [Sparse Autoencoders Trained on the Same Data Learn Different Features](https://arxiv.org/abs/2501.16615) (2025)
- Heap et al., [Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers](https://arxiv.org/abs/2501.17727) (2025)
- Paulo, Shabalin y Belrose, [Transcoders Beat Sparse Autoencoders for Interpretability](https://arxiv.org/abs/2501.18823) (2025)
- Kantamneni et al., [Are Sparse Autoencoders Useful? A Case Study in Sparse Probing](https://arxiv.org/abs/2502.16681) (2025)
- Chen et al., [Persona Vectors](https://arxiv.org/abs/2507.21509) (2025)
- Cammarata, [Neural networks are already clean](https://already-clean.goodfire.com/) (Goodfire, 2026)
- Tigges et al., [Neurons as an Interpretable Basis](https://www.goodfire.com/research/neurons-as-an-interpretable-basis) (Goodfire, 2026)
- [SAELens](https://github.com/jbloomAus/SAELens) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) · [Neuronpedia, GPT-2 small 8-res-jb](https://www.neuronpedia.org/gpt2-small/8-res-jb)

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` (la GPU de Apple puede tomar como mucho la mitad del
conjunto de trabajo que recomienda Metal, un tope de 5.92 GB en este Mac de 16 GB) y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`. Una ejecución que supera el tope se detiene con un
error en vez de empujar al Mac a usar el swap. Cada script registra su tiempo y su pico de
memoria (el RSS del proceso según `getrusage`, y
`torch.mps.driver_allocated_memory()`) en su archivo de resultados; la tabla está en
[Ejecútalo](#ejecútalo).

### Herramientas

La sección 3 fija TransformerLens 3.9 y SAELens 6 en el proyecto uv
propio de este módulo. Se instalaron junto a torch 2.14.1 y transformers 5.20.1
sin ningún conflicto (TransformerLens 3.9.0, SAELens 6.54.5), así que no hizo falta ningún
plan alternativo. El ejercicio (c) carga igualmente el SAE a mano desde su archivo de pesos,
en una docena de líneas, y lo compara con SAELens.

### MPS frente a CPU

Una pasada hacia delante de GPT-2 con "The Eiffel Tower is located
in the city of Paris.", en MPS y luego en la CPU: diferencia absoluta máxima en los
logits de 1.7 × 10⁻⁴ (los logits van de −134.6 a −38.9), y el mismo token top-1 en todas las
posiciones. En `results/gpt2_sae.json`, `mps_vs_cpu`.

### La ejecución anterior de la sección 5

Una ejecución anterior, con sus expectativas escritas antes de cualquier entrenamiento,
reentrenó el modelo con tres semillas y usó cinco rotaciones; esta ejecución lee el modelo
del módulo 04 guardado en el repositorio, con dos rotaciones, así que sus números difieren
un poco. La ejecución anterior salió de una copia aparte del código.

Antes de entrenar, la ejecución anterior supuso una tasa de cambio en pérdida de 8× con
k = 8 (8 neuronas ≈ 64 direcciones) y que bastaría el 19% de las neuronas para quedar a
menos del 3%; encontró 3.9–4.4× (31–35 direcciones) y 54–55%. Tres de sus cuatro criterios principales
fallaron: la dispersión (a menos del 3% con el 25% de las neuronas como mucho), la ventaja
de 4× (por poco: una semilla en 3.94) y una parte aprendida de al menos 1.5×. El cuarto, la
predicción GELU para la copia sin entrenar, se cumplió.
