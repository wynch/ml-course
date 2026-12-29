<!-- i18n: source=README.md sha256=86d0982aaefb -->
# Módulo 32: ¿Es real la explicación?

Los módulos 11 y 12 leyeron neuronas, entrenaron un autoencoder disperso (SAE) y
encontraron unidades que parecían limpias; el módulo 13 leyó modelos de visión frente a
un control con pesos aleatorios. Parecer limpio no es una prueba. Este módulo hace una
sola pregunta:

> **¿Qué hallazgos de interpretabilidad sobreviven a un modelo con pesos aleatorios, a
> una segunda semilla y a una verdad conocida?**

Para responderla, construye un modelo cuyas unidades conocemos y luego evalúa con él las
herramientas habituales. Tiene seis secciones, cada una con una figura y sus números al
lado:

1. **Un modelo cuyas neuronas son la verdad**: un transformer de dos capas entrenado con TinyStories cuyos MLP conservan solo 8 de 2 048 neuronas por token.
2. **Evaluar los diccionarios frente a la verdad**: un SAE y un transcodificador ajustados a un MLP, puntuados según lo bien que encuentran sus neuronas.
3. **El control con pesos aleatorios**: los mismos diccionarios y las mismas puntuaciones en una copia del modelo que nunca se entrenó.
4. **Una segunda semilla**: qué latentes reaparecen cuando solo cambia la semilla, y si son los verdaderos.
5. **Un grafo de atribución, y luego ablación**: qué neuronas impulsan una predicción, y si ponerlas a cero lo confirma.
6. **Al estilo de la biblioteca**: SAELens en GPT-2 small y en dos GPT-2 con pesos aleatorios.

Antes de cualquier ejecución escribimos lo que debía mostrar cada experimento
([`results/expectations.json`](results/expectations.json)); las
[notas de laboratorio](#notas-de-laboratorio) lo evalúan, y la última sección dice qué
sobrevive. Se cumplieron ocho de dieciséis. Cada número de este README sale de un
archivo JSON de [`results/`](results/), escrito por el script que lo midió.

Este es el cuarto módulo de la ruta 4, **Mirar por dentro**, después del
[módulo 11](../11-inside-a-language-model/README.md), el
[módulo 12](../12-features-and-dictionaries/README.md) y el
[módulo 13](../13-inside-vision-and-jepa/README.md). Luego, el
[módulo 14](../14-how-training-finds-a-solution/README.md) abre la ruta 5.

**🕹 Interactivo:** [¿Es real la explicación?](../../explorables/32-is-the-explanation-real.html):
recorre los latentes con la neurona verdadera al lado de cada uno, alterna entre el
modelo entrenado y el aleatorio, y haz clic en un grafo de atribución para ver el efecto
real de la ablación de cada neurona.

**✅ Cuestionario:** [10 preguntas](../../quizzes/32.html): ponte a prueba cuando hayas leído las seis secciones.

## Objetivos

Al terminar podrás:

- construir un modelo cuyas unidades se conocen, y decir qué ganas con eso;
- puntuar un diccionario frente a una verdad conocida con los mejores cosenos (MMCS);
- ejecutar el control con pesos aleatorios, y decir qué puntuaciones cambia y cuáles no;
- emparejar dos diccionarios uno a uno, y leer lo que te dice el acuerdo entre semillas;
- calcular una atribución como activación × gradiente en un modelo congelado, y ponerla a prueba con una ablación;
- entrenar un SAE con SAELens en un modelo que le pasas tú, incluso uno con pesos aleatorios.

## Preparación

Necesitas TinyStories, que se descarga en la primera ejecución, y GPT-2 small con su SAE
del módulo 12. La protección del portátil del módulo 11 también se usa aquí, más
estricta para que el módulo no pase de 4 GB; cada trabajo largo se detiene y guarda a los
4.5 minutos, y luego sigue donde se quedó. Puedes leer la lección sin ejecutar nada. Las
descargas, los tramos, los tiempos y la memoria están en [Ejecútalo](#ejecútalo); cómo
está hecha la protección y qué ejecuciones fallaron o se descartaron, en las
[notas de laboratorio](#notas-de-laboratorio).

## 1 · Un modelo cuyas neuronas son la verdad

Para evaluar una herramienta que dice encontrar las características (features) de un
modelo, necesitas conocer esas características. En una red normal no las conoces.
Korznikov et al. ([2026](https://arxiv.org/abs/2610.19907)) construyen un modelo en el que
sí: cada MLP es ancho, y una compuerta TopK conserva solo unas pocas neuronas por token.
Nosotros construimos una copia pequeña:

```
h   = TopK_8(ReLU(W_in · LN(x) + b_in))      2,048 neurons, 8 kept per token
out = W_out · h + b_out                      added to the residual stream
```

Cada salida del MLP es b_out más 8 columnas de W_out como máximo, escaladas. La columna i
de W_out es el **valor** de la neurona i, la dirección que escribe; la fila i de W_in es
su **clave**, la dirección que lee. El modelo calcula exactamente con estas unidades, así
que son la verdad que cualquier diccionario debería encontrar.

`src/model.py` tiene dos bloques, un flujo residual de anchura 128, 4 cabezas de atención,
ventanas de 128 tokens y una cabeza de salida que comparte los pesos del embedding de
tokens: 1 726 976 parámetros. El modelo de ellos tiene 5 capas, un flujo de anchura 256,
8 192 neuronas y k = 8. La **línea base densa** cambia cada MLP disperso por un MLP GELU
normal de 512 neuronas (937 472 parámetros). `src/train.py` entrena los dos igual:
8 000 pasos de 64 ventanas (65.5M tokens, unas 16 pasadas por las historias de
entrenamiento), AdamW, tasa 3 × 10⁻³ con warmup y decaimiento coseno. Cada 1 000 pasos,
una neurona dispersa que no se activó ni una vez en ese intervalo recibe una nueva clave
aleatoria, como en su artículo; les pasó a 2 959 neuronas en el paso 2 000 y a 1 470 en el
paso 4 000.

![Pérdida de entrenamiento de los dos modelos; neuronas reinicializadas](figures/testbed.png)

| Modelo | Pérdida con datos reservados (nats por token) | Neuronas vivas al final |
|---|---|---|
| MLP dispersos, 8 de 2,048 | 2.368 | 1,995 y 2,013 de 2,048 (bloques 0 y 1) |
| MLP GELU densos, 512 | 2.320 | todas |

"Viva" significa que se activa en al menos 1 de cada 100 000 tokens reservados. El modelo
disperso paga 0.048 nats por su compuerta. Sustituir toda la salida del MLP del bloque 1
por su media sube la pérdida en los primeros 2¹⁸ tokens reservados de 2.297 a 2.838, así
que ese MLP importa.

**¿Son más fáciles de leer sus neuronas?** Una puntuación hace las veces de la
autointerpretación (auto-interp), el proceso en el que un modelo de lenguaje lee los
contextos más fuertes de una unidad, escribe una explicación y luego predice a partir de
ella dónde se activa la unidad. Aquí una regla hace de modelo de lenguaje:

- **explicar**: los 3 tokens más frecuentes entre las 50 activaciones más fuertes de la
  unidad en la primera mitad de 2¹⁸ tokens reservados;
- **detectar**: en la segunda mitad, un token cuenta como "muy activo" cuando la unidad
  alcanza el 20% de su máximo de la primera mitad; predícelo a partir de "¿es el token
  actual uno de los 3?"; puntúa la exactitud equilibrada (la media de las tasas de
  acierto en los tokens activos y en los silenciosos; 0.5 es el azar).

La neurona dispersa mediana del bloque 1 obtiene **0.76** (mitad central, de 0.65 a 0.88;
1 875 neuronas se activan lo bastante a menudo para puntuarlas); la neurona densa mediana,
**0.56** (de 0.53 a 0.61). En el artículo, el juez, un modelo de lenguaje, dio 0.866
frente a 0.605 en su modelo más grande. La regla es estrecha: solo ve el token actual. Un
segundo número muestra lo que se le escapa. **R² por token** es la parte de la activación
de una unidad, en la segunda mitad, que explica su promedio para cada token en la
primera. Las neuronas densas obtienen 0.25 y las dispersas 0.04: una neurona dispersa se
activa con unos pocos tokens, pero solo en algunos contextos, así que el token por sí solo
predice mal su intensidad.

## 2 · Evaluar los diccionarios frente a la verdad

Dos diccionarios, cada uno con la misma forma que el MLP verdadero (2 048 latentes, TopK
k = 8), ajustados al MLP del bloque 1 con 2²⁰ tokens de entrenamiento:

- un **SAE** reconstruye la salida del MLP a partir de ella misma, como en el módulo 12;
- un **transcodificador** (transcoder; Dunefsky et al., [2024](https://arxiv.org/abs/2406.11944))
  predice la salida del MLP a partir de su entrada, así que tiene que hacer el trabajo del
  MLP.

Los dos entrenan 3 000 pasos de 4 096 tokens con Adam a 10⁻³, con las columnas del
decodificador fijas en norma 1 y tres semillas cada uno. La puntuación es la **MMCS** del
artículo (mean max cosine similarity, media de la similitud coseno máxima): para cada
neurona verdadera viva, el coseno más alto entre su vector de valor y cualquier columna
del decodificador, promediado. Una neurona cuenta como **recuperada** con un coseno de 0.9
o más. Como referencia: 2 048 direcciones aleatorias en 128 dimensiones dan una MMCS de 0.30
(ejercicio a).

![Mejor coseno de cada neurona verdadera; MMCS por diccionario y semilla](figures/truth.png)

| Diccionario, modelo entrenado | MMCS (semillas 0, 1, 2) | Recuperadas | Varianza sin explicar | Latentes muertos | Brecha de pérdida cerrada |
|---|---|---|---|---|---|
| SAE | 0.800 · 0.804 · 0.802 | 63.0% | 3.5% | 202 | 97.5% |
| Transcodificador | 0.627 · 0.624 · 0.624 | 34.9% | 11.1% | 703 | 92.7% |

"Recuperadas" es la media de tres semillas; las otras columnas son de la semilla 0. "Brecha
de pérdida cerrada" pone la salida del diccionario en lugar de la del MLP: 0% es la
pérdida tras la ablación con la media (2.838) y 100% la del modelo intacto (2.297).
Un latente muerto no se activa nunca en los tokens reservados.

**Aquí gana el SAE, lo contrario que en el artículo.** Korznikov et al. reportan una MMCS
de los valores de 0.709 para el transcodificador frente a 0.464 para el SAE (+52.6%), a su
escala. Esperábamos al transcodificador por delante en al menos 0.10, y queda 0.18 por
detrás. Las tres semillas de cada uno están a menos de 0.005 entre sí, así que la
diferencia no es ruido; es propia de este montaje. Una causa probable es el presupuesto:
nuestro transcodificador todavía deja sin explicar el 11% de la varianza, el triple que el
SAE, y un tercio de sus latentes están muertos, mientras que en el artículo el
transcodificador tenía el error más bajo. Una comprobación que añadimos después de ver
esto, no prevista de antemano: la semilla 0 de cada uno con 10 000 pasos en lugar de
3 000. El transcodificador gana más (MMCS 0.70, recupera el 51%) que el SAE (0.85,
recupera el 74%), pero sigue por detrás. Así que con nuestra receta y nuestro presupuesto
la afirmación no se traslada; con los de ellos, puede que sí.

**Lo que se le escapa a un diccionario.** Incluso el mejor, con coseno 0.9, encuentra unas
dos neuronas de cada tres. En el panel izquierdo, casi todas las demás están cerca de un
coseno de 0.3, que es el azar: el diccionario no tiene ningún latente para ellas. Con
2 048 latentes para 2 048 neuronas, cada latente gastado en una mezcla de neuronas es una
neurona que se queda fuera.

## 3 · El control con pesos aleatorios

Heap et al. ([2025](https://arxiv.org/abs/2501.17727)) entrenaron SAE en modelos Pythia
con pesos aleatorios, y encontraron que las puntuaciones de interpretabilidad automática
no podían distinguirlos de los SAE de los modelos entrenados. Su lectura: los modelos
aleatorios también tienen características fáciles, de un solo token. Hacemos el control en
nuestro banco de ensayo: la misma arquitectura con cada peso en su valor aleatorio inicial
(`model.random_copy`, semilla 1 de torch), y los mismos seis diccionarios (dos tipos, tres
semillas).

La copia aleatoria también tiene neuronas verdaderas, porque su compuerta es la misma. Así
que podemos hacer las dos preguntas a la vez: ¿encuentran los diccionarios sus neuronas, y
la distinguen las puntuaciones?

![Detección y R² por token de las neuronas verdaderas, los latentes del SAE y las neuronas densas; estabilidad entre semillas](figures/controls.png)

| Mediana de las unidades puntuadas | Modelo entrenado | Copia aleatoria |
|---|---|---|
| MMCS, SAE (media de 3 semillas) | 0.802 | 0.840 |
| MMCS, transcodificador | 0.625 | 0.627 |
| Detección, neuronas verdaderas | 0.76 | 0.61 |
| Detección, latentes del SAE (semilla 0) | 0.80 | 0.60 |
| Detección, latentes del transcodificador | 0.84 | 0.78 |
| R² por token, latentes del SAE | 0.05 | 0.00 |
| R² por token, latentes del transcodificador | 0.14 | 0.02 |

Tres lecturas:

- **Encontrar la verdad no exige entrenamiento.** Los diccionarios recuperan las neuronas
  del modelo aleatorio tan bien como las del entrenado; el SAE lo hace allí un poco mejor.
  Que un diccionario coincida con las unidades de un modelo no dice nada sobre si el modelo
  aprendió algo. Solo dice que la capa es dispersa en alguna base.
- **Aquí la puntuación de detección sí los distingue**, para las neuronas y los latentes
  del SAE: 0.80 frente a 0.60. Esperábamos el resultado de Heap et al., una diferencia de
  0.05 como máximo, y es de 0.19 (0.7963 frente a 0.6045 antes de redondear). Nuestro montaje se aparta del suyo en tres cosas que podrían
  importar: nuestro explicador es una regla sobre tokens, no un modelo de lenguaje; nuestra
  copia aleatoria conserva los pesos iniciales, pequeños, en lugar de volver a sortear cada
  matriz a su escala entrenada; y nuestro modelo tiene dos capas, no hasta 32. La sección 6
  prueba en GPT-2 su forma de aleatorizar.
- **El R² por token no hizo lo que esperábamos.** Pensábamos que los latentes del modelo
  aleatorio serían simples detectores de tokens, con un R² por token alto. No lo son: las
  medianas están cerca de 0 en los dos modelos. Una razón probable, que aquí no probamos:
  en la inicialización la atención se reparte por igual entre los tokens anteriores, así
  que la media del contexto que añade puede rivalizar con el embedding del token actual, y
  las 8 neuronas que elige la compuerta dependen entonces de todo el contexto.

## 4 · Una segunda semilla

Paulo y Belrose ([2025](https://arxiv.org/abs/2501.16615)) encontraron que dos SAE que solo
difieren en la semilla llegan a compartir apenas el 30% de sus latentes (131K latentes en
Llama 3 8B). Aquí además podemos preguntar *cuáles* reaparecen. `scores.seed_match`
empareja uno a uno las columnas del decodificador de dos semillas, maximizando la suma de
los cosenos (el método húngaro, `scipy.optimize.linear_sum_assignment`); un latente es
**compartido** cuando su pareja está a un coseno de 0.7 o más.

| | Compartidos, media de 3 pares | De los latentes sobre una neurona verdadera (≥ 0.9) | De los latentes sobre ninguna (< 0.5) | El resto |
|---|---|---|---|---|
| SAE, entrenado | 79.3% | 94.5% de 1,282 | 0.0% de 56 | 42.5% de 355 |
| Transcodificador, entrenado | 70.4% | 87.7% de 770 | 0.0% de 160 | 60.3% de 325 |
| SAE, copia aleatoria | 82.3% | 91.6% de 1,571 | 10.5% de 38 | 25.2% de 214 |
| Transcodificador, copia aleatoria | 54.6% | 83.8% de 643 | 17.7% de 215 | 42.0% de 846 |

Los porcentajes son sobre los latentes vivos de la primera semilla: los que se activan en al
menos 1 de cada 100 000 tokens reservados. Uno que se activa, pero menos veces, no está ni vivo ni muerto. Las otras columnas
comparan las semillas 0 y 1.

**El acuerdo entre semillas sigue a la verdad.** En el modelo entrenado, un latente que
coincide con una neurona verdadera reaparece en la otra semilla 95 veces de cada 100 (SAE);
un latente que no coincide con ninguna no reaparece nunca. Cuando no hay verdad conocida,
como en un modelo real, esta es una prueba barata que puedes hacer: entrena dos veces y
confía en los latentes que reaparecen. Eso sí, no puede distinguir una unidad aprendida de
una unidad de un modelo aleatorio: la sección 3 mostró que se encuentran las dos.

Esperábamos que los SAE compartieran menos del 80% (79.3%, cumplida por poco) y que los
transcodificadores compartieran más que los SAE; comparten menos (70.4%), un fallo.

## 5 · Un grafo de atribución, y luego ablación

Un **grafo de atribución** nombra las unidades que impulsan una predicción y cómo se
alimentan unas a otras (el rastreo de circuitos, circuit tracing, de Anthropic construye uno
con transcodificadores entre capas;
[Dunefsky et al.](https://arxiv.org/abs/2406.11944) lo hicieron con transcodificadores). En
este modelo no necesitamos ningún sustituto: las neuronas son las unidades.
`src/attribution.py`:

1. **Congela lo que no es lineal**: los patrones de atención, las escalas de LayerNorm y
   qué 8 neuronas conserva cada compuerta, en los valores que toman con el prompt. La ReLU
   de cada neurona conservada se queda; actúa como una recta salvo que un cambio empuje la
   entrada de esa neurona por debajo de cero. Así, el logit objetivo es una función lineal
   de la activación de cada neurona, para cambios así de pequeños.
2. **Atribución** de una neurona activa = su activación × el gradiente del logit objetivo
   respecto a ella, por todos los caminos posteriores. En el modelo congelado es igual a la
   caída que se produce al poner la neurona a cero, siempre que la entrada de ninguna
   neurona conservada cruce el cero (comprobado con un margen de 3 × 10⁻⁶ en las cinco
   neuronas principales).
3. **Aristas** de una neurona del bloque 0 a una del bloque 1: activación × la derivada de
   la neurona posterior respecto a ella × el gradiente de la neurona posterior.
4. **Rómpelo**: pon a cero las neuronas activas de una en una y vuelve a ejecutar el modelo
   real, sin congelar nada. Compara.

Los prompts son 20 comienzos de historias reservadas, de 40 tokens; el objetivo es el
siguiente token más probable según el modelo. Prompt 0:

> Once there was a little girl who was very restless. One day she decided to
> find something to do. She noticed something in her room that she hadn't
> noticed before, a pile of junk! She → **was** (p = 0.16)

![Prompt 0: las seis neuronas de mayor atribución de cada bloque, con aristas](figures/graph.png)

El nodo principal es la neurona 989 del bloque 0 en el último token, " She", una neurona
cuya explicación es solo el token " She": atribución +2.52, caída real +1.57. Esta, una
segunda neurona de " She" (1348) y una neurona de final de frase (1253, en "!") son las que
más alimentan a la neurona 191 del bloque 1; la 191 se activa con nombres y pronombres
sujeto ("Tom", " He"). La historia hasta aquí, leída por el grafo: se acaba de escribir un
pronombre sujeto, así que toca un verbo.

![Atribución frente a la ablación real; fidelidad de las neuronas principales](figures/attribution.png)

| En 20 prompts | Modelo entrenado | Copia aleatoria |
|---|---|---|
| r de Pearson, atribución frente a caída real, todas las neuronas activas juntas | 0.88 (12,789 neuronas) | 0.42 (12,800) |
| Mediana por prompt | 0.91 | 0.56 |
| Las 10 primeras por atribución bajan el objetivo más que 10 neuronas activas al azar (media de 100 sorteos) | 20 de 20 prompts | 4 de 20 |
| Caída mediana del logit objetivo, las 10 primeras frente a 10 al azar | 4.93 frente a 0.05 | −0.11 frente a 0.00 |
| Conservar solo las 20 primeras neuronas y poner a cero todas las demás activas: P(objetivo) / completo, mediana | 0.96 | 0.99 |
| No conservar ninguna (todas las neuronas activas a cero) | 0.01 | 1.22 |

En el modelo entrenado el grafo se sostiene: una descripción lineal predice el efecto real
de la mayoría de las neuronas individuales, las 10 primeras importan 73 veces más que unas
al azar (cociente mediano en los 16 prompts en los que las 10 al azar llegan a bajar el
logit), y 20 neuronas de unas 640 activas sostienen la predicción. Korznikov et al.
reportan un circuito mediano de 12 neuronas en su modelo, encontrado con otra búsqueda.

La **fidelidad** (faithfulness) son aquí las dos últimas filas de la tabla: P(objetivo)
conservando solo las neuronas principales, dividida entre P(objetivo) con todas.

**La copia aleatoria falla, y la puntuación de fidelidad lo escondería.** Esperábamos que
la atribución funcionara también en la copia aleatoria (r ≥ 0.8), porque el método es la
misma aritmética. No funciona: r = 0.42. Sus efectos son diminutos (los logits se mueven
centésimas), y con pesos aleatorios las neuronas 8.ª y 9.ª de la compuerta están tan cerca
que poner una neurona a cero cambia la selección más adelante; el modelo congelado no puede
ver eso. Y aun así, "conservar las 20 primeras" da 0.99 en la copia aleatoria, mejor que en
el modelo entrenado, porque sus neuronas de los MLP apenas importan: ponerlas todas a cero
deja P(objetivo) en 1.22 de su valor. Un cociente de fidelidad cercano a 1 significa poco
si antes no se comprueba que quitarlo todo cambia la respuesta.

## 6 · Al estilo de la biblioteca: SAELens en GPT-2

[SAELens](https://github.com/jbloomAus/SAELens) no solo carga SAE: también los entrena. Su
`LanguageModelSAETrainingRunner` recibe un modelo que le pasas tú, así que puede entrenar
en un modelo con pesos aleatorios:

```python
cfg = LanguageModelSAERunnerConfig(
    sae=TopKTrainingSAEConfig(d_in=768, d_sae=6144, k=32),
    hook_name="blocks.8.hook_resid_pre", context_size=128, exclude_special_tokens=True,
    training_tokens=1_500_000, train_batch_size_tokens=4096, lr=3e-4, ...)
sae = LanguageModelSAETrainingRunner(cfg, override_dataset=ds, override_model=model).run()
```

Una receta, tres modelos, todos leídos antes del bloque 8 (la capa del módulo 12) y todos
con nuestras historias de entrenamiento de TinyStories tokenizadas por GPT-2:

- **entrenado**: GPT-2 small, cargado como lo carga el módulo 12;
- **aleatorio (init)**: el GPT-2 de TransformerLens construido con la misma configuración,
  con los pesos sorteados por su inicialización de GPT-2 (normal, desviación estándar 0.02);
- **aleatorio (matched)**, igualado: añadido después de los primeros resultados, no previsto
  de antemano: cada parámetro (matrices de pesos, sesgos, ganancias de LayerNorm,
  embeddings) se vuelve a sortear de una gaussiana con la media y la desviación estándar de los
  valores entrenados de ese parámetro. Es el esquema principal de Heap et al.

Un bug que vale la pena conocer: un modelo de TransformerLens construido con la
configuración de un GPT-2 ya cargado hereda `init_weights=False`, así que sus pesos se
quedan con lo que hubiera en la memoria. Nuestra primera ejecución aleatoria entrenó con
eso; lo descubrimos cuando el SAE explicó menos que nada (−714% de la varianza), y ahora
llamamos a `init_weights()` de forma explícita.

Cada SAE entrena con 1.5M tokens (366 pasos), una ejecución corta elegida para no pasar de
cinco minutos. También puntuamos, como referencia, el SAE publicado del módulo 12
(`gpt2-small-res-jb`, entrenado con 300M tokens de texto web). Todo sobre 129 615 tokens
reservados, sin los tokens especiales.

![Detección y R² por token de los latentes de los SAE de GPT-2](figures/library.png)

| SAE | Varianza explicada | Latentes muertos | Latentes puntuados | Detección (mediana) | R² por token (mediana) |
|---|---|---|---|---|---|
| GPT-2 entrenado, nuestro | 77.0% | 4,412 de 6,144 | 1,441 | 0.70 | 0.62 |
| GPT-2 aleatorio (init), nuestro | 54.0% | 5,993 | 136 | 0.52 | −0.02 |
| GPT-2 aleatorio (matched), nuestro | 39.3% | 6,057 | 79 | 0.53 | 0.10 |
| GPT-2 entrenado, publicado | 84.2% | 1,400 de 24,576 | 11,854 | 0.69 | 0.02 |

También en GPT-2 nuestras puntuaciones separan lo entrenado de lo aleatorio: detección 0.70
frente a 0.52 y 0.53. Esperábamos los aleatorios a menos de 0.05 (fallida), y un R² por
token más alto en el aleatorio (fallida: más bajo). No le des mucho peso: los SAE de los
modelos aleatorios murieron casi por completo en sus 366 pasos, así que sus medianas se
apoyan en 136 y 79 latentes; y nuestro SAE del modelo entrenado se lee como un detector de
tokens (R² por token 0.62) mientras que el publicado no (0.02), así que una ejecución corta con
cuentos infantiles da un diccionario distinto que 300M tokens de texto web. Esta vía
muestra cómo se llama a la biblioteca; no zanja la cuestión.

## Lo que sobrevive

Antes de las ejecuciones escribimos dieciséis expectativas. Contando como fallo la que se
cumplió a medias, ocho se sostuvieron. Los fallos fueron la ventaja del transcodificador
(dos veces), las puntuaciones parecidas de la copia aleatoria (dos veces), el acuerdo entre
semillas del transcodificador, la atribución en la copia aleatoria y las dos comprobaciones
del GPT-2 aleatorio. La evaluación completa está en las
[notas de laboratorio](#notas-de-laboratorio).

Vamos a la pregunta. **Sobrevive**: el acuerdo entre semillas como señal de que un latente
es real (en este banco de ensayo siguió a la verdad casi a la perfección); la atribución
comprobada con ablación, en un modelo entrenado. **No sobrevive como prueba de
aprendizaje**: "el diccionario recupera unidades limpias", porque un modelo aleatorio da
unidades igual de limpias. **No se trasladó**: la ventaja publicada del transcodificador, a
nuestra escala y con nuestro presupuesto. **Queda abierto aquí**: si las puntuaciones de
autointerpretación separan lo entrenado de lo aleatorio. Las nuestras sí lo hicieron, en
los dos modelos, en contra del resultado publicado, pero con una regla sobre tokens como
juez, ejecuciones cortas de los SAE y modelos pequeños.

Eso responde también a la pregunta de la ruta. Cuando una herramienta dice que una unidad
del modelo significa algo, sabes que es verdad no por lo limpia que parece la unidad, sino
por una copia con pesos aleatorios, una segunda semilla, una ablación y, donde puedas
construirla, una verdad conocida.

## Ejecútalo

```bash
cd modules/32-is-the-explanation-real/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| `roneneldan/TinyStories`, revisión `f54c09fd`, archivo `TinyStories-valid.txt` | 19.4 MB | caché de Hugging Face, en la primera ejecución de cualquier script |
| GPT-2 small (`gpt2`), tokenizador y pesos | 548 MB | caché de Hugging Face; el módulo 12 ya lo descargó |
| SAE de GPT-2, capa 8 (`jbloom/GPT2-Small-SAEs-Reformatted`) | 151 MB | caché de Hugging Face; el módulo 12 ya lo descargó |
| El modelo disperso entrenado | 3.5 MB | guardado en el repositorio: `artifacts/sparse.pt` (float16) |
| La línea base densa | 1.9 MB | guardada en el repositorio: `artifacts/dense.pt` (float16) |
| Nuestro vocabulario (de nuestro id al id de GPT-2) | 26 KB | guardado en el repositorio: `artifacts/vocab.json` |

TinyStories (Eldan y Li, 2023) reúne historias cortas escritas por GPT-3.5 y GPT-4 con las
palabras que conoce un niño pequeño. Usamos uno de sus archivos, 21 990 historias: el primer
90% entrena, el último 10% queda reservado. El tokenizador de GPT-2 las divide en
4 162 954 tokens de entrenamiento y 504 198 reservados. Conservamos los 4 095 tokens más
frecuentes de las historias de entrenamiento, más un id para cualquier otro token, lo que
cubre todos los tokens reservados menos el 1.3%. El separador de historias sigue siendo un
token; en la página aparece como ¶.

El tiempo y el pico de memoria de cada tramo, según `results/*_log.jsonl`:

| Script | Tramos | Minutos en total | Tramo más largo | Pico de RSS | Pico del driver MPS |
|---|---|---|---|---|---|
| `src/train.py sparse` | 5 | 20.6 | 4.5 | 0.52 GB | 1.23 GB |
| `src/train.py dense` | 3 | 9.5 | 4.5 | 0.51 GB | 1.21 GB |
| `src/dicts.py` (12 diccionarios) | 3 | 13.9 | 4.8 | 0.50 GB | 3.06 GB |
| `src/dicts.py --long` (2 diccionarios) | 2 | 4.9 | 2.5 | 0.52 GB | 3.06 GB |
| `src/analyse_dicts.py` | 1 | 1.1 | 1.1 | 1.84 GB | 2.05 GB |
| `src/attribution.py` | 1 | 0.3 | 0.3 | 1.57 GB | 0 (CPU) |
| `src/library.py train` (3 SAE) | 3 | 11.0 | 4.6 | 1.87 GB | 3.02 GB |
| `src/library.py eval` | 1 | 1.6 | 1.6 | 2.75 GB | 0 |

Medido en un Apple M5 con 16 GB, torch 2.14.1, mientras otros trabajos compartían la GPU,
así que los tiempos tiran a lentos.

Todo a partir de los resultados guardados en el repositorio, sin necesidad de ningún modelo:

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

Reconstrúyelo desde cero, en orden. Cada script por tramos imprime "done" cuando no le
queda nada; vuelve a ejecutarlo hasta que lo haga.

```bash
uv run python src/train.py sparse      # 5 chunks
```

```bash
uv run python src/train.py dense       # 3 chunks
```

```bash
uv run python src/dicts.py             # 3 chunks
```

```bash
uv run python src/dicts.py --long      # 2 chunks
```

```bash
uv run python src/analyse_dicts.py
```

```bash
uv run python src/attribution.py
```

```bash
uv run python src/library.py train trained
```

```bash
uv run python src/library.py train random
```

```bash
uv run python src/library.py train matched
```

```bash
uv run python src/library.py eval
```

El entrenamiento reescribe `artifacts/sparse.pt`; los checkpoints, los diccionarios y los
SAE de GPT-2 van a `artifacts/runs/`, que git ignora.

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar.
Todos corren en la CPU en segundos, a partir del modelo guardado en el repositorio.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_truth.py`**: escribe la puntuación del mejor coseno y el emparejamiento
  uno a uno entre semillas. Luego baraja W_out y cambia el signo de la mitad de sus
  columnas: la MMCS de W_out frente a sí misma baja a 0.66, y solo el 48% se empareja uno a
  uno. El coseno tiene signo; un diccionario que aprende −w para el w de una neurona puntúa
  mal. Frente a 2 048 direcciones aleatorias la MMCS es 0.30.
- **(b) `exercise_b_detection.py`**: escribe la regla de explicación, la puntuación de
  detección y el R² por token, y prueba dos unidades inventadas. Una unidad que se activa
  con el token 7 solo la mitad de las veces sigue sacando 0.99 en detección, mientras que
  su R² por token baja a 0.45: la detección perdona mucho.
- **(c) `exercise_c_attribution.py`**: escribe activación × gradiente en el modelo
  congelado y una ablación de una sola neurona. En el prompt 0, la atribución de la neurona
  principal es +2.52 y su caída real +1.57 en el modelo entrenado; en la copia aleatoria,
  −0.035 frente a −0.095.

## Pruebas

```bash
uv run pytest
```

Veintidós pruebas, unos 10 segundos, sin entrenamiento. Comprueban nuestras soluciones frente a
`src/`, los registros de los tramos frente al presupuesto de 5 minutos y 4 GB, los
resultados entre sí, y el explorable frente a los resultados.

## Para ir más lejos

- Dale al transcodificador lo que le corresponde: AuxK (una pérdida adicional que entrena
  los latentes muertos con lo que se les escapa a los vivos) o reinicialización para sus
  latentes muertos, y más pasos, hasta que su varianza sin explicar baje de la del SAE, como
  en el artículo. ¿Supera entonces al SAE en MMCS?
- Repite la sección 3 en el banco de ensayo con la aleatorización igualada (matched) de Heap
  et al., y con un modelo de lenguaje como juez; ¿cuál de las dos cierra la diferencia de
  0.19?
- Entrena los SAE del GPT-2 aleatorio con más pasos o con una regla de reinicialización, para
  que no mueran; luego vuelve a puntuarlos.
- Un barrido de anchuras (de 1 024 a 8 192 latentes) en el banco de ensayo: ¿un diccionario
  más ancho que la verdad divide las neuronas en latentes más finos, como encontraron Leask
  et al. con SAE de distintas anchuras en modelos reales?

## Punto de control: ahora deberías poder…

- decir qué te deja probar un modelo de unidades conocidas que un modelo normal no;
- calcular la MMCS y decir qué significan aquí 0.30, 0.6 y 0.8;
- decir qué hallazgo elimina el control con pesos aleatorios, y cuál dejó en pie aquí;
- decir por qué el acuerdo entre semillas es una comprobación útil y barata, y qué no puede mostrar;
- explicar por qué activación × gradiente es exacta en el modelo congelado (mientras la entrada de ninguna neurona conservada cruce el cero) y solo aproximada en el real;
- decir por qué un cociente de fidelidad cercano a 1 puede no significar nada.

## Siguiente

**La ruta 4 de un vistazo.** *Cuando una herramienta dice que una unidad del modelo
significa algo, ¿cómo sabes que es verdad?* El módulo 11 leyó neuronas con hooks, sondas y
patching, y encontró que tres neuronas no prueban nada y que una sonda necesita un control
con pesos aleatorios. El módulo 12 encontró que "las neuronas superan a las direcciones
aleatorias" necesita una copia sin entrenar o un control nulo GELU antes de significar
"aprendido". Las dos mediciones previstas del módulo 13 fallaron, y su control con pesos
aleatorios mostró que una red que no aprendió nada ya distingue las fotos de los dibujos
planos. Este módulo evaluó las herramientas frente a una verdad conocida: ocho de dieciséis
expectativas se sostuvieron, y un modelo aleatorio da unidades tan limpias como uno
entrenado.

El [módulo 14](../14-how-training-finds-a-solution/README.md) abre la ruta 5. Has leído lo
que el entrenamiento deja en un modelo; la ruta 5 pregunta cómo llegó hasta ahí el
entrenamiento.

## Enlaces

- Korznikov, Dontsov y Tutubalina, [Sparse Transformer: a Controlled Testbed for Mechanistic Interpretability](https://arxiv.org/abs/2610.19907) (2026)
- Heap, Lawson, Farnik y Aitchison, [Automated Interpretability Metrics Do Not Distinguish Trained and Random Transformers](https://arxiv.org/abs/2501.17727) (2025)
- Paulo y Belrose, [Sparse Autoencoders Trained on the Same Data Learn Different Features](https://arxiv.org/abs/2501.16615) (2025)
- Paulo, Shabalin y Belrose, [Transcoders Beat Sparse Autoencoders for Interpretability](https://arxiv.org/abs/2501.18823) (2025)
- Dunefsky, Chlenski y Nanda, [Transcoders Find Interpretable LLM Feature Circuits](https://arxiv.org/abs/2406.11944) (2024)
- Karvonen et al., [SAEBench](https://arxiv.org/abs/2503.09532) (2025): las mejoras en puntuaciones indirectas no se trasladan de forma fiable a tareas prácticas
- Wu et al., [AxBench](https://arxiv.org/abs/2501.17148) (2025): líneas base simples superan a los SAE en direccionamiento (steering) y en detección de conceptos
- Leask et al., [Sparse Autoencoders Do Not Find Canonical Units of Analysis](https://arxiv.org/abs/2502.04878) (2025)
- Eldan y Li, [TinyStories](https://arxiv.org/abs/2305.07759) (2023) · [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
- [SAELens](https://github.com/jbloomAus/SAELens) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que torch.
Ese archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.3`: la GPU de Apple puede tomar como
máximo 0.3 del conjunto de trabajo que recomienda Metal, 3.55 GB en este Mac de 16 GB, así
que una ejecución que crece más allá del presupuesto de 4 GB del módulo se detiene con un
error en lugar de empujar el Mac al intercambio con el disco (swap). Eso pasó dos veces
mientras construíamos este módulo, y las dos veces el arreglo fue tener menos cosas en
memoria a la vez. Cada trabajo largo se detiene y guarda cuando han pasado 4.5 minutos,
después de terminar el paso o el diccionario en curso (por eso un tramo duró 4.8), y sigue
donde se quedó en la siguiente llamada. El tiempo y el pico de memoria de cada tramo quedan
registrados en `results/*_log.jsonl`; la tabla está en [Ejecútalo](#ejecútalo).

### Ejecuciones fallidas y descartadas

El primer tramo de diccionarios guardó sus cuatro diccionarios y luego se detuvo en el tope
de MPS mientras registraba el modelo aleatorio; su fila en `results/dicts_log.jsonl` lo dice
y no tiene cifra de memoria. `results/library_log.jsonl` conserva dos ejecuciones
descartadas, cada una con una nota: una prueba rápida (smoke test), y un GPT-2 aleatorio
construido con los pesos sin inicializar (sección 6).

### La evaluación

| | Esperado antes de las ejecuciones | Resultado |
|---|---|---|
| T1 | Modelo disperso a menos de 0.10 nats del denso; ≥ 90% de las neuronas vivas | **cumplida**: 0.048 nats; 1,995 y 2,013 de 2,048 |
| T2 | En detección, las neuronas dispersas superan a las densas en ≥ 0.05 | **cumplida**: 0.76 frente a 0.56 |
| G1 | MMCS del transcodificador ≥ SAE + 0.10 | **fallida, al revés**: 0.625 frente a 0.802 |
| G2 | Variación entre semillas menor que la diferencia entre métodos | **cumplida**: variaciones 0.004, diferencia 0.18 |
| G3 | El transcodificador recupera ≥ la mitad de las neuronas, el SAE menos | **fallida**: 34.9%, SAE 63.0% |
| R1 | Detección del SAE de la copia aleatoria a menos de 0.05 del entrenado | **fallida**: 0.60 frente a 0.80 |
| R2 | Los diccionarios recuperan igual de bien las neuronas de la copia aleatoria (MMCS a menos de 0.10) | **cumplida**: 0.840 y 0.627 frente a 0.802 y 0.625 |
| R3 | R² por token más alto en la copia aleatoria, con una diferencia ≥ 0.10 | **fallida**: 0.00 frente a 0.05 |
| S1 | Las semillas del SAE comparten < 80%; las del transcodificador comparten más | **cumplida a medias**: SAE 79.3%; transcodificador 70.4%, menos |
| S2 | ≥ 90% de los latentes sobre la verdad compartidos, < 50% de los que están fuera de ella | **cumplida para el SAE** (94.5%, 0%); transcodificador 87.7%, 0% |
| A1 | Atribución frente a ablación real, r ≥ 0.8 | **cumplida**: 0.88 |
| A2 | Las 10 primeras superan a 10 al azar en todos los prompts, mediana ≥ 5× | **cumplida**: 20 de 20, 73× |
| A3 | Las 20 primeras conservan ≥ 0.8 de P(objetivo) | **cumplida**: 0.96 |
| A4 | La copia aleatoria también r ≥ 0.8 | **fallida**: 0.42 |
| L1 | Detección del SAE del GPT-2 aleatorio a menos de 0.05 del entrenado | **fallida**: 0.52 frente a 0.70 |
| L2 | R² por token más alto en el GPT-2 aleatorio, con una diferencia ≥ 0.10 | **fallida**: −0.02 frente a 0.62 |

Contando S1 como fallo y S2 como cumplida, ocho de dieciséis se sostuvieron.
