<!-- i18n: source=README.md sha256=6a9ce9a53400 -->
# Módulo 27: La memoria como matriz: la regla delta

El módulo 18 construyó modelos recurrentes que llevan consigo un estado de tamaño
fijo en lugar de una caché KV. Este módulo hace una sola pregunta sobre ese estado:

> **¿Cuánto puede recordar un estado de tamaño fijo, y por qué el campo pasó del
> decaimiento a la regla delta?**

Aquí el estado es una matriz S que guarda valores bajo claves. Escribe el valor v
bajo la clave k; más tarde, `S k` lo devuelve. Todas las capas de este módulo leen
así. Se distinguen en una línea: cómo escriben. El módulo tiene cinco secciones, cada
una con una figura y sus números al lado:

1. **Escribir en una sola matriz, sin entrenar**: cuatro reglas de escritura, cuántos pares conserva cada una, y cuáles.
2. **Dos formas de calcular la misma capa**: un bucle sobre los tokens, y fragmentos de 64 tokens a la vez; coinciden, y los fragmentos son de 7 a 28 veces más rápidos.
3. **Modelos entrenados en una tarea de recuerdo**: cinco mezcladores (mixers), tres tamaños de estado, dos semillas cada uno.
4. **Una capa de atención de cada cuatro**: un híbrido en la misma tarea.
5. **Al estilo de la biblioteca**: Qwen3.5-0.8B, un híbrido con Gated DeltaNet, frente a Qwen3-0.6B, un transformer, en MLX.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió. La expectativa de cada experimento quedó escrita
antes de ejecutarlo; el README da cada una y dice dónde falló.

Este es el tercer módulo de la ruta 6, **Señal y memoria**. Léelo después del
[módulo 18](../18-beyond-attention/README.md), cuya recurrencia selectiva vuelve aquí
como la regla de "decaimiento". Después, el [módulo 19](../19-scaling-laws/README.md)
abre la ruta 7.

**🕹 Interactivo:** [La memoria como matriz](../../explorables/27-memory-as-a-matrix.html):
escribe pares en un estado de dos números y mira cuáles sobreviven con cada regla;
luego, 32 números; luego, los modelos entrenados y los dos reales.

**✅ Cuestionario:** [10 preguntas](../../quizzes/27.html): ponte a prueba cuando hayas leído las cinco secciones.

## Objetivos

Al terminar podrás:

- escribir la atención lineal, el decaimiento, la regla delta y la regla delta con compuerta en una línea cada una;
- mostrar que la escritura de la regla delta es un paso de descenso de gradiente;
- decir qué pares conserva cada regla cuando el estado está lleno, y por qué;
- calcular la regla delta por fragmentos con una sola resolución triangular, y compararla con el bucle;
- entrenar modelos pequeños en recuerdo asociativo con varias consultas y leer cuánto recuerdan según el tamaño del estado;
- contar lo que un modelo híbrido guarda entre tokens a partir de su configuración, y compararlo con una medición.

## 1 · Escribir en una sola matriz, sin entrenar

Un estado S de tamaño d_v × d_k guarda valores bajo claves: escribes v bajo k y lees
`S q` para una consulta q. Hay cuatro formas de escribir, cada una en una línea
([`src/memory.py`](python/src/memory.py)):

```
linear attention   S ← S + β v kᵀ
decay              S ← α S + β v kᵀ
delta rule         S ← S + β (v − S k) kᵀ
gated delta rule   S ← α S + β (v − α S k) kᵀ
```

β en (0, 1] es la fuerza de escritura; α en (0, 1], un decaimiento. La atención lineal
suma el par nuevo encima de todo lo demás (Katharopoulos et al., 2020). El decaimiento
primero encoge todo, así que los pares viejos se desvanecen; con un α por cabeza y por
paso, elegido a partir de la entrada, es la recurrencia selectiva del módulo 18, la
forma de Mamba-2, escrita con q, k y v (la sección 2 comprueba que las dos dan los
mismos números). La regla delta primero pregunta qué devuelve ya S para k, `S k`, y
escribe solo la diferencia. Si k ya se había escrito con otro valor, el valor viejo se
reemplaza; el nuevo no se le suma (Schlag et al., 2021, la llevaron a la atención lineal;
la regla en sí es de Widrow y Hoff, de 1960). Una capa que escribe así se llama
DeltaNet. La regla delta con compuerta hace las dos cosas; su capa es Gated DeltaNet
(Yang, Kautz y Hatamizadeh, 2024).

**La regla delta es un paso de gradiente.** Toma la pérdida ½‖S k − v‖²: lo lejos que
está de v la respuesta del estado para k. Su gradiente respecto a S es (S k − v) kᵀ. Un
paso de descenso de gradiente con tasa β da `S − β (S k − v) kᵀ`, la regla delta. El
estado aprende, token a token, a llevar claves a valores.
[`src/capacity.py`](python/src/capacity.py) lo comprueba con autograd en 100 casos al
azar: la mayor diferencia es 0: idénticos, en float64. El ejercicio (a) lo escribe.

**Cuántos pares caben.** `capacity.py` escribe n pares de vectores unitarios al azar en
un estado de 32 × 32 (d_k = d_v = 32), con β = 1, y luego vuelve a leer todas las
claves. Una lectura cuenta como correcta cuando queda más cerca de su propio valor que
de cualquier otro de los n valores. Cada punto es la media de 20 sorteos. Las mismas
ejecuciones con claves que comparten una dirección, de modo que dos cualesquiera tienen
un coseno cercano a 0.5, muestran qué pasa cuando las claves se parecen, como suele
ocurrir con las claves aprendidas.

![Pares leídos correctamente frente a pares escritos, con claves al azar y correlacionadas; recuerdo según la antigüedad con 64 pares](figures/capacity.png)

| Pares escritos | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| lineal | 1.00 | 1.00 | 0.99 | 0.83 | 0.46 |
| decaimiento, α = 0.95 | 1.00 | 1.00 | 0.75 | 0.40 | 0.20 |
| delta | 0.99 | 0.98 | 0.81 | 0.47 | 0.22 |
| delta con compuerta, α = 0.95 | 0.99 | 0.91 | 0.56 | 0.28 | 0.14 |
| delta, 10 pasadas sobre los pares | 1.00 | 1.00 | 0.99 | 0.54 | 0.23 |
| *claves correlacionadas:* lineal | 0.74 | 0.33 | 0.13 | 0.06 | 0.03 |
| *claves correlacionadas:* delta | 0.62 | 0.37 | 0.31 | 0.19 | 0.10 |
| *claves correlacionadas:* delta, 10 pasadas | 1.00 | 1.00 | 0.93 | 0.41 | 0.13 |

**Escrito antes de la primera ejecución**: la lineal baja de 0.5 cerca de los 64 pares;
la regla delta lee correctamente al menos tantos pares como la lineal con cualquier n;
el decaimiento conserva solo los últimos 20, más o menos; la regla delta con 10 pasadas
es exacta hasta 32 pares; al sobrescribir, la regla delta devuelve el valor nuevo y la
lineal, una mezcla.

Lo que muestran las ejecuciones:

- **Con claves al azar, la atención lineal supera a la regla delta de una sola pasada.**
  Con 64 pares, la lineal lee bien 0.83; la regla delta, 0.47. Aquí la expectativa
  falló. Las claves al azar en 32 dimensiones forman casi ángulos rectos, así que una
  simple suma mezcla los pares solo un poco. El borrado de la regla delta, con β = 1,
  también quita una parte de cada par más viejo cuya clave se inclina hacia la nueva.
- **Las dos conservan pares distintos.** Con 64 pares (panel derecho), la lineal
  conserva todos los pares más o menos por igual, 0.83 de los 16 más viejos y 0.82 de
  los 16 más nuevos. La regla delta conserva 0.96 de los más nuevos y 0.07 de los más
  viejos; el decaimiento es aún más tajante (0.98 frente a 0.02). Un estado con la
  regla delta sigue siendo exacto para lo último que vio y suelta el resto.
- **Sobrescribir.** Escribe k₁ con un valor, luego otros ocho pares, luego k₁ con un
  valor nuevo. La lectura de la regla delta tiene coseno 1.00 con el valor nuevo y
  -0.03 con el viejo: reemplazado. La lectura de la atención lineal es una mezcla,
  coseno 0.66 con el nuevo y 0.66 con el viejo.
- **Las claves correlacionadas perjudican a todas las reglas de una sola pasada.** La
  lineal baja de la mitad con 12 pares; la regla delta, con 16. A partir de 12 pares,
  la regla delta conserva más que la lineal (0.31 frente a 0.13 con 32).
- **Con más pasadas, la regla delta se vuelve un ajuste por mínimos cuadrados.** Repite
  las escrituras diez veces y el estado converge a la S que mejor lleva todas las
  claves a todos los valores: exacta hasta 32 pares al azar (0.99), ya que 32 claves en
  32 dimensiones se ajustan exactamente, y 1.00 con 16 pares correlacionados. La
  distancia entre una pasada y diez es lo que pueden recuperar una clave aprendida y un
  β aprendido.

**Frente a las expectativas:** la atención lineal aguantó mucho más de lo esperado (por
encima de la mitad hasta los 128 pares, no 64), y la regla delta no la igualó con
cualquier n: dos expectativas fallidas. El decaimiento conservó aproximadamente los 24
pares más nuevos por encima de la mitad, cerca de los 20 esperados; diez pasadas fueron
exactas hasta 32 pares, y la prueba de sobrescritura salió como se esperaba.

## 2 · Dos formas de calcular la misma capa

La generación ejecuta el bucle: una escritura y una lectura por token. El entrenamiento
quiere todas las posiciones a la vez. Para la atención lineal y el decaimiento,
desenrollar el bucle da una matriz (T × T) aplicada a los valores, la misma forma
matricial que la recurrencia selectiva del módulo 18. La regla delta es más difícil:
cada escritura depende de lo que S devuelve para k, que depende de todas las escrituras
anteriores.

La solución es trabajar por fragmentos de C tokens (Yang et al., 2024,
[arXiv 2406.06484](https://arxiv.org/abs/2406.06484)). Dentro de un fragmento que parte
del estado S₀, escribe el cambio de cada paso como `u_t k_tᵀ`, donde u_t es el error
escalado del paso t. Cada u_t depende de los anteriores a través de un solo sistema
triangular inferior:

```
(I + A) U = diag(β) (V − diag(g) K S₀ᵀ)      A[t, i] = β_t (g_t / g_i) k_t · k_i  for i < t
O = diag(g) Q S₀ᵀ + (tril(Q Kᵀ) ⊙ Γ) U        Γ[t, i] = g_t / g_i, the decay from i to t
```

g_t es el producto de los decaimientos desde el inicio del fragmento (todos 1 si no hay
compuerta). Una sola resolución triangular da todos los u_t, y entonces cada salida
es un producto de matrices. El fragmento le pasa su último estado al siguiente.
`memory.chunked` hace esto para las cuatro reglas; en las dos reglas sin delta, A es 0 y
U es simplemente diag(β) V. El ejercicio (b) resuelve el sistema por sustitución hacia
delante, fila a fila. `memory.py` hace la misma sustitución por bloques: invierte
bloques de 1 × 1, los une de dos en dos en bloques de 2 × 2, luego de 4 × 4, hasta 64 × 64, seis
rondas de productos de matrices. La resolución triangular del propio torch da la
misma respuesta, pero es lenta en la GPU de Apple.

Nuestra primera fórmula por fragmentos era exacta en el papel, pero fallaba en float32
con claves que se parecen, y las de un modelo entrenado se parecen. La resolución por
bloques de arriba la reemplazó, y se repitieron todas las ejecuciones que usan una regla
de escritura ([notas de laboratorio](#notas-de-laboratorio)).

[`src/forms.py`](python/src/forms.py) ejecuta las dos formas con las mismas entradas al
azar (lote (batch) de 8, 4 cabezas, d_k = 32, T = 512, fragmentos de 64):

| Regla | Mayor diferencia, bucle frente a fragmentos | Mayor salida |
|---|---|---|
| lineal | 5.2 × 10⁻⁶ | 9.8 |
| decaimiento | 7.2 × 10⁻⁷ | 2.1 |
| delta | 1.5 × 10⁻⁶ | 4.2 |
| delta con compuerta | 7.2 × 10⁻⁷ | 1.9 |

Redondeo de float32, nada más. La recurrencia selectiva del módulo 18, copiada en
[`src/m18_selective.py`](python/src/m18_selective.py), frente a la regla de decaimiento
con q = C, k = B, v = x, β = Δ: 1.4 × 10⁻¹³ en float64. Las dos son la misma capa.

![Tiempo de las pasadas hacia delante y hacia atrás de la regla delta con compuerta, bucle frente a fragmentos, a medida que crece la secuencia](figures/forms.png)

| ms, hacia delante + hacia atrás | T = 256 | 512 | 1,024 | 2,048 |
|---|---|---|---|---|
| bucle, CPU | 80.9 | 189.8 | 468.9 | 1,450.4 |
| fragmentos de 64, CPU | 10.9 | 21.7 | 49.6 | 112.2 |
| bucle, MPS | 79.9 | 123.1 | 315.2 | 1,197.8 |
| fragmentos de 64, MPS | 7.9 | 12.0 | 27.9 | 43.3 |

En MPS los fragmentos van de 10 a 28 veces más rápido que el bucle; en la CPU, de 7 a 13
veces. El tiempo del bucle crece más rápido que T: se multiplica por 18 en la CPU para
una longitud 8 veces mayor. Otros trabajos compartían el Mac, así que lee las
proporciones, no los milisegundos. Todos los entrenamientos de la sección 3 usan la
forma por fragmentos; al final de cada uno, la salida por fragmentos del modelo entrenado
se comparó con la de su bucle en dos secuencias: la mayor diferencia entre todas las
ejecuciones es 2.2 × 10⁻⁴ en los logits.

## 3 · Modelos entrenados en una tarea de recuerdo

**La tarea.** Recuerdo asociativo con varias consultas (multi-query associative recall,
MQAR; Arora et al., 2023, [arXiv 2312.04927](https://arxiv.org/abs/2312.04927)): una
secuencia enumera pares clave-valor y luego vuelve a preguntar por claves; en cada
consulta, el modelo debe decir el valor que iba con ella. Zoology, el artículo que la
creó, encontró que el 82% de la diferencia de perplejidad entre la atención y los
modelos de convolución con compuerta de su época venía de este tipo de recuerdo. Aquí
([`src/models.py`](python/src/models.py)): un vocabulario de 512 tokens (claves de la
primera mitad, valores de la segunda), secuencias de 128 tokens con 4 a 48 pares, y
luego consultas en todas las posiciones restantes. Solo se puntúan las consultas.

**Los modelos.** Un mismo armazón para todos: embedding, dos bloques, normalización,
cabeza de salida; anchura 64; unos 134 000 parámetros. Un bloque es un mezclador y luego
un MLP pequeño, cada uno pre-norm y residual. El mezclador proyecta q, k y v, los pasa
por una convolución causal corta (núcleo de 4, para que el token de la clave pueda
influir en lo que se escribe en la posición del valor), y luego aplica una de las cuatro
reglas de escritura sobre cabezas de tamaño d_k, o bien atención softmax. Las claves y
las consultas se escalan a longitud unitaria, como hace DeltaNet. Solo cambia el
mezclador.

**El tamaño del estado.** Un mezclador con memoria guarda H × d_k × d_k números por
capa, con H = 64 / d_k cabezas: 64 × d_k. Las cabezas de 8, 16 y 32 dan 4 096, 8 192 y
16 384 bytes en dos capas, en float32. La atención softmax guarda todas las claves y
todos los valores: 131 072 bytes después de 128 tokens, y sigue creciendo.

**Entrenamiento** ([`src/mqar.py`](python/src/mqar.py)): AdamW, tasa máxima 3 × 10⁻³, 100
pasos de warmup, planificación coseno hasta el 10%, weight decay (decaimiento de pesos)
de 0.1, lotes de 32, 4 000 pasos. Los primeros 1 000 pasos usan solo 4 y 8 pares; luego
cada lote toma el siguiente entre 4, 8, 16, 32 y 48. La exactitud se mide con 512
secuencias reservadas por cada número de pares, las mismas en todas las ejecuciones. La
semilla 0 se ejecutó en MPS y la semilla 1 en la CPU, para usar ambos a la vez.

**Tres cambios después de las ejecuciones piloto, antes de la rejilla.** En las
ejecuciones piloto con todos los números de pares desde el principio, los modelos con regla delta se
quedaron en el nivel del azar durante miles de pasos, mientras que la atención lineal
aprendió en unos cientos; una ejecución piloto posterior al arreglo de la sección 2 siguió igual.
Tres cambios, hechos para todos los mezcladores: el currículo de 1 000 pasos; la fuerza
de escritura β, que empieza cerca de 0.12 en lugar de 0.5, para que un estado recién
creado con la regla delta se comporte como la atención lineal; y la rejilla, reducida de
anchura 128 y 256 tokens a anchura 64 y 128 tokens, para que cupiera en el tiempo
disponible.

![Exactitud según los pares con cabezas de 16; exactitud con 48 pares según los bytes guardados](figures/mqar.png)

| Exactitud con 48 pares, media de 2 semillas | Cabezas de 8 (4,096 B) | Cabezas de 16 (8,192 B) | Cabezas de 32 (16,384 B) |
|---|---|---|---|
| atención lineal | 0.429 (±0.050) | 0.862 (±0.052) | 0.985 (±0.000) |
| decaimiento | 0.368 (±0.031) | 0.866 (±0.036) | 0.985 (±0.000) |
| regla delta | 0.363 (±0.070) | 0.884 (±0.020) | 0.982 (±0.001) |
| regla delta con compuerta | 0.220 (±0.031) | 0.863 (±0.013) | 0.986 (±0.003) |
| atención softmax, cabezas de 16 (caché 131,072 B) | 1.000 | | |

| Exactitud con 16 pares | Cabezas de 8 | Cabezas de 16 | Cabezas de 32 |
|---|---|---|---|
| atención lineal | 0.941 (±0.021) | 0.997 (±0.002) | 1.000 (±0.000) |
| decaimiento | 0.912 (±0.014) | 0.998 (±0.001) | 1.000 (±0.000) |
| regla delta | 0.898 (±0.049) | 0.999 (±0.000) | 1.000 (±0.000) |
| regla delta con compuerta | 0.774 (±0.055) | 0.999 (±0.000) | 1.000 (±0.000) |

± es la mitad de la diferencia entre las dos semillas. Los valores por semilla de cada
ejecución están en `results/mqar.json` (`grid.*.seeds`). Todas las semillas de todos los
modelos de dos capas aprendieron: leyeron bien al menos la mitad de las consultas con 4
pares.

**Escrito antes de la rejilla**: la atención, al menos 0.95 en todas partes; con cabezas
de 32, las reglas delta al menos tan buenas como la atención lineal con 48 pares; la
exactitud sube con el tamaño de cabeza en todas las reglas; delta y delta con compuerta
a menos de 0.1 de la lineal con cabezas de 16; el decaimiento, el más bajo con 48 pares.
Lo que nos haría cambiar de opinión: la atención lineal por delante de la regla delta en
todos los tamaños de cabeza por más que la variación entre semillas.

Lo que muestran las ejecuciones:

- **Decide el tamaño del estado; la regla de escritura, apenas.** Con 48 pares, todas las
  reglas suben: entre 0.2 y 0.4, aproximadamente, con cabezas de 8; entre 0.86 y 0.88,
  aproximadamente, con cabezas de 16; 0.98 o 0.99 con cabezas de 32. Con un mismo tamaño
  de cabeza, las cuatro reglas quedan cada una dentro de la variación entre semillas de
  las otras, con dos excepciones: la regla delta con compuerta queda atrás con cabezas de 8
  (0.220 frente a 0.429 de la atención lineal), y la regla delta queda atrás con cabezas de
  32, aunque por menos de 0.005 (0.982 frente a 0.985).
- **La atención softmax lee bien todas las consultas** (1.000 con 48 pares) con una caché
  de 131 072 bytes, 8 veces el mayor estado recurrente. Su caché seguiría creciendo con
  una secuencia más larga; los estados, no.
- **Ninguna regla es claramente mejor a esta escala.** La prueba de la ventaja de la
  regla delta, fijada de antemano (la atención lineal por delante por más que la
  variación entre semillas en todos los tamaños de cabeza), no se activó, pero lo
  contrario tampoco: con cabezas de 8, la atención lineal aventaja a la regla delta en
  0.066, dentro de la diferencia entre semillas. La sección 1 predice esto para claves
  que un modelo puede separar; la ventaja de la regla delta, sobrescribir una clave,
  nunca entra en juego aquí, porque MQAR escribe cada clave una sola vez.
- **Todas las ejecuciones de la rejilla con capas de memoria seguían mejorando al final.**
  En los últimos 1 000 pasos, la exactitud con 48 pares aumentó en 0.045 como máximo
  (donde más, con cabezas de 8). Entrenar más subiría los números de los estados pequeños; si separaría
  las reglas, esta rejilla no puede decirlo.

Frente a las expectativas: atención al menos 0.95, cumplida; reglas delta a la par de la
atención lineal con cabezas de 32, cumplida (todas a menos de 0.005); exactitud que sube
con el tamaño de cabeza en todas las reglas, cumplida; delta y delta con compuerta a
menos de 0.1 de la lineal con cabezas de 16, cumplida; decaimiento el más bajo con 48
pares, fallida (con cabezas de 8 la más baja es la regla delta con compuerta; en los
demás tamaños, el decaimiento queda en medio del grupo).

Las dos reglas con compuerta empiezan con su decaimiento α en 0.99. Con 0.95, un par
escrito 90 tokens atrás conserva el 1% de su tamaño, y en una primera rejilla los modelos
delta con compuerta y cabezas de 8 no aprendieron
([notas de laboratorio](#notas-de-laboratorio)).

## 4 · Una capa de atención de cada cuatro

Los híbridos en producción conservan unas pocas capas de atención entre muchas
recurrentes; Qwen3.5 conserva una de cada cuatro (sección 5).
[Jelassi et al.](https://arxiv.org/abs/2402.01032) demuestran la razón en el caso de
copiar: un estado fijo no puede copiar cadenas más largas de lo que le cabe, mientras que
dos capas de atención sí pueden. La sección 4 entrena modelos de cuatro capas en la misma
tarea: todas delta con compuerta, la atención como segunda o como última capa, y todas de
atención. Cabezas de 8, donde los estados de la sección 3 son más pequeños, dos semillas
cada uno, la misma receta. Una capa de memoria guarda aquí 2 048 bytes; una de atención,
65 536 después de 128 tokens.

![Exactitud por número de pares en las cuatro disposiciones](figures/hybrid.png)

| Cuatro capas, cabezas de 8 | 16 pares | 32 pares | 48 pares | Semillas que aprendieron | Bytes guardados después de 128 tokens |
|---|---|---|---|---|---|
| 4 × delta con compuerta | 0.004 (±0.001) | 0.004 (±0.001) | 0.004 (±0.000) | 0 de 2 | 8,192 |
| atención en segundo lugar | 0.467 (±0.300) | 0.217 (±0.158) | 0.127 (±0.092) | 2 de 2 | 71,680 |
| atención en último lugar | 0.156 (±0.145) | 0.054 (±0.047) | 0.033 (±0.027) | 1 de 2 | 71,680 |
| 4 × atención | 1.000 (±0.000) | 1.000 (±0.000) | 1.000 (±0.000) | 2 de 2 | 262,144 |

**Escrito antes de las ejecuciones**: una sola capa de atención recupera más del 80% de
la distancia entre todas delta con compuerta y todas de atención con 48 pares; dónde se
coloca importa menos que la variación entre semillas.

Lo que muestran las ejecuciones:

- **Cuatro capas delta con compuerta nunca aprendieron.** Las dos semillas se quedaron en
  el nivel del azar (0.004 con 48 pares, 0.005 con 4) durante los 4 000 pasos, con la
  receta que entrenó a todos los modelos de dos capas de la sección 3. Cuatro capas de
  atención aprendieron con las dos semillas (1.000).
- **Una capa de atención permitió aprender a los híbridos, en parte.** Con la atención
  en segundo lugar, las dos semillas aprendieron, pero llegaron solo a 0.127 con 48 pares, por
  debajo del modelo de dos capas delta con compuerta del mismo tamaño de cabeza (0.220).
  Con la atención en último lugar, una semilla aprendió y la otra no (0.033 de media).
- **Así que esta sección mide el entrenamiento, no la memoria.** Con el modelo recurrente
  puro en el nivel del azar, no hay distancia que recuperar. La prueba escrita antes de
  las ejecuciones, más del 80% de la distancia recuperada, falló por mucho (12%), y si
  importa dónde se coloca la capa de atención no se puede leer en dos semillas con una
  variación tan grande (0.183 con 48 pares para la atención en segundo lugar).

La causa probable es la receta, no las capas: una sola tasa de aprendizaje y 4 000 pasos
para todas las profundidades. Los modelos de dos capas de la sección 3 salieron del nivel
del azar (la mitad de las consultas bien con 4 pares) después de 500 a 1 250 pasos; los
híbridos de cuatro capas que aprendieron tardaron de 2 000 a 3 000. Puede que cuatro
capas de memoria apiladas necesiten más pasos o una tasa más baja. Este módulo no probó
ninguna de las dos cosas. Los híbridos de la propia Zoology
([arXiv 2312.04927](https://arxiv.org/abs/2312.04927)) y los de Gated DeltaNet se
entrenaron con tasas ajustadas y muchos más datos.

## 5 · Al estilo de la biblioteca: un híbrido con Gated DeltaNet frente a un transformer

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) apila 24 capas: tres capas Gated
DeltaNet y luego una de atención, seis veces. Cada capa Gated DeltaNet guarda 16 matrices
de 128 × 128 en float32, más las tres últimas entradas de su convolución corta. Sus seis
capas de atención guardan 2 cabezas clave-valor de 256 por token.
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) es un transformer corriente: 28
capas de atención, 8 cabezas clave-valor de 128. Los dos se ejecutan aquí con pesos de 4
bits mediante `mlx-lm`:

```python
model, tok = load("mlx-community/Qwen3.5-0.8B-4bit")
cache = make_prompt_cache(model)          # one ArraysCache per Gated DeltaNet layer, one KVCache per attention layer
```

[`src/library.py`](python/src/library.py) le da a cada modelo un texto de
tiny-shakespeare de exactamente 512, 4 096 o 16 384 tokens, con "Remember this: the pass
code is 4817." (recuerda este código de acceso) después del primer 5% y "What
was the pass code? The pass code is" (¿cuál era el código de acceso? El código de acceso
es) al final. El modelo lee el texto en pasos de 512 tokens y luego escribe 24 tokens con
decodificación voraz ("greedy"). Tres códigos de acceso por longitud. Los dos modelos
tienen tokenizadores distintos, así que la misma longitud en tokens es un texto
ligeramente distinto.

![Bytes de la caché, tiempo de lectura del contexto y tokens nuevos por segundo, en tres longitudes](figures/library.png)

| | 512 tokens | 4,096 | 16,384 |
|---|---|---|---|
| Qwen3-0.6B, caché | 58,720,256 B | 469,762,048 B | 1,879,048,192 B |
| Qwen3.5-0.8B, caché | 25,829,376 B | 69,869,568 B | 220,864,512 B |
| Qwen3-0.6B, segundos para leer el contexto | 0.12 | 1.26 | 9.54 |
| Qwen3.5-0.8B, segundos para leer el contexto | 0.20 | 1.67 | 7.16 |
| Qwen3-0.6B, tokens nuevos por segundo | 62.7 | 44.4 | 20.6 |
| Qwen3.5-0.8B, tokens nuevos por segundo | 59.8 | 56.4 | 65.6 |
| Qwen3-0.6B, códigos de acceso encontrados | 3 de 3 | 3 de 3 | 3 de 3 |
| Qwen3.5-0.8B, códigos de acceso encontrados | 3 de 3 | 3 de 3 | 3 de 3 |

Los bytes de la caché se cuentan en los propios arrays de la caché, después del contexto.
Qwen3-0.6B añade 114 688 bytes por token. Qwen3.5-0.8B añade 12 288, los de sus seis capas
de atención, sobre una base fija de 19 537 920 bytes (18.6 MB) para sus 18 capas Gated
DeltaNet. Su caché es la más pequeña a partir de 191 tokens; con 16 384 tokens ocupa
211 MB frente a 1.75 GB. El ejercicio (c) predice cada uno de estos recuentos solo a
partir de las configuraciones.

Las velocidades son medianas de tres pruebas (la primera prueba de cada combinación de
modelo y longitud es más lenta, porque es cuando MLX compila sus kernels), con otros
trabajos en el Mac. Leer el contexto es más rápido con Qwen3-0.6B hasta 4 096 tokens, y con
Qwen3.5-0.8B cuando son 16 384. Escribir es
distinto: Qwen3-0.6B baja de 62.7 a 20.6 tokens nuevos por segundo a medida que crece su
caché, porque cada token nuevo la lee entera, mientras que Qwen3.5-0.8B se mantiene entre
56.4 y 65.6. Los dos modelos encontraron todos los códigos de acceso, en todas las
longitudes: el código estaba a plena vista, cerca del principio, y un solo dato está muy
por debajo de lo que MQAR le pide a un estado.

**Escrito antes de la ejecución**: la caché de Qwen3.5, más pequeña a partir de unos 200
tokens; Qwen3-0.6B más rápido al decodificar con 512 tokens y Qwen3.5 más rápido con 16k;
los dos encuentran el código de acceso con 512 y 4 096 tokens. Todas cumplidas: 191
tokens; 62.7 frente a 59.8 con 512 (un margen dentro del ruido), 65.6 frente a 20.6 con
16k.

**Dónde encaja esto.** Los autores de Gated DeltaNet reportan que supera a Mamba-2 y a
DeltaNet, y que los híbridos con atención son aún mejores
([arXiv 2412.06464](https://arxiv.org/abs/2412.06464)). RWKV-7 escribe con una regla delta
generalizada, con compuertas por canal y tasas de escritura aprendidas
([arXiv 2503.14456](https://arxiv.org/abs/2503.14456)). Kimi Linear combina, capa por
capa, una regla delta de compuerta más fina con atención, y reporta hasta un 75% menos de
caché KV y hasta 6× la velocidad de decodificación con 1 millón de tokens
([arXiv 2510.26692](https://arxiv.org/abs/2510.26692)). Mamba-3 conserva los decaimientos
pero hace que el estado tome valores complejos, y reporta +0.6 puntos sobre Gated DeltaNet con
1.5 mil millones de parámetros ([arXiv 2603.15569](https://arxiv.org/abs/2603.15569)).
DeltaProduct da varios pasos delta por token para un mejor seguimiento de estado
([arXiv 2502.10297](https://arxiv.org/abs/2502.10297)). LFM2 toma otro camino, para
teléfonos: convoluciones cortas con compuerta y unas pocas capas de atención
([arXiv 2511.23404](https://arxiv.org/abs/2511.23404)). Hay una interpretación en disputa:
si las capas que aprenden en tiempo de prueba de verdad memorizan qué valor va con cada
clave, o actúan como atención lineal aprendida; Liu et al. defienden lo segundo
([arXiv 2602.21204](https://arxiv.org/abs/2602.21204)). La sección 1 de este módulo
muestra la visión del paso de gradiente; no resuelve qué hacen las capas entrenadas.

## Entonces, ¿por qué cambió el campo?

Las ejecuciones de este módulo dan una razón, de la sección 1. El decaimiento solo
desvanece los pares viejos. La regla delta reemplaza el valor bajo una clave escrita dos
veces (coseno 1.00 con el valor nuevo, donde la atención lineal devuelve una mezcla), y
con claves correlacionadas conserva más pares que la lineal a partir de 12 pares. La tarea
de recuerdo de la sección 3 nunca necesita eso: MQAR escribe cada clave una sola vez, y ahí
ninguna regla fue claramente mejor a esta escala. Así que el argumento a favor del cambio
se apoya en sobrescribir, algo que este módulo muestra en una matriz sola, no en un modelo
entrenado.

## Preparación

```bash
cd modules/27-memory-as-a-matrix/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| El corpus del módulo 04, tiny-shakespeare | 1.1 MB | guardado en el repositorio: `../04-attention-transformer/corpus/`, texto de relleno para la sección 5 |
| `mlx-community/Qwen3-0.6B-4bit`, revisión `73e3e38d` | 351 MB | caché de Hugging Face, en la primera ejecución de `library.py qwen3` |
| `mlx-community/Qwen3.5-0.8B-4bit`, revisión `da28692b` | 652 MB | caché de Hugging Face, en la primera ejecución de `library.py qwen3.5` |

Las secciones 1 a 4 no necesitan ninguna descarga. Los dos modelos Qwen tienen licencia
Apache-2.0. El archivo de Qwen3.5 también contiene un codificador de visión, que `mlx-lm`
descarta al cargar.

Cada script limita su propia memoria; cómo lo hace está en las
[notas de laboratorio](#notas-de-laboratorio). El presupuesto de este módulo es más
estricto: cada script y cada tramo deben tener un pico de menos de 4 GB y terminar en
menos de cinco minutos, y `tests/test_results.py` comprueba con ese límite cada pico
registrado. Los entrenamientos de las secciones 3 y 4 tardan más de cinco minutos en
total, así que se ejecutan en tramos de 4.5 minutos como máximo, y cada uno retoma desde
un checkpoint.

| Script | Minutos | Pico de RSS | Pico de memoria de GPU |
|---|---|---|---|
| `src/capacity.py` | 0.04 | 0.22 GB | 0 (CPU) |
| `src/forms.py` | 0.29 | 0.51 GB | 0.11 GB (driver de MPS) |
| `src/mqar.py`, 44 tramos | 185 min en total, tramo más largo 4.52 | 1.00 GB | 1.71 GB (driver de MPS) |
| `src/library.py qwen3` | 0.69 | 0.89 GB | 2.62 GB (pico de MLX) |
| `src/library.py qwen3.5` | 0.57 | 1.22 GB | 1.41 GB (pico de MLX) |

Medido en un Apple M5 con 16 GB, torch 2.14.1, MLX 0.32.4, mlx-lm 0.32.2, mientras otros
trabajos compartían el Mac. Los tiempos llevan ese ruido; los recuentos de bytes, no.

## Ejecútalo

Secciones 1 y 2, cada una en bastante menos de un minuto:

```bash
uv run python src/capacity.py --figures
```

```bash
uv run python src/forms.py --figures
```

Secciones 3 y 4: ejecuta hasta que imprima `pending: 0` (unas 3 horas de entrenamiento en
un solo dispositivo) y luego resume:

```bash
uv run python src/mqar.py run
```

```bash
uv run python src/mqar.py summarize --figures
```

`--only grid,_s0` o `--device cpu` reparten las ejecuciones, por ejemplo entre dos
terminales, una en MPS y otra en la CPU.

Sección 5, un modelo por llamada, y luego se combinan:

```bash
uv run python src/library.py qwen3
```

```bash
uv run python src/library.py qwen3.5
```

```bash
uv run python src/library.py merge --figures
```

Vuelve a dibujar todas las figuras, o reescribe el bloque de datos del explorable, a
partir de los JSON guardados en el repositorio:

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar.
Los tres se ejecutan en la CPU en un segundo.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_delta_step.py`**: escribe la escritura de la atención lineal y la de
  la regla delta, y un paso de gradiente con autograd; comprueba que la regla delta es ese
  paso. Luego escribe una clave dos veces y predice qué devuelve cada regla.
- **(b) `exercise_b_chunk.py`**: resuelve (I + A) U = diag(β) V por sustitución hacia
  delante y calcula de una vez un fragmento de la regla delta; la prueba lo compara con el
  bucle y con `memory.unit_lower_inverse`.
- **(c) `exercise_c_cache.py`**: a partir de la configuración de cada modelo, los bytes
  que ocupa su caché después de T tokens; la prueba compara tu recuento con las seis
  mediciones de la sección 5.

## Pruebas

```bash
uv run pytest
```

78 pruebas, unos segundos, sin cargar ningún modelo. Comprueban nuestras soluciones con `src/`,
el bucle con los fragmentos en todas las reglas (con y sin un estado inicial recibido), la
regla de decaimiento con la forma del módulo 18, la fórmula en producto de la inversa
triangular, que todos los modelos son causales, los lotes de MQAR, cada pico registrado
con el presupuesto de 4 GB y cinco minutos, los resultados entre sí, y el explorable con
los resultados.

## Punto de control: ahora deberías poder…

- escribir las cuatro reglas y decir qué le hace cada una a una clave escrita dos veces;
- deducir la regla delta a partir de la pérdida ½‖S k − v‖²;
- decir qué pares sobreviven en un estado lleno con cada regla;
- explicar por qué la forma por fragmentos necesita una resolución triangular, y comparar esa forma con el bucle;
- leer un resultado de recuerdo según el tamaño del estado, con sus semillas, y decir qué no muestra;
- contar la caché de un híbrido a partir de su configuración, y decir a partir de qué longitud compensa.

## Siguiente

**La ruta 6 de un vistazo.** *¿Qué puede cambiar además de los datos: la señal de la que
aprende un modelo y la memoria que lleva consigo?* El módulo 17 aprendió de elecciones
entre dos respuestas, y encontró que su cabeza de recompensa acertaba tres de cada cuatro
veces cuando la respuesta elegida era más larga y quedaba en el nivel del azar cuando era
más corta. El módulo 18 llevó consigo un estado de tamaño fijo; la caché del GPT superó al
estado del SSM a los 35 tokens, y en una ejecución de 60 segundos el SSM terminó con la
pérdida más baja. Este módulo encontró que la regla delta sobrescribe una clave donde la atención
lineal mezcla, y que en la tarea de recuerdo con modelos entrenados ninguna regla fue
claramente mejor.
Así que las dos cosas pueden cambiar, y cada cambio tiene su inconveniente. La señal
puede pasar de respuestas mostradas a elecciones, y las elecciones llevan un
sesgo de longitud que tienes que comprobar. La memoria puede pasar de una caché que crece a un estado que no crece, y
ese estado recuerda más o menos lo que su tamaño permite, sea cual sea la regla que lo
escribe.

El [módulo 19](../19-scaling-laws/README.md) abre la ruta 7. Las recetas de esta ruta
cambiaron de qué aprende un modelo y qué conserva; la ruta 7 pregunta qué gana con más
tamaño y más datos, y con ejemplos en su prompt.

## Enlaces

- Widrow y Hoff, "Adaptive switching circuits" (1960), la regla delta
- Katharopoulos et al., [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236) (2020)
- Schlag, Irie y Schmidhuber, [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174) (2021)
- Arora et al., [Zoology: Measuring and Improving Recall in Efficient Language Models](https://arxiv.org/abs/2312.04927) (2023), MQAR
- Jelassi et al., [Repeat After Me: Transformers are Better than State Space Models at Copying](https://arxiv.org/abs/2402.01032) (2024)
- Dao y Gu, [Transformers are SSMs](https://arxiv.org/abs/2405.21060) (2024), Mamba-2
- Yang et al., [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484) (2024), la forma por fragmentos de DeltaNet
- Yang, Kautz y Hatamizadeh, [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) (2024)
- Siems et al., [DeltaProduct](https://arxiv.org/abs/2502.10297) (2025)
- Peng et al., [RWKV-7 "Goose" with Expressive Dynamic State Evolution](https://arxiv.org/abs/2503.14456) (2025)
- Qwen Team, [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (2025)
- Kimi Team, [Kimi Linear](https://arxiv.org/abs/2510.26692) (2025)
- Amini et al., [LFM2 Technical Report](https://arxiv.org/abs/2511.23404) (2025)
- Liu et al., [Test-Time Training with KV Binding Is Secretly Linear Attention](https://arxiv.org/abs/2602.21204) (2026)
- Lahoti et al., [Mamba-3](https://arxiv.org/abs/2603.15569) (2026)
- [mlx-community/Qwen3.5-0.8B-4bit](https://huggingface.co/mlx-community/Qwen3.5-0.8B-4bit) · [mlx-community/Qwen3-0.6B-4bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notas de laboratorio

### Un error con el que se ejecutó la primera rejilla

La primera versión usaba una
fórmula más corta, (I + A)⁻¹ = (I − A)(I + A²)(I + A⁴)…, exacta en aritmética exacta
porque A^64 = 0. En float32 es inútil cuando las claves se parecen: las potencias de A
crecen como coeficientes binomiales y se cancelan, y con claves casi iguales el resultado
se desviaba hasta en 4.3 × 10¹⁰. Las claves de prueba al azar no lo mostraron. Las claves de
un modelo entrenado sí se inclinan unas hacia otras, y al final de la primera rejilla la
salida por fragmentos de un modelo difería de la de su propio bucle en 0.40 en los logits.
Reemplazamos la fórmula, añadimos una prueba con claves casi iguales y repetimos todas las
ejecuciones que usan una regla de escritura. El resumen de la primera rejilla se conserva
en `results/mqar_superseded/mqar.json`; ningún número de la lección sale de él, salvo que
se indique.

### Una compuerta que empezaba demasiado baja

En la primera rejilla (la del error de
arriba), el decaimiento α de la regla delta con compuerta empezaba en 0.95 en todas las
cabezas. Con cabezas de 8 no aprendió ninguna de las dos semillas (0.010 con 48 pares), ni
tampoco un modelo de cuatro capas delta con compuerta. Con 0.95, un par escrito 90 tokens
atrás conserva 0.95⁹⁰ = 1% de su tamaño, así que al principio del entrenamiento ninguna
señal de recuerdo llega al gradiente. Dos ejecuciones adicionales con α desde 0.99
aprendieron (0.245 con 48 pares). La nueva tanda empieza todas las compuertas, en las dos
reglas con compuerta, en 0.99. No volvimos a probar 0.95 una vez corregido el error.

### La protección del portátil

Cada script importa `src/common.py` antes que torch. Ese
archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5`, como en todos los módulos. MLX no
tiene un límite así, de modo que `library.py` limita la caché de búfer de MLX a 256 MB y
la vacía después de cada prueba: una primera ejecución sin ese límite dejó unos 10 GB de
búferes liberados retenidos por el proceso.
