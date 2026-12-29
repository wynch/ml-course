<!-- i18n: source=README.md sha256=1fd1b8ad3207 -->
# Módulo 19: Leyes de escala

Los grandes modelos de lenguaje se planifican con **leyes de escala**: curvas que dicen
cómo baja la pérdida a medida que añades parámetros, datos o cómputo. Este módulo dibuja
esas curvas desde cero, con seis modelos pequeños que entrenas en este Mac, y pregunta
hasta dónde se puede confiar en ellas.

**Ruta 7 · Escala y contexto** pregunta: *¿Qué gana un modelo con más tamaño y más datos, y
con ejemplos en su prompt?* Este módulo mide lo que aportan el tamaño y los datos, con seis
modelos pequeños; el módulo 20 mide lo que aportan los ejemplos en el prompt, primero en un
transformer construido para ajustar rectas y después en un modelo de lenguaje real.

Este módulo tiene cinco secciones, cada una con una figura y sus números al lado:

1. **Seis char-GPT**: el modelo del módulo 04 con seis anchuras, de 51 mil a 3.2 millones de parámetros, con los mismos 4 millones de caracteres.
2. **Ajustar las leyes**: el exponente de L(N) con 4 millones de tokens, L(D) para los dos más grandes y, antes de nada, una comprobación de la función de ajuste.
3. **El tamaño óptimo en cómputo**: con cada presupuesto de cómputo C = 6ND, ¿qué tamaño da la pérdida más baja?
4. **Kaplan y Chinchilla**: qué dicen las leyes publicadas, y qué no puede decir un ajuste de juguete.
5. *Un desvío:* **Mezcla de expertos**: el GPT del módulo 04 con su MLP dividido en expertos; parámetros totales frente a activos, y cómo reparte los tokens un enrutador.

Cada número de este README sale de un archivo JSON de [`results/`](results/), escrito por el
script que lo midió.

Este es el primer módulo de la ruta 7, **Escala y contexto**. Después, el
[módulo 20](../20-in-context-learning/README.md) pregunta cómo puede un transformer aprender
de los ejemplos de su prompt.

**🕹 Interactivo:** [Leyes de escala](../../explorables/19-scaling-laws.html):
recorre las seis curvas reales, arrastra N y D sobre una superficie ajustada y lee la
pérdida y el costo, y mira qué tamaño gana con cada presupuesto.

**✅ Cuestionario:** [10 preguntas](../../quizzes/19.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- contar a mano los parámetros N de un GPT, sin los embeddings, y su cómputo de entrenamiento C = 6ND (unas seis operaciones por parámetro y por token de entrenamiento; la sección 3 lo explica);
- entrenar una familia de modelos con una sola receta y leer sus curvas de pérdida con texto reservado;
- ajustar una ley de potencia en el espacio log-log, después de comprobar la función de ajuste con datos cuya respuesta se conoce;
- decir qué te permite afirmar una banda de ruido de dos semillas, y qué no;
- encontrar la pérdida más baja con cada presupuesto de cómputo, y decir por qué una rejilla de juguete puede fingir un óptimo;
- enunciar lo que encontraron Kaplan et al. y Chinchilla, y por qué no coincidían;
- decir qué es una mezcla de expertos, contar sus parámetros totales y activos, y escribir su enrutador y su pérdida de equilibrio.

## 1 · Seis char-GPT

El texto son los primeros 5 000 000 de caracteres de wikitext-103, el corpus de los módulos
11 y 12. Aquí un token es un carácter, de un vocabulario de 141 caracteres más un id para
todos los menos frecuentes.

El modelo es el GPT del módulo 04, sin cambios: bloques pre-norm, atención causal escrita a
mano, un MLP cuatro veces más ancho, posiciones aprendidas y una capa de salida que comparte
sus pesos con la tabla de tokens. Fijamos 4 capas, 4 cabezas y un contexto de 128 caracteres,
y cambiamos solo la anchura d:

| d | N, sin embeddings | Todos los parámetros |
|---|---|---|
| 32 | 50,880 | 59,520 |
| 48 | 113,184 | 126,144 |
| 64 | 200,064 | 217,344 |
| 96 | 447,552 | 473,472 |
| 160 | 1,237,440 | 1,280,640 |
| 256 | 3,159,552 | 3,228,672 |

**N** cuenta todos los parámetros salvo las tablas de tokens y de posiciones, como hacen
Kaplan et al. (2020); es aproximadamente 12 · capas · d². El ejercicio (a) lo deduce.

**Una sola receta para los seis.** AdamW (betas 0.9, 0.99, weight decay (decaimiento de
pesos) 0.1, los del módulo 04), recorte de gradiente en 1.0, dropout 0. La tasa de
aprendizaje sube durante 100 pasos de warmup hasta 3 × 10⁻⁴ y luego **se mantiene
constante**. Cada paso son 32 ventanas de 128 caracteres, 4 096 tokens; 977 pasos hacen
4 001 792 tokens: 31 264 ventanas de 129 caracteres (128 entradas y el carácter siguiente),
sacadas sin reemplazo de las 38 372 ventanas que hay en los primeros 4 950 000 caracteres.
Una ejecución ve el 81% de la parte de entrenamiento, y ninguna ventana dos veces. Los
últimos 50 000 caracteres quedan reservados; la pérdida con datos reservados es la entropía
cruzada media sobre 390 ventanas de 128, en nats por carácter.

Por qué constante: sin decaimiento de la tasa, el modelo después de D tokens es exactamente
el que daría una ejecución detenida en D tokens. Así, una sola ejecución da la pérdida para
cada D, y la sección 3 puede usar todos los checkpoints. Una planificación que baja la tasa
hacia el final daría pérdidas finales más bajas, y ataría cada checkpoint a la longitud
prevista.

Hägele et al. ([arXiv 2405.18392](https://arxiv.org/abs/2405.18392), 2024) conservan las dos
cosas. Entrena con una tasa constante y, para cada longitud que quieras, saca una rama y
baja la tasa hasta cero en un tramo final corto, un "cooldown" (enfriamiento). Encuentran que
esto escala con la misma fiabilidad que una planificación coseno de esa longitud, así que una
ejecución larga y unas pocas ramas baratas valen por muchas ejecuciones. Por eso esta
planificación warmup-stable-decay (calentamiento, meseta, decaimiento) es común hoy. Nosotros
nos saltamos los cooldowns: aquí cada número es una pérdida con tasa constante.

**Dos semillas para los dos más pequeños.** d 32 y d 48 se ejecutan también con la semilla 1
(otra inicialización, y otro 81% de las ventanas en otro orden). La diferencia entre sus dos
semillas es la única medida del ruido que tenemos, y mezcla las dos fuentes: los pesos
iniciales y el texto que vio cada ejecución. Todas las figuras la muestran como una banda.

![Pérdida con datos reservados frente a tokens para seis tamaños, con las líneas base de unigramas y bigramas](figures/loss_curves.png)

| d | 0.25M tokens | 0.5M | 1M | 2M | 4M | 4M, semilla 1 |
|---|---|---|---|---|---|---|
| 32 | 4.503 | 3.799 | 3.132 | 2.683 | 2.492 | 2.486 |
| 48 | 4.302 | 3.471 | 2.857 | 2.553 | 2.430 | 2.432 |
| 64 | 4.172 | 3.244 | 2.693 | 2.485 | 2.380 | |
| 96 | 3.807 | 2.889 | 2.554 | 2.429 | 2.239 | |
| 160 | 3.231 | 2.595 | 2.451 | 2.302 | 2.031 | |
| 256 | 2.763 | 2.490 | 2.387 | 2.122 | 1.855 | |

Dos líneas base, contadas en la parte de entrenamiento (con suavizado de sumar uno) y
puntuadas con el texto reservado: una tabla de frecuencias de caracteres sueltos da 3.169
nats; una tabla de pares de caracteres, 2.446.

Lo que muestran las curvas:

- Con cualquier número de tokens, un modelo más ancho tiene una pérdida más baja.
- Los tres más pequeños terminan cerca de la tabla de bigramas (2.49, 2.43 y 2.38 frente a
  2.45): después de 4 millones de caracteres han aprendido poco más que pares de letras.
- Los más grandes bajan rápido hacia el nivel de los bigramas, se aplanan cerca de él y luego
  vuelven a bajar (d 256, de 2.39 con 1 millón de tokens a 1.86 con 4 millones). Ninguno ha
  dejado de bajar.
- Las dos semillas coinciden mucho con 4 millones de tokens (diferencias de 0.006 y 0.002), y
  menos al principio (0.066 para d 48 con 0.25 millones).

Texto de d 256 con 4 millones de tokens, el comienzo de 160 caracteres escritos después de "The " con temperatura 1:
`The of staw ted d0 , Binde , Heng , prifuse mading of the Astariels , gen deat Zhay Fady wadden od tos her bages`.
La longitud de las palabras y los espacios están bien; la mayoría de las palabras, no. El
explorable tiene una muestra de cada tamaño.

## 2 · Ajustar las leyes

Una **ley de potencia** L = c · N^(−α) es una recta en el espacio log-log:
log L = log c − α log N. Así que el ajuste es una recta de mínimos cuadrados que pasa entre
los puntos (log N, log L), y α es su pendiente con el signo cambiado.

**Comprueba primero la función de ajuste.** Antes de meter ninguna pérdida real, `src/fit.py`
le da pérdidas fabricadas con α = 0.1 en los seis N reales, con un ruido de desviación
estándar 0.01 en log L. La semilla 0 devuelve α = 0.1003; en 1 000 sorteos, media 0.1000,
desviación estándar 0.0029, intervalo de 0.090 a 0.111. Una función de ajuste que fallara aquí
dejaría sin sentido todos los números que siguen. El ejercicio (b) lo escribe.

![L frente a N con 4 millones de tokens y la recta ajustada; L frente a D con los ajustes de los dos más grandes](figures/fit.png)

**L(N) con 4 millones de tokens.** Las seis pérdidas de la semilla 0 dan **α = 0.074**, con
R² = 0.962 en el espacio logarítmico. Si se usa la semilla 1 para los dos más pequeños: α 0.073,
R² 0.960. Cada paso a un tamaño mayor baja la pérdida entre 0.050 y 0.208 nats, entre 9 y 37
veces la mayor diferencia entre semillas (0.0056).

Tres razones para no tomarse este número al pie de la letra:

- **Los puntos se curvan.** Los residuos respecto a la recta, del más pequeño al más grande,
  son −0.030, +0.004, +0.025, +0.023, 0.000, −0.021 (en log L): la pérdida baja despacio de
  d 32 a 64 (0.11 nats) y rápido de 64 a 256 (0.53). Una sola recta es un resumen tosco de
  seis puntos.
- **α cambia con el presupuesto.** El mismo ajuste en checkpoints anteriores da:

  | Tokens | 0.25M | 0.5M | 1M | 2M | 4M |
  |---|---|---|---|---|---|
  | α | 0.121 | 0.107 | 0.064 | 0.053 | 0.074 |
  | R² | 0.957 | 0.980 | 0.928 | 0.976 | 0.962 |

  Como ningún modelo ha terminado de aprender con 4 millones de tokens, este α dice lo rápido
  que aprende cada tamaño en 977 pasos con una sola tasa de aprendizaje, tanto como lo que
  cada tamaño podría alcanzar.
- **El ruido se mide solo en dos tamaños.** Los tamaños mayores se ejecutaron con una semilla
  cada uno.

**L(D) para los dos más grandes.** Ajustar log L sobre log D en los checkpoints de 0.5, 1, 2 y
4 millones de tokens da β = 0.115 (R² 0.960) para d 160 y β = 0.144 (R² 0.956) para d 256. Son
cuatro puntos en curvas que se aplanan y vuelven a bajar: también aquí una ley de potencia es
un ajuste impreciso.

**Un ajuste conjunto, para el explorable.** Una sola fórmula para toda la rejilla, con la
forma que usó Chinchilla:

```
L(N, D) = E + A / N^α + B / D^β
```

Ajustada a los 42 checkpoints de la semilla 0 posteriores al warmup (búsqueda en rejilla
sobre α y β, mínimos cuadrados sobre L para E, A y B; Chinchilla, en cambio, minimizó una
pérdida de Huber sobre log L, que da menos peso a los valores atípicos, así que los dos ajustes
no son iguales): E = 0.842, A = 10.2, B = 2 375, α = 0.18, β = 0.58. Se desvía de los puntos
reales en 0.109 nats de media cuadrática y hasta en 0.331 (d 32 con 0.5 millones de tokens),
porque las curvas reales se aplanan cerca del nivel de los bigramas y esta forma no puede
hacerlo. E, el suelo que la fórmula alcanza con N y D infinitos, es lo que haga falta para que
la curva se ajuste a esta ventana; no es un límite medido del texto en inglés.

## 3 · El tamaño óptimo en cómputo

Entrenar cuesta unas **C = 6ND** operaciones de coma flotante: 2N por token en la pasada hacia
delante y unas 4N en la pasada hacia atrás. Dado C, ¿conviene entrenar un modelo grande con
pocos tokens o uno pequeño con muchos?

Con una tasa de aprendizaje constante, cada checkpoint vale por una ejecución de esa longitud,
así que cada tamaño da una curva de pérdida frente a C. `src/frontier.py` toma los checkpoints
posteriores al warmup, interpola la curva de cada tamaño en log-log y, en 40 presupuestos
espaciados por igual en log C de 1.5 × 10¹¹ a 7.6 × 10¹³, se queda con el tamaño de pérdida más
baja. El ejercicio (c) lo escribe.

![Pérdida frente a cómputo para seis tamaños; el mejor tamaño con cada presupuesto](figures/frontier.png)

| Mejor tamaño | Con presupuestos desde | hasta | Su ejecución termina en |
|---|---|---|---|
| d 32 | 1.5 × 10¹¹ | 1.2 × 10¹² | 1.2 × 10¹² |
| d 48 | 1.4 × 10¹² | 2.7 × 10¹² | 2.7 × 10¹² |
| d 64 | 3.1 × 10¹² | 4.3 × 10¹² | 4.8 × 10¹² |
| d 96 | 5.1 × 10¹² | 9.6 × 10¹² | 1.1 × 10¹³ |
| d 160 | 1.1 × 10¹³ | 2.9 × 10¹³ | 3.0 × 10¹³ |
| d 256 | 3.4 × 10¹³ | 7.6 × 10¹³ | 7.6 × 10¹³ |

En los 40 presupuestos, el ganador es el **tamaño más pequeño cuya ejecución todavía llega a ese
presupuesto**: allí donde dos tamaños se solapan, el más pequeño, entrenado con más tokens,
tiene la pérdida más baja. Cada tamaño gana hasta que su ejecución se detiene en 4 millones de
tokens, y entonces da el relevo al siguiente. Con la semilla 1 para d 32 y 48, el ganador
es el mismo en los 40 presupuestos.

Así que esta escalera no localiza un óptimo entre tamaños. Sigue el lugar donde terminan
nuestras ejecuciones. La pérdida de la frontera incluso sube en cada relevo (2.494 en
1.2 × 10¹² con d 32, 2.544 en 1.4 × 10¹² con d 48), algo que un óptimo de verdad nunca hace: con
más cómputo siempre puedes hacerlo al menos igual de bien. Lo que sí dice la rejilla es que,
con estos presupuestos, tener más tokens gana a tener más parámetros, y que nos quedamos sin tokens antes
de encontrar dónde se invierte eso.

Los **tokens por parámetro** (D / N) con 4 millones de tokens van de 78.7 (d 32) a 1.27 (d 256);
d 64 cae en 20.0, la regla práctica de Chinchilla (sección 4). Según esa regla, a d 96 y a los
mayores les faltan datos con todos los presupuestos de aquí, lo que encaja con que el modelo más
pequeño gane en cada solapamiento.

Una recta por los escalones (el N del ganador frente a C, sin contar los presupuestos en los que
gana d 256, ya que no había nada mayor que pudiera superarlo) tiene pendiente 0.76. El ajuste
conjunto de la sección 2 implica N_opt ∝ C^0.763 (β / (α + β)). Los dos coinciden, y ambos están
cerca del 0.73 de Kaplan, pero el primero mide una escalera y el segundo extiende una fórmula
que se desvía de los datos hasta en 0.33 nats. No leas ninguno de los dos como una ley.

**Es una demostración, no una medición.** Para encontrar un verdadero tamaño óptimo en cómputo,
cada tamaño necesita ejecuciones lo bastante largas para pasar de su mejor punto, una tasa de
aprendizaje ajustada por tamaño, varias semillas y una expectativa escrita antes de la ejecución.

**6ND se queda corto con los modelos pequeños.** Las puntuaciones de atención cuestan unas
2 · capas · contexto · d operaciones más por token en la pasada hacia delante, que 6ND deja
fuera. (Esto cuenta la matriz de puntuaciones completa de 128 × 128, porque nuestra atención la
calcula entera y luego enmascara el futuro; un kernel causal haría más o menos la mitad.) Eso es
el 24% de la pasada hacia delante con d 32 y el 4% con d 256
(`results/frontier.json`, `flops_note`). Contarlo desplazaría hacia la derecha las curvas de los
modelos pequeños.

## 4 · Kaplan y Chinchilla

Kaplan et al., [Scaling Laws for Neural Language
Models](https://arxiv.org/abs/2001.08361) (OpenAI, 2020), entrenaron transformers de 768
parámetros a 1.5 mil millones, sin contar los embeddings, con texto de la web, en tokens de
subpalabras. La pérdida siguió leyes de potencia en N, D y cómputo a lo largo de muchos órdenes
de magnitud, con α_N ≈ 0.076 y α_D ≈ 0.095, y dependió poco de la forma del modelo con N fijo.
Para un presupuesto de cómputo fijo encontraron N_opt ∝ C^0.73: gasta en tamaño la mayor parte de
un presupuesto mayor, y deja de entrenar mucho antes de la convergencia.

Hoffmann et al., [Training Compute-Optimal Large Language
Models](https://arxiv.org/abs/2203.15556) (DeepMind, 2022), "Chinchilla", entrenaron más de 400
modelos de 70 millones a 16 mil millones de parámetros y encontraron que N_opt y D_opt crecen
los dos aproximadamente como C^0.5: unos 20 tokens por parámetro. Chinchilla, 70 mil millones de
parámetros con 1.4 billones de tokens (1.4 × 10¹²), superó a Gopher, 280 mil millones de
parámetros con 300 mil millones de tokens, con el mismo cómputo. Su forma ajustada es la de la
sección 2, con E = 1.69, α = 0.34, β = 0.28 (de su tercer método, que ajusta esa fórmula a todas
las ejecuciones a la vez). Atribuyeron buena parte de la diferencia con Kaplan a la planificación
de la tasa de aprendizaje: los checkpoints intermedios de Kaplan venían de ejecuciones cuya
planificación estaba fijada para una longitud mayor, la trampa que evita la tasa constante de la
sección 1. Trabajos posteriores encontraron más causas: contar N sin los embeddings a escala
pequeña (Pearce y Song, [Reconciling Kaplan and Chinchilla
Scaling Laws](https://arxiv.org/abs/2406.12907), 2024), y el costo de la capa de salida, el
warmup y el ajuste del optimizador (Porian et al., [Resolving Discrepancies in Compute-Optimal
Scaling of Language Models](https://arxiv.org/abs/2406.19146), 2024). Una replicación de ese
tercer método encontró que sus números ajustados eran difíciles de reproducir
(Besiroglu et al., [Chinchilla Scaling: A replication
attempt](https://arxiv.org/abs/2404.10102), 2024); su nuevo ajuste da α ≈ 0.35 y β ≈ 0.37,
todavía cerca de 20 tokens por parámetro. Schaeffer et al.
([arXiv 2509.23963](https://arxiv.org/abs/2509.23963), 2025) encuentran que la recomendación es
robusta a la manera de contar los parámetros de los modelos y a errores considerables en esos
recuentos, aunque es más sensible a los errores que los empujan a todos en un mismo sentido.

**Después de Chinchilla: entrena más pequeño y durante más tiempo.** Chinchilla minimiza solo el
cómputo de entrenamiento. Un modelo que va a responder muchas consultas también gasta cómputo en
cada respuesta y, contando eso, Sardana et al.
([arXiv 2401.00448](https://arxiv.org/abs/2401.00448), 2023) encuentran que debería ser más
pequeño y entrenarse durante más tiempo; sus modelos siguieron mejorando hasta 10 000 tokens por
parámetro. Gadre et al. ([arXiv 2403.08540](https://arxiv.org/abs/2403.08540), 2024) muestran que
esas ejecuciones "over-trained" (sobreentrenadas) siguen siendo predecibles: a partir de 104
modelos predicen una ejecución 32 veces más allá de la proporción de Chinchilla. El informe de
Llama 3 (Grattafiori et al., [arXiv 2407.21783](https://arxiv.org/abs/2407.21783), 2024) elige el
tamaño de su modelo de 405 mil millones de parámetros para que sea aproximadamente óptimo en
cómputo con un corpus de unos 15 billones de tokens (15 × 10¹²), y entrena sus modelos más
pequeños "much longer than is compute-optimal" (mucho más de lo que sería óptimo en cómputo),
para que rindan mejor con el mismo costo de inferencia.

**Cómo ajustar con un presupuesto pequeño.** Choshen, Zhang y Andreas ([A Hitchhiker's
Guide to Scaling Law Estimation](https://arxiv.org/abs/2410.11840), 2024) estiman más de 1 000
leyes a partir de 485 modelos publicados. Encuentran que ajustar con checkpoints intermedios, y
no solo con las pérdidas finales, hace que una ley sea mucho más precisa, y que las semillas
varían tanto que varios modelos pequeños valen a veces más que uno grande. Este módulo sigue el
primer consejo, ya que sus ajustes usan todos los checkpoints posteriores al warmup, y atiende
al segundo en parte: dos semillas de los modelos más pequeños miden el ruido, aunque ningún
ajuste promedia sobre ellas. Gemstones (McLeish et al.,
[arXiv 2502.06857](https://arxiv.org/abs/2502.06857), 2025), con más de 4 000 checkpoints,
encuentra que las recomendaciones cambian con las formas de los modelos y con los checkpoints
elegidos para el ajuste: otra razón para no tomar las nuestras al pie de la letra.

Nuestro α = 0.074 queda cerca del 0.076 de Kaplan, y nuestro exponente de N_opt, 0.76, cerca de su
0.73. No saques ninguna conclusión de estas coincidencias: caracteres en lugar de subpalabras,
seis tamaños pequeños en un intervalo estrecho, y ejecuciones que se detienen antes de que ningún
modelo haya terminado de aprender. Ni confirman ni ponen a prueba ninguno de los dos artículos.

**Lo que un ajuste de juguete no puede decir:**

- **El suelo.** E necesita ejecuciones lo bastante largas para aplanarse; las nuestras nunca lo
  hacen.
- **El exponente fuera del intervalo.** Seis tamaños que abarcan un factor de 62 en N, con una
  curvatura visible, dicen poco sobre un factor de 1 000 más allá.
- **La proporción óptima en cómputo.** La sección 3 muestra que las ejecuciones que se detienen en
  un mismo número de tokens fingen una escalera; la proporción necesita ejecuciones que pasen del
  mejor punto de cada tamaño.
- **El efecto de la receta.** Usamos una sola tasa de aprendizaje para todos los tamaños. La mejor
  tasa suele cambiar con el tamaño, así que ajustarla por tamaño podría cambiar α. El remedio
  habitual es μP (Yang et al., [Tensor Programs
  V](https://arxiv.org/abs/2203.03466), 2022): una manera de escalar con la anchura la
  inicialización y la tasa de aprendizaje de cada capa para que la mejor tasa no se mueva cuando
  el modelo crece. La sección 5 examina nuestra tasa con modelos de anchura 128 entrenados con la misma
  receta: todos los brazos terminan entre 0.15 y 0.23 nats más abajo con 10⁻³ que con el
  3 × 10⁻⁴ de este módulo, así que la tasa usada aquí es demasiado baja para ejecuciones tan
  cortas.

## 5 · Mezcla de expertos: parámetros totales frente a activos

Esta sección es un desvío hacia la arquitectura: el módulo 20 no la necesita, y puedes volver a
ella más tarde.

Una mezcla de expertos tiene su sitio en una lección sobre la escala porque divide en dos "el
tamaño del modelo": los parámetros que tiene y los parámetros que usa cada token.

Las secciones 1 a 4 cuentan un solo N por modelo: todos los parámetros trabajan en todos los
tokens. Una **mezcla de expertos** (mixture of experts, MoE) rompe con eso. Sustituye el MLP de un
bloque por E MLP más pequeños, los **expertos**, y un **enrutador** (router): una aplicación lineal
que puntúa a los E expertos para cada token. Solo los k expertos con mejor puntuación se ejecutan
con ese token, y sus salidas se suman, ponderadas por el enrutador. Así, el modelo tiene muchos
parámetros en **total**, pero cada token usa solo los **activos**: la atención, el enrutador y k
expertos. El cómputo de entrenamiento sigue al recuento activo, C ≈ 6 · N_active · D, mientras que
lo que el modelo puede almacenar crece con el total.

Mixtral 8x7B, según su ficha: 8 expertos por capa, 2 por token, 46.7 mil millones de parámetros
en total y 12.9 mil millones activos
([Jiang et al., 2401.04088](https://arxiv.org/abs/2401.04088), sección 2.1). Usa el 25% de sus
expertos, pero el 27.6% de sus parámetros, ya que la atención y los embeddings son comunes a todos
los tokens (ejercicio d).

**Las piezas, tal como las usan los modelos reales.** Cada número de abajo se lee en la ficha del
modelo en el explorador de arquitecturas; cada enlace lo abre allí.

| Pieza | Qué hace | En las fichas |
|---|---|---|
| enrutamiento top-k | softmax sobre las puntuaciones de los expertos, conservar las k mayores, renormalizar sus pesos | [Mixtral 8x7B](../../explorables/05b-architecture-explorer.html#m=mixtral-8x7b): top-2 de 8. [Llama 4 Maverick](../../explorables/05b-architecture-explorer.html#m=llama-4-maverick): top-1 de 128, más un experto compartido, en una de cada dos capas; 400 mil millones en total, 17 mil millones activos |
| expertos de grano fino | muchos expertos estrechos en lugar de unos pocos anchos, para que un token elija una mezcla más fina | [DeepSeekMoE 16B](../../explorables/05b-architecture-explorer.html#m=deepseek-moe-16b): 64 expertos de anchura 1 408, cada uno un cuarto de un MLP estándar, top-6. [Qwen3 235B-A22B](../../explorables/05b-architecture-explorer.html#m=qwen3-235b-a22b): 128 expertos de anchura 1 536, top-8, 235.1 mil millones en total, 22.2 mil millones activos. [Inkling 2 Small](../../explorables/05b-architecture-explorer.html#m=inkling-2-small): 384 expertos, 8 enrutados, 594 mil millones en total, 17 mil millones activos |
| expertos compartidos | uno o dos expertos que todos los tokens ejecutan, para lo que todos necesitan; así los enrutados pueden especializarse | DeepSeekMoE 16B: 2 compartidos. [DeepSeek-V3](../../explorables/05b-architecture-explorer.html#m=deepseek-v3): 256 enrutados y 1 compartido, top-8, 671 mil millones en total, 37 mil millones activos |
| una pérdida de equilibrio | un término sumado a la pérdida que es mínimo cuando los tokens se reparten por igual entre los expertos | la de Switch Transformer (más abajo). Qwen3 235B-A22B: una pérdida de equilibrio de carga calculada sobre el lote (batch) global |
| un sesgo de equilibrio | ningún término en la pérdida: un sesgo por experto, sumado a su puntuación solo para elegir los k primeros, que sube un poco cuando el experto está ocioso y baja cuando está cargado | DeepSeek-V3 ([Wang et al., 2408.15664](https://arxiv.org/abs/2408.15664)). Inkling 2 Small: "a learned bias only steers the top-8 choice" (un sesgo aprendido solo orienta la elección del top-8) |
| primeras capas densas | los primeros bloques conservan un MLP simple | DeepSeek-V3: las 3 primeras de 61. DeepSeekMoE 16B: la primera de 28; su artículo dice que el equilibrio de carga converge más despacio en la primera capa |

Las fuentes son las de cada ficha: los artículos de Mixtral, DeepSeekMoE
([2401.06066](https://arxiv.org/abs/2401.06066)), DeepSeek-V3
([2412.19437](https://arxiv.org/abs/2412.19437)) y Qwen3
([2505.09388](https://arxiv.org/abs/2505.09388)), la publicación y la configuración de Llama 4, de
Meta, y la model card y la configuración de Inkling 2 Small.

**Por qué equilibrar.** Un enrutador que envía la mayoría de los tokens a un solo experto desperdicia
los demás y, con muchos chips, el experto más cargado marca el ritmo. Peor aún, el problema se
alimenta a sí mismo: el experto que recibe más tokens aprende más rápido, puntúa más alto y recibe
más. Shazeer et al. ([1701.06538](https://arxiv.org/abs/1701.06538), 2017), que llevaron la capa
dispersa con compuerta a los modelos de lenguaje, añadieron pérdidas de equilibrio desde el
principio. Switch Transformer (Fedus, Zoph y
Shazeer, [2101.03961](https://arxiv.org/abs/2101.03961), 2021) envía cada token a un solo experto y
usa un único término, E · Σ_e f_e · P_e, donde f_e es la proporción de tokens enviados al experto e
y P_e su probabilidad media en el enrutador. Vale 1 cuando las dos están repartidas por igual, y crece
cuando ambas se acumulan en los mismos expertos. El ejercicio (d) lo escribe.

**El experimento.** `src/moe.py` importa el `model.py` del módulo 04 (por su ruta, como hace el
módulo 18), lo construye con anchura 128, 4 capas y 4 cabezas, la forma de la familia de la sección 1,
y cambia el MLP de cada bloque. Los mismos datos y la misma receta que en la sección 1: 977 pasos de
32 × 128 caracteres, una tasa constante de 3 × 10⁻⁴, dos semillas por brazo. N cuenta los parámetros
sin los embeddings, como en la sección 1; "activos" deja fuera los expertos que un token no usa.

| Brazo | Parte feed-forward de cada bloque |
|---|---|
| dense | el MLP del módulo 04, 128 → 512 → 128 |
| dense_wide | un solo MLP 128 → 2 048 → 128: el tamaño total de los brazos MoE |
| moe8 | 8 expertos de anchura 256, top-2: el tamaño activo de dense, el total de dense_wide |
| moe8_bal | lo mismo, más la pérdida de equilibrio de Switch con peso 0.01 |
| moe32_bal | 32 expertos de anchura 64, top-8, pérdida de equilibrio: grano fino |
| moe30s_bal | 1 experto compartido de anchura 128 y 30 enrutados de anchura 64, top-6, pérdida de equilibrio |
| moe8_all | 8 expertos de anchura 256, se ejecutan los 8, mezclados con los pesos del enrutador: sin dispersión |

El último brazo es un control que añadimos después de ejecutar los seis primeros, para preguntar de
dónde venía su ganancia; no estaba en la predicción.

Para ir más rápido en la GPU de Apple, el script ejecuta todos los expertos con todos los tokens y
multiplica por cero los no elegidos. Un despacho (dispatch) que ejecuta cada experto solo con sus
propios tokens da las mismas salidas y los mismos gradientes (las pruebas lo comprueban), pero fue
varias veces más lento en nuestros ensayos. Así que los tiempos transcurridos de abajo no son lo que
ahorra un kernel MoE de verdad; lo que cuenta son los recuentos de parámetros.

**Predicción**, escrita antes de la ejecución:

1. Pérdida con datos reservados: dense_wide por debajo de todos los brazos MoE, y todos los brazos MoE por debajo de dense, con las dos semillas. Los brazos MoE cierran el 30–60% de la brecha entre los dos.
2. El de grano fino (moe32_bal) y el de experto compartido (moe30s_bal), a menos de 0.02 de moe8_bal; si acaso, ligeramente más bajos.
3. Sin el término de equilibrio, en al menos una capa el más cargado de los 8 expertos toma más del doble de su parte justa (más del 25% de las plazas). Con él, todos los expertos se quedan entre 0.5 y 1.5 veces su parte justa.
4. El término de equilibrio cuesta como mucho 0.01 nats.
5. Algún experto de la primera capa toma sobre todo espacios o puntuación, a más del doble de su proporción en el texto.

Daríamos por real una diferencia de más de 0.02 nats, a la vista de las diferencias entre
semillas de la sección 1 con 4 millones de tokens (de 0.002 a 0.006).

![Pérdida con datos reservados frente a N, con los brazos MoE en su recuento activo (relleno) y total (hueco); carga de los expertos con y sin el término de equilibrio](figures/moe.png)

| Brazo | Activos | Total | Semilla 0 | Semilla 1 | Semilla 2 | Media |
|---|---|---|---|---|---|---|
| dense | 0.79M | 0.79M | 2.111 | 2.110 | 2.085 | 2.102 |
| dense_wide | 2.37M | 2.37M | 2.128 | 2.149 | 2.173 | 2.150 |
| moe8 | 0.80M | 2.38M | 2.007 | 1.980 | 1.982 | 1.990 |
| moe8_bal | 0.80M | 2.38M | 1.977 | 1.972 | 1.963 | 1.971 |
| moe32_bal | 0.81M | 2.40M | 1.954 | 1.968 | 1.973 | 1.965 |
| moe30s_bal | 0.81M | 2.40M | 1.936 | 1.957 | 1.959 | 1.951 |
| moe8_all | 2.38M | 2.38M | 2.028 | 2.024 | 2.011 | 2.021 |

Los recuentos activo y total son de parámetros sin los embeddings, N. La pérdida con datos
reservados está en nats por carácter, después de 4 millones de tokens. Las semillas 0 y 1 están en
`results/moe.json`; la semilla 2 se añadió en la revisión (`moe.py --controls`,
`results/moe_controls.json`). La variación entre las tres semillas llega a 0.045 (dense_wide) y va
de 0.014 a 0.027 en los demás. Un paso tardó 21.5 ms con dense, 53.1 con dense_wide y 58–68 con los
brazos MoE, que ejecutan todos los expertos.

El brazo dense cae sobre la curva de la sección 1: su 2.110 con 0.79 millones queda entre d 96 (0.45
millones, 2.239) y d 160 (1.24 millones, 2.031), y a menos de 0.05 de la recta de la sección 2 en
log L (una prueba lo comprueba). Los brazos MoE, con los mismos 0.8 millones activos, llegan a
1.95–1.99, una pérdida que la sección 1 solo alcanza entre d 160 y d 256 (3.16 millones, 1.855).

**Comprobaciones añadidas en la revisión.** Dos de los resultados anteriores parecían demasiado
buenos para aceptarlos sin más: todos los brazos MoE superaron a un modelo denso tres veces mayor que
dense, y ese modelo denso más ancho salió peor que dense. La revisión preguntó si la comparación era
justa, con dos controles, ambos en `results/moe_controls.json`:

- **dense_gated**: 8 expertos de anchura 64, se ejecutan los 8, mezclados con los pesos del enrutador. Es el tamaño de dense (0.80 millones) con la compuerta del enrutador: la salida de cada experto se multiplica por un peso que depende del token, un producto que el MLP simple no tiene.
- **La tasa de aprendizaje.** La tasa de la sección 1, 3 × 10⁻⁴, nunca se ajustó. Volvimos a ejecutar todos los brazos con 10⁻³ (semillas 0 y 1), y dense, dense_wide y moe8_bal con tres tasas más (semilla 0).

| Brazo | 3 × 10⁻⁴, 3 semillas | 10⁻³, 2 semillas |
|---|---|---|
| dense | 2.102 | 1.926 |
| dense_wide | 2.150 | 1.929 |
| dense_gated | 2.079 | 1.845 |
| moe8 | 1.990 | 1.842 |
| moe8_bal | 1.971 | 1.818 |
| moe32_bal | 1.965 | 1.777 |
| moe30s_bal | 1.951 | 1.775 |
| moe8_all | 2.021 | 1.840 |

| Semilla 0 | 10⁻⁴ | 3 × 10⁻⁴ | 6 × 10⁻⁴ | 10⁻³ | 2 × 10⁻³ |
|---|---|---|---|---|---|
| dense | 2.368 | 2.111 | 1.976 | 1.922 | 1.876 |
| dense_wide | 2.349 | 2.128 | 2.018 | 1.927 | 1.828 |
| moe8_bal | 2.310 | 1.977 | 1.864 | 1.822 | 1.778 |

De aquí salen tres cosas. Primero, la tasa de la receta es demasiado baja, y por mucho, para esta
longitud: todos los brazos quedan 0.15–0.23 nats más abajo con 10⁻³, y la mejor tasa está en
2 × 10⁻³ o por encima para los tres brazos del barrido. Segundo, el mal resultado de dense_wide se
debía a la tasa: con 2 × 10⁻³ queda 0.048 por debajo de dense. Tercero, la compuerta explica la mayor
parte de la ganancia de la MoE a igual tamaño activo: con 10⁻³, dense_gated queda 0.081 por debajo de
dense, y moe8_bal solo 0.027 por debajo de dense_gated. La MoE sigue superando a los dos brazos
densos con todas las tasas que probamos, pero su ventaja sobre dense_wide se reduce a medida que sube
la tasa: 0.18 nats con 3 × 10⁻⁴, 0.11 con 10⁻³ (medias), 0.05 con 2 × 10⁻³ (solo semilla 0).

**Con qué igualdad reparte los tokens el enrutador.** Proporción de las plazas enrutadas que toma cada
experto sobre todos los tokens reservados, frente a la parte justa 1/E; el experto más cargado y el
menos usado en las cuatro capas y las semillas 0 y 1:

| Brazo | Experto más cargado | Experto menos usado |
|---|---|---|
| moe8, sin término | 2.77 × la parte justa (capa 1, semilla 0) | 0.01 × la parte justa |
| moe8_bal | 1.30 × | 0.73 × |
| moe32_bal | 1.46 × | 0.59 × |
| moe30s_bal | 1.63 × | 0.60 × |

Ningún experto quedó sin usar del todo, ni siquiera sin el término, pero en la capa 1 de la semilla 0
un experto tomó el 35% de las plazas y otro el 0.1%.

**Qué toman los expertos.** Para cada experto, los caracteres de entrada de los tokens que se le
envían, frente al texto en conjunto (19.4% espacios, 27.7% vocales minúsculas, 43.5% consonantes
minúsculas, 3.1% puntuación), semilla 0:

| Brazo, capa, experto | Proporción de las plazas | Sus tokens | Los más comunes |
|---|---|---|---|
| moe8_bal, capa 0, experto 4 | 11.2% | 86.9% espacios | espacio, g, 0 |
| moe8_bal, capa 0, experto 3 | 16.3% | 71.8% vocales | e, a, i |
| moe8_bal, capa 0, experto 2 | 13.1% | 97.6% consonantes | t, n, r |
| moe30s_bal, capa 0, experto 9 | 3.2% | 98.9% espacios | espacio, p, u |
| moe30s_bal, capa 0, experto 19 | 3.7% | 99.6% vocales | e, a, o |
| moe8 (sin término), capa 1, experto 6 | 1.7% | 75.2% puntuación | , . = |

Los tokens de los expertos en espacios están de media a 4 caracteres del comienzo de su palabra: el
espacio que termina una palabra. En la capa 0 este es el reparto fácil: allí el enrutador lee el
embedding del carácter después de una sola capa de atención, así que el propio carácter es la mayor
parte de lo que ve. Las capas más profundas mezclan más; `results/moe.json` enumera todos los expertos. Una
copia reentrenada de moe8_bal, semilla 0, repartió la capa 0 de la misma manera, con los mismos
números de experto.

**Balance de las expectativas.**

1. **Fallida.** Todos los brazos MoE superaron a los dos brazos densos, con cada semilla y con las dos tasas. dense_wide no superó a dense con 3 × 10⁻⁴ (2.150 frente a 2.102), pero la revisión mostró que se debía a la tasa: con 2 × 10⁻³ queda 0.048 más abajo. La mayor parte de la ganancia de la MoE a igual tamaño activo viene de la compuerta del enrutador, no de los expertos adicionales: dense_gated, con el tamaño de dense, se lleva 0.081 de los 0.108 de ventaja de moe8_bal con 10⁻³ (0.022 de 0.131 con 3 × 10⁻⁴, dentro de la variación entre semillas). El control moe8_all, añadido después de la primera ejecución, apunta en el mismo sentido: ejecuta los 8 expertos y aun así supera a dense_wide.
2. **No demostrada con la tasa de la receta, cumplida con 10⁻³.** Con 3 × 10⁻⁴ y tres semillas, moe32_bal queda 0.006 por debajo de moe8_bal, y moe30s_bal 0.020 por debajo, ambos dentro de la variación entre semillas. Con 10⁻³ los dos quedan unos 0.04 por debajo de moe8_bal, el doble de la variación entre dos semillas.
3. **Cumplida.** Sin el término, el experto más cargado llegó a 2.77 × su parte justa; con él, los 8 se quedaron entre 0.73 y 1.30 ×.
4. **Cumplida, y mejor de lo previsto:** el término bajó la pérdida, en 0.019 con 3 × 10⁻⁴ y en 0.024 con 10⁻³ (medias). Con la primera tasa eso es menos que la variación entre semillas; con la segunda, las semillas de los dos brazos no se solapan.
5. **Cumplida.** El experto 4 de la capa 0 toma un 86.9% de espacios, 4.5 veces su proporción en el texto.

Las diferencias entre semillas fueron mayores que las de la sección 1, de hasta 0.045 entre tres
semillas, así que el criterio de 0.02 que fijamos era demasiado fino para esta ejecución.

**Lo que esto dice y lo que no.** Un modelo de caracteres de 4 capas con 4 millones de caracteres no
es un modelo de 600 mil millones de parámetros con billones (10¹²) de tokens. Aquí una MoE supera a
un modelo denso del mismo tamaño activo con todas las tasas que probamos, como reportan los
laboratorios a gran escala. Pero la mayor parte de esa ventaja es la compuerta del enrutador, que un
modelo denso del mismo tamaño también puede tener; los expertos, más allá de ella, añadieron 0.027
nats con 10⁻³. Frente a un modelo denso del mismo tamaño total, la ventaja bajó de 0.18 a 0.05 nats
al subir la tasa a 2 × 10⁻³, y no encontramos la mejor tasa de ningún brazo, así que esta ejecución
no puede decir cómo se comparan los dos en su mejor punto. Los modelos densos grandes ya tienen una
compuerta en cada MLP (SwiGLU, en la tabla de cambios posteriores del módulo 04); un MLP GELU como el
nuestro no la tiene, lo que puede hacer que la compuerta del enrutador valga más aquí que allí. Una sola
longitud, tres semillas: esto ni confirma ni refuta las decisiones de los laboratorios.

## Preparación

```bash
cd modules/19-scaling-laws/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| El código del char-GPT del módulo 04 | 7 KB | copiado en `src/char_gpt.py`; no hacen falta pesos, todos los modelos se entrenan desde cero. El `src/moe.py` de la sección 5 importa en su lugar el propio `model.py` del módulo 04 |
| wikitext-103, los primeros 5 000 000 de caracteres | unos 12 MB leídos de un archivo de 157 MB | `~/.cache/huggingface/mlcourse/`, en la primera ejecución de `train.py`; se reutiliza si los módulos 11 o 12 ya guardaron en caché un trozo más largo |

`src/corpus.py` lee wikitext como lo hacen los módulos 11 y 12: abre el archivo Parquet por HTTP y
lee grupos de filas (row groups) hasta tener los caracteres que necesita. Wikitext tiene licencia
CC BY-SA 3.0. Aquí un token es un carácter. El vocabulario son todos los caracteres vistos al menos
10 veces en la parte de entrenamiento (141), más un id para todos los menos frecuentes.

Cómo está hecha la protección de la memoria, la comprobación de MPS frente a la CPU y una ejecución
anterior que coincidió con esta están en las [notas de laboratorio](#notas-de-laboratorio).

Cada script registra en su archivo de resultados su tiempo y su pico de memoria (el RSS del proceso,
de `getrusage`, y `torch.mps.driver_allocated_memory()`, leído en cada evaluación con datos
reservados, del que se conserva el valor mayor):

| Script | Minutos | Pico de RSS | Pico del driver de MPS |
|---|---|---|---|
| `src/train.py --d 32` (dos semillas) | 0.40 | 0.61 GB | 1.13 GB |
| `src/train.py --d 48` (dos semillas) | 0.47 | 0.59 GB | 1.18 GB |
| `src/train.py --d 64` | 0.27 | 0.61 GB | 1.19 GB |
| `src/train.py --d 96` | 0.33 | 0.62 GB | 1.22 GB |
| `src/train.py --d 160` | 0.50 | 0.63 GB | 1.10 GB |
| `src/train.py --d 256` | 0.87 | 0.65 GB | 1.14 GB |
| `src/fit.py` | 0.01 | 0.32 GB | 0 (solo CPU) |
| `src/frontier.py` | 0.00 | 0.21 GB | 0 (solo CPU) |
| `src/moe.py` (seis brazos, dos semillas) | 11.31 | 0.59 GB | 2.27 GB |
| `src/moe.py --arms moe8_all` | 2.15 | 0.61 GB | 1.13 GB |
| `src/moe.py --controls` (35 ejecuciones, revisión) | 30.57 | 0.53 GB | 2.28 GB |

Medido en un Apple M5 con 16 GB, torch 2.14.1. Los seis tamaños se entrenan en 2.8 minutos.

## Ejecútalo

Cada llamada a `train.py` entrena un tamaño, imprime su pérdida y escribe
`results/train_d<d>.json`; `--figures` vuelve a dibujar las curvas.

```bash
for d in 32 48 64 96 160 256; do uv run python src/train.py --d $d; done
```

```bash
uv run python src/fit.py --figures
```

```bash
uv run python src/frontier.py --figures
```

```bash
uv run python src/moe.py
```

`moe.py` entrena los siete brazos de la sección 5, dos semillas cada uno, en unos 13 minutos en la
GPU de Apple; `--arms moe8_all` vuelve a ejecutar un brazo y lo incorpora a los resultados.
`--controls` ejecuta las comprobaciones de la revisión (una tercera semilla, dense_gated, cinco tasas
de aprendizaje) en unos 31 minutos; toma antes el bloqueo compartido de la GPU.

Vuelve a dibujar todas las figuras a partir del JSON guardado en el repositorio, sin entrenar ningún
modelo:

```bash
uv run python src/figures.py
```

Reescribe el bloque de datos del explorable a partir del JSON:

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de referencia,
en [`solutions/`](solutions/). Cada uno te pide una predicción antes de ejecutarlo. Los cuatro corren
en la CPU en un segundo.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_count.py`**: cuenta a mano N para el bloque del módulo 04, y el cómputo C = 6ND.
  La prueba compara tu recuento con el modelo en las seis anchuras.
- **(b) `exercise_b_fit.py`**: escribe la función de ajuste log-log y las pérdidas sintéticas, y mira
  cuánto se desvía el α ajustado con tres niveles de ruido. La prueba lo compara con `src/fit.py` y
  con la respuesta conocida.
- **(c) `exercise_c_frontier.py`**: interpola la pérdida de cada tamaño con un presupuesto dado y
  elige el mejor tamaño. La prueba compara los 40 presupuestos con `results/frontier.json`.
- **(d) `exercise_d_router.py`**: el enrutador top-k, la pérdida de equilibrio de Switch y los parámetros activos de Mixtral 8x7B contados a partir de su ficha. La prueba los compara con `src/moe.py` y con la ficha.

## Pruebas

```bash
uv run pytest
```

Veintiocho pruebas, menos de 10 segundos, sin entrenamiento. Comparan nuestras soluciones con los scripts;
los resultados guardados en el repositorio con el presupuesto del portátil, la banda de semillas y la
frontera; el explorable con los resultados; y, para la sección 5, comprueban que los expertos
multiplicados por cero dan las mismas salidas y los mismos gradientes que un despacho de verdad, los
tamaños de los brazos, y que el brazo dense cae sobre la recta de la sección 2.

## Punto de control: ahora deberías poder…

- contar N para un GPT y decir por qué se dejan fuera los embeddings;
- decir por qué una tasa de aprendizaje constante permite que una ejecución valga por muchas longitudes de ejecución;
- ajustar una ley de potencia y decir qué descarta la comprobación con datos sintéticos;
- decir por qué α = 0.074 cambia aquí con el presupuesto de tokens;
- explicar por qué el ganador con cada presupuesto es aquí el tamaño más pequeño que llega a él;
- enunciar las respuestas de Kaplan y de Chinchilla sobre el óptimo en cómputo y una razón por la que difieren;
- decir por qué el cómputo de entrenamiento de una MoE sigue a sus parámetros activos, y qué hacen el enrutamiento top-k, los expertos compartidos, los de grano fino y un término de equilibrio.

## Siguiente

[Módulo 20](../20-in-context-learning/README.md). Este módulo midió lo que aportan más parámetros y
más datos, mediante el entrenamiento. El módulo 20 pregunta qué aportan los ejemplos en el prompt, sin
ningún cambio en los pesos.

## Enlaces

- Kaplan et al., [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (2020)
- Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (2022), Chinchilla
- Pearce y Song, [Reconciling Kaplan and Chinchilla Scaling Laws](https://arxiv.org/abs/2406.12907) (2024)
- Porian et al., [Resolving Discrepancies in Compute-Optimal Scaling of Language Models](https://arxiv.org/abs/2406.19146) (2024)
- Besiroglu et al., [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102) (2024)
- Schaeffer et al., [Evaluating the Robustness of Chinchilla Compute-Optimal Scaling](https://arxiv.org/abs/2509.23963) (2025)
- Hägele et al., [Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations](https://arxiv.org/abs/2405.18392) (2024), warmup-stable-decay
- Sardana et al., [Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws](https://arxiv.org/abs/2401.00448) (2023)
- Gadre et al., [Language models scale reliably with over-training and on downstream tasks](https://arxiv.org/abs/2403.08540) (2024)
- Grattafiori et al., [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783) (2024)
- Choshen, Zhang y Andreas, [A Hitchhiker's Guide to Scaling Law Estimation](https://arxiv.org/abs/2410.11840) (2024)
- McLeish et al., [Gemstones: A Model Suite for Multi-Faceted Scaling Laws](https://arxiv.org/abs/2502.06857) (2025)
- Yang et al., [Tensor Programs V](https://arxiv.org/abs/2203.03466) (2022), μP
- Shazeer et al., [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538) (2017)
- Fedus, Zoph y Shazeer, [Switch Transformers](https://arxiv.org/abs/2101.03961) (2021)
- Dai et al., [DeepSeekMoE](https://arxiv.org/abs/2401.06066) (2024)
- Jiang et al., [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024)
- Wang et al., [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664) (2024)
- [Explorador de arquitecturas de LLM](../../explorables/05b-architecture-explorer.html#m=deepseek-v3): todos los modelos MoE de la base de datos del curso, con sus expertos dibujados a partir de su configuración
- Merity et al., [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843) (2016), que presentó wikitext-103

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`: la GPU de Apple puede
tomar como mucho 5.92 GB en este Mac de 16 GB, y una ejecución que supera ese tope se detiene con un
error en lugar de empujar el Mac al swap.

### Una ejecución anterior

Una ejecución anterior de la misma receta, desde una copia aparte del código y con torch 2.14.0, dio
pérdidas con datos reservados a menos de 0.001 de las de la sección 1 en todos los tamaños.

### MPS frente a CPU

Después del entrenamiento, cada script hace una pasada hacia delante con 8
ventanas reservadas en MPS y luego en la CPU. Para d 256: diferencia absoluta máxima en los logits de
1.5 × 10⁻⁵ (los logits van de −8.2 a 11.3), la misma pérdida hasta el último dígito impreso, el mismo
carácter top-1 en todas las posiciones. En `results/train_d256.json`, `mps_vs_cpu`; los demás tamaños
quedan a menos de 2.1 × 10⁻⁵.
