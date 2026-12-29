<!-- i18n: source=README.md sha256=faf1a44ffcef -->
# Módulo 00c — Núcleos, memoria y el puente hacia el ML moderno

> Tres ideas anteriores al aprendizaje profundo que se niegan a quedarse en el pasado.
> El hueco más ancho que puedes abrir entre dos clases. Una forma de curvar el espacio
> para que un corte recto funcione con datos curvos. Y una red cuyos recuerdos son los
> fondos de unos valles, y que resulta ser, cuarenta años después, una capa de atención.

Este es el módulo que cierra la **ruta 0 · Orígenes**, y el que llega más lejos hacia
delante. El [módulo 00a](../00a-perceptron/README.md) encontró *una* recta separadora;
aquí encuentras la *mejor*, y descubres que solo un puñado de puntos tenía voto. Después
dejas de tocar los datos directamente y tocas solo productos escalares: en eso consiste
todo el truco del núcleo. Luego construyes una red de Hopfield, mides exactamente
cuántos recuerdos caben en ella y ves cómo la versión de 2020 de su regla de
actualización se convierte en `softmax(QKᵀ)V`. Por último, tomas la curva sesgo-varianza
de los libros de texto y la rompes: pasado el punto en que el modelo puede ajustarse
exactamente a los datos de entrenamiento, el error de prueba vuelve a bajar.

**🕹 Interactivo:** [Doble descenso y elevación por núcleo](../../explorables/00c-double-descent.html) —
cambia el grado del polinomio y mira cómo el ajuste, el pico y el segundo descenso se
dibujan en vivo; después envía los círculos a una tercera dimensión.

**✅ Cuestionario:** [10 preguntas](../../quizzes/00c.html) — ponte a prueba cuando tengas
las figuras en tu disco.

## Objetivos

Al terminar podrás:

- enunciar la **SVM de margen duro** (máquina de vectores de soporte) en sus formas primal
  y dual, y explicar qué te aporta la dual;
- resolver ese dual con **ascenso de gradiente proyectado**, incluida la proyección exacta
  sobre {α ≥ 0, αᵀy = 0}, y verificar por tu cuenta las condiciones KKT;
- explicar **por qué solo importan los vectores de soporte**, y leer `α` como un recuento
  de votos;
- escribir la función de características (feature map) que hay detrás de un núcleo cuando es
  lo bastante pequeña (φ(x) = (x₁², √2·x₁x₂, x₂²)) y decir por qué nunca querrías hacerlo
  con un núcleo RBF;
- guardar patrones en una **red de Hopfield**, demostrarte que las actualizaciones
  asíncronas nunca suben la energía, y reparar una entrada corrompida;
- medir la **capacidad de 0.138·N** en lugar de citarla, y explicar la diferencia, debida
  al tamaño finito, entre tu número y el teórico;
- comparar `Xᵀ softmax(βXξ)` con `softmax(QKᵀ/√d)V` término a término;
- localizar el **umbral de interpolación** en p = n y explicar qué hace la solución de
  norma mínima a cada lado.

## Lo que verás

Aquí cada concepto produce una figura. Este módulo trae nueve.

**El margen, y los tres puntos que lo fijan.** Veinticuatro puntos, una frontera y un `α`
junto a cada punto que tuvo voto. Los otros veintiuno tienen α = 0: bórralos y la
respuesta no se mueve.

![SVM de margen duro con sus vectores de soporte y el objetivo dual](figures/svm_margin.png)

**La elevación, dibujada paso a paso.** Anillos concéntricos que ninguna recta puede
separar, enviados por φ(x) = (x₁², √2·x₁x₂, x₂²) a tres dimensiones, donde basta un
plano corriente. El panel de la derecha es la versión de libro ilustrado,
(x₁, x₂, ‖x‖²): más bonita, y es un núcleo *distinto*.

![La función de características cuadrática y el plano separador](figures/kernel_lift_3d.png)

**Un solver, tres núcleos.** El mismo código de gradiente proyectado, los mismos datos;
solo cambia `K`. El panel lineal necesita un margen blando para tener siquiera una
respuesta, y aun así se queda en el 50%: casi todos los puntos se convierten en vectores de soporte.

![Fronteras de decisión lineal, cuadrática y RBF](figures/kernel_boundaries.png)

**La memoria como física.** Cinco letras guardadas en 100 neuronas con una sola suma de
productos exteriores. Destruye el 30% de los bits y la red vuelve paso a paso al
original, una neurona cada vez.

![Una red de Hopfield recupera cinco letras corrompidas](figures/hopfield_retrieval.png)

**Siempre cuesta abajo.** La traza de la energía de esas cinco ejecuciones. Nunca sube, y
cada ejecución se detiene exactamente en la línea de puntos que marca la energía de su
patrón guardado.

![Descenso de la energía durante el recuerdo asíncrono](figures/hopfield_energy.png)

**El precipicio de la memoria.** La fracción de patrones recordados frente a la carga
α = P/N, con cinco tamaños de red. El umbral teórico es 0.138; el medido es más alto y se
acerca a él a medida que N crece, algo que el panel de la derecha dibuja directamente.

![Capacidad medida de la red de Hopfield frente al umbral de 0.138](figures/hopfield_capacity.png)

**Adivina primero.** Con 100 neuronas, esta red empieza a fallar en algún punto entre
14 y 20 patrones. Cambia su regla de actualización por un softmax, el de la atención.
¿Cuántos patrones pueden recordar ahora 100 neuronas: 30, 300 o 10 000? Elige una
respuesta.

**El puente.** Un solo paso de softmax recupera una letra destruida al 35%, y el gráfico
de barras que tiene debajo *es* una fila de atención. Más abajo: hasta dónde escala cada
regla.

![La recuperación de Hopfield moderna como un paso de atención](figures/attention_hopfield.png)

Una carga de α = 100 son 10 000 patrones en 100 neuronas, y el softmax todavía los
recuerda; la parte 4 dice por qué.

**Adivina primero.** Ajusta un polinomio de cada grado, del 1 al 80, a los mismos 20
puntos con ruido, y mide su error respecto a la curva verdadera. ¿Cuál lo hace mejor:
el grado 3; el grado 19, el primero que puede pasar por los 20 puntos; o el grado 80?
Elige una respuesta.

**Y la curva que rompió el libro de texto.** Cuando el sesgo² baja, la varianza sube, tal
como dice el libro, hasta el punto en que el modelo tiene tantos parámetros como puntos de
entrenamiento. Ahí el error se dispara, y después vuelve a bajar.

![Descomposición sesgo-varianza, y la imagen del subajuste, el buen ajuste y el sobreajuste](figures/bias_variance.png)

![La curva de doble descenso](figures/double_descent.png)

Gana el grado 3. El segundo descenso es real, pero aquí su punto más bajo queda muy
por encima del que alcanza el primero; la parte 5 dice cuándo puede bajar más.

## Parte 1: el hueco más ancho

Un perceptrón se detiene en la primera recta que funciona. Hay infinitas, y no son igual
de buenas: una recta que pasa rozando una clase tiene más probabilidades de clasificar
mal el próximo punto que salga de esa clase. El principio del **margen máximo** elige la
recta cuya distancia al punto más cercano es la mayor. Fija la escala exigiendo
`yᵢ(wᵀxᵢ + b) ≥ 1`; entonces los puntos más cercanos quedan a distancia `1/‖w‖` de la
recta, y la banda vacía entre las clases tiene una anchura de `2/‖w‖`. Este módulo da
la anchura de la banda; el γ del módulo 00a es la mitad de esa anchura. Maximizar
cualquiera de las dos equivale a minimizar ‖w‖, así que el problema es

```
minimise  ½‖w‖²    subject to  yᵢ(wᵀxᵢ + b) ≥ 1  for all i.
```

Es un programa cuadrático convexo con restricciones lineales. Asigna un multiplicador
αᵢ ≥ 0 a cada restricción, elimina `w` y `b` minimizando, y obtienes el **dual**:

```
maximise  W(α) = Σᵢ αᵢ − ½ ΣᵢΣⱼ αᵢαⱼ yᵢyⱼ ⟨xᵢ, xⱼ⟩
subject to  αᵢ ≥ 0   and   Σᵢ αᵢyᵢ = 0,        with  w = Σᵢ αᵢyᵢxᵢ.
```

Tiene dos consecuencias, y son la razón de que alguien se tome la molestia de usar el dual.

**Dispersión.** La holgura complementaria dice que
`αᵢ·[yᵢ(wᵀxᵢ+b) − 1] = 0`. En un punto estrictamente fuera del margen, el corchete es
positivo, así que su αᵢ tiene que ser cero. Solo los puntos situados *sobre* el margen
pueden llevar peso. Esos son los **vectores de soporte**, y en la figura de arriba hay
exactamente **3 de 24**. Los otros 21 se podrían borrar y la frontera no se movería ni en el
último decimal.

**Los datos entran solo a través de productos escalares.** `⟨xᵢ, xⱼ⟩` es la única
aparición de x en todo el problema, incluida la predicción
`f(z) = Σᵢ αᵢyᵢ⟨xᵢ, z⟩ + b`. Ten presente esta idea para la parte 2.

*Un paréntesis, que puedes saltarte en una primera lectura; nombra optimizadores que
presenta el [módulo 14](../14-how-training-finds-a-solution/README.md).* Una tercera razón
por la que el margen importa hoy: entrena un clasificador lineal con la pérdida logística
y descenso de gradiente simple sobre datos separables, sin mencionar nunca un margen, y su
dirección deriva, despacio, hacia la del margen máximo (Soudry et al., 2018; su modelo no
tiene desplazamiento b, o lo trata como un peso más). En un clasificador multiclase, cuyos
pesos forman una matriz, el margen que obtienes depende del optimizador: el euclídeo
habitual con descenso de gradiente, un margen según la norma espectral con Muon, y uno
según la norma del máximo con Adam (Fan, Schmidt y Thrampoulidis, 2025).

### Resolverlo subiendo

`∇W(α) = 1 − Qα` con `Q = (yyᵀ) ⊙ K`. El ascenso de gradiente saldría enseguida del
conjunto factible, así que después de cada paso
proyectamos α de vuelta sobre él. Esa proyección no es una heurística: las condiciones KKT
del problema de proyección dicen que la respuesta es

```
α = clip(v − μ·y, 0, C)
```

para un único escalar μ, y como y ∈ {−1,+1}, la función `μ ↦ α(μ)ᵀy` es no creciente, de
modo que una bisección encuentra μ exactamente.
[`svm.py:project_feasible`](python/src/kernelmem/svm.py) tiene quince líneas, y esa es toda
la maquinaria de las restricciones. El tamaño del paso es `1/λ_max(Q)`: una elección
segura que nunca se pasa de largo en ninguna dirección. Los pasos de hasta `2/λ_max`
todavía suben; ese es el límite que midió el módulo 00a.

4 000 pasos con 24 puntos dan:

| cantidad | valor |
|---|---|
| vectores de soporte | **3** de 24 |
| w | (1.294725, 0.439761) |
| b | −0.065263 |
| anchura de la banda `2/‖w‖` | **1.462661** |
| anchura de la banda `2/√(Σαᵢ)` | 1.462661 |
| menor `yᵢf(xᵢ)` | 1.000000 |
| `Σαᵢyᵢ` | 1.1e−16 |

Que las dos fórmulas coincidan no es casualidad: en el óptimo, `‖w‖² = Σαᵢ`, así que la
segunda mide la banda *sin formar nunca w*. Eso es lo que necesitas cuando w vive en un
espacio que no puedes escribir.

`sklearn.svm.SVC(kernel="linear", C=1e6, tol=1e-12)` con los mismos datos devuelve el mismo
hiperplano, con una diferencia de **2.6e−8** en w y de **2.2e−8** en b, y elige los mismos
tres vectores de soporte. Esa comprobación está en
[`tests/test_svm.py`](python/tests/test_svm.py); `sklearn` es una dependencia de desarrollo
y nada en `src/` la importa.

## Parte 2: el truco del núcleo, sin misterio

Si los datos solo aparecen como `⟨xᵢ, xⱼ⟩`, cualquier función `K(a,b) = ⟨φ(a), φ(b)⟩`
puede ocupar ese lugar, y el solver habrá ajustado, sin saberlo, un hiperplano en el
espacio de φ. El truco solo tiene interés porque K suele ser mucho más barato que φ.

Para el núcleo cuadrático homogéneo en 2D, la función φ es lo bastante pequeña para
escribirla:

```
φ(x₁, x₂) = (x₁²,  √2·x₁x₂,  x₂²)

⟨φ(a), φ(b)⟩ = a₁²b₁² + 2a₁a₂b₁b₂ + a₂²b₂² = (a₁b₁ + a₂b₂)² = (aᵀb)²
```

El √2 es imprescindible: quítalo y el término cruzado se cuenta una vez en lugar de dos.
[`lift.py:check_identity`](python/src/kernelmem/lift.py) mide la identidad con datos reales
y obtiene **1.07e−14**: ruido de coma flotante, como estaba prometido.

Ajustado a 120 puntos de anillos concéntricos, el núcleo cuadrático los separa a la
perfección con **4 vectores de soporte**. Recupera el plano en el espacio de
características, `w = Σ αᵢyᵢφ(xᵢ) = (−1.2030, +0.1131, −1.0677)`, `b = +2.8000`, y
devuélvelo a 2D:

```
−1.2030·x₁²  +0.1599·x₁x₂  −1.0677·x₂²  +2.8000 = 0
```

Es una elipse de semiejes 1.503 y 1.648. El término x₁x₂ gira sus ejes unos 25° respecto a
x₁ y x₂ (el eje largo queda a 65° de x₁), así que los semiejes no son los cortes con los
ejes, 1.526 y 1.619, que leerías poniendo una coordenada a cero: salen de los valores
propios de la forma cuadrática. Es casi un círculo, pero no exactamente, porque los
anillos muestreados no son exactamente simétricos; y el plano se inclina de verdad para
adaptarse a ellos. `scripts/kernel_lift.py` escribe estos números en
`python/run_kernel_lift.json`. Evaluar el ajuste de las dos maneras, con el núcleo y con
la φ explícita, da el mismo resultado, con una diferencia de **7.1e−15**.

El tercer panel de la figura de la elevación muestra la función que dibuja la mayoría de los
libros de texto, (x₁, x₂, ‖x‖²). Es una función de características legítima, da una imagen más
bonita, y pertenece a un núcleo distinto (`aᵀb + ‖a‖²‖b‖²`). Conviene saber cuál estás
mirando.

El núcleo RBF `exp(−γ‖a−b‖²)` necesita 13 vectores de soporte para los mismos datos y su
espacio de características tiene dimensión infinita: no podrías escribir φ aunque
quisieras, y esa es justamente la ventaja de no necesitarla nunca.

El panel lineal es el control. Los anillos no son linealmente separables, así que el dual
de margen *duro* no tiene ningún óptimo finito; con una restricción de caja C = 1,
devuelve una respuesta de margen blando con **50.0% de exactitud y 118 de
120 puntos como vectores de soporte**. Cuando casi todo es vector de soporte, no se ha
aprendido nada. El script imprime de todos modos `2/√(Σαᵢ) = 0.1854` para esta fila, pero
eso no es un margen: la identidad `‖w‖² = Σαᵢ` solo se cumple en un óptimo de margen duro.

## Parte 3: la memoria como paisaje

Toma N neuronas, cada una con `sᵢ ∈ {−1,+1}`, y conéctalas de forma simétrica, sin
conexiones de una neurona consigo misma. Para guardar patrones `ξ¹ … ξᴾ`, no entrenes
nada, solo súmalos:

```
W = (1/N) Σ_μ ξ^μ (ξ^μ)ᵀ ,     W_ii = 0
```

El recuerdo es una dinámica. Con

```
E(s) = −½ sᵀWs
```

actualiza una neurona cada vez: `sᵢ ← sign((Ws)ᵢ)`. Si eso invierte sᵢ, el cambio de
energía es `ΔE = −Δsᵢ·(Ws)ᵢ`, y la regla eligió el signo que hace `Δsᵢ·(Ws)ᵢ` positivo, o
cero cuando `(Ws)ᵢ = 0`: por eso **E nunca sube**. Una inversión que deja E igual solo
puede convertir un −1 en +1 (la regla manda `(Ws)ᵢ = 0` a +1), así que E no puede quedarse
plana mucho tiempo. E está acotada por debajo y el espacio de estados es finito, de modo
que la ejecución llega a un estado que un barrido completo deja sin cambios. La mayor
subida de energía medida en una sola actualización, entre las cinco ejecuciones de recuerdo, es **+0.000e+00**.

El lugar donde se detiene es un mínimo local, y los patrones guardados son (casi)
exactamente esos mínimos. Así, una entrada corrompida rueda cuesta abajo hasta el original
limpio: consulta la memoria con un trozo del contenido y recuperas el conjunto. Cinco
letras de 10×10, el 30% de los bits destruidos, las cinco recuperadas con un solapamiento
de **+1.000**: esa es la figura de la recuperación, y la figura de la energía muestra las mismas cinco ejecuciones
frente al número de actualizaciones de neuronas.

### Cuánto cabe

La interferencia entre los patrones guardados excava valles espurios y, pasada cierta
carga, estos se tragan a los verdaderos. La respuesta de la mecánica estadística (Amit,
Gutfreund y Sompolinsky, 1985) es `α_c ≈ 0.138` cuando N → ∞. Al medirlo:

| N | α_c medido (50% de recuerdo) | patrones con esa carga |
|---|---|---|
| 100 | 0.1950 | 19.5 |
| 200 | 0.1807 | 36.1 |
| 400 | 0.1688 | 67.5 |
| 800 | 0.1585 | 126.8 |
| 1600 | **0.1528** | 244.4 |

Más alto que 0.138, y camino de él. Esa diferencia es la parte honesta: 0.138 es un
resultado para N → ∞, y una red de 100 neuronas está muy lejos del infinito. El número
depende también de cómo se mide el "recuerdo": aquí, se invierte el 5% de los bits de un
patrón, se hacen como mucho 8 barridos y se cuenta como recordado si el solapamiento
termina en 0.95 o más. Otro umbral da otro α_c. El script escribe la tabla en
`python/run_hopfield_capacity.json`. El solapamiento medio *en* α = 0.138 se mantiene entre
0.943 y 0.972 con todos los tamaños, que es la otra mitad de la predicción de la teoría:
con la carga crítica, los estados de recuperación todavía llevan un pequeño porcentaje de
bits equivocados.

Las cinco letras de la demostración equivalen a α = 0.05, holgadamente por debajo. Además
están **correlacionadas** (Z y T comparten sus dos filas superiores), cuando la regla de
Hebb supone que no lo están; con un 25% de corrupción, 42 de 50
ejecuciones recuperan la letra limpia, en lugar de las 50.

## Parte 4: el puente hacia la atención

La red clásica se rompe hacia 0.138·N patrones porque su energía es una suma de
solapamientos al cuadrado. Krotov y Hopfield (2016) hicieron la energía más afilada, con
una potencia mayor de cada solapamiento, y la capacidad creció mucho más allá de N: es la
"dense associative memory" (memoria asociativa densa). Lleva eso hasta una exponencial y
llegas a la versión de abajo. Hopfield compartió el Premio Nobel de Física de 2024 con
Geoffrey Hinton por esta línea de trabajo.

Cambia `sign` por `softmax` y la actualización de Hopfield se convierte en
(Ramsauer et al., 2020):

```
ξ_new = Xᵀ · softmax(β · X ξ)
```

donde los patrones guardados son las filas de X. Ahora compáralas:

| atención | Hopfield |
|---|---|
| `softmax(QKᵀ/√d)·V` | `Xᵀ·softmax(β·Xξ)` |
| consulta Q | la entrada por completar ξ |
| claves K | los patrones guardados X |
| valores V | los patrones guardados X |
| `1/√d` | β |

Con claves = valores = X, son la misma expresión. En un transformer, las claves y los
valores son dos proyecciones aprendidas distintas de los tokens, `XW_K` y `XW_V`; Ramsauer
et al. las conservan, y la identidad se sigue cumpliendo. **Una capa de atención hace
recuperación asociativa**: la consulta de cada token extrae una mezcla ponderada de los
patrones que hay en su ventana de contexto, una vez por token, en cada pasada hacia
delante. El mapa de calor de la atención del módulo 04 y las barras del softmax en la
figura del puente son el mismo objeto.

β es la inversa de una temperatura, y decide qué clase de memoria tienes. Con `βN = 1`, el softmax es casi
plano y el patrón "recuperado" es un borrón de las cinco letras: una mezcla metaestable.
Con `βN = 16`, un peso vale **0.894** y la letra vuelve exacta, **en un solo paso**, mientras
que la red clásica necesitó 200 actualizaciones de neuronas (dos barridos;
`python/run_hopfield_demo.json`).

La capacidad también cambia, y no poco. Con N = 100 neuronas y un 20% de corrupción:

| P (patrones) | α = P/N | clásica | moderna, 1 paso |
|---|---|---|---|
| 15 | 0.15 | 0.56 | 1.00 |
| 20 | 0.20 | 0.20 | 1.00 |
| 50 | 0.50 | 0.00 | 1.00 |
| 10,000 | 100 | — | 1.00 |
| 20,000 | 200 | — | 0.88 |
| 40,000 | 400 | — | 0.00 |

La regla clásica muere justo después de su precipicio. La regla softmax guarda 10 000
patrones en 100 neuronas, y esa es la propiedad que necesita un transformer, porque sus
"patrones guardados" son los tokens que haya en el contexto, sean cuantos sean.

## Parte 5: sesgo, varianza y la curva que los rompió

Ajusta un polinomio de grado d a n = 20 muestras con ruido de `f(x) = sin(3x) + 0.35x`. En
promedio sobre 300 conjuntos de datos nuevos, el error de prueba se separa limpiamente:

- **sesgo²**: cuánto se equivoca el ajuste *medio*. Baja a medida que d crece.
- **varianza**: cuánto se mueve el ajuste cuando se vuelven a muestrear los datos. Sube.

Su suma es mínima en el **grado 3**, con sesgo² 0.0032 + varianza 0.0088 = 0.0120. Esa es
la historia clásica, y dice con claridad: pasado el punto óptimo, más parámetros es peor.

Ahora sigue adelante. Pasado el grado 19 hay más coeficientes que puntos, e infinitos
polinomios interpolan exactamente el conjunto de entrenamiento. `np.linalg.pinv` elige
el de menor ‖β‖₂: el interpolante de **norma mínima**. Esa elección cuenta de verdad. El descenso de gradiente sobre la misma pérdida de
mínimos cuadrados, partiendo de β = 0, llega exactamente a esta solución: nunca sale del
espacio generado por los datos, y el interpolante de norma mínima es el único que está
dentro de él.

| grado | p = d+1 | MSE (error cuadrático medio) de prueba (un solo conjunto de datos) |
|---|---|---|
| 3 | 4 | **0.0183** ← el mejor clásico |
| 10 | 11 | 0.3309 |
| 18 | 19 | 4.38e+06 |
| **19** | **20 = n** | **1.11e+12** ← el pico |
| 20 | 21 | 5.57e+07 |
| 25 | 26 | 37.95 |
| 30 | 31 | 3.019 |
| 47 | 48 | 0.4825 ← suelo del segundo descenso |
| 80 | 81 | 0.5991 |

El pico cae en el **grado 19, exactamente p = n**, tanto para el único conjunto de datos
fijo como para la mediana de 200 nuevos. En ese punto hay un interpolante y solo uno, así
que "elige el más pequeño" no tiene entre qué elegir: ‖β‖ llega a **1.26e+06**, frente a
2.45 en el grado 30 y 0.70 en el grado 80. Lo fundamental no es el error, es la norma.

El error de entrenamiento no te dice nada de esto. Se desliza hacia abajo a lo largo de la
U, llega a **2.07e−18** en el umbral y se queda para siempre en el cero de la máquina.

### La nota honesta

Vuelve a leer la última columna. El segundo descenso es real y es enorme (doce órdenes de
magnitud desde el pico), pero toca fondo en el grado 47, en 0.48, que es **peor** que el
0.0183 del grado 3. Con ajustes polinómicos de norma mínima sobre n = 20 puntos, el otro
lado nunca supera al punto óptimo clásico.

El doble descenso que baja *por debajo* del primer mínimo aparece en entornos más ricos:
modelos de características aleatorias, redes neuronales anchas, modelos en los que la
capacidad adicional aporta interpolantes realmente mejores, y no oscilaciones más
suaves. La forma que ves aquí es real; la promesa de "basta con hacerlo más grande" no es
automática. La forma también depende de la base: la norma mínima es una afirmación sobre
*coordenadas*, así que pasar de los polinomios de Legendre a los monomios sin más cambia
tanto el condicionamiento como la respuesta.

## Recorrido práctico

Todo está en `python/`, un proyecto `uv`. Primero ve allí:

```bash
cd modules/00c-kernels-hopfield/python
```

Resuelve el dual de margen duro y dibuja el margen, los vectores de soporte y el ascenso:

```bash
uv run scripts/svm_margin.py
```

Verifica la identidad cuadrática, eleva los círculos a 3D y compara tres núcleos con un
mismo solver:

```bash
uv run scripts/kernel_lift.py
```

Guarda cinco letras, estropéalas y mira cómo cae la energía:

```bash
uv run scripts/hopfield_demo.py
```

Mide el precipicio de la capacidad con cinco tamaños de red (~45 s):

```bash
uv run scripts/hopfield_capacity.py
```

Recupera con softmax en lugar de sign, y mira hasta dónde escala cada regla:

```bash
uv run scripts/attention_bridge.py
```

Recorre los grados y dibuja la curva de doble descenso:

```bash
uv run scripts/double_descent.py
```

Vuelve a generar los números que lleva dentro el explorable y ejecuta las pruebas:

```bash
uv run scripts/export_explorable.py
uv run pytest
```

El código es corto y vale la pena leerlo de arriba abajo:

- `python/src/kernelmem/svm.py` — los núcleos, la proyección exacta sobre el conjunto factible, `DualSVM`
- `python/src/kernelmem/lift.py` — la función de características cuadrática, escrita entera
- `python/src/kernelmem/hopfield.py` — almacenamiento, recuerdo, energía, capacidad, actualización softmax
- `python/src/kernelmem/polyreg.py` — características de Legendre y ajustes de norma mínima

## Ejercicios

Los esqueletos están en `exercises/` (busca `# TODO(you):`), las respuestas completas en
`solutions/`. Cada archivo es independiente y se comprueba solo. Ejecútalos desde el
directorio `python/`, por ejemplo `uv run ../exercises/ex1_dual_solver.py`.

1. **`ex1_dual_solver.py`** — escribe `dual_gradient` y `project_feasible`, las dos
   funciones sobre las que se apoya toda la SVM. El verificador comprueba las condiciones
   KKT: vectores de soporte exactamente sobre el margen, nada dentro de él, y
   `‖w‖² = Σαᵢ`. Si lo haces bien, reproduces la anchura de la banda, 1.4627, dada más arriba.
2. **`ex2_hopfield.py`** — escribe la regla de Hebb, la actualización asíncrona y el
   barrido de capacidad. Repara tres letras corrompidas, luego mide α_c con N = 100, 400 y
   1600 y mira cómo deriva hacia 0.138.
3. **`ex3_double_descent.py`** — escribe el ajuste de norma mínima y encuentra el pico.
   Luego cambia `N_TRAIN` de 20 a 30 y confirma que el umbral sigue a n en lugar de
   quedarse quieto.

## Punto de control: ahora deberías poder…

- [ ] escribir el dual de la SVM a partir del primal y decir qué implica la holgura
      complementaria para los puntos fuera del margen;
- [ ] proyectar un vector sobre {α ≥ 0, αᵀy = 0} y explicar por qué basta una bisección
      sobre un solo escalar;
- [ ] calcular la anchura de la banda de dos maneras, `2/‖w‖` y `2/√(Σαᵢ)`, y decir cuál
      sobrevive al paso a los núcleos;
- [ ] desarrollar `(aᵀb)²` como una función de características explícita y señalar el √2;
- [ ] argumentar que las actualizaciones asíncronas de Hopfield terminan, a partir del
      signo de ΔE;
- [ ] enunciar la capacidad de 0.138, y explicar por qué tu propia medición es más alta;
- [ ] hacer corresponder cada símbolo de `softmax(QKᵀ/√d)V` con `Xᵀsoftmax(βXξ)`;
- [ ] localizar el umbral de interpolación solo a partir de n, y predecir qué hace ‖β‖ ahí.

## Dónde vuelve a aparecer esto

**Los núcleos miden similitud, y la atención es una función de similitud.** El
`f(z) = Σᵢ αᵢyᵢ K(xᵢ, z) + b` del dual pondera cada ejemplo guardado según lo similar que
es a la consulta, y suma. Eso es lo que hace una fila del `softmax(QKᵀ)V` del
[módulo 04](../04-attention-transformer/README.md), con similitud aprendida en lugar de un
núcleo fijo y pesos softmax en lugar de α. La matriz de Gram que construiste aquí es `QKᵀ`
sin las etiquetas.

**Hopfield es el otro progenitor de la atención.** La equivalencia de la parte 4 es exacta
(con proyecciones aprendidas para claves y valores), y por eso el mapa de atención del
módulo 04 se lee como recuperación y no como aritmética. Cada vez que un token del módulo
05 trae información de un token situado 300 posiciones atrás, es una entrada por completar
que encuentra un valle.

**Los vectores de soporte son la intuición de la dispersión** que hay detrás de todo lo
que poda: la mayoría de los datos, la mayoría de los pesos, la mayor parte del rango no
importan. La LoRA del [módulo 06](../06-fine-tuning/README.md) es la misma apuesta en otro
sistema de coordenadas: la parte útil de una actualización de pesos vive en unas pocas
direcciones, igual que la parte útil de un conjunto de datos vive en unos pocos puntos.

**El doble descenso explica un hecho:** pasado el umbral de interpolación, tener más
parámetros no tiene por qué perjudicar, porque el solver elige un interpolante de norma
pequeña. Por eso "reduce la capacidad para reducir el sobreajuste" ya no es un consejo
fiable para las redes del [módulo 02](../02-neural-networks/README.md) en adelante. No
explica por sí solo por qué funciona un modelo de 3 mil millones de parámetros ajustado con
unos pocos miles de ejemplos en el [módulo 06](../06-fine-tuning/README.md); la mayor parte
de eso la hace el preentrenamiento. Y la forma depende de lo que cuentes como parámetro:
medidas en parámetros efectivos, las curvas clásicas se pliegan de nuevo en una U (Curth,
Jeffares y van der Schaar, 2023). La solución de `pinv` es exactamente el lugar al que
llega el descenso de gradiente desde cero en mínimos cuadrados; en las redes profundas, el
sesgo implícito es del
mismo tipo, pero no es una norma ℓ₂ (mira la nota de la parte 1 sobre el margen).

## Siguiente

La ruta 0 termina aquí. Continúa con el
[módulo 04](../04-attention-transformer/README.md), que retoma directamente la parte 4.

## Fuentes

- **Boser, B., Guyon, I. & Vapnik, V. (1992), *A Training Algorithm for Optimal
  Margin Classifiers***, COLT '92: la primera aparición del truco del núcleo en un
  clasificador de margen: <https://doi.org/10.1145/130385.130401>
- **Cortes, C. & Vapnik, V. (1995), *Support-Vector Networks***, Machine Learning
  20(3), 273–297: el margen blando y la restricción de caja C:
  <https://doi.org/10.1007/BF00994018>
- **Mercer, J. (1909), *Functions of Positive and Negative Type***,
  Philosophical Transactions of the Royal Society A 209: la condición para que un núcleo
  tenga siquiera una función de características.
- **Hopfield, J. J. (1982), *Neural Networks and Physical Systems with Emergent
  Collective Computational Abilities***, PNAS 79(8), 2554–2558: la función de energía y la
  regla de almacenamiento: <https://doi.org/10.1073/pnas.79.8.2554>
- **Amit, D., Gutfreund, H. & Sompolinsky, H. (1985), *Storing Infinite Numbers
  of Patterns in a Spin-Glass Model of Neural Networks***, Physical Review
  Letters 55(14), 1530–1533: de donde sale α_c ≈ 0.138:
  <https://doi.org/10.1103/PhysRevLett.55.1530>
- **Ramsauer, H. et al. (2020), *Hopfield Networks is All You Need***,
  arXiv:2008.02217: la actualización continua de la parte 4 y su identidad con la atención
  de los transformers: <https://arxiv.org/abs/2008.02217>
- **Krotov, D. & Hopfield, J. J. (2016), *Dense Associative Memory for Pattern
  Recognition***, NIPS 2016, arXiv:1606.01164: energías más afiladas, capacidad mucho más
  allá de N: <https://arxiv.org/abs/1606.01164>
- **Krotov, D., Hoover, B., Ram, P. & Pham, B. (2025), *Modern Methods in
  Associative Memory***, tutorial de ICML 2025, arXiv:2507.06211: la memoria asociativa
  vinculada a los transformers y los modelos de difusión, con notebooks:
  <https://arxiv.org/abs/2507.06211>
- **Soudry, D., Hoffer, E., Nacson, M. S., Gunasekar, S. & Srebro, N. (2018),
  *The Implicit Bias of Gradient Descent on Separable Data***, arXiv:1710.10345: el
  descenso de gradiente sobre la pérdida logística deriva hacia la SVM de margen duro:
  <https://arxiv.org/abs/1710.10345>
- **Fan, C., Schmidt, M. & Thrampoulidis, C. (2025), *Implicit Bias of Spectral
  Descent and Muon on Multiclass Separable Data***, NeurIPS 2025, arXiv:2502.04664: Muon
  llega al margen máximo según la norma espectral, Adam al de la norma del máximo:
  <https://arxiv.org/abs/2502.04664>
- **Belkin, M., Hsu, D., Ma, S. & Mandal, S. (2019), *Reconciling Modern
  Machine-Learning Practice and the Classical Bias–Variance Trade-off***,
  PNAS 116(32), 15849–15854: el doble descenso, con nombre propio:
  <https://doi.org/10.1073/pnas.1903070116>
- **Nakkiran, P. et al. (2019), *Deep Double Descent: Where Bigger Models and
  More Data Hurt***, arXiv:1912.02292: la misma forma en redes profundas, más el doble
  descenso a lo largo de las épocas: <https://arxiv.org/abs/1912.02292>
- **Curth, A., Jeffares, A. & van der Schaar, M. (2023), *A U-turn on Double
  Descent: Rethinking Parameter Counting in Statistical Learning***, NeurIPS
  2023, arXiv:2310.18988: contadas en parámetros efectivos, las curvas clásicas se pliegan
  de nuevo en una U: <https://arxiv.org/abs/2310.18988>
- Lectura recomendada: Anil Ananthaswamy, *Why Machines Learn: The Elegant Math
  Behind Modern AI* (Dutton, 2024): los capítulos sobre las máquinas de vectores de soporte
  y el truco del núcleo, sobre las redes de Hopfield y la memoria asociativa, y la discusión
  final sobre el doble descenso cuentan, en forma de relato, la historia que hay detrás de
  este módulo.
