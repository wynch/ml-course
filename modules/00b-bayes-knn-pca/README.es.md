<!-- i18n: source=README.md sha256=2c17a49396a3 -->
# Módulo 00b — Probabilidad, vecinos, vectores propios y clústeres

> Cuatro ideas más antiguas que todas las redes neuronales de este curso, y las
> cuatro siguen funcionando dentro de ellas. **Bayes** convierte la evidencia en
> creencia. **Los vecinos más cercanos** convierten una memoria en un
> clasificador, y traen una garantía que nadie esperaba. **Los vectores propios**
> encuentran las direcciones en las que tus datos varían de verdad, que es lo que
> todo embedding ha intentado hacer desde entonces. **k-means** (k-medias) resume una
> nube de puntos con unos pocos centros; un preprint de 2026 afirma hacerlo en una décima
> parte de las pasadas, y aquí pones a prueba su regla central.

Vas a implementar las cuatro con numpy, sin nada de scikit-learn en los propios
algoritmos. Por el camino consigues algo poco común: un conjunto de datos cuyo
**error de Bayes se conoce con exactitud**. Así puedes comparar el error de un
clasificador con el mejor error que cualquier clasificador podría alcanzar, y no
con una tabla de clasificación. Varios experimentos usan también FashionMNIST,
las mismas imágenes con las que aprendió la red del módulo 02.

**🕹 Interactivo:** [Banco de pruebas de PCA](../../explorables/00b-pca.html) —
arrastra una nube de puntos y mira cómo la iteración de potencias busca su eje
principal.

**✅ Cuestionario:** [10 preguntas](../../quizzes/00b.html) — para después de ejecutar los experimentos.

## Objetivos

Al terminar podrás:

- convertir la regla de Bayes en **odds × cociente de verosimilitudes** y explicar
  por qué una prueba con un 96% de sensibilidad puede dejarte con un 95% de
  probabilidad de estar sano;
- ajustar **naive Bayes gaussiano** en forma cerrada y decir con precisión a qué
  supuesto se refiere la palabra "naive" (ingenuo), y qué cuesta;
- escribir **k-NN** en cuatro líneas de numpy y leer la curva de exactitud según k
  como un equilibrio entre sesgo y varianza;
- enunciar la cota de **Cover-Hart** y *medirla*: el error de 1-NN atrapado entre
  el error de Bayes y su doble;
- encontrar vectores propios por **iteración de potencias con deflación**, y
  compararlos con `numpy.linalg.eigh`: los valores propios hasta catorce cifras
  significativas, las direcciones hasta unas ocho;
- leer un **gráfico de sedimentación** (scree plot), y conectar el error de
  reconstrucción con la varianza descartada;
- ejecutar **k-means** de dos maneras desde los mismos arranques, la pasada
  completa de Lloyd y una media móvil sobre minilotes, y decir cuándo el ruido de
  los lotes (batch) saca a un centro de una mala solución y cuándo no puede.

## Lo que verás

Trece figuras, todas generadas por los scripts de `python/scripts/`.

### 1 · Bayes: la tasa base hace casi todo el trabajo

Una enfermedad ficticia con una prevalencia del **0.4%** y una prueba con un **96% de sensibilidad** y un **92% de
especificidad**. Todos los números de abajo salen de
`scripts/bayes_screening.py`.

![Posterior después de cada prueba positiva, en probabilidad y en log-odds](figures/bayes_posterior.png)

### 2 · Naive Bayes: lo que cuesta ser "naive"

Los mismos datos, dos modelos. El modelo naive solo puede dibujar elipses alineadas
con los ejes; el modelo de covarianza completa puede inclinarlas. Con clases
inclinadas a propósito, eso vale seis puntos de exactitud.

![Regiones de decisión del modelo naive y del de covarianza completa, y el mapa de calor de la posterior](figures/naive_bayes_regions.png)

Después, el mismo estimador con 784 píxeles en bruto: sin optimizador, sin épocas,
solo medias y varianzas por clase.

![Naive Bayes en dos pares de FashionMNIST: medias de clase, diferencia de medias, confusión](figures/naive_bayes_fashion.png)

### 3 · k-NN: la frontera a medida que crece k

Con k = 1 la frontera está hecha jirones y memoriza cada punto de entrenamiento;
con k = 101 casi ha convergido a la verdadera frontera vertical.

![Regiones de decisión de k-NN con k = 1, 5, 25, 101 frente a la frontera óptima de Bayes](figures/knn_regions.png)

![Error de entrenamiento y de prueba de k-NN en función de k](figures/knn_accuracy_vs_k.png)

### 4 · Cover-Hart, medido en vez de citado

La banda sombreada es todo lo que permite el teorema. La curva de 1-NN entra en
ella y ahí se queda.

![Error de 1-NN medido según el tamaño del conjunto de entrenamiento, frente al techo de Cover-Hart](figures/cover_hart.png)

### 5 · PCA: la iteración de potencias, y lo que encuentra

![La iteración de potencias converge a PC1, la elipse de varianza y la velocidad de convergencia](figures/pca_power_iteration.png)

![Gráfico de sedimentación y varianza acumulada de FashionMNIST](figures/pca_scree.png)

![Los primeros 15 vectores propios dibujados como imágenes de 28x28](figures/pca_eigenimages.png)

![FashionMNIST proyectado sobre sus dos primeras componentes principales](figures/pca_projection.png)

![Las mismas seis imágenes de prueba reconstruidas con k componentes](figures/pca_reconstruction.png)

![Error de reconstrucción según el número de componentes conservadas](figures/pca_recon_error.png)

### 6 · k-means: Lloyd frente a una media móvil

Los mismos arranques, el mismo paso de asignación, dos maneras de mover los
centros. El panel (c) es la proporción de 300 arranques que cada regla deja en una
solución peor.

![Lloyd y la regla de la media móvil: un arranque, error por pasada, arranques atascados según la separación, FashionMNIST](figures/kmeans_lloyd_vs_ema.png)

---

## Parte 1: la regla de Bayes, y el número en el que todos se equivocan

La regla de Bayes es una definición reordenada:

```
P(H | E) = P(E | H) · P(H) / P(E)
```

*Probabilidad a posteriori (la posterior) = verosimilitud × probabilidad a priori
(la prior) / evidencia.* Aquí no se supone nada: es solo lo que significa la probabilidad condicional. Lo interesante
es lo que le hace a tu intuición.

### El ejemplo desarrollado

Números inventados, elegidos para que la aritmética salga limpia:

| cantidad | símbolo | valor |
|---|---|---|
| prevalencia | `P(D)` | 0.004 (4 de cada 1 000) |
| sensibilidad | `P(+ \| D)` | 0.96 |
| especificidad | `P(− \| ¬D)` | 0.92 |
| tasa de falsos positivos | `P(+ \| ¬D)` | 0.08 |

Das positivo. ¿Cuánto deberías preocuparte?

```
P(+)     = 0.004 · 0.96  +  0.996 · 0.08  =  0.00384 + 0.07968 = 0.08352
P(D | +) = 0.00384 / 0.08352 = 0.045977  ≈  4.6%
```

**4.6%.** Una prueba que acierta el 96% de las veces con personas enfermas te ha
dejado con un 95.4% de probabilidad de estar bien. La razón es aritmética, no una
paradoja: entre 1 000 personas hay 4 enfermas (de las que 3.84 dan positivo) y 996
sanas (de las que 79.68 dan positivo). Los falsos positivos superan a los
verdaderos en una proporción de veinte a uno, porque hay 249 veces más personas sanas de donde
sacarlos.

### Lo mismo en odds, donde es una sola multiplicación

Las **odds** son la probabilidad de que algo sea cierto dividida entre la
probabilidad de que no lo sea. Divide la regla de Bayes del caso positivo entre la
del caso negativo y el término de evidencia `P(+)` se cancela:

```
posterior odds  =  prior odds  ×  LR+ ,      LR+ = sensitivity / (1 − specificity)
```

LR+ es el **cociente de verosimilitudes** (likelihood ratio) de un positivo.
Aquí `LR+ = 0.96 / 0.08 = 12` exactamente. Las odds previas son
`0.004 / 0.996 = 1 : 249`. Así que las odds posteriores son `12 : 249`, es decir,
`p = 12/261 = 0.045977`: la misma respuesta, sin término de evidencia que calcular.
Cada nuevo positivo independiente vuelve a multiplicar por 12, sin más:

| positivos | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| P(enfermedad) | 0.400% | **4.598%** | 36.641% | 87.405% | 98.813% |

Ese es el panel (a) de la figura de la posterior, y el (b) es la misma tabla en
log-odds (el logaritmo de las odds), donde la actualización es una línea recta de
pendiente `log₁₀ 12 = 1.079`.

**La advertencia honesta.** Multiplicar por 12 cuatro veces supone que los cuatro
resultados son *condicionalmente independientes dado tu estado verdadero*. Las
pruebas repetidas de verdad no lo son: si lo que produce el falso positivo es la
química de tu cuerpo, lo volverá a producir. La prueba **1** es el número fiable de
esa tabla; toma el resto como una ilustración del mecanismo, no de la práctica
clínica.

## Parte 2: naive Bayes gaussiano

Ahora usa la misma regla como clasificador. Elige la clase con el mayor
`P(class) · P(x | class)`. Todo depende de cómo modeles `P(x | class)`, y la opción
más barata posible es:

> **el supuesto naive**: dada la clase, las características (features) son
> independientes.

Entonces `P(x | c) = Π_d P(x_d | c)`, y si cada factor es una gaussiana 1-D, el
modelo entero es una media y una varianza por característica y por clase. Ajustarlo
es una pasada de `.mean()` y `.var()`: no hay función de pérdida, ni gradiente, ni
época. La implementación es `python/src/origins/bayes.py`, y en espacio logarítmico
se lee así:

```python
z = ((X - self.theta_[i]) ** 2 / self.var_[i]).sum(axis=1)
norm = np.log(2.0 * np.pi * self.var_[i]).sum()
out[:, i] = self.log_prior_[i] - 0.5 * (norm + z)
```

Ese `.sum(axis=1)` **es** el supuesto naive. Un producto de densidades se ha
convertido en una suma de log-densidades, y nada une unas características con
otras.

### Lo que cuesta, en 2D

`scripts/naive_bayes.py` construye dos clases gaussianas *correlacionadas* a
propósito (`corr = +0.85` y `+0.62` en la muestra), y luego ajusta el modelo naive
y el mismo modelo con covarianzas completas por clase:

| modelo | parámetros (2 características, 2 clases) | exactitud de prueba (2,000 puntos) |
|---|---|---|
| naive Bayes, diagonal | 8 | **0.8320** |
| covarianza completa | 10 | **0.8930** |

Seis puntos de exactitud por dos números más, una covarianza por clase (una matriz
de covarianza 2×2 es simétrica, así que contiene tres números libres, no cuatro).
El modelo naive no está roto: está *mal especificado*, y el panel central de la
figura muestra exactamente cómo. La frontera alineada con los ejes no puede seguir
la inclinación de las nubes.

### Lo que gana, en 784D

La covarianza completa cuesta `D(D+1)/2` parámetros por clase. Con `D = 784` son
**307 720 por clase**, estimados a partir de unas 3 000 imágenes cada una. Eso solo
funciona con shrinkage (contracción): sumar un pequeño múltiplo de la identidad
antes de invertir. Naive Bayes cuesta `2D = 1,568` por clase y no necesita ese
cuidado. En FashionMNIST (cargado desde la caché local de Hugging Face, 6 012
imágenes de entrenamiento / 2 000 de prueba por par, `var_smoothing = 1e-2`):

| par | exactitud de prueba | confusión `[[TN FP],[FN TP]]` |
|---|---|---|
| Trouser y Sneaker | **1.0000** | `[[1000, 0], [0, 1000]]` |
| Pullover y Coat | **0.7225** | `[[624, 376], [179, 821]]` |

El mismo modelo, los mismos 3 136 parámetros, la misma cantidad de entrenamiento.
Los pantalones (Trouser) y las zapatillas (Sneaker) ocupan píxeles distintos, así
que bastan las medias por píxel. Los suéteres (Pullover) y los abrigos (Coat) ocupan
los *mismos* píxeles y se distinguen por la textura y la posición de los bordes:
justo la información que vive en las *correlaciones* entre píxeles, que es justo lo
que naive Bayes tira a la basura. Mira los paneles de diferencia de medias: el del
par fácil salta a la vista; el del par difícil es un contorno tenue.

Con el mismo suavizado (`1e-2`), el `GaussianBayes` de covarianza completa del mismo
archivo obtiene **0.8590** en Pullover y Coat, frente al 0.7225 de naive Bayes. Las
correlaciones que naive Bayes tira valen 13.7 puntos, y con shrinkage el ajuste
tarda segundos en un portátil. `scripts/naive_bayes.py` escribe los dos números en
`python/naive_bayes_results.json`.

## Parte 3: los k vecinos más cercanos, y una garantía

k-NN no ajusta nada. Guarda el conjunto de entrenamiento y, al llegar una consulta,
toma la etiqueta mayoritaria de los k puntos más cercanos. En `origins/knn.py` las
distancias son una sola multiplicación de matrices gracias a
`||a−b||² = ||a||² − 2a·b + ||b||²`; el resto es `argpartition`.

### Los datos con una respuesta conocida

Dos gaussianas esféricas, con priors iguales, medias `(−1, 0)` y `(+1, 0)`, y
covarianza `I`. Como las covarianzas son iguales, la frontera óptima es la recta
vertical `x₀ = 0` y su tasa de error se obtiene en forma cerrada:

```
R* = Φ(−sep / 2σ) = Φ(−1) = 0.158655
```

Nada puede bajar del 15.87% con estos datos. Eso no es un benchmark, es un suelo
inscrito en la distribución: las dos clases se solapan de verdad.

La posterior es una logística (todos los términos cuadráticos se cancelan cuando las
covarianzas coinciden): `η(x) = P(y=1 | x) = σ(2x₀)`. Una estimación de Monte Carlo
de `E[min(η, 1−η)]` con 2 millones de puntos da 0.158622, que coincide con la forma
cerrada con una diferencia de 3.3e-05. Es la
comprobación de `scripts/knn_lab.py` en la que se apoya todo lo que sigue.

### Error según k

1 000 puntos de entrenamiento, 20 000 puntos de prueba:

| k | 1 | 3 | 5 | 9 | 15 | 25 | 65 | 101 | **151** | 201 | 301 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| error de entrenamiento | 0.0000 | 0.1170 | 0.1280 | 0.1420 | 0.1520 | 0.1510 | 0.1590 | 0.1540 | 0.1570 | 0.1620 | 0.1540 |
| error de prueba | 0.2274 | 0.1900 | 0.1821 | 0.1760 | 0.1662 | 0.1615 | 0.1599 | 0.1596 | **0.1593** | 0.1605 | 0.1598 |

Lee dos veces la primera columna. **El error de entrenamiento con k = 1 es
exactamente cero**, porque cada punto es su propio vecino más cercano, mientras que
el error de prueba es el peor de la fila. Es el ejemplo más puro de sobreajuste de
este curso: un modelo con exactitud de entrenamiento perfecta y varianza máxima. Al
subir k se promedian más etiquetas, la varianza baja, y con k = 151 el error de
prueba es **1.004 × R\***: a un error de redondeo de lo mejor que podría hacer
cualquier clasificador.

### Cover y Hart (1967)

Aquí llega la sorpresa. Toma la versión más tonta (k = 1, sin promediar nada) y deja
crecer el conjunto de entrenamiento. Su error *no* tiende a R\*, pero tampoco puede
dispararse:

```
R*  ≤  lim R_1NN  ≤  R* (2 − M/(M−1) · R*)     ( = 2R*(1 − R*) for two classes )
```

La intuición: a medida que n crece, el vecino
más cercano de un punto de consulta converge al propio punto de consulta, así que su
etiqueta es una extracción independiente de `η(x)`. Por tanto, la consulta y su
vecino discrepan con probabilidad `2η(1−η)`, y al promediar eso sobre los datos sale
el límite. Para nuestra distribución:

| cantidad | valor | × R\* |
|---|---|---|
| error de Bayes R\* | 0.158655 | 1.000 |
| error asintótico de 1-NN `E[2η(1−η)]` | 0.224758 | 1.417 |
| techo de Cover-Hart `2R*(1−R*)` | 0.266968 | 1.683 |

Y la medición (20 000 puntos de prueba fijos, media de 3 extracciones del conjunto
de entrenamiento):

| n | 50 | 100 | 200 | 500 | 1,000 | 2,000 | 5,000 | 10,000 | 20,000 | 50,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| error de 1-NN | 0.2052 | 0.2188 | 0.2247 | 0.2333 | 0.2231 | 0.2216 | 0.2225 | 0.2226 | 0.2218 | **0.2245** |
| error con k≈√n | 0.1723 | 0.1791 | 0.1643 | 0.1652 | 0.1617 | 0.1613 | 0.1606 | 0.1589 | 0.1591 | **0.1591** |

La fila de 1-NN se estabiliza en ≈ 0.222–0.225, frente a un límite predicho de
0.224758, y no supera ni una sola vez el techo de 0.266968. Cover y Hart lo dicen
así: la mitad de la información de clasificación de una muestra infinita está en el
vecino más cercano. Léelo como una afirmación sobre el error: **1-NN tiene, como
mucho, alrededor del doble del error de Bayes.**

La segunda fila es la otra mitad de la historia: deja que k crezca con n (aquí
k ≈ √n) y k-NN se vuelve *consistente*: 0.1591 con
n = 50 000, que es 1.003 × R\*. La condición es `k → ∞` con `k/n → 0`: suficientes
vecinos para promediar el ruido hasta que desaparezca, y lo bastante cerca para que
sigan siendo locales.

Dos notas honestas sobre la tabla. Los valores de n = 50 y n = 100 quedan *por
debajo* del límite asintótico, lo que parece un error hasta que recuerdas que el
teorema habla del límite: con muy pocos puntos, las celdas de 1-NN son enormes y
actúan como un suavizador tosco, que resulta que ayuda con una distribución tan
sencilla. Y la fila tiene ruido: el 0.2333 de n = 500 es una media de 3
extracciones, no un número que haya convergido.

## Parte 4: PCA por iteración de potencias

Centra los datos, forma la covarianza `C = XᵀX/(n−1)` y toma sus vectores propios.
El vector propio principal es la dirección de mayor varianza; su valor propio *es*
esa varianza.

### Por qué funciona multiplicar una y otra vez

Escribe cualquier vector inicial en la base de vectores propios: `v = Σ cᵢ uᵢ`.
Entonces `Cᵏv = Σ cᵢ λᵢᵏ uᵢ`. Todas las componentes se amplifican, pero la del mayor
`λ` se amplifica más rápido, así que, tras renormalizar, todo salvo `u₁` se ha
encogido en un factor `(λᵢ/λ₁)ᵏ`. Ese es el algoritmo entero, y también te dice la
velocidad de convergencia: **el cociente `λ₂/λ₁` es el factor por el que se encoge
en cada iteración el error del vector (la tangente de su ángulo con `u₁`).** El
error del valor propio se encoge más rápido, en un factor `(λ₂/λ₁)²`.

En la nube 2-D de demostración (400 puntos, construida estirando por `(3.0, 0.8)` y
rotando 30°):

- covarianza `[[5.9978, 3.2276], [3.2276, 2.4977]]`
- `λ₁ = 7.9192411088` por iteración de potencias, `7.9192411088` por `eigh`:
  diferencia relativa **0.0e+00**, ángulo entre vectores propios **0.0e+00°**
- **13 iteraciones** hasta `tol = 1e-12`, con `λ₂/λ₁ = 0.0728`; el panel (c) de la
  figura de la iteración de potencias muestra que el error medido sigue
  exactamente `0.0728ᵏ` hasta que choca con el ruido de coma flotante
- dirección de PC1 (la primera componente principal) recuperada: **30.77°**, frente
  a los 30° con los que se construyeron los datos

### La deflación, y la comprobación en 784 dimensiones

Para la componente siguiente, resta la que ya encontraste: `C ← C − λ₁u₁u₁ᵀ`. Los
demás pares propios quedan intactos (son ortogonales a `u₁`); este
cae a cero. Repite.

Si haces eso con 40 componentes en la covarianza de FashionMNIST (10 000 imágenes,
784×784) y comparas cada par con `numpy.linalg.eigh`:

| comprobación | resultado |
|---|---|
| iteraciones por componente | mín. 22, mediana 431, máx. 3,390 |
| error relativo del valor propio frente a `eigh` | máx. **4.98e-15**, media 9.81e-16 |
| ángulo del vector propio frente a `eigh` | máx. **2.7e-06°**, media 8.2e-07° |

Catorce cifras significativas en los valores propios, con un algoritmo que es un
bucle `for` alrededor de un producto matriz-vector. Las direcciones son buenas hasta
unas ocho (2.7e-06° son 4.7e-08 radianes). Esa diferencia es de esperar: el valor
propio es un cociente de Rayleigh, cuyo error es más o menos el cuadrado del error
del vector, (4.7e-08)² ≈ 2e-15. Lo interesante son las iteraciones: las componentes
con valores propios bien separados convergen en decenas de iteraciones; las que casi
empatan necesitan miles. Otra vez `(λ₂/λ₁)ᵏ`. Para una descomposición completa,
`eigh` llama a LAPACK, que primero reduce la matriz a forma tridiagonal. Para las k
primeras componentes de una matriz grande, la herramienta habitual es la SVD
aleatorizada, que es iteración de potencias sobre un bloque de vectores a la vez
(Halko, Martinsson y Tropp); `PCA(svd_solver="randomized")` de scikit-learn la usa.

### Qué son las componentes

| varianza buscada | componentes necesarias (de 784) |
|---|---|
| 50% | **3** |
| 90% | **83** |
| 95% | **183** |
| 99% | **447** |

PC1 por sí sola lleva el **28.68%** de la varianza total de los píxeles; PC2, otro
17.82%. Dibujadas como imágenes (la rejilla de imágenes propias) se reconocen:
PC1 es "cuántos píxeles claros hay en la zona de la parte superior del cuerpo", y
PC2 separa las cosas altas y estrechas de las anchas y bajas. Nadie le habló de ropa
al algoritmo: son solo las direcciones en las que varían los píxeles.

Proyecta sobre las dos primeras y las clases se separan a simple vista (el diagrama
de dispersión de la proyección), **sin haber usado ni una sola etiqueta para
encontrar los ejes**. Los pantalones, los bolsos y el calzado caen en regiones
distintas; las cuatro prendas de la parte superior del cuerpo se amontonan unas
sobre otras, el mismo hecho que hacía tan difícil el par Pullover y Coat para naive Bayes.

### Reconstrucción: pierdes exactamente la varianza que descartaste

Proyecta a k dimensiones y vuelve. MSE (error cuadrático medio) por píxel con
imágenes de prueba reservadas:

| k | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 | 400 | 784 |
|---|---|---|---|---|---|---|---|---|---|---|
| MSE de prueba | 0.0614 | 0.0461 | 0.0333 | 0.0244 | 0.0187 | 0.0121 | 0.0078 | 0.0042 | 0.0014 | 6.7e-31 |

y la línea discontinua de la figura del error según k es la suma de los valores
propios *descartados* dividida entre 784. Cae exactamente sobre la curva de
*entrenamiento*, porque esa identidad es lo que optimiza la PCA. Con imágenes
reservadas queda cerca, pero no es exacta: la curva de prueba está un poco por debajo
con k pequeño y un poco por encima con k grande (0.00142 en prueba frente a 0.00119
en entrenamiento con k = 400; ambos en `python/pca_results.json`). Con k = 50 (el
6.4% de las dimensiones) las imágenes de la rejilla de reconstrucción ya son
inconfundibles; con k = 100 empieza a volver la textura fina.

## Parte 5: k-means, Lloyd frente a una media móvil

k-means coloca k centros y busca los que hacen lo más pequeña posible la distancia
cuadrática media de cada punto a su centro más cercano:

```
error(C) = (1/n) Σᵢ ‖xᵢ − c_a(i)‖²,      a(i) = the centre nearest xᵢ
```

### La regla de Lloyd, y dónde se atasca

La regla de Lloyd (un memorando de Bell Labs de 1957, publicado en 1982) repite dos
pasos:

1. **asignar**: envía cada punto a su centro más cercano;
2. **mover**: coloca cada centro en la media de sus puntos.

El primer paso es la consulta de vecino más cercano de la Parte 3, con los k centros
como conjunto guardado y sus números como etiquetas. `origins/kmeans.py` lo calcula
con la misma multiplicación de matrices `‖a‖² − 2a·b + ‖b‖²`, y una prueba verifica
que coincide con `KNN(k=1)`. El segundo paso aprovecha que la media es el punto con
la menor distancia cuadrática a un conjunto. Ninguno de los dos pasos puede subir el
error, así que el error baja hasta que nada se mueve.

Dónde se detiene depende del arranque. Toma las
dos gaussianas de la Parte 3, separa sus medias una distancia de 5 (σ = 1) y pide k = 4. La mejor
respuesta pone dos centros en cada mancha. Empieza con tres en una sola mancha y
Lloyd los deja ahí: cada punto de la otra mancha está más cerca de su único centro
que de cualquiera de los tres, así que ningún punto cambia de lado. El panel (a) de
la figura de k-means muestra un arranque así.

### La regla de la media móvil

e-means (Bessa et al., 2026) trabaja con minilotes. Lleva dos números acumulados por
cada centro j, un recuento `N_j` y una suma `S_j`, y nunca guarda el centro en sí:

```
for each batch of B points:
    assign each batch point to its nearest centre      # Lloyd's first step
    n_j, s_j = count and sum of the batch points at centre j
    N_j ← (1 − α) N_j + α n_j
    S_j ← (1 − α) S_j + α s_j
    c_j = S_j / N_j
```

Así, `c_j` es una media de puntos recientes en la que los más nuevos pesan más: cada
lote posterior encoge el peso de un lote antiguo en un factor `1 − α`. Las reglas de
minilotes anteriores (MacQueen 1967; Sculley 2010) guardan la media de todos los
puntos que un centro ha recibido alguna vez, incluidas las malas asignaciones del
principio; esta las olvida al ritmo α. Con `B = n` y `α = 1`, una actualización es
una pasada de Lloyd, y las pruebas verifican que las dos coinciden hasta 12 cifras.

En `moving_average_kmeans` hay dos partes más de la receta:

- **un paso que decae con un coseno**: α baja desde α₀ en la primera actualización
  hasta α₀/10 en la última, a lo largo de medio coseno (ec. 5 del artículo).
- **una pasada exacta final**: asigna cada punto a los centros finales y mueve cada
  centro a la media de sus puntos. Eso es un paso de Lloyd, así que no puede subir el
  error; el código lo comprueba en cada ejecución. El artículo, en cambio, reutiliza
  las etiquetas de la última pasada, y así se ahorra esta.

### Qué pasó

Las dos reglas parten de los mismos centros, en las dos gaussianas de la Parte 3 con
las medias separadas de 3 a 6 y en FashionMNIST. Tras una pasada, la media móvil va
por delante en todas las separaciones y en FashionMNIST. Con separación 5 acaba
atascada en el 32.7% de los arranques, donde Lloyd acaba atascado en el 55.3%. Con
separación 6 las dos acaban atascadas con una frecuencia parecida, 58.7% y 59.0%; con
lotes de 32 en vez de 256, la proporción de la media móvil cae al 11.3%. En
FashionMNIST acaba con un error más bajo que el de Lloyd tras 25 pasadas, en torno a
medio por ciento menos, pero necesita una mediana de 6 pasadas para alcanzar el error de
Lloyd tras 25 pasadas, donde el artículo reporta de 1.4 a 2.6. El artículo reporta
mejoras mucho mayores a una escala mucho mayor; ejecuciones tan pequeñas como estas
ni las confirman ni las refutan. La predicción escrita antes de las ejecuciones,
todos los números y las afirmaciones del propio artículo están en las
[notas de laboratorio](#notas-de-laboratorio).

Por qué importa la separación, según nuestra lectura: la media móvil solo sale de la
trampa gracias al ruido. Un lote con más puntos en un lado que el promedio empuja un
poco a un centro fuera de su sitio. Con separación 5, las colas de las dos manchas
se tocan, así que un centro desplazado puede empezar a recoger puntos de la otra
mancha y cruzar. Con separación 6 hay menos puntos entre las manchas, y el ruido de
un lote de 256 puntos es demasiado débil para hacer cruzar a un centro. Lloyd no
tiene ruido alguno: solo sale cuando la trampa es poco profunda.

## Práctica

Todo vive en `python/`, un proyecto de `uv` fijado a Python 3.12.

```bash
cd modules/00b-bayes-knn-pca/python
```

El ejemplo de la prueba médica y su figura de tres paneles (instantáneo):

```bash
uv run scripts/bayes_screening.py
```

Naive Bayes en 2D y en FashionMNIST (~30 s; lee la caché local de `datasets` y, si no
está, recurre a datos sintéticos):

```bash
uv run scripts/naive_bayes.py
```

k-NN, el barrido de exactitud según k y la medición de Cover-Hart (~70 s; lo que
cuesta son las ejecuciones con n = 50 000):

```bash
uv run scripts/knn_lab.py
```

PCA de extremo a extremo: iteración de potencias, comprobación con `eigh`,
sedimentación, proyección, reconstrucción (~45 s):

```bash
uv run scripts/pca_lab.py
```

k-means, Lloyd frente a la regla de la media móvil, en 2-D y en FashionMNIST (unos
75 s; 1 200 arranques 2-D y 50 de FashionMNIST, cada uno ejecutado de las dos
maneras, y luego 600 ejecuciones de la media móvil con separación 6 y lotes más
pequeños):

```bash
uv run scripts/kmeans_lab.py
```

La batería de comprobaciones: nuestro numpy frente a scikit-learn,
`numpy.linalg.eigh` y la probabilidad en forma cerrada, más las soluciones de los
cuatro ejercicios:

```bash
uv run pytest
```

El código que vale la pena leer de arriba abajo:

- `python/src/origins/bayes.py` — actualización de odds, `GaussianNaiveBayes`, `GaussianBayes`
- `python/src/origins/knn.py` — `KNN`, y las cantidades de Cover-Hart
- `python/src/origins/pca.py` — `power_iteration`, `top_eigenpairs`, `PCA`
- `python/src/origins/kmeans.py` — `assign`, `lloyd`, `moving_average_kmeans`
- `python/src/origins/data.py` — los generadores con semilla y el cargador de FashionMNIST

Cuatro archivos JSON, `python/knn_results.json`, `python/pca_results.json`,
`python/kmeans_results.json` y `python/naive_bayes_results.json`, guardan los números medidos; el explorable lleva
incrustados los datos de sedimentación del segundo.

## Ejercicios

Los esqueletos están en `exercises/` (busca `# TODO(you):`), las respuestas completas
en `solutions/`. Ejecútalos desde `python/`, por ejemplo
`uv run ../exercises/ex1_naive_bayes.py`.

1. **`ex1_naive_bayes.py`** — `fit` ya está escrito; tú escribes
   `joint_log_likelihood`. La comprobación compara tus log-verosimilitudes con las de
   la implementación del módulo, elemento a elemento, y con un número que puedes
   verificar a mano (la puntuación de la clase 0 en su propia media, `−3.026002`).
2. **`ex2_knn_weighted.py`** — implementa el recuento de votos, tanto uniforme como
   ponderado por `1/distance`. Luego explica la tabla que imprime: ponderar por la
   distancia es *peor* aquí con todo k > 1 (0.1611 frente a 0.1596 con k = 101), e
   idéntico con k = 1. ¿Por qué?
3. **`ex3_power_iteration.py`** — escribe la iteración de potencias y la deflación, y
   deja que la comprobación las compare con `numpy.linalg.eigh` en una matriz 6×6, en
   una covarianza 784×784 construida con datos aleatorios con semilla, y en
   `diag(−5, 1, 0.5)`. Si omites el paso de alineación del signo, la última
   comprobación nunca converge: llega al límite de 20 000 iteraciones y falla.
4. **`ex4_moving_average.py`** — escribe el paso con coseno y las dos líneas que
   mueven el recuento y la suma acumulados. La comprobación compara tus centros con
   los del módulo, y luego ejecuta cuatro configuraciones con 100 arranques y
   separación 5: lote de 256 con el decaimiento, lote de 256 con paso constante, lote
   de 64 y lote de 2 048, todas con α₀ = 0.8. Antes de ejecutarlo, adivina la
   proporción de arranques atascados de cada fila; la de Lloyd es del 55%. La solución
   imprime la tabla y explica por qué sale así.

## Punto de control: ahora deberías poder…

- [ ] calcular una posterior a partir de una prior y un cociente de verosimilitudes sin
      escribir el término de evidencia;
- [ ] explicar por qué una prueba con un 96% de sensibilidad da una posterior del 4.6%
      con una prevalencia del 0.4%;
- [ ] enunciar el supuesto naive, señalar la línea de código que lo es, y dar un caso
      en el que te cuesta y otro en el que te salva;
- [ ] implementar k-NN en numpy y explicar por qué el error de entrenamiento con k = 1
      es cero;
- [ ] enunciar la cota de Cover-Hart y describir un experimento que la mida;
- [ ] hacer a mano la iteración de potencias en una matriz 2×2, y decir qué controla
      `λ₂/λ₁`;
- [ ] explicar la deflación, por qué 40 deflaciones encadenadas siguen coincidiendo con
      LAPACK hasta 1e-15 en los valores propios, y por qué las direcciones coinciden en
      menos cifras;
- [ ] leer un gráfico de sedimentación y predecir con él el error de reconstrucción;
- [ ] escribir los dos pasos de Lloyd y decir por qué ninguno puede subir el error;
- [ ] escribir la actualización de la media móvil para un centro, y decir en qué la
      convierten `B = n`, `α = 1`;
- [ ] decir por qué la media móvil acaba atascada menos a menudo que Lloyd con
      separación 5 pero con la misma frecuencia con separación 6 y lotes de 256, y qué le
      hace a eso un lote más pequeño.

## Dónde reaparece esto

**Bayes** es la forma de todas las pérdidas probabilísticas que vas a encontrar:
minimizar la entropía cruzada en el [módulo 02](../02-neural-networks/README.md) es
maximizar una log-verosimilitud, y la suma `log_prior + log_likelihood` que escribiste
aquí es el mismo objeto que un modelo de lenguaje calcula sobre un vocabulario en el
[módulo 05](../05-transformers-library/README.md). El `log-sum-exp` que usa
`predict_log_proba` es, literalmente, el denominador del softmax del
[módulo 04](../04-attention-transformer/README.md).

**Los vecinos más cercanos** son recuperación. La atención del
[módulo 04](../04-attention-transformer/README.md) es un k-NN *flexible*: una consulta
puntúa cada clave por su similitud y toma una media ponderada de los valores. Es el
mismo cálculo, con softmax en lugar de la mayoría de los k primeros. El truco
`||a−b||² = ||a||² − 2a·b + ||b||²` que usaste para la matriz de distancias es la misma
multiplicación de matrices `QKᵀ`, y la clasificación zero-shot (sin ejemplos) de CLIP
en el [módulo 08](../08-vision/README.md) es 1-NN en el espacio de embeddings contra un
prototipo por clase (el embedding del texto de cada nombre de clase).

**Los vectores propios** son la idea de rango bajo que el
[módulo 06](../06-fine-tuning/README.md) convierte en dinero: LoRA congela una matriz
de pesos y aprende una actualización de rango r, apostando a que el cambio útil vive en
unas pocas direcciones; es la misma apuesta que quedarte aquí con 83 de 784
componentes. La proyección 2-D de arriba es lo que hace toda visualización de
embeddings que verás en el [módulo 08](../08-vision/README.md), y el gráfico de
sedimentación es la manera de elegir r.

**k-means** vuelve en tres sitios. Su recuento y su suma acumulados son la misma media
móvil que el momentum (inercia) y las estimaciones de momentos de Adam en el
[módulo 14](../14-how-training-finds-a-solution/README.md), cuya sección 2 también hace
decaer el paso con un coseno y cuya sección 3 enfrenta lotes pequeños y grandes; el
`ema_update` del [módulo 16](../16-self-supervised-and-jepa/README.md) mantiene su
codificador objetivo como una media móvil del codificador en línea; y la búsqueda
vectorial del [módulo 21](../21-retrieval-and-memory/README.md) recorre todos los
vectores, mientras que los almacenes grandes los dividen primero en celdas de k-means y
recorren solo unas pocas (los índices IVF de Faiss).

## Siguiente

Continúa con el **[módulo 00c — Núcleos, memoria y el puente hacia el ML moderno](../00c-kernels-hopfield/README.md)**,
que lleva la idea del margen a los núcleos y la idea de la recuperación a las redes de
Hopfield. Si quieres volver a la línea principal, el
[módulo 04](../04-attention-transformer/README.md) la retoma.

## Fuentes

- **Cover, T. M. & Hart, P. E. (1967), *Nearest Neighbor Pattern Classification***,
  IEEE Transactions on Information Theory 13(1), 21–27: el teorema que se mide en la
  parte 3: <https://ieeexplore.ieee.org/document/1053964>
- **Pearson, K. (1901), *On Lines and Planes of Closest Fit to Systems of Points
  in Space***, Philosophical Magazine 2(11), 559–572: la primera aparición de la PCA,
  planteada como un problema de ajuste por mínimos cuadrados y no de valores propios.
- **Hotelling, H. (1933), *Analysis of a Complex of Statistical Variables into
  Principal Components***, Journal of Educational Psychology 24: de donde vienen el
  nombre y la formulación con vectores propios de la covarianza.
- **von Mises, R. & Pollaczek-Geiringer, H. (1929), *Praktische Verfahren der
  Gleichungsauflösung***: el método de las potencias.
- **Halko, N., Martinsson, P.-G. & Tropp, J. A. (2011), *Finding Structure with
  Randomness: Probabilistic Algorithms for Constructing Approximate Matrix
  Decompositions***, SIAM Review 53(2), arXiv:0909.4061: la SVD aleatorizada,
  iteración de potencias sobre un bloque: <https://arxiv.org/abs/0909.4061>
- **Lloyd, S. P. (1982), *Least Squares Quantization in PCM***, IEEE
  Transactions on Information Theory 28(2), 129–137: la regla de k-means de la parte
  5, al principio un memorando de Bell Labs de 1957.
- **MacQueen, J. (1967), *Some Methods for Classification and Analysis of
  Multivariate Observations***, Proc. 5th Berkeley Symposium 1, 281–297, y
  **Sculley, D. (2010), *Web-Scale K-Means Clustering***, WWW 2010: las
  actualizaciones de media acumulada a las que sustituye la media móvil.
- **van den Oord, A., Vinyals, O. & Kavukcuoglu, K. (2017), *Neural Discrete
  Representation Learning***, arXiv:1711.00937: la actualización del libro de
  códigos (codebook) de VQ-VAE que e-means toma prestada:
  <https://arxiv.org/abs/1711.00937>
- **Bessa, S., Mazaré, P.-E., Szilvasy, G., Touvron, H., Picard, D., Douze, M.
  & Jégou, H. (2026), *e-means: outperforming k-means (in one-tenth the
  epochs)***, arXiv:2611.09501v1, 2026-11-06, un preprint (FAIR, de Meta, con
  ENPC): la regla y los números citados en la parte 5 y en las notas de laboratorio:
  <https://arxiv.org/abs/2611.09501>. Página del proyecto, con un banco de pruebas en
  el navegador con datos 2-D: <https://e-means.github.io/>,
  <https://e-means.github.io/playground.html>. Código:
  [`faiss/contrib/e_means` en GitHub](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).
- **Anil Ananthaswamy, *Why Machines Learn: The Elegant Math Behind Modern AI*
  (Dutton, 2024)**: lectura recomendada para acompañar esta ruta. Sus capítulos sobre
  el razonamiento bayesiano, sobre los vecinos más cercanos y la maldición de la
  dimensionalidad, y sobre los vectores propios y la PCA cubren el terreno de las
  partes 1–4 en forma de relato, con los personajes históricos que hay detrás de cada
  resultado.
- **FashionMNIST**: Xiao, Rasul & Vollgraf (2017),
  <https://huggingface.co/datasets/zalando-datasets/fashion_mnist>. Aquí se carga desde
  la caché local de Hugging Face que comparten los módulos 02 y 09.
- Implementaciones de referencia, usadas solo como comprobación en `python/tests/`:
  `GaussianNB`, `KNeighborsClassifier`, `PCA` y `QuadraticDiscriminantAnalysis` de
  scikit-learn.

## Notas de laboratorio

### Lo que añade el artículo

Lo que añade el artículo y este módulo deja fuera:

| en el artículo | aquí |
|---|---|
| dos leyes de potencia, ajustadas con un solo conjunto de datos (DEEP), fijan el lote B y el paso α₀ a partir de n, k y el número de pasadas | B fijado a mano en 256 (el código de los autores elegiría 128 para las ejecuciones 2-D y 1 024 para FashionMNIST); α₀ es el número que da la ley del paso para B = 256 y 10 pasadas, copiado como constante (0.80 para k = 4, 0.31 para k = 32) |
| reactivación de clústeres muertos: un centro cuyo recuento cae por debajo de una décima parte de la media se reconstruye dividiendo un clúster grande | desactivada. El propio código de los autores en Faiss la desactiva para d ≤ 2, donde vieron que perjudica, y su banco de pruebas en el navegador funciona sin ella; con d = 50, en FashionMNIST, su código la dejaría activada |
| una segunda media móvil, más lenta, para bajar el error de prueba; kernels de GPU | no se construye |

### La ejecución, y lo que esperábamos

En cada arranque, las dos reglas sacan de los datos los mismos k centros. Lloyd
ejecuta 25 pasadas; la media móvil ejecuta 10 pasadas más su pasada exacta, 11 en
total.

- **2-D**: 10 000 puntos de `two_gaussians`, con la separación entre las medias en 3,
  4, 5 y 6; k = 4; 300 arranques por separación.
- **FashionMNIST**: 10 000 imágenes de entrenamiento proyectadas sobre sus 50
  primeras componentes principales (Parte 4); k = 32; 50 arranques; 5 000 imágenes de
  prueba evaluadas con los mismos centros.

Una ejecución cuenta como **atascada** cuando su error final queda más de un 2% por
encima del mejor error final que alcanzó cualquier ejecución con esos datos. Fijamos
esa línea después de mirar la dispersión de los errores: con separaciones 5 y 6, los
errores finales caen en dos grupos, a menos del 1.3% por encima del mejor y a más del
5.2%. Una línea en el 1% o en el 5% no mueve ahí ninguna proporción más de 3 puntos.
Con separaciones 3 y 4, los errores de Lloyd se reparten sin un corte así, de modo que
su proporción depende de la línea (separación 4: 28.3% con el 1%, 10.3% con el 2%,
3.7% con el 5%); la de la media móvil sigue en 0 con las tres.

La predicción, escrita antes de la primera ejecución:

> Con datos 2-D y una separación amplia, Lloyd acaba atascado en el 40–60% de los
> arranques y la media móvil en más o menos la mitad. Tras una pasada, el error de la
> media móvil es el más bajo. En FashionMNIST alcanza el error de Lloyd tras 25
> pasadas en menos de 5 pasadas y acaba un poco más abajo.

Qué ocurrió (`scripts/kmeans_lab.py`, unos 75 s en la CPU de un portátil):

| separación | Lloyd atascado, 25 pasadas | media móvil atascada, 10 + 1 | mediana del error final, Lloyd / media móvil | mediana tras una pasada |
|---|---|---|---|---|
| 3 | 2.3% | 0.0% | 1.1615 / 1.1605 | 1.2827 / 1.1682 |
| 4 | 10.3% | 0.0% | 1.2853 / 1.2750 | 1.4009 / 1.2906 |
| 5 | **55.3%** | **32.7%** | 1.4083 / 1.3401 | 1.4668 / 1.4122 |
| 6 | 59.0% | 58.7% | 1.4419 / 1.4411 | 1.4934 / 1.4489 |

| FashionMNIST, 50 arranques | Lloyd, 25 pasadas | media móvil, 10 + 1 |
|---|---|---|
| error de entrenamiento tras una pasada (mediana) | 17.553 | **15.758** |
| error de entrenamiento final (mediana) | 15.377 | **15.295** |
| error de prueba final (mediana) | 15.362 | **15.286** |
| arranques en los que la media móvil acaba más abajo, entrenamiento y prueba | | 84%, 84% |
| pasadas para alcanzar el error de entrenamiento de Lloyd@25 del mismo arranque | 25 | mediana 6, en 42 de 50 arranques (uno solo en la pasada exacta, contada como pasada 11); 8 nunca llegan |

Tres de las cinco partes se cumplieron y dos fallaron. La proporción de Lloyd con
separaciones 5 y 6 cae dentro del intervalo que predijimos, y tras una pasada la media
móvil va por delante en todas las separaciones y en FashionMNIST. "Más o menos la
mitad" falló en los dos sentidos: la media móvil no acaba atascada en ningún arranque
con separaciones 3 y 4, se atasca en 0.59 veces la proporción de Lloyd con separación
5, y en la misma proporción con separación 6. En FashionMNIST fue más lenta de lo que
dijimos, una mediana de 6 pasadas y no menos de 5, pero sí acaba más abajo, en torno a
medio por ciento tanto en entrenamiento como en prueba.

El script pone a prueba una pieza de la lectura de [Qué pasó](#qué-pasó). Con
separación 6, los mismos arranques y el mismo α₀, la media móvil acaba atascada en el
57.3% de los arranques con lotes de 64 y en el 11.3% con lotes de 32. Así que la
separación 6 no está fuera de alcance; necesita más ruido del que dan los lotes de 256.
El ejercicio 4 varía el lote y el paso con separación 5. El código de los autores apunta
en la misma dirección: para d ≤ 16 usa por defecto un lote unas ocho veces más pequeño,
que según vieron ayuda sobre todo en dimensión baja.

### Lo que reporta el artículo, a su escala

Todas las medidas de abajo son del propio artículo (arXiv 2611.09501v1, sección 4 y
apéndice D), sobre el error de prueba con datos reservados salvo que se indique otra
cosa.

| afirmación | datos | número |
|---|---|---|
| épocas para alcanzar el error de prueba de Lloyd tras 25 iteraciones (ejecutado con Flash-KMeans) | DEEP, DINO10B, SPACEV, SimSearchNet++; de 1 millón a mil millones de puntos, k = 16 384 a 1 048 576 (tabla 4) | 1.4 a 2.6 |
| aceleración en tiempo transcurrido de GPU en ese punto, frente a Flash-KMeans | las mismas 16 ejecuciones; una H100 hasta 100 millones, ocho con mil millones | 9.5× a 45.5× |
| aceleración en tiempo transcurrido de CPU hasta Lloyd@25, frente a Faiss | once conjuntos de datos de VIBE, 64 núcleos (tabla 11) | 9.0× a 15.0× |
| error de prueba final, 3 épocas frente a 25 iteraciones de Lloyd, ambos desde arranques aleatorios | 8 configuraciones (tabla 5) | más bajo en las 8 |
| lo mismo, 5 épocas frente a Lloyd inicializado con k-means++ | las mismas 8 | más bajo en las 8, entre un 0.06% y un 0.33% |

Límites:

- Es un preprint (v1, 2026-11-06) de un solo laboratorio, FAIR, de Meta, con ENPC, que
  otros aún no han comprobado.
- Las dos leyes se ajustaron con un solo conjunto de datos, DEEP. El artículo dice que
  están afinadas para datos de alta dimensión y que no son óptimas en conjuntos
  diminutos y de dimensión muy baja.
- Nuestras ejecuciones son en 2-D y 50-D con 10 000 puntos; las del artículo son
  embeddings, de millones a mil millones de puntos. Lo que medimos ni confirma ni
  refuta sus números. Coincide con ellos en la dirección: por delante tras una pasada,
  más bajo al final y menos arranques atascados con separaciones de 3 a 5. Es mucho más
  débil: una mediana de 6 pasadas hasta el error de Lloyd tras 25 pasadas, donde el
  artículo reporta de 1.4 a 2.6, y ninguna mejora con separación 6 y nuestro lote.

El código de los autores está en Faiss, en `faiss/contrib/e_means` (`NumpyEmeans` en
CPU, `Emeans` para tensores de PyTorch); este módulo no lo usa.
