<!-- i18n: source=README.md sha256=238c051b1e11 -->
# Módulo 15: Geometría de las representaciones

El módulo 02 construyó una red pequeña y la entrenó. Este mira las formas que hay
en juego: cómo una red ReLU corta su espacio de entrada en trozos, cuánto espacio
ocupan de verdad los datos y si dos redes entrenadas igual acaban conteniendo la
misma forma. Tiene cuatro secciones, cada una con una figura y los números al
lado:

1. **Regiones lineales**: los trozos exactos de una red ReLU en 2D, y cuántos trozos cruza una recta entre dos imágenes a medida que la red se ensancha.
2. **Dimensión intrínseca**: dos estimadores comprobados en conjuntos de dimensión conocida; luego, FashionMNIST a través del MLP del módulo 02, y ViT-base con fotos.
3. **Ver los datos como una variedad**: la PCA frente a la dimensión intrínseca, y qué hay a medio camino entre dos imágenes.
4. **CKA lineal**: dos semillas del MLP del módulo 02, entrenado y sin entrenar.

Todos los números de este README salen de un archivo JSON de
[`results/`](results/), escrito por el script que lo midió.

El módulo 14 seguía el camino que toma el entrenamiento; este mira dónde termina.
Para la pregunta de la ruta 5, *¿qué le hace el entrenamiento a una red?*, pone
lado a lado la misma red antes y después de entrenar: sus regiones, la dimensión
de lo que contiene y cuánto coinciden dos copias entrenadas. La copia sin entrenar
resulta ser la línea base que importa.

Este es el segundo módulo de la ruta 5, **Cómo funciona el aprendizaje**. Después,
el [módulo 16](../16-self-supervised-and-jepa/README.md) entrena un codificador
sin etiquetas, de tres maneras, y muestra qué lo hace colapsar.

**🕹 Interactivo:** [Geometría de las representaciones](../../explorables/15-geometry-of-representations.html):
arrastra un segmento a través de las regiones de una red en 2D, cambia la anchura,
mira el recuento; con las cifras de dimensión intrínseca y de CKA al lado.

**✅ Cuestionario:** [10 preguntas](../../quizzes/15.html): ponte a prueba cuando hayas ejecutado los cuatro scripts.

## Objetivos

Al terminar podrás:

- decir qué es una región lineal de una red ReLU, y cortar con exactitud las regiones de una red pequeña;
- contar con exactitud las regiones a lo largo de una recta, y decir cómo crece el recuento con la anchura;
- escribir dos estimadores de la dimensión intrínseca, TwoNN y MLE, y comprobarlos en conjuntos de dimensión conocida;
- decir por qué, con datos curvos, la PCA necesita muchas más componentes que la dimensión intrínseca;
- escribir la CKA lineal, y decir por qué una puntuación alta entre dos capas no muestra por sí sola que aprendieron lo mismo.

## Preparación

Necesitas FashionMNIST y el código del MLP del módulo 02; la sección 2 también
descarga ViT-base e imagenette (diez clases fáciles de ImageNet). Cada script
tarda menos de cinco minutos en un portátil de 16 GB y limita su propia memoria.
Puedes leer la lección sin ejecutar nada. Qué descargar, los tiempos y los picos
de memoria están al principio de [Ejecútalo](#ejecútalo); cómo funciona el límite
y una comprobación de MPS frente a la CPU están en las
[notas de laboratorio](#notas-de-laboratorio).

## 1 · Regiones lineales

Una neurona ReLU está apagada (salida 0) o encendida (salida = su entrada). Fija
qué neuronas están encendidas y la red entera es una sola aplicación lineal. Una
**región lineal** es el conjunto de entradas que comparten un mismo patrón de
encendido y apagado. Dentro de ella la red es lineal; en sus bordes, una neurona
cambia de estado.

**Regiones exactas en 2D.** En una red 2 → w → w → salida, cada neurona de la
primera capa cambia a lo largo de una recta, así que la capa 1 corta el plano en
trozos convexos. Dentro de cada trozo la capa 1 es una aplicación lineal fija, así
que cada neurona de la segunda capa cambia allí a lo largo de una recta más.
`src/regions.py` corta así el cuadrado [−2.5, 2.5]², polígono a polígono, sin
muestreo. La red es 2 → 12 → 12 → 2 con la inicialización por defecto de PyTorch,
entrenada con 400 puntos de dos lunas (2 000 pasos de Adam a 0.01).

![Regiones exactas de una red 2-12-12-2 antes y después de entrenar con dos lunas, y regiones a lo largo de una recta según la anchura en FashionMNIST](figures/regions.png)

| | Regiones en el cuadrado |
|---|---|
| en la inicialización | 158 |
| después de entrenar (100% de exactitud de entrenamiento) | 236 |

El entrenamiento añadió regiones y, a simple vista, movió fronteras hacia los
datos: se juntan astillas finas donde se encuentran las dos lunas. Una red y una
semilla; el explorable te deja dibujar otras. Humayun, Balestriero y Baraniuk
([2024](https://arxiv.org/abs/2402.15555)) siguen esto durante un entrenamiento
largo: tras un cambio de fase, las regiones dejan los puntos de entrenamiento y se
juntan en la frontera de decisión, y a eso le sigue una generalización tardía
(grokking). Este módulo cuenta solo dos instantáneas, así que no puede mostrar ese
cambio.

**Regiones a lo largo de una recta, según la anchura.** En 784 dimensiones no
podemos dibujar las regiones, pero sí contar las que cruza una recta. A lo largo de
x(t) = (1 − t)a + tb, cada preactivación de la primera capa es lineal en t, así que
cambia de signo como mucho una vez, en un punto que podemos calcular. Entre dos de
esos puntos, las preactivaciones de la segunda capa también son lineales en t. Por
eso el recuento es exacto. `src/regions.py` entrena redes 784 → w → w → 10 con
FashionMNIST (inicialización del módulo 02, SGD a 0.1 con momentum 0.9, 5 épocas
con las 60 000 imágenes) y cuenta las regiones a lo largo de 30 rectas, cada una
entre dos imágenes de prueba:

| Anchura | Neuronas ocultas | Exactitud de prueba | Regiones por recta, entrenada | En la inicialización | Cortadas solo por la capa 1, entrenada |
|---|---|---|---|---|---|
| 32 | 64 | 83.7% | 21.3 | 18.6 | 7.8 |
| 64 | 128 | 84.7% | 32.6 | 37.3 | 10.5 |
| 128 | 256 | 86.0% | 68.3 | 70.6 | 16.9 |
| 256 | 512 | 86.7% | 127.7 | 151.0 | 40.9 |

Duplicar la anchura multiplica el recuento por 1.53, 2.09 y 1.87 en las redes
entrenadas (2.01, 1.89, 2.14 en la inicialización): más o menos al ritmo del número
de neuronas. Es lo que Hanin y Rolnick
([2019](https://arxiv.org/abs/1901.09021)) predicen, en la inicialización y al
principio del entrenamiento, para la densidad de regiones a lo largo de una recta;
su artículo complementario ([2019](https://arxiv.org/abs/1906.00904)) dice lo mismo
de las regiones en el espacio de entrada completo. Un recuento que creciera con el
*producto* de las anchuras de las capas, como lo hace el máximo que una red podría
contener, se multiplicaría aquí por aproximadamente 4 en cada duplicación. El
entrenamiento cambia el recuento en torno a un 15% o menos con estas anchuras
(cociente entre entrenada e inicialización: 1.15, 0.87, 0.97, 0.85). Lo que sí cambia es quién
hace los cortes: desde la anchura 64, una recta cruza cerca de la mitad
de fronteras de la primera capa en una red entrenada que en una sin entrenar (40.9 frente a 76.8
trozos con anchura 256), y la segunda capa añade más cortes propios.

**Es una demostración, no una medición.** Una semilla y 30 rectas, y el recuento
varía mucho de una recta a otra: de 6 a 40 con anchura 32, de 40 a 233 con anchura
256. Una medición necesita varias semillas, muchas rectas y una expectativa escrita
antes de la ejecución.

## 2 · Dimensión intrínseca

Las imágenes de FashionMNIST tienen 784 píxeles, pero no llenan 784 dimensiones:
ningún ruido aleatorio de píxeles se parece a un zapato. La **dimensión intrínseca**
(ID) es el número de coordenadas que necesitarían los datos si pudieras seguir sus
curvas. Dos estimadores la leen solo a partir de las distancias a los vecinos más
cercanos:

- **TwoNN** (Facco et al., [2017](https://www.nature.com/articles/s41598-017-11873-y)):
  para cada punto, μ = (distancia al 2.º vecino) / (distancia al 1.º). En un
  conjunto de dimensión d, P(μ > m) = m⁻ᵈ. Ordena los μ, descarta el 10% más grande
  y ajusta −log(1 − F(μ)) = d log μ con una recta que pase por el origen.
- **MLE** (Levina y Bickel, [2004](https://papers.nips.cc/paper_files/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html)):
  con T₁ ≤ … ≤ T_k las distancias a los k vecinos más cercanos, 1/d es la media de
  log(T_k / T_j) para j < k. Promediamos eso sobre todos los puntos, y luego
  promediamos d sobre k = 10 a 20.

**Primero, conjuntos de dimensión conocida.** Los números de un estimador con datos
reales solo valen algo si acierta donde sabemos la respuesta. `src/idest.py` crea un
**cubo curvado**: puntos uniformes en [0, 1]ᵈ, curvados en 784 dimensiones
mediante x = sin(zW + b) con una W aleatoria. El conjunto tiene dimensión d por
construcción, pero un subespacio plano necesita muchas más: para d = 10, 87 de las
784 dimensiones contienen el 95% de su varianza, y 216 contienen el 99% (sección 3).
Con 10 000 puntos cada uno:

| Dimensión verdadera | TwoNN | MLE |
|---|---|---|
| 2 | 1.98 | 1.98 |
| 5 | 4.86 | 4.71 |
| 10 | 9.15 | 9.06 |
| 20 | 19.96 | 20.12 |

Los dos quedan a menos de 1 de la verdad en estos conjuntos. Las pruebas del módulo
hacen la misma comprobación con 4 000 puntos (d = 2, 5, 8, y un conjunto plano de
dimensión 4), así que un estimador roto hace fallar `pytest` antes de poder imprimir
un número equivocado.

![Dimensión intrínseca: conjuntos conocidos, FashionMNIST a través del MLP del módulo 02, CLS de ViT-base por bloque](figures/intrinsic_dim.png)

**FashionMNIST a través del MLP del módulo 02.** Las 10 000 imágenes de prueba, y
luego las mismas imágenes leídas en la capa oculta del MLP (256 salidas ReLU) y en
sus logits (10). El MLP es el 784 → 256 → 10 del módulo 02, entrenado con la receta
del módulo 02 (86.5% de exactitud de prueba). "En la inicialización" es la misma red
antes de entrenar.

| Capa | TwoNN | MLE | TwoNN en la inicialización | MLE en la inicialización |
|---|---|---|---|---|
| píxeles (784) | 15.69 | 13.14 | | |
| capa oculta (256) | 10.21 | 8.47 | 15.82 | 13.34 |
| logits (10) | 6.80 | 5.95 | 9.08 | 8.27 |

Los píxeles están cerca de un conjunto de 13 a 16 dimensiones. El MLP entrenado baja
ese valor en cada capa. El que está sin entrenar mantiene el valor de los píxeles en
su capa oculta: una capa ReLU aleatoria de 256 unidades conserva más o menos la
geometría de su entrada. Así que la caída a 8.5–10.2 llega con el entrenamiento, en
esta única ejecución. Los dos estimadores discrepan entre 0.8 y 2.5 en cada capa, con
TwoNN siempre por encima; lee el par como un intervalo.

**ViT-base con imagenette.** El vector CLS (768 números) de
`google/vit-base-patch16-224` después de cada uno de sus 12 bloques, con 5 000 fotos
de entrenamiento de imagenette (semilla 0 de numpy, las diez clases). Antes del
bloque 1, el token CLS es el mismo vector para todas las fotos, así que ahí no hay
nada que estimar. ViT-base se ajustó con ImageNet-1k, y las fotos de imagenette salen
de ImageNet: el modelo vio estas imágenes durante el entrenamiento.

| | TwoNN | MLE |
|---|---|---|
| píxeles, redimensionados a 64 × 64 (12 288 números) | 33.87 | 23.97 |
| CLS después del bloque 1 | 12.98 | 10.10 |
| CLS después del bloque 4 | 21.02 | 19.79 |
| CLS después del bloque 11 | 24.50 | 20.77 |
| CLS después del bloque 12, tras la normalización final | 24.67 | 19.64 |

Aquí la estimación sube en los primeros bloques y se estabiliza en torno a 20–24. En
el último bloque, el MLE baja (de 20.77 a 18.81 antes de la normalización final);
TwoNN apenas se mueve (de 24.50 a 24.23). Ansuini et al.
([2019](https://arxiv.org/abs/1905.12784)) aplicaron TwoNN a capas enteras de CNN
entrenadas y encontraron una subida en las primeras capas y luego una bajada
sostenida hacia la salida. Esta ejecución no se puede poner al lado de aquello: lee
un solo token, no una capa entera; ningún bloque sube por encima de la estimación de
los píxeles; y con TwoNN, su estimador, el último bloque no muestra ninguna bajada.
En el bloque 1 el token CLS todavía ha visto poco de la imagen, lo que puede explicar
su valor bajo; esta ejecución no lo pone a prueba. La comparación más cercana son los
transformers: Valeriani et al. ([2023](https://arxiv.org/abs/2302.00294)) encuentran
que la ID sube en las primeras capas, cae con fuerza en las intermedias y luego se
queda plana o forma un segundo pico, más pequeño. Esta ejecución muestra la subida y
la parte plana, no la caída intermedia. En cuanto a la bajada del MLE en el bloque
12: antes de la normalización final, unas pocas dimensiones del flujo residual de un
transformer pueden ser mucho mayores que el resto
(Darcet et al., [2023](https://arxiv.org/abs/2309.16588); Sun et al.,
[2024](https://arxiv.org/abs/2402.17762)), y entonces las distancias a los vecinos más
cercanos siguen a esas pocas dimensiones. Esta ejecución tampoco comprueba eso. Un
modelo, un conjunto de fotos. Las fotos y FashionMNIST son distintas, así que no
compares los niveles.

## 3 · Ver los datos como una variedad

**La PCA frente a la dimensión intrínseca.** La PCA encuentra el subespacio plano que
contiene más varianza. En un conjunto curvo necesita muchas más direcciones que la
dimensión del conjunto:

| Datos | ID (TwoNN, MLE) | Componentes de PCA para el 50% | 90% | 95% | 99% |
|---|---|---|---|---|---|
| cubo curvado de dimensión 10 | 9.15, 9.06 | 8 | 52 | 87 | 216 |
| píxeles de prueba de FashionMNIST | 15.69, 13.14 | 3 | 83 | 183 | 446 |

Las primeras 10 componentes del cubo curvado contienen el 66% de su varianza (la parte
plana del seno); después, la curvatura reparte el resto entre cientos de ellas, muy poco
en cada una. FashionMNIST se comporta igual: 83 componentes para el 90% de la varianza,
frente a una ID de 13 a 16. Un ajuste plano paga por cada curva.

![Puntos medios de dos imágenes de prueba frente a la imagen de entrenamiento más cercana; curvas de varianza de la PCA](figures/manifold.png)

**Las líneas rectas pueden salirse de los datos.** Toma dos imágenes de prueba a y b y
su punto medio en píxeles (a + b)/2, y busca la más cercana de las 60 000 imágenes de
entrenamiento. Si el punto medio está sobre los datos, esa distancia debería parecerse
a la de una imagen de prueba real a su imagen de entrenamiento más cercana. 300 pares
de cada tipo:

| | Distancia mediana a la imagen de entrenamiento más cercana |
|---|---|
| una imagen de prueba real (2 000 imágenes) | 3.43 |
| punto medio de dos imágenes de la misma clase | 3.54 |
| punto medio de dos imágenes de clases distintas | 4.58 |

Dentro de una clase, el punto medio queda más o menos tan cerca de las imágenes reales
como una imagen real. Entre clases queda un tercio más lejos, y el 29% de esos puntos
medios están más lejos de cualquier imagen de entrenamiento que el 90% de las imágenes
de prueba reales (el 6% en los pares de la misma clase). La figura muestra por qué: el
punto medio entre una sandalia y un vestido es un fantasma de los dos, y su imagen real
más cercana es un vestido. Entre clases, la imagen de entrenamiento más cercana aún
comparte clase con uno de los dos extremos el 73% de las veces (el 79% dentro de una
clase). **Es una demostración, no una medición**: la distancia euclidiana en píxeles es
una vara de medir tosca, y 300 pares de cada tipo son una muestra pequeña.

## 4 · CKA lineal: ¿contienen dos redes la misma forma?

Entrena dos veces el MLP del módulo 02, con las semillas 0 y 1. La neurona 17 de una
red no tiene por qué corresponder a la neurona 17 de la otra. La **CKA lineal**
(Kornblith et al., [2019](https://arxiv.org/abs/1905.00414)) compara, en cambio, capas
enteras. Toma las activaciones X e Y de las dos capas con las mismas n entradas, centra
cada columna, y

```
CKA(X, Y) = ‖Yᵀ X‖²_F / (‖Xᵀ X‖_F · ‖Yᵀ Y‖_F)
```

Vale 1 cuando Y es una rotación de X con un cambio de escala, sea cual sea el orden de
las neuronas, y casi 0 cuando no comparten ninguna estructura lineal. `src/cka.py`
comprueba las dos cosas: una copia rotada y escalada da 1.000000, una copia permutada
1.000000, el ruido 0.01. Junto a la CKA, una pregunta más estrecha: para cada neurona de
la primera red, ¿cuánto se correlaciona con ella su mejor pareja entre las neuronas de
la segunda (mediana de |correlación|)?

![CKA y mejor pareja de neuronas individuales entre semillas, con y sin entrenar](figures/cka.png)

Con 5 000 imágenes de prueba (exactitud de prueba del 86.5% con la semilla 0 y del 86.2%
con la semilla 1):

| Par | CKA, capa oculta | CKA, logits | Mejor pareja de neuronas, capa oculta |
|---|---|---|---|
| semilla 0 entrenada vs. semilla 1 entrenada | 0.93 | 0.91 | 0.64 |
| semilla 0 sin entrenar vs. semilla 1 sin entrenar | 0.95 | 0.51 | 0.51 |
| semilla 0 entrenada vs. semilla 0 sin entrenar | 0.51 | 0.38 | 0.45 |
| semilla 0 entrenada vs. semilla 1 sin entrenar | 0.43 | 0.57 | 0.41 |

| | CKA con los píxeles |
|---|---|
| capa oculta, entrenada | 0.54 |
| capa oculta, sin entrenar | 0.97 |

Las dos redes entrenadas coinciden mucho como capas (0.93), mientras que sus neuronas
una a una se corresponden mucho peor (0.64): la misma forma, contenida en neuronas
distintas.

Pero las dos redes *sin entrenar* coinciden todavía más en la capa oculta (0.95). Una
capa ReLU aleatoria conserva la mayor parte de la geometría de la entrada (0.97 con los
píxeles), así que dos cualesquiera de ellas se parecen para la CKA, porque ambas se
parecen a los píxeles. El entrenamiento aleja la capa oculta de los píxeles (0.54) y de
su propio punto de partida (0.51). Solo en los logits, donde el par sin entrenar obtiene
0.51, el 0.91 del par entrenado queda claramente por encima de la línea base. **Una CKA
alta solo dice algo al lado de la línea base correcta.** La CKA lineal pondera las
direcciones por su varianza, así que unas pocas direcciones grandes y compartidas pueden
dominarla, y Davari et al. ([2022](https://arxiv.org/abs/2210.16156)) muestran que se
puede empujar hacia arriba o hacia abajo con cambios que dejan intacto el comportamiento
de la red. El "casi 0" para capas sin relación también pide cuidado: cuando el número de
entradas n es pequeño frente a la anchura, la CKA escrita arriba da puntuaciones altas
incluso a pares de matrices aleatorias, y una versión sin sesgo lo corrige (Murphy et
al., [2024](https://arxiv.org/abs/2405.01012)). Con n = 5 000 y 256 unidades, aquí el
sesgo es pequeño: la comprobación con ruido da 0.01.

**¿Contienen la misma forma modelos distintos?** Huh et al.
([2024](https://arxiv.org/abs/2405.07987)), con la "Platonic Representation Hypothesis"
(hipótesis de la representación platónica), sostienen que, a medida que crecen, los
modelos de visión y de lenguaje miden de forma cada vez más parecida las distancias entre
los mismos datos. Comparan los modelos con una puntuación de vecinos más cercanos mutuos,
no con la CKA, pero la lección de esta sección sigue valiendo: una puntuación de
alineación alta solo significa algo al lado de la puntuación de la línea base correcta,
aleatoria o sin entrenar.

## Ejecútalo

```bash
cd modules/15-geometry-of-representations/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| FashionMNIST (`zalando-datasets/fashion_mnist`) | 34 MB | caché de Hugging Face; el módulo 02 ya lo descargó |
| El código del MLP del módulo 02 | nada | se lee de `../02-neural-networks/python/src/` |
| ViT-base (`google/vit-base-patch16-224`) | 330 MB | caché de Hugging Face, en la primera ejecución de `intrinsic_dim.py` |
| imagenette, versión de 160 px | archivo de 99 MB | `~/.cache/huggingface/mlcourse/`, se descarga y descomprime en la primera ejecución de `intrinsic_dim.py` |

Imagenette son diez clases fáciles de ImageNet (pez, perro, iglesia, paracaídas…),
publicadas por fast.ai. Las secciones 2 y 4 entrenan el MLP del módulo 02 con el código
NumPy y la receta del propio módulo 02, así que "el MLP del módulo 02" significa aquí la
misma red y el mismo entrenamiento, no una copia.

Cada script registra su tiempo y su pico de memoria (el RSS del proceso según `getrusage`,
y `torch.mps.driver_allocated_memory()`) en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver MPS |
|---|---|---|---|
| `src/regions.py` | 0.11 | 1.19 GB | 0 (corre en la CPU) |
| `src/intrinsic_dim.py` | 1.36 | 3.68 GB | 2.39 GB |
| `src/manifold.py` | 0.16 | 1.52 GB | 0 (corre en la CPU) |
| `src/cka.py` | 0.15 | 1.31 GB | 0 (corre en la CPU) |

Medido en un Apple M5 con 16 GB, torch 2.14.1. La mayor parte del tiempo de
`intrinsic_dim.py` es ViT-base leyendo 5 000 fotos en la GPU (65 s).

Cada script imprime sus números, escribe `results/<name>.json` y, con `--figures`,
vuelve a dibujar su figura.

```bash
uv run python src/regions.py --figures
```

```bash
uv run python src/intrinsic_dim.py --figures
```

```bash
uv run python src/manifold.py --figures
```

```bash
uv run python src/cka.py --figures
```

Vuelve a dibujar todas las figuras a partir de los JSON guardados en el repositorio, sin
entrenar ninguna red:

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
Los tres corren en la CPU en segundos.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_id.py`**: escribe TwoNN y MLE a partir de las distancias a los
  vecinos, y ejecútalos con cubos curvados de dimensión 2, 5 y 10. La prueba compara los
  dos con `src/idest.py`.
- **(b) `exercise_b_regions.py`**: cuenta con exactitud las regiones que cruza un segmento
  en una red con dos capas ocultas. La prueba compara tu recuento con `src/regions.py` y
  con 100 001 muestras a lo largo del segmento.
- **(c) `exercise_c_cka.py`**: escribe la CKA lineal y luego predice cuáles de cuatro
  pares (una rotación, una aplicación lineal cualquiera, ruido, una ReLU) dan 1. La prueba
  la compara con `src/cka.py` y comprueba sus invariancias.

## Pruebas

```bash
uv run pytest
```

Diecinueve pruebas, unos 12 segundos en un Mac sin otra carga, sin GPU y sin descargar
ningún modelo. Comprueban los estimadores en conjuntos de dimensión conocida, comparan nuestras
soluciones con los scripts y contrastan los resultados guardados en el repositorio con el
presupuesto del portátil y con el explorable.

## Para ir más lejos

- Hanin y Rolnick, [Deep ReLU Networks Have Surprisingly Few Activation Patterns](https://arxiv.org/abs/1906.00904) (2019), y [Complexity of Linear Regions in Deep Networks](https://arxiv.org/abs/1901.09021) (2019): por qué el recuento crece con el número de neuronas, y no con el producto de las anchuras.
- Ansuini et al., [Intrinsic dimension of data representations in deep neural networks](https://arxiv.org/abs/1905.12784) (2019): TwoNN a través de las capas de CNN entrenadas.
- Pope et al., [The Intrinsic Dimension of Images and Its Impact on Learning](https://arxiv.org/abs/2104.08894) (2021): el MLE en ImageNet y otros conjuntos de datos, y cómo se relaciona la ID con cuántos ejemplos necesita una red.
- Kornblith et al., [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) (2019): la CKA y sus líneas base.
- Valeriani et al., [The geometry of hidden representations of large transformer models](https://arxiv.org/abs/2302.00294) (2023): la ID a través de las capas de los transformers.
- Humayun, Balestriero y Baraniuk, [Deep Networks Always Grok and Here is Why](https://arxiv.org/abs/2402.15555) (2024): cómo se mueven las regiones lineales durante el entrenamiento. El cortador exacto de la sección 1 puede contar las regiones cerca de los datos y cerca de la frontera a lo largo de un entrenamiento largo.
- Murphy, Zylberberg y Fyshe, [Correcting Biased Centered Kernel Alignment Measures](https://arxiv.org/abs/2405.01012) (2024): cuándo la CKA da puntuaciones altas a matrices aleatorias.
- Huh et al., [The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) (2024): ¿convergen los modelos entrenados con datos y sentidos distintos?

## Punto de control: ahora deberías poder…

- decir qué es una región lineal, y por qué una recta que atraviesa una red ReLU se puede cortar con exactitud en sus regiones;
- decir cómo creció aquí con la anchura el recuento a lo largo de una recta, y por qué una semilla y 30 rectas lo dejan en una demostración;
- nombrar dos estimadores de la dimensión intrínseca y la comprobación que deben pasar primero;
- explicar por qué la PCA necesita 83 componentes donde la ID es de 13 a 16;
- decir qué hay cerca del punto medio de dos imágenes de clases distintas;
- leer una puntuación de CKA frente a la línea base correcta.

## Siguiente

El [módulo 16](../16-self-supervised-and-jepa/README.md) cambia aquello de lo que aprende
la red: entrena un codificador de imágenes sin etiquetas, de tres maneras, y muestra qué lo
hace colapsar.

## Enlaces

- Hanin y Rolnick, [Complexity of Linear Regions in Deep Networks](https://arxiv.org/abs/1901.09021) (2019)
- Hanin y Rolnick, [Deep ReLU Networks Have Surprisingly Few Activation Patterns](https://arxiv.org/abs/1906.00904) (2019)
- Facco et al., [Estimating the intrinsic dimension of datasets by a minimal neighborhood information](https://www.nature.com/articles/s41598-017-11873-y) (2017), TwoNN
- Levina y Bickel, [Maximum Likelihood Estimation of Intrinsic Dimension](https://papers.nips.cc/paper_files/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html) (2004)
- Ansuini et al., [Intrinsic dimension of data representations in deep neural networks](https://arxiv.org/abs/1905.12784) (2019)
- Kornblith et al., [Similarity of Neural Network Representations Revisited](https://arxiv.org/abs/1905.00414) (2019)
- [ViT-base en el Hub](https://huggingface.co/google/vit-base-patch16-224) · [imagenette](https://github.com/fastai/imagenette) · [FashionMNIST](https://huggingface.co/datasets/zalando-datasets/fashion_mnist)

## Notas de laboratorio

### La protección del portátil

Cada script importa `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`: la GPU de
Apple puede tomar como mucho 5.92 GB en este Mac de 16 GB, y una ejecución que crezca más
allá se detiene con un error en vez de empujar al Mac a usar el swap. El tiempo y la
memoria de cada script están al principio de [Ejecútalo](#ejecútalo).

### MPS frente a CPU

ViT-base con ocho fotos de imagenette, en MPS y luego en la CPU: diferencia absoluta máxima
de 8.0 × 10⁻⁶ en el vector CLS (cuyos valores llegan a 4.24). En
`results/intrinsic_dim.json`, `vit.mps_vs_cpu`.
