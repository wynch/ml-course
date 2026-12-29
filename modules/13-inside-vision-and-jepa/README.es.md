<!-- i18n: source=README.md sha256=2f5792f447b5 -->
# Módulo 13: Dentro de los modelos de visión y JEPA

Los módulos 11 y 12 abrieron modelos de lenguaje. Este abre modelos de visión, y un
pequeño modelo del mundo. Trata cuatro preguntas, cada una con una figura y los
números al lado:

1. **La neurona V**: ¿responde el canal 4e:55 de InceptionV1 a las formas en V, como se dice?
2. **Visualización de características** (feature visualisation): ¿qué imagen quiere un canal, si le pintamos una?
3. **Dentro de CLIP**: ¿en qué bloque puede una recta leer la clase, y a qué responden las neuronas sueltas?
4. **Qué contiene un latente de JEPA**: la posición, los vecinos y la longitud del camino hasta la meta.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió.

A la pregunta de la ruta, este módulo le añade una lección: una lectura puede no
superar su prueba sin ser errónea. Las secciones 1 y 4 hacen dos mediciones planeadas, con los
resultados esperados por escrito antes de ejecutarlas. En las dos, la expectativa
resultó fallida. Este módulo las muestra tal como salieron; sus scripts reproducen los números hasta el último
dígito, y una prueba lo comprueba.

Este es el tercer módulo de la ruta 4, **Mirar por dentro**, después del
[módulo 11](../11-inside-a-language-model/README.md) (hooks, sondas, patching, polos
de las neuronas, cableado) y del [módulo 12](../12-features-and-dictionaries/README.md)
(superposición, autoencoders dispersos, direccionamiento, neuronas frente a
direcciones aleatorias). Después, el
[módulo 32](../32-is-the-explanation-real/README.md) cierra la ruta poniendo a prueba
este tipo de hallazgos frente a controles; luego el
[módulo 14](../14-how-training-finds-a-solution/README.md) abre la ruta 5 y pregunta
cómo es que el entrenamiento encuentra una solución.

**🕹 Interactivo:** [Dentro de los modelos de visión y JEPA](../../explorables/13-inside-vision-and-jepa.html):
recorre los canales 45 a 65 de la capa 4e con seis conjuntos de imágenes, mira los
renders, elige una neurona de CLIP y ve sus mejores imágenes, compara las sondas del
JEPA.

**✅ Cuestionario:** [10 preguntas](../../quizzes/13.html): ponte a prueba cuando hayas ejecutado los cuatro scripts.

## Objetivos

Al terminar podrás:

- leer un canal de una red convolucional con un hook, sobre imágenes que dibujas tú;
- decir por qué una afirmación sobre una unidad necesita un conjunto de comparación y un puesto entre sus vecinas;
- generar una visualización de características, y decir qué muestra y qué no;
- sondear un vision transformer capa por capa frente a un control con pesos aleatorios;
- leer una neurona por sus mejores imágenes, y decir por qué tres neuronas no prueban nada;
- sondear un codificador JEPA para saber qué conserva, y leer un R² negativo.

## Preparación

Necesitas InceptionV1 (Lucent lo descarga), CLIP ViT-B/32 del módulo 08, imagenette,
gatos y coches, y el codificador JEPA guardado en el repositorio. La misma protección
del portátil que en el módulo 11 limita la memoria de la GPU; ningún script tarda más
de un minuto y medio. Puedes leer la lección sin ejecutar nada. Qué descargar, los
tiempos y la memoria están en [Ejecútalo](#ejecútalo); la protección, las
comprobaciones de MPS frente a CPU y los apuntes sobre las herramientas están en las
[notas de laboratorio](#notas-de-laboratorio).

## 1 · La neurona V

InceptionV1 (GoogLeNet) es la red que más estudiaron los primeros trabajos de
interpretabilidad, porque sus canales a menudo parecen legibles. El canal 55 de la
capa `mixed4e` se leyó durante mucho tiempo como una mezcla de gatos y coches. El
ensayo de Goodfire
[Neural networks are already clean](https://already-clean.goodfire.com/)
(Cammarata, 2026) lo lee como una sola neurona de la forma en V: en las fotos, las
cosas puntiagudas (hocicos, orejas en punta, frentes de coches, llamas, un tren bala)
la activan, y las redondas (una pelota de golf, un reloj) la vuelven negativa. Aquí
probamos una versión estrecha de esa afirmación: V dibujadas frente a fotos de gatos y
coches.

`src/v_neuron.py` dibuja 200 V y 200 O (abertura, grosor del trazo, colores y posición
aleatorios) y toma 200 gatos, 200 coches de CIFAR-10 (32 píxeles, ampliados 7×), 200
camiones de basura y otras 200 fotos de imagenette. Para cada imagen registra, con un
hook en la pasada hacia delante, el valor más alto de los canales 45 a 65 en cualquier
punto del mapa de 14 × 14, leído **antes de la ReLU** para que pueda ser negativo:

```python
h = model.mixed4e_1x1_pre_relu_conv.register_forward_hook(
    lambda mod, inp, out: seen.__setitem__("a", out))
model(x * 255 - 117)                          # Lucent's InceptionV1 input range
a = seen["a"][:, 45:66].amax(dim=(2, 3))      # (N, 21): spatial max per channel
```

Lo esperado antes de la ejecución: una mediana en las V al menos igual a la de los
gatos y a la de los coches, las O en lo más bajo y negativas, 4e:55 primero de 21.

![4e:55 en seis conjuntos de imágenes, pesos entrenados y aleatorios, y la brecha de los canales 45 a 65](figures/v_neuron.png)

| Conjunto (200 imágenes cada uno) | Mediana de 4e:55 | Mitad central |
|---|---|---|
| V dibujadas | 68.0 | 32.2 a 108.7 |
| O dibujadas | 34.8 | 17.5 a 52.2 |
| gatos | **798.2** | 519.5 a 1028.1 |
| coches de CIFAR | 194.6 | 148.3 a 255.8 |
| camiones de basura | 247.2 | 194.5 a 320.4 |
| otras de imagenette | 153.1 | 108.5 a 205.3 |

Las V solo superan a las O. Los gatos activan el canal más de diez veces más fuerte que
las V.

**Una unidad necesita vecinas.** Un canal puede poner las V por encima de los gatos por
razones que no tienen nada que ver con las V, así que la prueba pregunta si 4e:55 lo
hace *más que sus vecinos*. Para cada uno de los canales 45 a 65, la **brecha** es la
mediana en las V menos la mayor de las medianas de gatos y coches, dividida por la
desviación estándar combinada de los tres conjuntos (la raíz cuadrada de la media de
sus tres varianzas). Si 4e:55 fuera el canal de las V, quedaría primero de 21; un canal
elegido al azar queda primero una vez de cada 21.

| | Brecha de 4e:55 | Puesto de 21 |
|---|---|---|
| entrenado, gatos y coches | **−3.48** | **21** |
| entrenado, gatos y camiones de basura | −3.44 | 20 |
| pesos aleatorios, gatos y coches | −1.06 | 16 |

4e:55 tiene la brecha más negativa de las 21. Las 21 brechas están todas por debajo de
cero (la mayor, la de 4e:52, es −0.21): a esta profundidad, las fotos activan todos
estos canales más que los dibujos planos. La prueba del puesto es justa, pero aquí
compara 21 canales que apenas responden a los dibujos.

**El control con pesos aleatorios.** La misma red con pesos aleatorios apenas se mueve
en 4e:55 (medianas de 0.032 a 0.036 en los seis conjuntos) y aun así su brecha es
−1.06, no cercana a 0: las fotos quedan un poco por encima de los dibujos. Las fotos y
los dibujos planos difieren en simples estadísticas de la imagen, y una red que no
aprendió nada lo capta. El criterio previsto para este control era una brecha dentro de
±0.5, así que el control también falló.

`figures/v_examples.png` muestra las cinco imágenes más altas y las cinco más bajas de
cada conjunto para 4e:55.

**Esto es una medición con la expectativa fallida.** Las V salieron por debajo de gatos y coches, las
O en lo más bajo pero positivas, 4e:55 último.

**Qué muestra el fallo y qué no.** La unidad es la correcta: Lucent carga los mismos
pesos de TensorFlow que usaba Lucid y une las ramas de `mixed4e` en el mismo orden, así
que su canal 55 es el 4e:55 del ensayo. Puede que el estímulo no corresponda a la
afirmación. La V del ensayo es una forma puntiaguda en una foto, y el ensayo cuenta a
los gatos y los coches entre las cosas puntiagudas que activan la unidad, así que una
mediana alta en los gatos es también lo que espera. No menciona ninguna línea dibujada,
y nada en él dice que las V deban superar a los gatos. Los dibujos planos de líneas
apenas activan canal alguno a esta profundidad. Así que esta ejecución no supera
*esta prueba* de la lectura en V; no refuta la lectura. Una prueba más justa compararía
formas puntiagudas y redondas dentro de fotos.

## 2 · Visualización de características

Una sonda pregunta qué hace una unidad con imágenes reales. La visualización de
características lo pregunta al revés: ¿qué imagen la activaría más? `src/feature_vis.py`
parte de ruido y da 512 pasos de gradiente sobre los píxeles para subir el valor medio
de un canal, con los ajustes por defecto de Lucent: la imagen vive en una base de
Fourier con colores decorrelacionados, y cada paso aplica pequeños desplazamientos,
escalados y rotaciones aleatorios, para que el resultado no pueda apoyarse en un único
patrón de píxeles.

```python
from lucent.optvis import param, render
img = render.render_vis(model, "mixed4e:55",
                        param_f=lambda: param.image(128, fft=True, decorrelate=True),
                        thresholds=(512,), show_image=False)
```

![Renders de Lucent para 4e:54, 4e:55 y 4e:56](figures/feature_vis.png)

| Canal | El render alcanza | La mejor de las 1 200 imágenes reales | Cociente |
|---|---|---|---|
| 4e:54 | 2885.9 | 980.4 | 2.94 |
| 4e:55 | 3634.8 | 1788.1 | 2.03 |
| 4e:56 | 3229.5 | 1174.0 | 2.75 |

Leído a ojo: el render de 4e:55 muestra caras de gato (ojos, pelaje, narices rosadas),
el de 4e:56 caras de perro, el de 4e:54 grupos redondeados. Eso concuerda con la
sección 1, donde los gatos dominaban 4e:55 con mucha ventaja, pero es el retrato de una
imagen que encontró el optimizador, no una medición de lo que hace el canal. El ensayo
que lee 4e:55 como una V también espera un render así: sostiene que el optimizador
encuentra la ruta de los gatos hacia la unidad y se trae los bigotes de paso. Los
renders alcanzan entre dos y tres veces la mejor imagen real: muestran qué hace subir
un canal en el límite, al que las imágenes reales nunca llegan.

## 3 · Dentro de CLIP

CLIP ViT-B/32 corta una imagen en 7 × 7 parches de 32 píxeles, añade un token CLS y
ejecuta 12 bloques de transformer. `src/clip_inside.py` toma 1 000 imágenes de
entrenamiento de imagenette (100 por clase) y 500 reservadas (50 por clase), y lee la
torre de imagen de dos maneras.

**Una sonda de clase por bloque.** Como en el módulo 11, una regresión logística por
capa lee la clase (10 clases) en el vector CLS, aquí después de cada bloque. El control
es la misma arquitectura con pesos aleatorios.

![Exactitud de la sonda por bloque, modelo entrenado frente a pesos aleatorios](figures/clip_probe.png)

| | Exactitud en las imágenes reservadas |
|---|---|
| azar (10 clases) | 10.0% |
| embeddings, entrenado o aleatorio | 10.0% |
| entrenado, tras el bloque 1 | 32.4% |
| entrenado, tras el bloque 4 | 78.2% |
| entrenado, tras el bloque 8 | 89.2% |
| **entrenado, tras el bloque 12** | **98.0%** |
| pesos aleatorios, mejor bloque (11) | 33.6% |

Antes del bloque 1, el token CLS es el mismo vector aprendido para todas las imágenes,
así que ahí ninguna sonda puede superar al azar. La curva del modelo entrenado sube en
cada bloque. La red aleatoria se queda entre 24.6% y 33.6% después del bloque 1: una
atención con pesos aleatorios también mezcla contenido de los parches en CLS, lo
bastante para que una recta lea un poco.

**Tres neuronas elegidas al azar.** En el MLP de cada bloque, el valor de una neurona es
uno de los 3 072 valores de la capa oculta, después de su activación (quick GELU, x·sigmoid(1.702x), un sustituto barato de GELU). Sacamos una neurona en los
bloques 3, 7 y 11 con `numpy.random.default_rng(0)`, puntuamos cada una de las 1 500
imágenes con el valor más alto de la neurona en los 49 parches y mostramos las ocho
primeras.

![Las ocho imágenes que más activan cada una de las tres neuronas de CLIP](figures/clip_neurons.png)

| Neurona | Valor máximo (mediana de las 1 500) | Clases entre las 8 primeras | Leído a ojo |
|---|---|---|---|
| L3/N2613 | 1.708 (0.456) | reproductor de casetes 3, surtidor de gasolina 2, trompa, springer, camión de basura | mezcla; ningún tema único |
| L7/N1956 | 3.542 (0.209) | reproductor de casetes 3, surtidor de gasolina 2, paracaídas 2, iglesia | sobre todo máquinas con forma de caja (surtidores, equipos de música), más dos paracaídas y una iglesia |
| L11/N1570 | 1.238 (−0.036) | motosierra 4, surtidor de gasolina 2, camión de basura, tenca | motosierras, y personas que sostienen una herramienta o un pez |

**Es una demostración, no una medición.** Ocho imágenes por neurona y el ojo de un
lector no prueban nada sobre las otras 36 861 neuronas. Imagenette solo tiene diez
clases, así que las mejores imágenes de una neurona salen de esas diez, responda a lo
que responda.

## 4 · Qué contiene un latente de JEPA

Un JEPA (joint-embedding predictive architecture) aprende prediciendo el *latente* de la
siguiente observación, nunca sus píxeles. Aquí el codificador viene de **gridjepa, un
experimento anterior del autor** ([procedencia](artifacts/README.md)): una CNN de 0.36
millones de parámetros que convierte una ventana de 15 × 15 de un mundo de casillas (muros, bloques,
llaves, puertas, peligros, una meta; el agente en el centro) en 128 números. Se entrenó
solo para predecir el siguiente latente a partir del actual y de la acción, con un
codificador objetivo EMA (una segunda copia del codificador cuyos pesos siguen a los de
la primera con retraso, como una media móvil lenta) y stop-gradient (ningún gradiente
entra en esa copia); ninguna etiqueta entró en el entrenamiento. El
[módulo 16](../16-self-supervised-and-jepa/README.md) construye JEPA desde cero. Los
JEPA más nuevos prescinden de los dos trucos: LeJEPA ([Balestriero y LeCun,
2025](https://arxiv.org/abs/2511.08544)) evita el colapso de los latentes con un solo
término de pérdida adicional, SIGReg, que los empuja hacia una nube gaussiana redonda;
el módulo 16 lo prueba.

`src/jepa_probe.py` congela el codificador, codifica 10 000 fotogramas de 97 episodios
(una arena cada uno, arenas con las que el modelo nunca se entrenó), los divide por
episodios enteros (6 905 fotogramas de entrenamiento, 3 095 reservados) y consulta tres
sondas lineales:

- **posición**: la (x, y) del agente en la arena, regresión ridge (mínimos cuadrados con
  una pequeña penalización sobre el tamaño de los pesos), puntuada con R² (1 menos el
  error cuadrático de la sonda dividido por el de adivinar siempre la media: 1 es
  perfecto, 0 no mejora la media, por debajo de 0 es peor);
- **vecinos**: qué hay en cada una de las 8 casillas alrededor del agente, regresión logística de 10 clases, exactitud media;
- **longitud del camino**: el mínimo de movimientos del agente a la meta (búsqueda en
  anchura en la arena; muros, bloques, puertas y peligros impiden el paso), con
  tope en 30, las metas inalcanzables cuentan como 30, regresión ridge, R².

Controles: tres codificadores de la misma forma con pesos aleatorios (semillas 0, 1, 2),
una sonda con etiquetas barajadas y una sonda sobre la ventana en bruto (2 250 entradas
one-hot).

Lo esperado antes de la ejecución: un R² de 0.5 a 0.75 para el entrenado, al menos 0.10
por encima del mejor codificador aleatorio.

![Puntuaciones de las sondas por codificador, y longitudes de camino adivinadas frente a la verdad](figures/jepa_probe.png)

| Codificador | R² de la posición | Vecinos, exactitud | R² de la longitud del camino |
|---|---|---|---|
| **entrenado** | **0.983** | **97.4%** | **−0.347** |
| aleatorio, semilla 0 | 0.960 | 89.8% | −0.214 |
| aleatorio, semilla 1 | 0.944 | 88.2% | −0.210 |
| aleatorio, semilla 2 | 0.950 | 86.6% | −0.218 |
| ventana en bruto | 0.894 | 91.4% | −0.629 |

Longitud del camino con etiquetas barajadas: R² −0.034. El informe del propio gridjepa
daba 0.989 y 97.9% para la posición y los vecinos con este codificador, con una división
por fotogramas y sus propios fotogramas.

**Posición y vecinos.** El latente entrenado contiene bien las dos cosas. Los
codificadores aleatorios se acercan (posición de 0.944 a 0.960, vecinos de 86.6% a
89.8%). Una suposición que esta ejecución no pone a prueba: una CNN aleatoria sobre una
ventana one-hot conserva buena parte de dónde están los muros, y los muros delatan la
posición.

**Longitud del camino.** Todos los R² están por debajo de cero: en las arenas
reservadas, todas las sondas lo hacen peor que adivinar la media de los datos
reservados. El codificador entrenado lo hace peor que los aleatorios. La ventana en
bruto, que muestra la meta siempre que está a la vista, es la peor de todas. Así que
esta sonda, con estos fotogramas, no puede leer la longitud del camino en nada, ni
siquiera en la entrada. El 5.65% de las etiquetas está en el tope, todas ellas de
fotogramas cuya meta no se puede alcanzar; en el diagrama de dispersión forman la
columna en 30.

Medido: −0.347, es decir, 0.138 *por debajo* del mejor codificador aleatorio (antes de redondear).

**Qué salió mal, leído a posteriori.** 10 000 fotogramas parecen muchos, pero vienen de
97 arenas, y el 85% de la varianza de la etiqueta está entre arenas. Una razón probable:
la sonda se ajusta a las 67 arenas de entrenamiento y eso no se traslada a las 30 nuevas. Una
segunda lectura, hecha después de la primera y no planeada, sacó en cambio 10 000 fotogramas
de 875 arenas. Todos los R² pasaron a ser positivos: entrenado 0.092, aleatorios de 0.022 a
0.031, ventana en bruto 0.353; solo con fotogramas de meta alcanzable, entrenado 0.234
frente a valores de 0.066 a 0.083 en los aleatorios. Esa ejecución no se reproduce aquí; las
[notas de laboratorio](#notas-de-laboratorio) dicen por qué. Incluso con muchas arenas,
la longitud del camino queda muy por debajo de la posición: en esa lectura, el latente
conserva *dónde* mucho mejor que *a qué distancia*.

## Ejecútalo

```bash
cd modules/13-inside-vision-and-jepa/python
```

```bash
uv sync
```

```bash
uv run python src/fetch_imagenette.py
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| InceptionV1 (la copia de Lucent de los pesos de TensorFlow, `inception5h.pth`) | 27 MB | `~/.cache/torch/hub/checkpoints/`, lo descarga Lucent en el primer uso |
| CLIP ViT-B/32 (`openai/clip-vit-base-patch32`) | ~600 MB | caché de Hugging Face; el módulo 08 ya lo descargó |
| imagenette2-160 (fast.ai) | 99 MB de descarga, 129 MB descomprimido | `~/.cache/huggingface/mlcourse/imagenette/`, con `src/fetch_imagenette.py` (comprueba el SHA-256) |
| Gatos (`Bingsu/Cat_and_Dog`) y coches (`uoft-cs/cifar10`) | 435 MB y 274 MB en caché | caché de Hugging Face; los módulos 05a y 08 ya los descargaron |
| El codificador de gridjepa y 10 000 fotogramas | 1.4 MB y 0.2 MB | guardados en el repositorio: [`artifacts/`](artifacts/README.md) |

La copia de imagenette en Hugging Face (`frgfm/imagenette`) es un script de carga que
descarga el mismo archivo de fast.ai, así que el módulo baja el archivo directamente. Su
versión de 160 px mantiene el lado corto de cada imagen en 160 píxeles; los scripts
amplían a 224.

Tiempo y pico de memoria de cada script:

| Script | Minutos | Pico de RSS | Pico del driver MPS |
|---|---|---|---|
| `src/v_neuron.py` | 0.16 | 2.04 GB | 3.22 GB |
| `src/feature_vis.py` | 1.24 | 0.56 GB | 0 (corre en la CPU) |
| `src/clip_inside.py` | 0.38 | 2.21 GB | 1.36 GB |
| `src/jepa_probe.py` | 0.49 | 0.85 GB | 0 (corre en la CPU) |

Medido en un Apple M5 con 16 GB, torch 2.14.1.

Cada script imprime sus números, escribe `results/<name>.json` y, con `--figures`,
vuelve a dibujar sus figuras. Ejecuta `v_neuron.py` antes que `feature_vis.py`, que
compara cada render con la mejor imagen real de la sección 1.

```bash
uv run python src/v_neuron.py --figures
```

```bash
uv run python src/feature_vis.py --figures
```

```bash
uv run python src/clip_inside.py --figures
```

```bash
uv run python src/jepa_probe.py --figures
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

- **(a) `exercise_a_channel_hook.py`**: escribe el hook que lee el máximo espacial de
  4e:55 y ejecútalo con ocho V nuevas y ocho O nuevas. CPU, segundos.
- **(b) `exercise_b_gap_rank.py`**: calcula la brecha y el puesto de la sección 1 a
  partir de las activaciones guardadas en el repositorio, y luego cambia los coches por camiones de
  basura. Sin modelo.
- **(c) `exercise_c_path_probe.py`**: escribe la búsqueda en anchura y la sonda ridge en
  forma cerrada, y obtén el R² de la longitud del camino de la sección 4 para el
  codificador entrenado y uno aleatorio. CPU, segundos.

## Pruebas

```bash
uv run pytest
```

119 pruebas, unos 10 segundos con los pesos ya en caché. Comparan nuestras soluciones con los
scripts; los resultados con el presupuesto del portátil; cada número que las secciones 1
y 4 comparten con las mediciones anteriores, con la copia fija del módulo en
`results/measured.json` (y con los archivos de la propia medición, cuando están junto al
curso); y el explorable con los resultados.

## Para ir más lejos

- [Feature Visualization](https://distill.pub/2017/feature-visualization/) (Olah, Mordvintsev y Schubert, Distill, 2017): cómo funcionan los renders, y por qué importan las transformaciones.
- [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) (Distill, 2018) y el [hilo Circuits](https://distill.pub/2020/circuits/) (Distill, 2020): InceptionV1 leído canal por canal, con detectores de curvas entre ellos.
- [Multimodal Neurons in Artificial Neural Networks](https://distill.pub/2021/multimodal-neurons/) (Goh et al., Distill, 2021): neuronas sueltas de CLIP que responden a un concepto en fotos, dibujos y texto.
- I-JEPA ([Assran et al., 2023](https://arxiv.org/abs/2301.08243)) y V-JEPA ([Bardes et al., 2024](https://arxiv.org/abs/2404.08471)): JEPA con imágenes y vídeo.
- V-JEPA 2 ([Assran et al., 2025](https://arxiv.org/abs/2506.09985)): un JEPA de vídeo entrenado con más de un millón de horas de vídeo, al que luego se le dan acciones y que se usa para planificar los movimientos de un brazo robótico hacia una imagen objetivo.
- LeJEPA ([Balestriero y LeCun, 2025](https://arxiv.org/abs/2511.08544)): un JEPA sin copia EMA y sin stop-gradient.
- Autoencoders dispersos en modelos de visión: Stevens et al., [Interpretable and Testable Vision Features via Sparse Autoencoders](https://arxiv.org/abs/2502.06755) (2025). La herramienta del módulo 12 en un ViT, en lugar de una neurona cada vez.
- [DINOv3](https://arxiv.org/abs/2508.10104) (Siméoni et al., 2025) y V-JEPA 2 son los modelos de visión base (backbones) que alguien que aprende en 2026 sondearía; CLIP ViT-B/32 sigue siendo una opción razonable para un portátil.
- Para el campo en su conjunto, la página de investigación del curso [Interpretability](../../research/interp.html).

## Punto de control: ahora deberías poder…

- poner un hook en un canal de una CNN y puntuar imágenes por su máximo espacial;
- explicar por qué una afirmación sobre una unidad necesita un puesto entre sus vecinas y un control con pesos aleatorios;
- decir qué muestra una visualización de características, y por qué no es una medición;
- leer la curva de una sonda capa por capa en un vision transformer frente a su control aleatorio;
- leer una neurona por sus mejores imágenes, con las reservas debidas;
- sondear un codificador congelado, y leer un R² negativo como "peor que la media".

## Siguiente

[Módulo 32](../32-is-the-explanation-real/README.md). Aquí, las dos mediciones
planeadas dieron una expectativa fallida, y sin una verdad conocida un fallo no podía
decir si lo erróneo era la lectura o la prueba. El módulo 32 construye un modelo cuyas unidades se conocen y evalúa
las herramientas frente a esa verdad.

## Enlaces

- [Lucent](https://github.com/greentfrapp/lucent), visualización de características para PyTorch
- [Model card de CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
- [Imagenette](https://github.com/fastai/imagenette) (fast.ai)
- Szegedy et al., [Going Deeper with Convolutions](https://arxiv.org/abs/1409.4842) (2014), InceptionV1
- Radford et al., [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (2021), CLIP
- LeCun, [A Path Towards Autonomous Machine Intelligence](https://openreview.net/forum?id=BZ5a1r-kVsf) (2022), la propuesta de los JEPA

## Notas de laboratorio

### La protección del portátil

Cada script importa `src/common.py` antes que torch. Ese
archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` (la GPU de Apple puede tomar como
mucho la mitad de la memoria de trabajo que recomienda Metal, un tope de 5.92 GB en este Mac de
16 GB) y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`. Cada script anota su pico de memoria y su
tiempo en su archivo de resultados; la tabla está en [Ejecútalo](#ejecútalo).

### MPS frente a CPU

Dos pasadas hacia delante comprobadas en MPS frente a la CPU, ambas en `results/`:

- InceptionV1, 8 V dibujadas, canales 45 a 65 de 4e: diferencia absoluta máxima 0.00098,
  en activaciones que van de −15.1 a 1788.1;
- CLIP, 16 imágenes, el vector CLS final: diferencia absoluta máxima 1.7 × 10⁻⁵, en
  valores que van de −1.82 a 1.65.

### Herramientas

InceptionV1 y la visualización de características vienen de
[Lucent](https://github.com/greentfrapp/lucent) 0.1.8, la adaptación de Lucid a PyTorch.
Se importa y corre con torch 2.14.1. Elige su dispositivo como "CUDA o CPU", así que sus
renders corren en la CPU. CLIP viene de `transformers` 5.20; en esa versión
`CLIPVisionModel` contiene el codificador directamente (`model.encoder`), no bajo
`model.vision_model` como en 4.x.

### Sección 4: cómo se fijaron las arenas, y la segunda lectura

El plan fijaba el número de fotogramas, no el de arenas; las 97 salieron de reutilizar
los ajustes de recolección del propio gridjepa, una elección hecha antes de la ejecución.

La segunda lectura, sobre 875 arenas, usó el generador de mundos de gridjepa, que este módulo no
incluye, así que sus números están copiados en `results/measured.json`, no reproducidos
aquí.
