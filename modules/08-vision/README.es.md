<!-- i18n: source=README.md sha256=02d4df1e439e -->
# Módulo 08 — Visión: de las convoluciones a los ViT

Llevas cinco módulos enseñando a leer a un transformer. Ahora apuntamos la misma
maquinaria a los píxeles. La sorpresa de los últimos años es que la visión *no*
necesitaba una arquitectura fundamentalmente nueva: el **Vision Transformer (ViT)**
corta una imagen en parches, llama "token" a cada parche y ejecuta el mismo bloque
que construiste en el módulo 04, sin la máscara causal. Este módulo recorre todo el
camino: empiezas con la humilde **convolución** (el sesgo inductivo que dominó la
visión durante una década), ves a una CNN diminuta *inventar sus propios detectores
de bordes*, luego pasas a los ViT, miras a qué zonas atienden, ajustas uno con un
conjunto de datos real y terminas con **CLIP** clasificando imágenes
para las que nunca fue entrenado.

La **Ruta 3 · Panorama** pregunta: *¿Funciona la misma maquinaria más allá del texto escrito de izquierda a derecha: con píxeles, con ruido, con acciones?*
Este módulo prueba con píxeles, con el bloque del módulo 04 leyendo parches de
imagen; [el módulo 09](../09-diffusion/README.md) entrena una red para volver a
convertir el ruido en datos; [el módulo 33](../33-text-by-denoising/README.md)
lleva la eliminación de ruido al texto, escrito en cualquier orden en vez de
izquierda a derecha; y [el módulo 10](../10-agents/README.md) pone un modelo de
lenguaje en un bucle donde sus salidas son acciones.

Seguimos el [Community Computer Vision Course de Hugging Face](https://huggingface.co/learn/computer-vision-course)
(unidades 1–3) y todo es práctico y visual.

**🕹 Interactivo:** [Convolución frente a parches](../../explorables/08-conv-vs-patches.html) —
desliza los núcleos reales de este módulo sobre una imagen real y mira cómo se va
pintando el mapa de características; luego mira cómo la misma imagen se convierte en
la secuencia de parches de un ViT.

**✅ Cuestionario:** [10 preguntas](../../quizzes/08.html) — ponte a prueba después de la CNN y el ViT.

## Objetivos

Al terminar podrás:

- implementar la **convolución 2D desde cero** y explicar los núcleos clásicos
  (bordes / desenfoque / nitidez) como sumas ponderadas deslizantes;
- formular el **sesgo inductivo de la convolución** (localidad + pesos compartidos)
  y *ver* a una CNN aprender detectores de bordes y manchas sin ninguna supervisión
  de los filtros;
- explicar cómo un ViT **tokeniza una imagen en parches**, y relacionar
  cada componente del ViT con el transformer de texto que ya conoces;
- leer **mapas de atención** sobre imágenes ("¿dónde mira el modelo?") con la
  atención del [CLS] en la última capa y con attention rollout (la atención
  acumulada capa tras capa);
- **ajustar un ViT preentrenado** con un conjunto de datos real usando el `Trainer`
  de Hugging Face, y leer curvas de entrenamiento, una matriz de confusión y
  predicciones por clase;
- ejecutar clasificación **zero-shot con CLIP** (sin ejemplos) a partir de prompts
  de texto, y razonar sobre el equilibrio entre *escala del preentrenamiento* y
  *fine-tuning (ajuste fino) específico de la tarea*.

## El puente teórico: dos sesgos inductivos

Una **convolución** lleva incorporadas suposiciones fuertes: las características
(features) son *locales* (un píxel se explica por sus vecinos) y *equivariantes a la traslación*:
desplazar la entrada desplaza la salida en la misma cantidad, porque el mismo núcleo
se desliza por todas partes, así que un borde es un borde aparezca donde aparezca.
Gracias a ese sesgo las CNN aprenden con una cantidad modesta de datos, pero también *limita* lo que
pueden expresar.

Un **Vision Transformer** descarta casi todo eso. Corta la imagen en parches, convierte
cada uno en un vector con una proyección lineal, suma un embedding de posición y
deja que la **autoatención** decida qué parches hablan con cuáles, de forma global,
desde la primera capa. Un prior más débil, más flexibilidad; necesita más datos (o
un preentrenamiento grande) para que compense. Es el mismo bloque que para el texto,
sin la máscara causal, con otra forma de convertir la entrada en tokens:

```mermaid
flowchart TB
    subgraph CNN["CNN — strong, local prior"]
        A["image (H×W×3)"] --> B["conv: sliding kernels<br/>locality + weight sharing"]
        B --> C["pool / more convs"]
        C --> D["class head"]
    end
    subgraph ViT["ViT — weak prior, global attention"]
        E["image (224×224×3)"] --> F["cut into 16×16 patches"]
        F --> G["flatten + linear projection<br/>= patch tokens"]
        G --> H["+ position emb, prepend [CLS]"]
        H --> I["transformer encoder<br/>(module 04's block, no causal mask)"]
        I --> J["[CLS] → class head"]
    end
```

Todo el módulo trata de que sientas en tus manos los dos lados de ese equilibrio.

## Lo que verás

**1a: la convolución como suma ponderada deslizante.** Un núcleo diseñado a mano no
es más que una pequeña cuadrícula de pesos. Deslízalo sobre la imagen, y pesos
distintos sacan a la luz estructuras distintas: bordes verticales, bordes
horizontales, todos los bordes, desenfoque, nitidez.

![núcleos diseñados a mano](figures/conv_kernels.png)

**1b: la red inventa sus propios detectores de bordes.** En la práctica nadie elige
los núcleos a mano. Entrena una CNN de dos capas con FashionMNIST, las imágenes de
ropa que el MLP del módulo 02 aprendió a clasificar, y los filtros 5×5 de su primera
capa se organizan en detectores de bordes orientados y de manchas; los mapas de
características de abajo se encienden justo en esas estructuras. Esto es extracción
de características *aprendida*, y es la razón por la que el aprendizaje profundo
desplazó a la visión diseñada a mano.

![filtros aprendidos](figures/learned_filters.png)

**2: un ViT tokeniza una imagen en parches.** El puente con los módulos
03–05, hecho literal: una imagen de 224×224 se convierte en una cuadrícula de 14×14
parches de 16×16, cada uno aplanado y proyectado linealmente en un token. 196 tokens
de parche + 1 `[CLS]`, y luego el bloque de transformer que conoces del texto,
ejecutado sin máscara causal.

![cuadrícula de parches](figures/patch_grid.png)

| aspecto | transformer de texto (módulos 04/05) | Vision Transformer |
| --- | --- | --- |
| unidad de entrada | token de subpalabra BPE | parche de 16×16 píxeles |
| longitud de la secuencia | hasta la longitud de contexto | 196 parches + 1 `[CLS]` |
| embedding | tabla de tokens aprendida | proyección lineal del parche aplanado |
| información de posición | tabla aprendida (módulo 04) o RoPE (SmolLM2, módulo 05) | embedding de posición aprendido |
| bloque del codificador | MHSA (autoatención multicabeza) + MLP + normalización, **máscara causal** | las mismas piezas, **sin máscara**: cada parche ve todos los parches |
| capas / tamaño oculto / cabezas | ~30 / 512–4096 / 8–32 | 12 / 768 / 12 (ViT-base) |
| lectura del resultado | cabeza que predice el token siguiente | `[CLS]` → cabeza de clasificación |

**3: ¿dónde mira el ViT?** Los pesos de atención, superpuestos a la foto. La
atención del `[CLS]` en la última capa tiene picos muy marcados; **attention rollout** da
un mapa más limpio. Multiplica las matrices de atención de las 12 capas, cada una
mezclada antes como 0.5·A + 0.5·I para que la identidad haga las veces de la
conexión directa (skip). Fíjate en el fallo honesto con la hoja de frijol (judía, "bean" en inglés): ViT-base
solo conoce las clases de ImageNet, así que responde "leaf beetle" (escarabajo de
las hojas), pero aun así *atiende a la hoja*.

![mapas de atención](figures/attention_maps.png)

Lee estos mapas con cuidado. A los ViT grandes les salen unos pocos tokens
*artefacto*: parches de fondo con normas muy grandes que absorben atención y llevan
información global, así que un mapa puede encenderse donde nada en la imagen importa.
*Vision Transformers Need Registers* ([arXiv 2309.16588](https://arxiv.org/abs/2309.16588))
los descubrió y añadió unos pocos tokens extra, los "registros", para que esa
información tenga otro sitio donde vivir; DINOv3 ([arXiv 2508.10104](https://arxiv.org/abs/2508.10104))
mantiene limpias sus características de parche con un término de entrenamiento
adicional. La atención muestra por dónde fluye la información, no lo que el modelo
usa.

**4: fine-tuning de un ViT con `beans`.** Tomamos un **ViT-tiny** preentrenado en
ImageNet (5.7M parámetros), reemplazamos su cabeza de 1000 clases (la capa lineal
final que convierte las características en puntuaciones de clase) por una cabeza
nueva de 3 clases, y ajustamos todos los pesos, los 5.5M, con
[`beans`](https://huggingface.co/datasets/AI-Lab-Makerere/beans), un conjunto de
datos de enfermedades de las hojas (1034 imágenes de entrenamiento). La alternativa
más barata, una *sonda lineal*, congela el backbone (el cuerpo preentrenado de la
red) y entrena solo la cabeza nueva.

![muestras de beans](figures/beans_samples.png)

Cuatro épocas, cerca de un minuto en un M5, y la pérdida se desploma mientras la
exactitud de validación sube a ~98%:

![curvas de entrenamiento](figures/training_curves.png)

En el conjunto de prueba reservado alcanza **95.3%** (122 de 128; las cifras están en
[`results/finetune.json`](results/finetune.json)). La división en entrenamiento,
validación y prueba y la matriz de confusión son las herramientas del
[laboratorio 05½](../05a-data-evaluation/README.md), ahora con imágenes. La matriz de
confusión muestra los seis errores: tres confunden las dos *enfermedades* entre sí
y tres afectan a "healthy" (sana):

![matriz de confusión](figures/confusion_matrix.png)

Predicciones por clase con su confianza, incluido un error honesto cometido con mucha confianza (una
hoja sana etiquetada como `bean_rust`):

![predicciones](figures/predictions.png)

**Adivina primero.** CLIP aprendió a emparejar imágenes con sus descripciones.
Descríbele cada clase de hoja en pocas palabras, sin ningún entrenamiento con beans.
El azar da un 33%, y nuestro ViT ajustado obtuvo un 95.3%: ¿cuánto obtiene CLIP? Anota
un número.

**5: CLIP zero-shot, sin ningún entrenamiento.** [CLIP](https://huggingface.co/openai/clip-vit-base-patch32)
fue preentrenado para emparejar imágenes con sus descripciones. Clasificamos el
*mismo* conjunto de prueba de beans solo con prompts de texto que describen los
síntomas visibles, sin fine-tuning. La matriz de similitud muestra la elección de
CLIP (recuadro rojo) para cada imagen; colapsa hacia una sola clase y se queda en
**43.8%** (56 de 128,
[`results/clip_zeroshot.json`](results/clip_zeroshot.json)), apenas por encima de
la línea base del azar, 33%, y muy por debajo del **95.3%** de nuestro modelo ajustado.

![similitud de CLIP](figures/clip_similarity.png)

La lección no es "CLIP es malo": CLIP es *asombroso* en el reconocimiento de
vocabulario abierto (puede puntuar cualquier clase que escribas como texto, no una
lista fija) de cosas que vio durante el preentrenamiento. La lección es que un enorme
prior generalista **no** reemplaza unos minutos de fine-tuning específico de la tarea
en una distribución estrecha y especializada (enfermedades agrícolas con diferencias
sutiles). La escala y el fine-tuning se complementan, no se sustituyen.

CLIP ViT-B/32 es de 2021. Los codificadores de imagen y texto más nuevos son más
fuertes y más pequeños: SigLIP 2 ([arXiv 2502.14786](https://arxiv.org/abs/2502.14786))
añade mejor localización y características densas, y MobileCLIP2
([arXiv 2508.20691](https://arxiv.org/abs/2508.20691)) apunta a los teléfonos. Pon uno
aquí en lugar de CLIP y mira si se reduce la distancia con el fine-tuning; nosotros no
lo hemos ejecutado. Los modelos de visión del tamaño de un teléfono también mezclan los
dos lados de este módulo: MobileNetV4 ([arXiv 2404.10518](https://arxiv.org/abs/2404.10518))
y el codificador de FastVLM ([arXiv 2412.13303](https://arxiv.org/abs/2412.13303)) usan
convoluciones al principio, donde las imágenes son grandes, y atención después.

## Recorrido práctico

Todo se ejecuta desde el proyecto uv `python/`. Primero sincroniza el entorno (trae
torch, transformers, datasets; los modelos y los conjuntos de datos se descargan en la
caché predeterminada de Hugging Face, nunca en el repositorio):

```bash
cd modules/08-vision/python
```

```bash
uv sync
```

**Convolución desde cero**: aplica los núcleos clásicos e imprime una
autocomprobación (instantáneo):

```bash
uv run python src/conv.py
```

**Entrena la CNN diminuta** y mírala aprender (~15 s en M5, descarga FashionMNIST una
sola vez). Mide la exactitud en 1 000 imágenes de prueba de FashionMNIST después de
cada época, así que esas imágenes hacen de conjunto de validación:

```bash
uv run python src/cnn.py
```

**Anatomía de un ViT**: corta en parches una imagen en blanco y confirma la forma de la
secuencia, (196, 768) (instantáneo):

```bash
uv run python src/vit_anatomy.py
```

**Attention rollout** en la foto de Grace Hopper incluida (~5 s después de descargar
ViT-base):

```bash
uv run python src/attention.py
```

**Ajusta ViT-tiny con beans**: el entrenamiento de verdad (~1 min en M5, da una
exactitud honesta de validación y de prueba):

```bash
uv run python src/finetune.py
```

**CLIP zero-shot** en el conjunto de prueba de beans (~15 s, imprime la exactitud
zero-shot):

```bash
uv run python src/clip_zeroshot.py
```

**Regenera todas las figuras** de este README (vuelve a entrenar la CNN *y* el ViT de
beans, así que calcula ~3 min en M5):

```bash
uv run python src/figures.py
```

También puedes generar solo algunas figuras, por ejemplo las del Vision Transformer:

```bash
uv run python src/figures.py patches attention
```

### Tiempos honestos en M5

| paso | qué hace | tiempo (M5, MPS) | resultado |
| --- | --- | --- | --- |
| `src/conv.py` | autocomprobación de la convolución en numpy | < 1 s | — |
| `src/cnn.py` | entrena TinyCNN, 6 épocas | ~15 s | 79.3% en validación |
| `src/attention.py` | rollout de ViT-base, 1 imagen | ~5 s | "military uniform" |
| `src/finetune.py` | ajusta ViT-tiny, 4 épocas | ~55 s | **95.3%** en prueba |
| `src/clip_zeroshot.py` | CLIP zero-shot, 128 imágenes | ~15 s | **43.8%** |
| `src/figures.py` (todas) | reentrenamiento + las 9 figuras | ~3 min | 9 PNG |

(Las primeras ejecuciones son más lentas: descargan los conjuntos de datos y los tres
checkpoints, ViT-tiny 23 MB, ViT-base 346 MB, CLIP 605 MB.) Cada script de
entrenamiento escribe sus cifras en [`results/`](results/): `cnn.json`,
`finetune.json`, `clip_zeroshot.json`, y `swap_dataset.json` del ejercicio (c).
Ejecutados de nuevo el 2026-10-19: los cuatro se reproducen.

## Ejercicios

Esqueletos con marcadores `# TODO(you):` en [`exercises/`](exercises/); soluciones de
referencia verificadas en [`solutions/`](solutions/). Comprueba (a) desde
`python/` con `CHECK=exercises uv run pytest tests/test_solutions.py -k patchify -v`;
(b) y (c) muestran su propio resultado. Sin `CHECK=exercises`, las pruebas
comprueban nuestras soluciones.

- **(a) `exercise_a_patchify.py`**: implementa la función `patchify` desde cero con
  numpy (reshape → transpose → reshape). Es la primerísima operación de un ViT; la
  prueba comprueba tanto la forma de la salida como el orden de los parches.
- **(b) `exercise_b_your_photo.py`**: conecta el script de attention rollout y
  ejecútalo con **tu propia foto**, y luego interpreta el mapa de calor. Prueba con
  una foto de estudio limpia y con una escena recargada:

  ```bash
  uv run python ../exercises/exercise_b_your_photo.py /path/to/your_photo.jpg
  ```

- **(c) `exercise_c_swap_dataset.py`**: cambia `beans` por otro conjunto pequeño de
  imágenes de HF ([`Bingsu/Cat_and_Dog`](https://huggingface.co/datasets/Bingsu/Cat_and_Dog),
  2 clases) y repite el fine-tuning. Como los gatos y los perros están muy
  representados en ImageNet, ViT-tiny se transfiere casi al instante: la solución de
  referencia alcanza un **96%** de exactitud de prueba (96.5% en validación) con un
  subconjunto de 800 imágenes en unos 18 s de entrenamiento (2 épocas). Informa de
  qué se transfiere: las características sutiles de las enfermedades del frijol hubo
  que aprenderlas desde cero; gato contra perro lo tiene casi resuelto el backbone
  preentrenado.

  ```bash
  uv run python ../solutions/solution_c_swap_dataset.py
  ```

## Ejecuta todas las pruebas

```bash
uv run pytest
```

Las pruebas rápidas (convolución en numpy, patchify, equivalencia de las soluciones)
tardan ~2 s; la única prueba marcada como `slow` descarga Cat_and_Dog y entrena unos
pocos pasos para demostrar que la solución del cambio de conjunto de datos funciona de
verdad (~12 s). Exclúyela con `-m "not slow"`.

## Punto de control: ahora deberías poder…

- implementar la convolución 2D y explicar los núcleos de bordes, desenfoque y nitidez
  como sumas ponderadas locales, y por qué el padding (relleno) `same` o `valid`
  cambia la forma de la salida;
- describir el **sesgo inductivo de la convolución** y por qué los filtros de la
  primera capa de una CNN entrenada parecen detectores de bordes orientados y de
  manchas;
- explicar, de extremo a extremo, cómo un ViT convierte una imagen en una secuencia de
  tokens de parche, y emparejar cada bloque del ViT con su equivalente en el
  transformer de texto del módulo 04;
- calcular y leer mapas de calor de **attention rollout**, y razonar sobre un modelo
  que atiende a la región correcta mientras predice la etiqueta equivocada (fuera de
  distribución);
- ajustar un ViT preentrenado con el `Trainer`, e interpretar curvas de entrenamiento,
  una matriz de confusión y predicciones con su confianza;
- ejecutar clasificación **zero-shot con CLIP** y explicar cuándo un preentrenamiento
  generalista supera al fine-tuning y cuándo no.

## Siguiente

[Módulo 09](../09-diffusion/README.md): este módulo clasificó imágenes. El módulo 09
las crea: entrena una red que parte de ruido puro y lo quita paso a paso.

## Enlaces

- [Hugging Face Community Computer Vision Course](https://huggingface.co/learn/computer-vision-course)
  — unidades 1–3 (fundamentos, CNN, Vision Transformers)
- [transformers: guía de la tarea de clasificación de imágenes](https://huggingface.co/docs/transformers/tasks/image_classification)
- [Documentación de `timm` (PyTorch Image Models)](https://huggingface.co/docs/timm)
- [Artículo de ViT: *An Image is Worth 16×16 Words*](https://arxiv.org/abs/2010.11929)
- [Attention rollout: Abnar & Zuidema, 2020](https://arxiv.org/abs/2005.00928)
- [Model card de CLIP: `openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32)
- [Conjunto de datos `beans`](https://huggingface.co/datasets/AI-Lab-Makerere/beans)
