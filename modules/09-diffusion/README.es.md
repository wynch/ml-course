<!-- i18n: source=README.md sha256=877ff28e355b -->
# Módulo 09 — Difusión: aprender a eliminar el ruido

*Destruir es fácil; aprender a revertir la destrucción es modelado generativo.* El
módulo 08 le enseñó a una red a nombrar lo que hay en una imagen; este le enseña a
una red a crear una. Ya construiste transformers y ajustaste LLM, modelos que
predicen el siguiente token. Los modelos de difusión generan de otra manera: parten
de **ruido puro** y **lo eliminan de forma iterativa** hasta que aparece una estructura.
Este módulo construye esa idea tres veces: primero con una nube de puntos 2D que
puedes ver disolverse y recomponerse, luego con un DDPM escrito desde cero sobre
las imágenes de FashionMNIST, y luego lo mismo a la manera industrial con
`diffusers` de Hugging Face. Se cierra con el camino hacia Stable Diffusion. Adapta
las unidades 1–2 del
[curso de modelos de difusión de Hugging Face](https://huggingface.co/learn/diffusion-course).

**🕹 Interactivo:** [Difusión sobre una espiral](../../explorables/09-diffusion.html) —
arrastra una espiral 2D hasta el ruido puro y luego ejecuta en vivo en tu navegador
el eliminador de ruido entrenado de este módulo para volver a sacar la espiral.

**✅ Cuestionario:** [10 preguntas](../../quizzes/09.html) — ponte a prueba cuando el eliminador de ruido ya genere muestras.

## Objetivos

Al terminar podrás:

- Explicar el **proceso hacia delante** (añadir ruido gaussiano según una
  planificación) y por qué tiene una forma cerrada que te permite saltar a
  cualquier paso de tiempo de una sola vez.
- Explicar el **proceso inverso** y el **objetivo de predicción del ruido**:
  entrenar una red para predecir el ruido añadido y luego restarlo paso a paso.
- Implementar la difusión de extremo a extremo con datos 2D (planificación,
  embedding temporal sinusoidal, MLP, bucle de muestreo) y *ver* el campo vectorial
  de eliminación de ruido que aprendió la red.
- Escribir una **UNet** pequeña y entrenar un **mini-DDPM** en FashionMNIST hasta
  obtener muestras reconocibles (aunque borrosas) en minutos en un Mac con chip M.
- Usar `diffusers` para cargar un DDPM preentrenado, luego **cambiar el scheduler**
  (DDPM→DDIM) y leer el equilibrio entre calidad y número de pasos, relacionando
  cada pieza con lo que construiste a mano.
- Describir la **difusión latente**, el **condicionamiento por texto** y la **guía
  sin clasificador** (classifier-free guidance): las tres ideas que convierten un
  eliminador de ruido en Stable Diffusion.

## Lo que verás

El **proceso hacia delante** sobre una espiral 2D: la estructura se disuelve en
ruido gaussiano isótropo a medida que sube el paso de tiempo `t`. Esto viene
*dado*, no se aprende: es álgebra pura.

![proceso hacia delante](./figures/forward_process.png)

El **proceso inverso**, la parte que sí se aprende. Ruido puro, reorganizado en la
espiral por un MLP pequeño aplicado ~200 veces:

![proceso inverso](./figures/reverse_process.gif)

**Adivina primero.** Toma un punto que es casi puro ruido. ¿Hacia dónde lo empuja la
red entrenada: hacia el brazo más cercano de la espiral o hacia el centro de toda la
forma? Elige una respuesta.

Lo que la red aprendió en realidad: el **campo vectorial de eliminación de ruido**
(`−ε`, que es proporcional al score de los datos con ruido). El *score* es
`∇ₓ log p(x_t)`, la dirección en la que los datos con ruido se vuelven más
probables; `−ε/√(1−ᾱ_t)` lo estima. Con `t` alto, el campo apunta a grandes rasgos
hacia el centro de masa de los datos; con `t` bajo, se afina hacia la variedad que
forma la espiral:

![campo vectorial](./figures/vector_field.png)

Cuando el ruido es fuerte, un punto puede venir de cualquier parte de la espiral, así
que la mejor estimación es la media de toda ella.

La misma idea, con **imágenes**. Una UNet escrita desde cero y entrenada en
FashionMNIST (las imágenes de ropa del módulo 02): los mismos 16 ruidos iniciales,
y el mismo ruido en cada paso inverso, muestreados en checkpoints sucesivos del
entrenamiento. La red aprende a *soñar mejor*:

![soñar mejor](./figures/ddpm_dreaming.png)

La **trayectoria de eliminación de ruido** de una muestra, `t = T → 0` (del ruido
puro a la prenda):

![trayectoria de eliminación de ruido](./figures/ddpm_trajectory.png)

Las muestras finales del mini-DDPM escrito desde cero: camisas, pantalones, bolsos
y botas reconocibles:

![muestras del mini-DDPM](./figures/ddpm_samples.png)

**Al estilo de Hugging Face**: un DDPM preentrenado, muestreado con **DDIM** en
10 / 50 / 200 pasos (misma UNet, misma semilla). Mira cómo sube la calidad con el
número de pasos y fíjate en el costo en tiempo transcurrido:

![pasos de DDIM y calidad](./figures/ddim_steps_quality.png)

## Teoría: destruir es fácil, revertir la destrucción es modelado generativo

### El proceso hacia delante (fijo)

Toma un punto de datos `x0`. Añade un poco de ruido gaussiano, una y otra vez,
durante `T` pasos. Cada paso es `x_t = sqrt(1-β_t)·x_{t-1} + sqrt(β_t)·ε`. Los
valores `β_t` son la **planificación del ruido**. Tras suficientes pasos, los datos
no se pueden distinguir de `N(0, I)`: toda la estructura ha desaparecido. Cuántos
son "suficientes" depende de la planificación: el intervalo lineal `1e-4 → 0.02` se
ajustó para `T = 1000`; con menos pasos hay que aumentarlo, o `x_T` conserva parte
de los datos. Con `T = 300` deja `√ᾱ_T = 0.22`, así que el DDPM de imágenes de este
módulo multiplica el intervalo por `1000 / T`.

La magia es que nunca simulas esos pasos. Como una suma de valores gaussianos
independientes es gaussiana, hay una **forma cerrada** para saltar directamente a
cualquier `t`:

```
x_t = sqrt(ᾱ_t)·x0 + sqrt(1 − ᾱ_t)·ε,     ε ~ N(0, I)
```

donde `ᾱ_t = Π_{s≤t}(1 − β_s)`. Los datos se multiplican por `√ᾱ_t`, así que `ᾱ_t`
es la parte de la varianza de la señal que sobrevive. Implementas esta única línea
en el ejercicio (a): es todo el proceso hacia delante.

### El proceso inverso (aprendido)

Queremos deshacer el ruido: a partir de `x_t`, producir un `x_{t-1}` un poco más
limpio. DDPM entrena una red `ε_θ(x_t, t)` para **predecir el ruido** `ε` que se
añadió, con la pérdida más simple del mundo:

```
L = ‖ ε − ε_θ(x_t, t) ‖²          (mean-squared error on the noise)
```

Eso es todo: toma al azar un punto de datos, un paso de tiempo y un ruido; añade el
ruido al punto con la forma cerrada; pídele a la red que te devuelva el ruido; MSE
(el error cuadrático medio). El experimento 2D y el DDPM de imágenes usan un
objetivo *idéntico*; solo cambia la red (MLP o UNet). Para **muestrear**, parte de
`x_T ~ N(0, I)` y baja por la cadena: en cada paso, resta el ruido predicho y vuelve
a añadir un poco (el término estocástico). Obtener así cada `x_{t−1}`, con ruido
nuevo incluido, se llama *muestreo ancestral*:

```mermaid
flowchart LR
    subgraph Forward["forward q — fixed, closed form"]
        x0["x0 (data)"] -->|"+ noise"| xt["x_t"] -->|"+ noise"| xT["x_T ≈ N(0, I)"]
    end
    subgraph Reverse["reverse p — learned denoiser ε_θ"]
        xT2["x_T (noise)"] -->|"predict ε, subtract"| xt2["x_{t-1}"] -->|"repeat T times"| x02["x0 (sample)"]
    end
    xT -.->|"train ε_θ to predict the added noise"| xT2
```

La red necesita saber *qué* nivel de ruido está mirando, así que el paso de tiempo
`t` entra mediante un **embedding sinusoidal**: la codificación posicional del
artículo original del transformer, reutilizada para el tiempo. (El GPT del módulo 04
aprendía en cambio una tabla de posiciones; la sinusoide no necesita entrenamiento y
funciona para cualquier `t`).

## Práctica

Todo se ejecuta con `uv` desde el directorio `python/`. Los tiempos son mediciones
honestas en un **Apple M5 (MPS)**.

```bash
cd modules/09-diffusion/python
uv sync
```

**1. Difusión en 2D (toda la idea, en segundos).** Entrena el modelo de la espiral
durante 2 500 pasos, con un lote (batch) aleatorio en cada uno, con la planificación coseno y `T = 200`, y genera la figura
del proceso hacia delante, el GIF del proceso inverso, el campo vectorial y la
pérdida.

```bash
uv run python run_toy2d.py     # 7 s train + figures on M5
```

```
device: mps
step  2499/2500 | loss 0.3366
trained in 6.1s | final loss 0.3366
```

Los números están en [`results/toy2d.json`](results/toy2d.json). El explorable usa
otra ejecución del mismo script, en CPU, que termina con una pérdida de 0.369.

**2. Mini-DDPM en FashionMNIST (desde cero).** Una UNet de ~377K parámetros, 10k
imágenes, 40 épocas, `T = 300` pasos con la planificación lineal reescalada por
`1000 / T` (betas `3.3e-4 → 0.0667`, así que `√ᾱ_T = 0.006`). Descarga ~30MB de
FashionMNIST la primera vez (en caché en `~/.cache/huggingface`; no se guarda nada
en el repositorio).

```bash
uv run python run_ddpm.py      # 3.2 min on M5, figures included
```

```
params: 376,833
epoch   0/40 | loss 0.2678
epoch  39/40 | loss 0.0480
trained in 3.1 min | final loss 0.0480
```

Los números están en [`results/ddpm.json`](results/ddpm.json). La planificación
cambia lo que mide la pérdida, así que compara pérdidas solo dentro de una misma
planificación. Aquí también probamos la planificación coseno ([`results/ddpm_cosine.json`](results/ddpm_cosine.json)):
sus últimos betas llegan a 0.999, nuestro muestreador no recorta los valores de la
imagen predicha, y las muestras salieron saturadas a blanco y negro.

**3. Al estilo de Hugging Face (`diffusers`).** Carga el modelo preentrenado
`google/ddpm-cifar10-32`, genera, luego cambia DDPM→DDIM y cronometra 10/50/200
pasos. Descarga ~100MB de pesos la primera vez.

```bash
uv run python run_diffusers.py
```

```
model: google/ddpm-cifar10-32 | UNet params: 35,746,307
DDIM  10 steps | 6 imgs | 0.65s (65 ms/step)
DDIM  50 steps | 6 imgs | 1.91s (38 ms/step)
DDIM 200 steps | 6 imgs | 7.53s (38 ms/step)
```

Los pesos de la UNet son los mismos en todo momento: solo cambió el **scheduler**.
Ese es todo el sentido de la abstracción (siguiente sección). Diez pasos de DDIM ya
dan una imagen verosímil; los 190 pasos extra aportan nitidez a ~10× el costo.

**4. Esquemas del camino hacia SD** (sin descargar modelos, instantáneo):

```bash
uv run python run_roadmap.py
```

### La abstracción de `diffusers`, relacionada con lo que construiste

`diffusers` divide un modelo de difusión en tres objetos. Tú escribiste los tres a
mano; la biblioteca solo los hace intercambiables:

| objeto de `diffusers` | qué es | tu versión desde cero |
| --- | --- | --- |
| **model** (`UNet2DModel`) | predice el ruido `ε_θ(x_t, t)` | `TinyUNet` en `src/ddpm_mnist.py` |
| **scheduler** (`DDPMScheduler`, `DDIMScheduler`, …) | la planificación del ruido **y** las matemáticas del paso de muestreo | `Diffusion` en `src/schedules.py` (`betas`, `q_sample`, `p_sample_step`) |
| **pipeline** (`DDPMPipeline`) | el pegamento: generar ruido, aplicar el scheduler al modelo en bucle, devolver imágenes | el `p_sample_loop` que llamas en los scripts de ejecución |

Como el scheduler es un objeto aparte, puedes entrenar con DDPM y *muestrear* con
DDIM, un solver determinista que alcanza una calidad similar en muchos menos pasos,
sin reentrenar nada. Ese cambio es la figura de `run_diffusers.py`.

El defecto de planificación que encuentras en el ejercicio (b), un último paso que
todavía contiene parte de los datos, tiene nombre: Lin et al.,
[Common Diffusion Noise Schedules and Sample Steps are Flawed](https://arxiv.org/abs/2305.08891).
Los schedulers de `diffusers` aceptan `rescale_betas_zero_snr=True` para corregirlo,
de modo que `ᾱ_T` llegue exactamente a cero.

## El camino hacia Stable Diffusion

El DDPM desde cero elimina el ruido de **píxeles** y es **incondicional**. Tres ideas
llevan de aquí a un modelo de texto a imagen como Stable Diffusion. Esta sección es
conceptual (no se descargan pesos de SD); el tratamiento completo está en las
[unidades 3–4 del curso de difusión](https://huggingface.co/learn/diffusion-course).

**Difusión latente.** Eliminar el ruido de megapíxeles es un desperdicio. Stable
Diffusion primero comprime la imagen ~48× con el codificador de un VAE y ejecuta
*todo* el proceso de difusión en ese pequeño espacio latente; solo decodifica a
píxeles al final del todo. La UNet que construiste es la misma en espíritu: solo que
elimina el ruido de un latente de `64×64×4` en lugar de una imagen de `512×512×3`.

![difusión latente](./figures/latent_diffusion.png)

**Condicionamiento por texto.** Un codificador de texto **CLIP** convierte el prompt
en una secuencia de embeddings, y las capas de **atención cruzada** (cross-attention)
de la UNet permiten que cada posición espacial del mapa de características atienda a
esos embeddings de palabras, en la mayoría de las resoluciones de la UNet. El
eliminador de ruido pasa a ser `ε_θ(x_t, t, text)`: mismo objetivo, una entrada más.

![condicionamiento por texto](./figures/text_conditioning.png)

**Guía sin clasificador (CFG, classifier-free guidance).** Para que las muestras
sigan el prompt con más fuerza, ejecuta el eliminador de ruido dos veces, una con el
prompt y otra con un prompt vacío, y extrapola:
`ε = ε_uncond + w·(ε_cond − ε_uncond)`. Un `w` mayor da imágenes más nítidas, más
fieles al prompt y menos diversas. Implementas exactamente esto, en 2D, en el
ejercicio (c).

![guía sin clasificador](./figures/cfg.png)

**Desde 2023.** Esta sección se queda en Stable Diffusion 1.x, pero los modelos de
imágenes han cambiado en cuatro puntos:

| Este módulo (SD 1.x) | Modelos más nuevos | Fuente |
| --- | --- | --- |
| eliminador de ruido UNet | un eliminador de ruido transformer | común ya en 2024 |
| proceso de ruido de DDPM | *flow matching* (emparejamiento de flujos): un camino recto del ruido a los datos, a lo largo del cual la red predice la velocidad | Lipman et al., [Flow Matching Guide and Code](https://arxiv.org/abs/2412.06264) |
| predecir el ruido `ε` | predecir la imagen limpia; en dimensiones altas, el entrenamiento para predecir ε puede fallar | Li & He, [Back to Basics: Let Denoising Generative Models Denoise](https://arxiv.org/abs/2511.13720) |
| decenas de pasos de muestreo | de uno a cuatro, por destilación o entrenando con la velocidad media | Geng et al., [Mean Flows](https://arxiv.org/abs/2505.13447); Chen et al., [SANA-Sprint](https://arxiv.org/abs/2503.09641) |

El DDPM que construiste sigue siendo la base de la que parten los cuatro.

## Ejercicios

Esqueletos en [`python/exercises/`](./python/exercises) con marcadores
`# TODO(you):`; respuestas verificadas en [`python/solutions/`](./python/solutions).
Cada ejercicio se ejecuta por sí solo y se comprueba a sí mismo. Ejecútalos desde
`python/`.

**(a) Implementa el proceso hacia delante `q_sample`.** Completa la forma cerrada
`x_t = sqrt(ᾱ_t)·x0 + sqrt(1−ᾱ_t)·ε`. Dos comprobaciones: coincidencia exacta con la
referencia, y datos colocados en `(5, 5)`, que deben quedarse en su sitio en `t = 0`
y convertirse en ruido de media cero y varianza uno en `t = T−1`.

```bash
uv run python exercises/ex_a_q_sample.py   # raises until you fill it in
uv run python solutions/ex_a_q_sample.py   # ALL PASS
```

**(b) Cambia la planificación del ruido (lineal o coseno).** Implementa la
planificación coseno y luego compara los dos GIF del proceso inverso y las curvas de
decaimiento de `ᾱ_t`. Genera `figures/ex_b_linear.gif`, `ex_b_cosine.gif`,
`ex_b_schedules.png`.

```bash
uv run python solutions/ex_b_schedule.py   # ~11 s
```

**(c) Generación condicional con guía sin clasificador (2D).** Entrena con two-moons
(dos lunas) un solo modelo al que se le pueda decir *qué* luna dibujar, y luego recorre la escala
de guía `w ∈ {0, 1, 3}`. `w=0` ignora la etiqueta (ambas lunas), `w=1` selecciona la
luna, `w=3` se ciñe a ella. Genera `figures/ex_c_conditional.png`.

```bash
uv run python solutions/ex_c_conditional.py   # ~11 s
```

## Punto de control: ahora deberías poder…

- [ ] Enunciar la forma cerrada del proceso hacia delante y explicar por qué añadir
      ruido no tiene parámetros que aprender.
- [ ] Explicar el objetivo de predicción del ruido y escribir de memoria su paso de
      entrenamiento de dos líneas.
- [ ] Implementar un modelo de difusión 2D completo (planificación, embedding
      temporal, MLP, bucle de muestreo) e interpretar el campo vectorial de
      eliminación de ruido que aprendió.
- [ ] Escribir una UNet pequeña y entrenar un DDPM en FashionMNIST hasta obtener
      muestras reconocibles en la GPU de un portátil.
- [ ] Explicar la división model / scheduler / pipeline de `diffusers` y relacionar
      cada parte con el código que escribiste a mano.
- [ ] Explicar el equilibrio entre calidad y número de pasos, y por qué cambiar
      DDPM→DDIM no exige reentrenar.
- [ ] Explicar la difusión latente, el condicionamiento por texto con CLIP y la guía
      sin clasificador, y cómo la CFG dirige la generación.

## Siguiente

[Módulo 33](../33-text-by-denoising/README.md): este módulo convirtió ruido en
imágenes. El módulo 33 lo convierte en texto: quita la máscara causal del char-GPT
del módulo 04 y lo entrena para desenmascarar caracteres.

## Enlaces

- Curso de modelos de difusión de Hugging Face: <https://huggingface.co/learn/diffusion-course>
- Documentación de `diffusers`: <https://huggingface.co/docs/diffusers>
- Artículo de DDPM — Ho, Jain, Abbeel 2020, *Denoising Diffusion Probabilistic
  Models*: <https://arxiv.org/abs/2006.11239>
- Artículo de DDIM — Song, Meng, Ermon 2021, *Denoising Diffusion Implicit Models*:
  <https://arxiv.org/abs/2010.02502>
- Improved DDPM (planificación coseno) — Nichol & Dhariwal 2021:
  <https://arxiv.org/abs/2102.09672>
- La difusión no es solo para imágenes. Los modelos de lenguaje de difusión
  enmascarada escriben texto desenmascarando muchos tokens a la vez
  (el [módulo 33](../33-text-by-denoising/README.md) construye uno pequeño): LLaDA
  8B, Nie et al. 2025, *Large Language Diffusion Models*:
  <https://arxiv.org/abs/2502.09992>; Dream 7B, Ye et al. 2025:
  <https://arxiv.org/abs/2508.15487>.
