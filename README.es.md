<!-- i18n: source=README.md sha256=83c947b2d53a -->
# Construye ML desde cero — y luego al estilo de Hugging Face

Aprende a **construir** modelos de aprendizaje automático, no solo a llamarlos:
desde un motor de autograd escalar hasta el fine-tuning (ajuste fino) de un LLM y su puesta en
servicio. El truco de este curso: construyes **todo dos veces**. Primero desde
cero, para entender cada pieza; luego al estilo de Hugging Face, para avanzar
rápido y sacar adelante trabajo real. **Ves cada concepto como una imagen** (superficies
de pérdida, mapas de calor de atención, mapas de características, trayectorias
de eliminación de ruido), porque la intuición nace de las imágenes, no solo de
las ecuaciones. Y escribes los algoritmos centrales en **dos lenguajes**:
**Python** por su alcance y su ecosistema, y **Zig** para entender. En Zig nada
está oculto, la memoria es explícita y por fin ves lo que la biblioteca de
tensores hacía todo este tiempo.

Es un curso práctico. Aquí no hay "mírame programar". Cada módulo es un
recorrido paso a paso que ejecutas en tu propia máquina, un Mac con Apple
silicon, con aceleración opcional en la nube cuando la quieras.

---

## Antes de empezar

- **Para quién:** sabes programar y quieres ver cómo funciona un modelo por dentro. No hace falta saber aprendizaje automático.
- **Matemáticas:** derivadas y regla de la cadena, productos de matrices, logaritmos, probabilidad básica.
  Los módulos 14 y 16 usan también valores propios; el módulo opcional 00b los calcula desde cero.
- **Código:** Python con funciones y clases, y una terminal. Escribes numpy desde el
  módulo 02 y PyTorch desde el módulo 04, sin presentación de ninguno de los dos. Zig se explica al lado de
  Python: no necesitas conocerlo antes.
- **Máquina:** un Mac con Apple silicon; las lecciones se ejecutaron en un M5 con 16 GB. Sin él, aún puedes
  leer todas las lecciones, jugar con todos los explorables y hacer todos los cuestionarios en el [lector](https://wynch.github.io/ml-course/reader/).
- **Tiempo:** unas 74 horas, 31 de ellas para la primera parte. Son estimaciones: ningún estudiante las ha comprobado.
- **Camino corto:** la primera parte sola (módulos 01–10 y 33) es un curso completo.

---

## Empieza aquí

1. Sigue [SETUP.md](SETUP.md) para comprobar tus herramientas.
2. Abre el [módulo 01](modules/01-autograd/README.md) y avanza ruta por ruta:
   01 02 03 | 04 05 05½ 06 07 | 08 09 33 10 | 11 12 13 32 |
   14 15 16 29 30 | 17 18 27 | 19 20 | 22 34 21 23 28 |
   24 25 26 35 36 31.
3. Después del módulo 03, si quieres las matemáticas clásicas detrás de todo
   esto, haz la ruta Orígenes, opcional y aparte: 00a, 00b, 00c. Nada de lo
   que viene después depende de ella.

Cada lección termina con una sección **Siguiente** que te dice adónde ir.

---

## La historia

El curso tiene dos mitades.

**Primera parte: construir** (módulos 01–10 y 33). Empiezas con un solo número
y su gradiente. Terminas con un modelo que lee, ve, dibuja y actúa. Construyes
cada pieza dos veces: a mano, para que nada quede oculto, y luego con la
biblioteca que usa la comunidad.

**Segunda parte: cuestionar** (módulos 11–36). Ahora tienes un modelo propio, y
seis preguntas sobre él tienen cada una su ruta. El método también cambia. Cada
lección es un pequeño experimento que corre en un portátil. Cuando puede, anota
primero lo que espera, mide frente a un control y conserva los fallos. El registro de
cada experimento (lo que se esperaba, cada ejecución, lo que salió mal) te
espera en una sección `Lab notes` (notas de laboratorio) al final de la
lección, para que la lección en sí se lea de corrido. La vía Zig se queda en la
primera parte.

| Ruta | Su pregunta |
|---|---|
| 1 · Fundamentos | ¿Cómo aprende una máquina a partir de ejemplos, y cómo se convierte el texto en números de los que pueda aprender? |
| 2 · Transformers y LLM | ¿Qué hay dentro de un modelo de lenguaje, y cómo se mide, se adapta y se ejecuta? |
| 3 · Panorama | ¿Funciona la misma maquinaria más allá del texto escrito de izquierda a derecha: con píxeles, con ruido, con acciones? |
| 4 · Mirar por dentro | Cuando una herramienta dice que una unidad del modelo significa algo, ¿cómo sabes que es verdad? |
| 5 · Cómo funciona el aprendizaje | ¿Qué le hace el entrenamiento a una red, y cuánto cuesta? |
| 6 · Señal y memoria | ¿Qué puede cambiar además de los datos: la señal de la que aprende un modelo y la memoria que lleva consigo? |
| 7 · Escala y contexto | ¿Qué gana un modelo con más tamaño y más datos, y con ejemplos en su prompt? |
| 8 · Usar bien los modelos | ¿Cómo sacas más de un modelo entrenado, y cómo haces que sea más barato de ejecutar? |
| 9 · Actuar y planificar | ¿Cómo mejora un aprendiz sin etiquetas: con la recompensa, con un modelo de su mundo o con un programa que comprueba su trabajo? |

La primera lección de cada ruta plantea su pregunta y la última la responde.
Cada lección termina con una línea **Siguiente**, así que siempre sabes adónde
ir.

**El reparto.** Unos pocos modelos y conjuntos de datos vuelven una y otra vez,
para que cada idea nueva caiga sobre algo que ya conoces:

- el **char-GPT** que entrenas en el módulo 04 (vuelve en 07, 11, 12, 18, 19, 23, 26, 28, 29, 33);
- **SmolLM2-360M**, abierto en el módulo 05 (vuelve en 06, 11, 12, 17, 20, 21, 23, 26, 28, 29, 30);
- la **red de FashionMNIST** del módulo 02 (vuelve en 14, 15, 29, 30);
- la **espiral** del módulo 09 (vuelve en 33);
- un **JEPA**, uno nuevo cada vez: sondeado en 13, entrenado en 16, 25 y 31.

---

## Después del último módulo

Después de la primera parte sabes construir un modelo a mano y con la
biblioteca: uno que lee, ve, dibuja y actúa. Después de la segunda sabes
cuestionar uno: abrirlo, entrenarlo, cambiar su receta y decir qué gana y qué
cuesta. Lo que perdura es el hábito: adivinar primero, medir frente a un
control, conservar los fallos. La última ruta añade uno más: donde un programa
puede comprobar el trabajo, deja que él decida qué cuenta, y ya no hace falta
fiarse de quien adivina.

Pon en práctica ese hábito por tu cuenta:
**[haz tu propio experimento](PROJECT.md)**. Una página te lleva de una pregunta
pequeña a un resultado, con seis preguntas para empezar. La primera parte basta
para las tres primeras.

¿Y después? La **[agenda de investigación de IA en el dispositivo](research/agenda.html)**
reúne preguntas abiertas en las que una sola persona puede trabajar con un
portátil; **[RESOURCES.md](RESOURCES.md)** lista los mejores cursos gratuitos
para profundizar; **[Cien jugadas](moves/index.html)** resume el campo en un
solo scroll; y **[la casa del modelo](palace/index.html)** fija el curso
en la memoria.

---

## El camino de aprendizaje

```mermaid
flowchart TD
    subgraph F["Foundations · 01–03"]
        M01["01 · autograd"] --> M02["02 · neural networks"] --> M03["03 · tokenization"]
    end
    subgraph O["Origins · 00a–00c (optional)"]
        M00A["00a · perceptron"] --> M00B["00b · Bayes, k-NN, PCA & k-means"] --> M00C["00c · kernels & Hopfield"]
    end
    subgraph T["Transformers & LLMs · 04–07"]
        M04["04 · attention & transformer"] --> M05["05 · transformers library"] --> M05A["05½ · data & evaluation"] --> M06["06 · fine-tuning"] --> M07["07 · inference internals"]
    end
    subgraph B["Breadth · 08–10, 33"]
        M08["08 · vision"]
        M09["09 · diffusion"]
        M10["10 · agents"]
        M33["33 · text by denoising"]
    end
    subgraph L["Looking inside · 11–13, 32"]
        M11["11 · inside a language model"]
        M12["12 · features and dictionaries"]
        M13["13 · inside vision and JEPA models"]
        M32["32 · is the explanation real?"]
    end
    subgraph H["How learning works · 14–16, 29–30"]
        M14["14 · how training finds a solution"]
        M15["15 · geometry of representations"]
        M16["16 · self-supervised learning and JEPA"]
        M29["29 · learning new, keeping old"]
        M30["30 · without a backward pass"]
    end
    subgraph R["Signal and memory · 17–18, 27"]
        M17["17 · learning from preferences"]
        M18["18 · beyond attention"]
        M27["27 · memory as a matrix"]
    end
    subgraph W["Scale and context · 19–20"]
        M19["19 · scaling laws"]
        M20["20 · in-context learning"]
    end
    subgraph U["Using models well · 21–23, 28, 34"]
        M22["22 · reasoning at test time"]
        M34["34 · prompts as parameters"]
        M21["21 · retrieval and memory"]
        M23["23 · compression"]
        M28["28 · fewer bits, trained in"]
    end
    subgraph A["Acting and planning · 24–26, 31, 35–36"]
        M24["24 · reinforcement learning"]
        M25["25 · world models and planning"]
        M26["26 · RL with a checker"]
        M35["35 · evolution with an LLM"]
        M36["36 · proofs a machine can check"]
        M31["31 · a world model from pixels"]
    end
    F -.-> O -.-> T
    F --> T --> B
    T --> L
    F --> H
    T --> R
    T --> W
    T --> U
    F --> A
    M08 -.-> M09 -.-> M33 -.-> M10
    M11 --> M12 --> M13 -.-> M32
    M14 --> M15 --> M16 -.-> M29 --> M30
    M17 -.-> M18 --> M27
    M19 --> M20
    M22 --> M34 -.-> M21 -.-> M23 --> M28
    M24 --> M25 --> M26 --> M35 --> M36 -.-> M31

    classDef track fill:#eef,stroke:#88a,color:#113;
    classDef origins fill:#fdf2df,stroke:#a86b0e,color:#4a2f05;
    class F,T,B,L,H,R,W,U,A track;
    class O origins;
```

- **Orígenes** (00a–00c) es opcional: hazla después del módulo 03, o asómate
  a ella cuando una idea posterior te haga preguntarte de dónde viene. Nada de
  lo que viene después depende de ella, y te devuelve al recorrido principal en
  el módulo 04.
- Las rutas 1 a 3 se apoyan unas en otras. **Panorama** se lee en el orden 08,
  09, 33 y luego 10: visión y difusión, texto por eliminación de ruido y, al
  final, un modelo que actúa.
- **Mirar por dentro** necesita la ruta 2, no la 3.
- **Cómo funciona el aprendizaje** necesita la ruta 1; el módulo 29 usa además
  el char-GPT del módulo 04 y la LoRA del módulo 06.
- **Señal y memoria**, **Escala y contexto** y **Usar bien los modelos**
  necesitan la ruta 2. Lee **Usar bien los modelos** en el orden 22, luego 34,
  luego 21, luego 23 y luego 28.
- **Actuar y planificar** necesita la ruta 1; el módulo 25 usa además el JEPA
  del módulo 16, el módulo 26 usa los módulos 17 y 22, el módulo 35 usa los
  módulos 22 y 26, y el módulo 36 usa los módulos 22 y 35.

El orden sugerido va ruta por ruta: después del módulo 09 viene el 33 y luego
el 10; después del 13, el 32; después del 16, el 29 y el 30; después del 18, el
27; luego 19, 20, 22, 34, 21, 23, 28, 24, 25, 26, 35, 36, 31. Orígenes, si la
haces, va después del 03.

---

## Módulos

### Rutas 1–9: el recorrido principal

| # | Módulo | Lo que construyes |
|---|--------|----------------|
| 01 | [Autograd desde cero](modules/01-autograd) | Un motor de autograd escalar, en **Python y en Zig**: retropropagación en modo inverso, partiendo de los fundamentos. |
| 02 | [Redes neuronales y el bucle de entrenamiento](modules/02-neural-networks) | Un MLP en numpy entrenado con **FashionMNIST**, cargado con `datasets` de Hugging Face. |
| 03 | [Tokenización: de bytes a tokens](modules/03-tokenization) | **BPE desde cero** en Python y en Zig, luego el tokenizador real de **SmolLM3**, con un banco de pruebas en **Gradio**. |
| 04 | [La atención y el transformer](modules/04-attention-transformer) | Atención desde cero → un **char-GPT** diminuto, con **mapas de calor de atención**. |
| 05 | [La biblioteca transformers](modules/05-transformers-library) | `pipeline`, `AutoModel`, la **anatomía de SmolLM2-360M** y las estrategias de muestreo. |
| 05½ | [Datos y evaluación](modules/05a-data-evaluation) | Divisiones, matrices de confusión, umbrales, calibración, subgrupos y comprobaciones de fuga de datos, **desde cero**. |
| 06 | [Fine-tuning: haz tuyo el modelo](modules/06-fine-tuning) | **TRL SFT + LoRA** con SmolLM2-360M (SmolLM3-3B en el trabajo en la nube), una vía para Mac con **MLX** y seguimiento con **trackio**. |
| 07 | [La inferencia por dentro](modules/07-inference-internals) | **Caché KV**, cuantización y un **proyecto final de inferencia en Zig**. |
| 08 | [Visión: de las convoluciones a los ViT](modules/08-vision) | Ajustar un **ViT** y visualizar sus **mapas de características**. |
| 09 | [Difusión: aprender a eliminar el ruido](modules/09-diffusion) | Un eliminador de ruido de juguete desde cero → la biblioteca **`diffusers`**. |
| 10 | [Agentes: modelos que actúan](modules/10-agents) | Construir agentes con **smolagents** y el **Model Context Protocol (MCP)**. |
| 11 | [Dentro de un modelo de lenguaje](modules/11-inside-a-language-model) | **Hooks**, una **sonda** por capa, **patching de activaciones**, **polos de neuronas** y el **cableado** de una neurona en SmolLM2-360M, con **nnsight**. |
| 12 | [Características y diccionarios](modules/12-features-and-dictionaries) | **Superposición de juguete**, un **autoencoder disperso** desde cero, el SAE publicado de GPT-2 a través de **SAELens**, una demostración de **direccionamiento** y **neuronas frente a direcciones aleatorias**, con una copia sin entrenar y un control nulo GELU. |
| 13 | [Dentro de los modelos de visión y JEPA](modules/13-inside-vision-and-jepa) | **Un canal de InceptionV1** probado con imágenes dibujadas y reales, **visualización de características** con Lucent, una **sonda** por bloque y tres neuronas de **CLIP**, y **sondas sobre un codificador JEPA**. |
| 14 | [Cómo el entrenamiento encuentra una solución](modules/14-how-training-finds-a-solution) | **SGD**, **momentum** y **Adam** en pérdidas de juguete y un MLP, **planificaciones de la tasa de aprendizaje**, **cortes de la pérdida** y sharpness (agudeza), y **grokking** con y sin weight decay. |
| 15 | [Geometría de las representaciones](modules/15-geometry-of-representations) | Las **regiones lineales** de una red ReLU recortadas con exactitud, la **dimensión intrínseca** de los datos y la **CKA lineal** entre dos redes entrenadas. |
| 16 | [Aprendizaje autosupervisado y JEPA](modules/16-self-supervised-and-jepa) | **SimCLR**, **reconstrucción enmascarada** y un objetivo al estilo **I-JEPA** sobre una misma CNN pequeña; el **colapso** mostrado y bloqueado (stop-grad, EMA, varianza de VICReg, **SIGReg**); una sonda de **DINOv2**. |
| 17 | [Aprender de preferencias](modules/17-learning-from-preferences) | **Bradley-Terry** a mano, una **cabeza de recompensa** sobre un modelo congelado, **DPO** deducido y comprobado frente a **TRL**, luego entrenado con **LoRA**, y el **sesgo de longitud** en todo ello. |
| 18 | [Más allá de la atención](modules/18-beyond-attention) | Una **GRU**, una recurrencia diagonal fija y un **escaneo selectivo (al estilo Mamba)** frente al GPT diminuto; la memoria por token generado; **Mamba-130M** frente a GPT-2; **atención de ventana deslizante** con capas locales y globales. |
| 19 | [Leyes de escala](modules/19-scaling-laws) | Seis **char-GPT** de 51k a 3.2M parámetros con los mismos datos, **L(N)** y **L(D)** ajustadas, y por qué una rejilla de juguete falsea un tamaño **óptimo en cómputo**; luego una **mezcla de expertos** frente a modelos densos con los mismos parámetros activos y con los mismos parámetros totales. |
| 20 | [Aprendizaje en contexto](modules/20-in-context-learning) | Un transformer de 2 bloques que **hace regresión en contexto**, comparado con **mínimos cuadrados**, ridge, k-NN y un paso de gradiente; luego SST-2 **few-shot** con SmolLM2-360M. |
| 21 | [Recuperación y memoria](modules/21-retrieval-and-memory) | **Embeddings** por promedio (mean pooling), **BM25** sobre un **índice invertido** hecho a mano y un bucle **RAG** sobre SQuAD con el párrafo de referencia como techo. |
| 22 | [Razonar en tiempo de prueba](modules/22-reasoning-at-test-time) | **Cadena de pensamiento**, **autoconsistencia** y **best-of-n** en 200 problemas de GSM8K con Qwen3-1.7B en **MLX**: exactitud frente a tokens gastados. |
| 23 | [Compresión](modules/23-compression) | **Destilación** en un alumno de la mitad de tamaño, **poda por magnitud**, **cuantización int8 y de 4 bits** a mano, y luego la copia de 4 bits que hace el propio MLX. |
| 24 | [Aprendizaje por refuerzo](modules/24-reinforcement-learning) | **Bandidos**, **Q-learning** tabular, luego **REINFORCE** y **PPO** en un CartPole escrito a mano a partir de sus ecuaciones. |
| 25 | [Modelos del mundo y planificación](modules/25-world-models-and-planning) | Un **mundo en cuadrícula** de 8 × 8, un modelo one-hot y un **JEPA** de ese mundo, y **planificación por muestreo aleatorio (random shooting)** en cada uno. |
| 26 | [RL con un verificador](modules/26-rl-with-a-checker) | **GRPO**, **Dr. GRPO** y **RLOO** a mano en un char-GPT que suma números, calificado por un programa; luego el **GRPOTrainer** de TRL con LoRA en SmolLM2-360M. |
| 27 | [La memoria como matriz: la regla delta](modules/27-memory-as-a-matrix) | Atención lineal, decaimiento, la **regla delta** y la **regla delta con compuerta** como escrituras en una matriz; el recuerdo según el tamaño del estado; un híbrido **Gated DeltaNet** en MLX. |
| 28 | [Menos bits, desde el entrenamiento](modules/28-fewer-bits-trained-in) | El char-GPT entrenado con **pesos ternarios** frente a modelos float redondeados a 4 y 2 bits con el mismo tamaño de archivo; luego una **caché KV** redondeada a 8–2 bits. |
| 29 | [Aprender algo nuevo sin perder lo viejo](modules/29-learning-new-keeping-old) | El **olvido** con fine-tuning completo, LoRA, **repetición** (replay) y autodestilación; la **pérdida de plasticidad** y la continual backprop; una sonda de olvido en SmolLM2-360M. |
| 30 | [Aprender sin pasada hacia atrás](modules/30-learning-without-a-backward-pass) | Un mismo MLP entrenado con retropropagación, checkpointing, **MeZO**, **forward-forward**, **Mono-Forward** y **codificación predictiva**: la memoria y la exactitud de cada uno. |
| 31 | [Un modelo del mundo a partir de píxeles](modules/31-world-model-from-pixels) | Un pequeño **modelo del mundo JEPA** entrenado de extremo a extremo con fotogramas y **SIGReg**; planificación por muestreo aleatorio y **CEM**; los términos de PLDM en la cuadrícula del módulo 25. |
| 32 | [¿Es real la explicación?](modules/32-is-the-explanation-real) | **SAE** y **transcodificadores** sobre un modelo cuyas neuronas verdaderas se conocen, frente a una **copia con pesos aleatorios** y una segunda semilla; un **grafo de atribución** comprobado por ablación. |
| 33 | [Texto por eliminación de ruido](modules/33-text-by-denoising) | El char-GPT sin su máscara causal, entrenado como modelo de **difusión enmascarada** junto a un gemelo autorregresivo; **difusión por bloques** con caché KV; **flow matching** sobre la espiral. |
| 34 | [Los prompts como parámetros](modules/34-prompts-as-parameters) | La instrucción de un Qwen3-1.7B congelado, ajustada como un peso: **APE**, **OPRO**, un paso al estilo **TextGrad** y un bucle al estilo **GEPA** a mano, un único presupuesto, semillas y un conjunto reservado; luego el GEPA de **DSPy**. |
| 35 | [Evolución con un LLM como mutador](modules/35-evolution-with-an-llm-mutator) | Un **bucle al estilo FunSearch** sobre empaquetado en contenedores (bin packing) en línea: islas, padres elegidos por puntuación, un **Qwen3-4B** local como mutador, un verificador aislado con deduplicación; frente a búsqueda aleatoria, muestreo sin selección, un bucle **sin verificador** y **OpenEvolve**. |
| 36 | [Demostraciones que una máquina puede comprobar](modules/36-proofs-a-machine-can-check) | Un **núcleo de demostraciones** en Python, **Lean 4** a mano, luego un **Qwen3-4B** local frente al verificador en 72 enunciados de dos listas públicas: un intento, seis intentos, seis intentos con el error de Lean, frente a once demostraciones de una línea **sin modelo**. Un **enjambre** de 1 a 8 agentes sobre un **blueprint** de 29 lemas, con Lean o el modelo como juez, y un **modelo de stocks y flujos** contrastado con las ejecuciones. |

### Ruta 0: Orígenes (opcional, después del módulo 03)

Las matemáticas clásicas detrás del ML moderno, a partir de *Why Machines Learn*
de Anil Ananthaswamy: las mismas ideas, reconstruidas aquí con código y figuras
originales. Tres módulos a nivel de numpy, sin nada de aprendizaje profundo: una
regla de aprendizaje con su demostración, cuatro algoritmos más antiguos que
cualquier red de este curso y que todavía funcionan dentro de ellas, y la curva
que contradijo a los libros de texto. **Opcional**: nada de lo que viene después
depende de ella. Hazla después del módulo 03, donde termina la ruta 1, o asómate
a ella cuando quieras saber de dónde viene una idea; te devuelve al recorrido
principal en el módulo 04.

| # | Módulo | Lo que construyes |
|---|--------|----------------|
| 00a | [El perceptrón y los mínimos cuadrados](modules/00a-perceptron) | El **perceptrón de Rosenblatt** con su cota de errores, y los mínimos cuadrados de dos maneras, **en Python y en Zig**. |
| 00b | [Probabilidad, vecinos, vectores propios y clústeres](modules/00b-bayes-knn-pca) | **Naive Bayes**, **k-NN** frente al techo de Cover-Hart, **PCA por iteración de potencias** y **k-means**, Lloyd frente a la media móvil e-means, todo desde cero. |
| 00c | [Núcleos, memoria y el puente hacia el ML moderno](modules/00c-kernels-hopfield) | Una **SVM** dual, el **truco del núcleo**, una memoria de **Hopfield** y una curva de **doble descenso** medida. |

---

## Cómo usar este curso

Cada **módulo** es una carpeta autónoma dentro de `modules/` y sigue la misma
forma:

- **El recorrido del README**: el relato. Léelo de principio a fin; explica el
  concepto, las matemáticas que de verdad necesitas y lo que vas a construir.
- **Scripts ejecutables**: cada bloque de código es un script real que lanzas
  con [uv](https://docs.astral.sh/uv/). Sin preparación oculta: `uv run script.py`
  simplemente funciona.
- **Ejercicios con soluciones**: tú escribes el código; hay una solución de
  referencia en `solutions/` para que te corrijas (mírala solo después de
  intentarlo).
- **Figuras**: gráficos y diagramas generados en `figures/`. Regenéralos tú
  mismo; ver la imagen es lo importante.
- **Un punto de control**: cerca del final, cada módulo tiene una breve lista
  "ahora deberías poder…". No sigas hasta que puedas marcar cada casilla.

**Haz los módulos en el orden que da [Empieza aquí](#empieza-aquí).** Los módulos posteriores dan por hechos las
herramientas, el vocabulario y el código que construiste antes. Fundamentos
(01–03) sostiene todo lo que viene después. Orígenes (00a–00c) es la única
ruta opcional; hazla después del módulo 03, o asómate a ella cuando una idea
posterior te haga preguntarte de dónde viene.

Si alguna vez tu Mac se queda corto (un fine-tuning grande, un trabajo que
pide mucha GPU), **[CLOUD.md](CLOUD.md)** muestra la vía opcional en
la nube.

¿Prefieres un lector unificado, con búsqueda, progreso local, preguntas de
repaso y modo sin conexión instalable? Está en línea en
**<https://wynch.github.io/ml-course/reader/>**: instálalo una vez y todo el
curso, figuras y explorables incluidos, funciona sin red. La CI lo reconstruye a
partir de los módulos en cada push, así que nunca se aparta de este repositorio.
Para construirlo tú mismo, o para preparar un paquete reader/core/full, consulta
**[OFFLINE.md](OFFLINE.md)**.

---

## Herramientas

El curso está pensado para un **Mac con Apple silicon** y un conjunto pequeño y
moderno de herramientas:

- **[uv](https://docs.astral.sh/uv/)** — entorno de Python y lanzador de scripts (uno por módulo).
- **[Zig](https://ziglang.org/)** — la vía de sistemas, escrita desde cero.
- **[CLI `hf`](https://huggingface.co/docs/huggingface_hub/guides/cli)** — autenticación en el Hub, descargas y Jobs en la nube.
- Extras opcionales según el módulo: **PyTorch**, **mlx-lm**, **Gradio**, **graphviz**.

Los pasos de comprobación completos y la preparación de cada módulo están en
**[SETUP.md](SETUP.md)**. La vía opcional en la nube (HF Jobs, trackio, Spaces,
ZeroGPU) está en **[CLOUD.md](CLOUD.md)**.

La idea de usar dos lenguajes tiene su propia página: **[docs/algorithm-cards.md](docs/algorithm-cards.md)**
explica el formato de "ficha de algoritmo" (el mismo algoritmo lado a lado en
Python y en Zig) y lista las fichas que trae este curso.

---

## Más allá de las lecciones

### Explorables

Los cuarenta módulos (los tres módulos de Orígenes, los treinta y seis
numerados y el laboratorio puente de evaluación) incluyen una **explicación
interactiva en el navegador**: un solo archivo HTML, sin dependencias, sin paso
de compilación y sin llamadas de red. Cuando un módulo produjo artefactos reales
(pesos entrenados, listas de fusiones, matrices de atención, tiempos medidos),
su explorable los incluye dentro, así que lo que arrastras y recorres son los
mismos datos que producen tus propias ejecuciones.

Los módulos 34, 35 y 36 construyen los suyos, y sus cuestionarios, con
**learnkit**, un pequeño kit de componentes web copiado en `learnkit/` (su
archivo `VERSION` indica el commit): diapositivas (`<lk-deck>`), una apuesta
antes de la respuesta (`<lk-predict>`), la reproducción de una ejecución grabada
(`<lk-stepper>`) y un cuestionario leído desde JSON (`<lk-quiz>`), cuyas
preguntas falladas vuelven en días posteriores. Siguen sin hacer ninguna llamada
de red.

Sirve la raíz del repositorio y abre la galería:

```bash
python3 -m http.server        # then browse to
# http://localhost:8000/explorables/
```

| Explorable | Módulo | Lo que haces |
|---|---|---|
| [El perceptrón, un error a la vez](explorables/00a-perceptron.html) | 00a | Arrastra el margen, mira cómo la recta salta con cada error, reproduce la ejecución real del módulo y luego pasa a XOR. |
| [Componentes principales, a mano](explorables/00b-pca.html) | 00b | Arrastra una nube de puntos y mira cómo la iteración de potencias busca el eje principal, con los datos reales del gráfico de sedimentación del módulo al lado. |
| [El doble descenso y la elevación por núcleo](explorables/00c-double-descent.html) | 00c | Recorre el grado del polinomio hasta que el error se dispara y vuelve a bajar, y luego eleva unos círculos a una tercera dimensión. |
| [Descenso de gradiente y retropropagación](explorables/01-gradient-descent.html) | 01 | Haz rodar una bola por una superficie de pérdida no convexa y luego avanza paso a paso por un grafo de cómputo real, hacia delante y hacia atrás. |
| [Banco de pruebas de redes neuronales](explorables/02-nn-playground.html) | 02 | Entrena la red escrita desde cero **en tu navegador** con dos lunas y mira cómo se curva la frontera de decisión. |
| [BPE, una fusión a la vez](explorables/03-bpe-stepper.html) | 03 | Recorre paso a paso las 60 primeras fusiones reales y luego aplícalas a un texto que escribas. |
| [La atención, una consulta a la vez](explorables/04-attention.html) | 04 | Maneja un mapa de calor Q·Kᵀ con máscara causal y temperatura: vectores de juguete o las cabezas reales del tiny-GPT. |
| [Anatomía de un transformer](explorables/05-transformer-anatomy.html) | 05 | Envía un pulso por la pila del decodificador, pasa el cursor sobre los componentes para ver sus formas reales, lee un **logit lens**. |
| [Explorador de arquitecturas de LLM](explorables/05b-architecture-explorer.html) | 05 | Elige un modelo real, mira su bloque dibujado a partir de su configuración, compara dos lado a lado, recorre una familia de padre a hijo. |
| [La evaluación honesta](explorables/05a-evaluation-lab.html) | 05½ | Mueve un umbral, examina cada error, compara subgrupos e introduce una fuga de datos para fabricar una mejora falsa. |
| [Rango bajo: lo que LoRA entrena de verdad](explorables/06-lora-rank.html) | 06 | Mueve el control del rango y mira cómo un **ΔW** real entrenado se reconstruye a partir de 7 direcciones singulares. |
| [Caché KV e int8](explorables/07-kv-cache.html) | 07 | Ejecuta el bucle de decodificación con y sin caché, contando cada celda de atención, y luego cuantiza. |
| [Convolución frente a parches](explorables/08-conv-vs-patches.html) | 08 | Desliza núcleos reales sobre una imagen real y luego mira cómo se convierte en una secuencia de parches de **ViT**. |
| [Difusión sobre una espiral](explorables/09-diffusion.html) | 09 | Lleva una espiral hasta el ruido puro y luego ejecuta en directo el eliminador de ruido entrenado para recuperarla. |
| [El bucle ReAct](explorables/10-agent-loop.html) | 10 | Reproduce mensaje a mensaje la transcripción de un agente real, incluida la ejecución en la que falla. |
| [Dentro de un modelo de lenguaje](explorables/11-inside-a-language-model.html) | 11 | Recorre tres neuronas de SmolLM2 polo a polo y luego pasa el cursor sobre una curva de sonda y un mapa de calor de patching. |
| [Características y diccionarios](explorables/12-features-and-dictionaries.html) | 12 | Cambia la dispersión del modelo de juguete y luego recorre latentes del SAE, neuronas en bruto y características de GPT-2 según sus contextos principales. |
| [Dentro de los modelos de visión y JEPA](explorables/13-inside-vision-and-jepa.html) | 13 | Recorre los canales 45–65 de la capa 4e de InceptionV1 en seis conjuntos de imágenes, mira los renders de Lucent, recorre tres neuronas de CLIP, compara las sondas de JEPA. |
| [Cómo el entrenamiento encuentra una solución](explorables/14-how-training-finds-a-solution.html) | 14 | Haz competir a tres optimizadores en una pérdida 2-D desde el punto de partida y la tasa que quieras, recorre la rejilla de tasas de aprendizaje, reproduce las curvas de grokking. |
| [Geometría de las representaciones](explorables/15-geometry-of-representations.html) | 15 | Arrastra un segmento a través de las regiones de una pequeña red ReLU, cambia la anchura, mira el recuento; dimensión intrínseca y CKA al lado. |
| [Aprendizaje autosupervisado y JEPA](explorables/16-self-supervised-and-jepa.html) | 16 | Entrena un JEPA 2D en directo y activa o desactiva el stop-grad, el codificador objetivo EMA y el término de varianza; reproduce las ejecuciones de colapso en CIFAR-10 y las sondas. |
| [Aprender de preferencias](explorables/17-learning-from-preferences.html) | 17 | Arrastra las puntuaciones de los elementos y mira las probabilidades de los pares, mueve β y mira la pérdida DPO de un par, lee respuestas antes y después del entrenamiento. |
| [Más allá de la atención](explorables/18-beyond-attention.html) | 18 | Avanza una caché KV y dos estados recurrentes token a token, y maneja una recurrencia de dos estados con sus decaimientos y su compuerta. |
| [Leyes de escala](explorables/19-scaling-laws.html) | 19 | Recorre las seis curvas reales, arrastra N y D sobre una superficie ajustada y lee la pérdida y el costo, mira qué tamaño gana con cada presupuesto. |
| [Aprendizaje en contexto](explorables/20-in-context-learning.html) | 20 | Coloca puntos y mira cómo la predicción de una red entrenada y la recta de mínimos cuadrados se mueven juntas; recorre las curvas de error y los prompts few-shot. |
| [Recuperación y memoria](explorables/21-retrieval-and-memory.html) | 21 | Escribe una pregunta y mira cómo BM25 y el coseno ordenan 200 párrafos lado a lado, con la parte de cada palabra en la puntuación BM25. |
| [Razonar en tiempo de prueba](explorables/22-reasoning-at-test-time.html) | 22 | Recorre las respuestas reales, ocho muestras por problema, mueve n y mira cómo cambian el voto y las curvas de exactitud. |
| [Compresión](explorables/23-compression.html) | 23 | Cuantiza un bloque de pesos reales con los bits y el tamaño de grupo que elijas y mira el histograma de error; mira lo que elimina la poda. |
| [Aprendizaje por refuerzo](explorables/24-reinforcement-learning.html) | 24 | Juega al bandido a mano contra las tres reglas, reproduce un episodio entrenado de CartPole, recorre las curvas y el recorte (clip). |
| [Modelos del mundo y planificación](explorables/25-world-models-and-planning.html) | 25 | Dibuja muros, coloca al agente y la meta, y mira cómo los dos planificadores eligen sus movimientos, con el camino que imagina cada uno. |
| [RL con un verificador](explorables/26-rl-with-a-checker.html) | 26 | Cambia las recompensas de un grupo y mira las ventajas de GRPO, Dr. GRPO y RLOO; reproduce el entrenamiento; mueve k y compara pass@k antes y después. |
| [La memoria como matriz](explorables/27-memory-as-a-matrix.html) | 27 | Escribe pares clave-valor en un estado que puedes ver y léelos de nuevo con cada regla; mira qué pares sobreviven, el recuerdo según el tamaño del estado y la memoria de dos modelos reales a medida que crece el contexto. |
| [Menos bits, desde el entrenamiento](explorables/28-fewer-bits-trained-in.html) | 28 | Compara pesos ternarios desde el entrenamiento con pesos float redondeados después, con el mismo tamaño de archivo; redondea las claves que un modelo real guardó en caché y mira lo que conserva la caché cuantizada de mlx-lm. |
| [Aprender algo nuevo sin perder lo viejo](explorables/29-learning-new-keeping-old.html) | 29 | Todas las ejecuciones en un solo diagrama de dispersión: el olvido frente a la ganancia en el texto nuevo o a la KL respecto al modelo de partida; la retropropagación simple perdiendo la capacidad de aprender; adónde va la memoria de un paso de LoRA. |
| [Aprender sin pasada hacia atrás](explorables/30-learning-without-a-backward-pass.html) | 30 | Entrena en directo cinco redes pequeñas, una regla cada una, lado a lado; lee lo que cada una añade a la memoria a medida que la red se hace más profunda y cómo el error de la codificación predictiva se desvanece capa a capa. |
| [Un modelo del mundo a partir de píxeles](explorables/31-world-model-from-pixels.html) | 31 | Coloca al agente y la meta, mira el costo del planificador por las habitaciones y cómo los caminos imaginados por CEM se estrechan ronda a ronda; activa los términos de PLDM en la cuadrícula del módulo 25. |
| [¿Es real la explicación?](explorables/32-is-the-explanation-real.html) | 32 | Recorre latentes de SAE y de transcodificadores con la neurona verdadera al lado de cada uno, en un modelo entrenado y en uno aleatorio; navega por un grafo de atribución y compáralo con ablaciones reales. |
| [Texto por eliminación de ruido](explorables/33-text-by-denoising.html) | 33 | Mira cómo una línea de Shakespeare se desenmascara paso a paso, mueve el control de 1 a 128 pasos, reproduce una línea con difusión por bloques y mira cuándo los datos repetidos permiten a la difusión superar a un modelo de izquierda a derecha. |
| [Los prompts como parámetros](explorables/34-prompts-as-parameters.html) | 34 | Recorre las diapositivas, predice la puntuación de prueba del mejor optimizador, reproduce cualquiera de las doce ejecuciones evento por evento y lee cada instrucción elegida con su puntuación por etiqueta. |
| [Evolución con un LLM como mutador](explorables/35-evolution-with-an-llm-mutator.html) | 35 | Recorre las diapositivas, predice cuántos contenedores usa la mejor regla evolucionada en las instancias reservadas, reproduce una ejecución prompt a prompt y empaqueta una instancia reservada con cuatro reglas lado a lado. |
| [Demostraciones que una máquina puede comprobar](explorables/36-proofs-a-machine-can-check.html) | 36 | Avanza por una demostración de Lean táctica a táctica, predice cuántos enunciados demuestran el modelo y las demostraciones de una línea, luego mueve los agentes y las tasas del modelo de stocks y flujos del enjambre y mira cómo se llena la biblioteca. |

### Cuestionarios

Cada uno de los treinta y seis módulos numerados, más los tres módulos de
Orígenes y el laboratorio puente 05½, incluye un **cuestionario de 10
preguntas**. Cada pregunta se basa en el código, las figuras y los números
medidos del propio módulo, con una explicación que aparece en cuanto respondes.
Empieza en [`quizzes/index.html`](quizzes/index.html), que lista los cuarenta y
muestra tu puntuación en cada uno. No se sube nada: respuestas y puntuaciones se
quedan en el `localStorage` de tu navegador, y cada cuestionario tiene un botón
para reiniciarlo. Una pregunta que fallas en cualquiera de ellos vuelve en una sola
lista, [Para repasar hoy](quizzes/review.html).

### Mapa del curso

El **mapa del curso** es un panel visual de todo el curso en una sola página:
una tarjeta por módulo con su figura más representativa, los resultados medidos
que ese módulo produjo de verdad y enlaces directos a su explorable y a su
cuestionario. Unas casillas de progreso te permiten marcar los módulos a medida
que los terminas; como los cuestionarios, se guardan en tu navegador y no se
suben a ningún sitio.

Léelo en línea en **<https://wynch.github.io/ml-course/map.html>**, o abre
`map.html` cuando sirvas la raíz del repositorio en local.

Regenéralo después de cambiar una figura o un número:

```bash
uv run tools/coursemap/build_map.py
```

La fuente de verdad es `tools/coursemap/template.html`: edita ese archivo, nunca
el `map.html` generado, que es la plantilla con cada figura de módulo incrustada
como URI data:. El mapa nació como un artifact puntual de claude.ai; la copia
publicada aquí en GitHub Pages es ahora la que se mantiene.

### Compañero de investigación

[`research/`](research/) contiene cuatro páginas que conectan el curso con la
investigación actual, todas construidas en torno a una pregunta: ¿*por qué*
funciona esto?

- **Hidden Patch** ([`research/index.html`](research/index.html)): dieciocho
  capítulos sobre aprendizaje predictivo y JEPA, colapso, sesgo implícito,
  generalización, interpretabilidad, razonamiento, modelos del mundo, eficiencia
  de la IA en el dispositivo y vida artificial, cada uno con laboratorios
  interactivos, tres ideas clave y un cuestionario.
- **The Why Atlas** ([`research/why-atlas.html`](research/why-atlas.html)):
  unas 85 personas y artículos enlazados a catorce preguntas de tipo "por qué".
- **Mapa del campo JEPA** ([`research/jepa-field-map.html`](research/jepa-field-map.html)):
  la literatura sobre JEPA, filtrable por tema.
- **Agenda de investigación de IA en el dispositivo** ([`research/agenda.html`](research/agenda.html)):
  once preguntas abiertas en las que una sola persona puede trabajar con un
  portátil o un teléfono, cada una con un primer experimento escrito antes de
  cualquier código y los artículos en los que se basa.

Son páginas HTML sencillas con fuentes alojadas en el propio sitio y sin
llamadas de red en tiempo de ejecución, y el lector las incluye, así que
funcionan sin conexión en `reader/research/`.

### Cien jugadas

[`moves/index.html`](moves/index.html) resume el campo en un solo scroll:
una nube de 420 puntos se va transformando a lo largo de cien jugadas, con una
tarjeta breve para cada una; la página está pensada primero para el teléfono. Es un solo
archivo HTML sin llamadas de red; toma prestadas las fuentes de las páginas de
investigación, y el lector lo incluye en `reader/moves/`.

### La casa del modelo

[`palace/index.html`](palace/index.html) es un palacio de la memoria del curso:
una casa que recorres, con una habitación por módulo y un objeto por idea clave.
Cada planta dice qué les pasa a los pesos, desde el viejo jardín hasta la torre.
No hace llamadas de red, y el lector la incluye en `reader/palace/`.

### Juegos

Nueve juegos pequeños en `games/`, cada uno construido sobre una idea de ML.
Primero juegas; cada nivel termina con una tarjeta breve que nombra la idea que
acabas de usar. Como los explorables, cada uno es un solo archivo HTML sin
dependencias ni llamadas de red. Tu progreso se queda en tu navegador. Abre la
lista en [`games/index.html`](games/index.html).

| Juego | Idea | Lo que haces |
|---|---|---|
| [Fog Golf](games/fog-golf.html) | Descenso de gradiente | Juega al golf en la niebla sintiendo solo la pendiente bajo la bola; elige la fuerza y luego añade momentum. |
| [Neuron Factory](games/neuron-factory.html) | Redes y parámetros | Construye un clasificador con neuronas y diales, con el menor número de diales, y luego deja que el modo "culpa" lo ajuste. |
| [Creature Trainer](games/creature-trainer.html) | Sobreajuste y doble descenso | Elige el tamaño de una criatura que ajusta curvas en el gimnasio y ponla a prueba con puntos nuevos en el mundo real. |
| [Border Desk](games/border-desk.html) | Clasificación y calibración | Sella pasaportes según una regla oculta, di lo seguro que estás y lee el informe del final del día. |
| [Reward Hacker](games/reward-hacker.html) | Aprendizaje por refuerzo | Escribe la recompensa de un agente de Q-learning y tapa cada resquicio que encuentre. |
| [Spotlight Heist](games/spotlight-heist.html) | Atención | Reparte la luz del foco desde la última palabra hacia las anteriores para descifrar el código. |
| [Expert Metro](games/expert-metro.html) | Mezcla de expertos | Envía a cada pasajero a dos de cuatro estaciones, mantén la carga equilibrada y luego entrena un enrutador. |
| [Neuron Detective](games/neuron-detective.html) | Interpretabilidad | Etiqueta ocho neuronas según lo que las activa y luego predice cómo se activan con un texto nuevo. |
| [Lab Tycoon](games/lab-tycoon.html) | Leyes de escala | Reparte cada presupuesto de cómputo entre el tamaño del modelo y los datos, y gana a los laboratorios rivales. |

---

## Construido sobre

Este curso se apoya en la
[plataforma de aprendizaje de Hugging Face](https://huggingface.co/learn),
gratuita y abierta. Cada ruta se nutre directamente de uno o varios de estos
cursos: profundiza allí cuando quieras. Para el catálogo completo, un mapa
módulo por módulo, las certificaciones y caminos sugeridos para continuar, más
una segunda parte con los mejores recursos gratuitos verificados *más allá* de
Hugging Face, desde explicaciones interactivas hasta cursos universitarios e
implementaciones comentadas, consulta **[RESOURCES.md](RESOURCES.md)**.

- **[LLM Course](https://huggingface.co/learn/llm-course)** — transformers, tokenizadores, `datasets` y fine-tuning.
- **[smol-course](https://huggingface.co/learn/smol-course)** — SmolLM3, TRL, LoRA y fine-tuning de modelos pequeños.
- **[Agents Course](https://huggingface.co/learn/agents-course)** — smolagents y patrones agénticos.
- **[MCP Course](https://huggingface.co/learn/mcp-course)** — el Model Context Protocol.
- **[Community Computer Vision Course](https://huggingface.co/learn/computer-vision-course)** — ViT y aprendizaje por transferencia en visión.
- **[Diffusion Course](https://huggingface.co/learn/diffusion-course)** — difusión por eliminación de ruido y `diffusers`.
- **[Deep RL Course](https://huggingface.co/learn/deep-rl-course)** — los fundamentos del aprendizaje por refuerzo.
- **[Open-Source AI Cookbook](https://huggingface.co/learn/cookbook)** — recetas prácticas, centradas en tareas.
