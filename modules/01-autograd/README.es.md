<!-- i18n: source=README.md sha256=afb1d8da2d61 -->
# Módulo 01 — Autograd desde cero

> La única idea que hay debajo de toda red neuronal: construir un grafo de
> operaciones diminutas y dejar que los gradientes lo recorran **hacia atrás**.
> Entiende esto y el resto del aprendizaje profundo es contabilidad.

En este módulo construyes un **motor de diferenciación automática escalar**: un
tipo `Value` que registra cada `+`, `*`, `tanh`, `exp`, `pow`, `relu` que le
aplicas y luego deriva toda la expresión con una sola llamada a `backward()`.
Encima construyes un MLP pequeño (un perceptrón multicapa: capas de neuronas,
cada neurona, una suma ponderada que pasa por una no linealidad como tanh) y lo
entrenas para clasificar el conjunto de datos two-moons (dos semicírculos de
puntos en 2D, encajados uno en el otro) hasta un 100% de exactitud en sus 100 puntos de entrenamiento
(aquí no hay conjunto reservado; el módulo 02 añade uno). Después lo haces
**otra vez en Zig**, para ver el mismo algoritmo con toda su gestión de memoria
y de propiedad a la vista.

La **Ruta 1 · Fundamentos** pregunta: *¿Cómo aprende una máquina a partir de ejemplos, y cómo se convierte el texto en números de los que pueda aprender?*
Este módulo construye el gradiente con el que aprende cada modelo del curso;
[el módulo 02](../02-neural-networks/README.md) lo usa para entrenar una red
entera con imágenes reales, evaluada con datos que nunca vio;
[el módulo 03](../03-tokenization/README.md) convierte el texto en los ids
enteros de los que un modelo puede aprender.

Es una reconstrucción desde cero de
[micrograd](https://github.com/karpathy/micrograd) de Karpathy, ampliada con una
segunda vía en otro lenguaje y un enfoque que empieza por lo visual.

**🕹 Interactivo:** [Descenso de gradiente y retropropagación](../../explorables/01-gradient-descent.html) —
haz rodar una bola por una superficie de pérdida con la tasa de aprendizaje que
elijas, y luego recorre paso a paso la pasada hacia delante y la pasada hacia
atrás del grafo de cómputo de este módulo en tu navegador.

**✅ Cuestionario:** [10 preguntas](../../quizzes/01.html) — ponte a prueba cuando `backward()` funcione.

## Objetivos

Al terminar podrás:

- explicar la diferenciación automática en modo inverso como **paso de mensajes en un grafo**;
- implementar la pasada hacia atrás de `+`, `*`, `pow`, `exp`, `tanh`, `relu`;
- hacer una **ordenación topológica** y entender por qué hace falta el orden inverso;
- **comprobar numéricamente los gradientes** de un motor y detectar una derivada errónea;
- entrenar hasta la convergencia un MLP hecho desde cero y leer su **frontera de decisión**;
- relacionar cada línea del motor en Python con su equivalente en Zig.

## Lo que verás

Cada concepto de este curso produce una figura que puedes mirar. Este módulo trae cuatro.

**Adivina primero.** Toma una neurona, `o = tanh(x1*w1 + x2*w2 + b)`, con `x2 = 0` y
`w2 = 1`. Mueve un poco `x2`; déjalo como estaba; luego mueve `w2`. ¿Cuál de los dos
cambios deja `o` exactamente donde estaba? Elige uno.

**Un grafo de cómputo, con los valores de la pasada hacia delante (azul) y los gradientes (rojo).**
Una neurona tanh, `o = tanh(x1*w1 + x2*w2 + b)`, después de `backward()`. Léelo
de derecha a izquierda para ver cómo el gradiente fluye desde la salida hasta
cada entrada.

![Grafo de cómputo con valores y gradientes](figures/computation_graph.png)

El gradiente de un nodo dice cuánto se mueve `o` cuando mueves un poco ese nodo. El de
`w2` es 0: este peso solo llega a `o` multiplicado por `x2`, y `x2` es 0.

**La pérdida de entrenamiento**, que baja a medida que el MLP aprende make_moons:

![Curva de la pérdida de entrenamiento](figures/loss_curve.png)

**La frontera de decisión** que traza la red entrenada, con las dos lunas
entrelazadas bien separadas:

![Frontera de decisión sobre make_moons](figures/decision_boundary.png)

**Una comprobación de gradientes**: los gradientes analíticos (de `backward()`)
frente a las estimaciones numéricas por diferencias finitas. Coinciden hasta
~1e-10, y así es como *sabes* que el motor es correcto:

![Comprobación de gradientes, analíticos frente a numéricos](figures/grad_check.png)

## La teoría en un minuto: la regla de la cadena como paso de mensajes

Una expresión es un grafo dirigido acíclico. Cada nodo guarda un valor (la
pasada **hacia delante**) y, cuando ejecutamos la pasada **hacia atrás**, un
gradiente `∂(output)/∂(node)`.

La retropropagación es una sola regla aplicada en todas partes: un nodo toma el
gradiente que le llega de su salida, lo multiplica por su propia **derivada
local** y suma el resultado en cada una de sus entradas. Hazlo en orden
topológico inverso, cada consumidor antes que su productor, y el gradiente de
cada nodo estará completo cuando le toque pasar sus mensajes.

Dos términos. Un **grafo dirigido acíclico (DAG)** es un grafo cuyas flechas
nunca vuelven al punto de partida. Una **ordenación topológica** enumera sus
nodos de modo que cada nodo va después de todos los nodos de los que lee;
recorrer esa lista al revés visita cada consumidor antes que su productor.

El grafo de abajo es la neurona de la figura, con entradas `x1 = 2`, `w1 = −3`,
`x2 = 0`, `w2 = 1`, `b = 6.8814`. Entonces `n = 0.8814`, `o = tanh(n) = 0.7071`, y
la derivada local de tanh es `1 − o² = 0.5`.

```mermaid
flowchart RL
    O["o = tanh(n)<br/>grad = 1.0"] -->|"× (1 − o²)"| N["n<br/>grad = 0.5"]
    N -->|"× 1"| S["x1·w1 + x2·w2<br/>grad = 0.5"]
    N -->|"× 1"| B["b<br/>grad = 0.5"]
    S -->|"× 1"| P1["x1·w1<br/>grad = 0.5"]
    S -->|"× 1"| P2["x2·w2<br/>grad = 0.5"]
    P1 -->|"× w1"| X1["x1<br/>grad = −1.5"]
    P1 -->|"× x1"| W1["w1<br/>grad = 1.0"]
    P2 -->|"× w2"| X2["x2<br/>grad = 0.5"]
    P2 -->|"× x2"| W2["w2<br/>grad = 0.0"]
```

Cada flecha significa "multiplica el gradiente que llega por esta derivada
local". Ese es todo el algoritmo. Una deducción completa, en paralelo en Python
**y** en Zig, está en [ALGORITHM.md](ALGORITHM.md).

### Para qué sirve el gradiente

La red que entrenas más abajo separa puntos en dos clases, etiquetadas −1 y +1,
y la pérdida es la **pérdida
bisagra** (hinge, de margen máximo): cada punto cuesta `max(0, 1 − y·score)`, así
que deja de costar en cuanto queda del lado correcto con un margen de 1. La
exactitud que se imprime en cada paso se mide sobre los puntos de entrenamiento,
antes de la actualización de ese paso.

Lo que hace un paso de entrenamiento: la pérdida puntúa las predicciones
actuales, `backward()` da a cada peso su gradiente y cada peso da un pequeño
paso cuesta abajo, `w ← w − lr · grad`. La **tasa de aprendizaje** `lr` fija el
tamaño de ese paso; en `train_moons.py` se reduce a medida que avanza el
entrenamiento. (El [módulo 00a](../00a-perceptron/README.md), de la ruta opcional
Orígenes, después del módulo 03, trata el descenso de gradiente con más detalle).

## Recorrido práctico (vía Python)

Todo está en `python/`, un proyecto `uv`. Primero entra ahí:

```bash
cd modules/01-autograd/python
```

Dibuja el grafo de cómputo de arriba (con valores **y** gradientes anotados). Si
el binario `dot` de graphviz está instalado, se usa; si no, el grafo se dibuja
solo con matplotlib, sin ningún paquete del sistema:

```bash
uv run scripts/computation_graph.py
```

Entrena el MLP con make_moons y genera las figuras de la curva de pérdida y de la
frontera de decisión.

```bash
uv run scripts/train_moons.py
```

Convéncete de que los gradientes son correctos comparándolos con **diferencias
finitas**: mueve una entrada un `ε` diminuto en cada sentido y mide cuánto cambia
la salida, `(f(x+ε) − f(x−ε)) / 2ε`. Eso no requiere cálculo diferencial, así
que es una comprobación independiente:

```bash
uv run scripts/grad_check.py
```

El motor es pequeño y vale la pena leerlo de principio a fin:

- `python/src/micrograd/engine.py` — la clase `Value` y `backward()`
- `python/src/micrograd/nn.py` — `Neuron`, `Layer`, `MLP` construidos sobre `Value`
- `python/src/micrograd/draw.py` — el renderizador del grafo (graphviz o matplotlib)

## La vía Zig

El mismo motor escalar, reescrito en Zig 0.16. Donde Python asocia una
*clausura* (closure) a cada nodo, Zig guarda la operación como un enum `Op` y los
hijos como índices de un array, y la pasada hacia atrás es un solo `switch`. Los
nodos viven en un único `ArrayList` respaldado por una arena, que se reutiliza
entre pasos de entrenamiento. Lee [ALGORITHM.md](ALGORITHM.md) para la
comparación línea por línea.

Las dos vías usan el mismo generador (`make_moons`, ruido 0.1, semilla 1337),
pero la vía Zig usa una muestra y una red más pequeñas: 40 puntos y un MLP
2→8→1, frente a 100 puntos y 2→16→16→1 en Python. `python/scripts/gen_zig_data.py`
escribe los 40 puntos en `zig/moons_data.zig` como un array de Zig.

Regenera el conjunto de datos compartido (opcional: ya hay una copia en el repositorio):

```bash
uv run scripts/gen_zig_data.py
```

Luego entrena el MLP en Zig e imprime su tabla de pérdidas (ejecútalo desde el directorio `zig/`):

```bash
cd ../zig && zig run main.zig
```

O con el script de build:

```bash
zig build run
```

Verás subir la exactitud de ~43% a ~95% en la muestra de 40 puntos:

- `zig/engine.zig` — `Engine`, `Node`, las operaciones y el `backward()` topológico
- `zig/nn.zig` — el MLP con parámetros persistentes
- `zig/main.zig` — el bucle de entrenamiento y la tabla de pérdidas
- `zig/build.zig` — un build mínimo con un paso `run`

## Ejercicios

Los esqueletos están en `exercises/` (busca `# TODO(you):`) y las respuestas
completas en `solutions/`. Ejecútalos desde el directorio `python/`, por ejemplo
`uv run ../exercises/ex1_exp_pow.py`.

1. **`ex1_exp_pow.py`** — el motor tiene las pasadas hacia delante de `exp` y
   `pow`, pero no la pasada hacia atrás. Escribe las dos clausuras `_backward`;
   una comprobación de gradientes incorporada te dice cuándo están bien.
2. **`ex2_relu.py`** — implementa una operación `relu` (hacia delante + hacia
   atrás), cambia la no linealidad de la red a ReLU y vuelve a entrenarla con
   make_moons.
3. **`ex3_gradcheck.py`** — una operación de `exercises/buggy_engine.py` tiene
   una pasada hacia atrás errónea. Escribe un comprobador numérico de gradientes
   y deja que señale la operación culpable. (Sin mirar: deja que las matemáticas
   la encuentren).

## Punto de control: ahora deberías poder…

- [ ] dibujar un grafo de cómputo y anotar en cada nodo su valor y su gradiente;
- [ ] implementar `backward()` para una operación nueva escribiendo su derivada local;
- [ ] explicar por qué la pasada hacia atrás recorre el grafo en **orden topológico inverso**;
- [ ] comprobar los gradientes de un motor e interpretar una discrepancia;
- [ ] entrenar un MLP con autograd escalar para separar make_moons y dibujar su frontera;
- [ ] leer el motor en Zig y señalar la línea que corresponde a cualquier línea de Python.

## Siguiente

Acabas de construir la maquinaria que PyTorch y JAX escalan a miles de millones
de parámetros. El [módulo 02](../02-neural-networks/README.md) pasa de escalares
a matrices: la misma pasada hacia atrás, escrita a mano para capas enteras y
entrenada con imágenes reales y un conjunto reservado. Para una visión más amplia
de adónde lleva esto, el **Hugging Face LLM Course, Chapter 1** es un buen
compañero: <https://huggingface.co/learn/llm-course/chapter1>.

Referencia de este módulo: el
[micrograd](https://github.com/karpathy/micrograd) original de Karpathy.
