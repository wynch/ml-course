<!-- i18n: source=README.md sha256=8745b55e54a9 -->
# Módulo 00a — El perceptrón y los mínimos cuadrados

> Dos viejas ideas que nunca se fueron. Una pregunta *¿de qué lado de la
> recta?* y aprende admitiendo sus errores. La otra pregunta *¿a qué distancia?* y
> aprende minimizando una distancia. Los módulos siguientes minimizan una
> distancia, como los mínimos cuadrados, con muchas unidades apiladas en
> capas, parecidas a la unidad de umbral que es el perceptrón.

Este módulo abre la **Ruta 0 · Orígenes**. Es pequeño a propósito: 200 puntos,
tres pesos, cuentas que puedes hacer en papel. Lo que hace que merezca tu tiempo es
que sus dos algoritmos vienen con algo que el aprendizaje profundo moderno no tiene
casi nunca: una **demostración**. Vas a entrenar un perceptrón, contar sus errores,
calcular la cota que dice que no puede cometer más y ver los dos números en la
misma imagen. Luego chocarás con XOR, el límite que, cuando aún no se sabía
entrenar capas ocultas, contribuyó a estancar el campo hasta la retropropagación en
1986, y lo superarás con nueve parámetros.

**🕹 Interactivo:** [El perceptrón, un error a la vez](../../explorables/00a-perceptron.html) —
arrastra el margen, mira cómo salta la recta, reproduce la ejecución real de este
módulo y activa XOR para ver cómo la convergencia se vuelve un ciclo.

**✅ Cuestionario:** [10 preguntas](../../quizzes/00a.html) — ponte a prueba cuando las dos vías ya funcionen.

## Objetivos

Al terminar podrás:

- explicar una unidad de **McCulloch–Pitts** y cablear puertas lógicas a mano;
- implementar la **regla de Rosenblatt**, `w ← w + y·x`, y decir por qué termina;
- calcular el **radio R** y el **margen γ** de un conjunto de datos, evaluar la cota
  de errores de Novikoff `(R/γ)²` y luego medir lo holgada que es;
- resolver los **mínimos cuadrados** de dos formas, con las ecuaciones normales y
  con descenso de gradiente, y predecir la tasa de aprendizaje a partir de la cual
  la segunda explota;
- leer los mínimos cuadrados como una **proyección**: el residuo es perpendicular al
  espacio de columnas, y esa es toda la deducción;
- decir exactamente por qué el perceptrón **no puede** aprender XOR, y arreglarlo
  con una capa oculta;
- señalar cualquier línea del perceptrón en Zig y nombrar su equivalente en Python.

## Lo que verás

Aquí cada concepto produce una figura. Este módulo trae siete.

**Lógica sin aprendizaje.** Una unidad de McCulloch–Pitts se activa cuando
`w·x ≥ θ`. Elige `w` y `θ` a mano y obtienes una puerta lógica; el semiplano
sombreado es el conjunto de entradas que la activan. Sin datos, sin entrenamiento:
toda la inteligencia está en los números que eliges.

![Cuatro puertas de McCulloch-Pitts y sus rectas de umbral](figures/mcculloch_pitts.png)

**El perceptrón encuentra una recta que nadie le dio.** La misma arquitectura, pero
ahora los pesos salen de los datos: cada punto mal clasificado se suma a `w` (o se
le resta), y la recta gira. Doce actualizaciones con 200 puntos, y después no vuelve
a cometer un error.

![La recta de decisión del perceptrón tras 0, 1, 2, 4, 8 y 12 errores](figures/perceptron_evolution.png)

**La garantía, dibujada a escala.** La escalera verde azulada es lo que pasó de
verdad; la línea roja es el máximo que permite el teorema de Novikoff. La ejecución
usó el **8.6%** de la cota.

![Errores acumulados frente a la cota de Novikoff](figures/mistakes_vs_bound.png)

**Adivina primero.** Reduce a la mitad el margen, la distancia entre la recta y el
punto más cercano: la cota de Novikoff se multiplica por cuatro. ¿Y los errores
cometidos de verdad: también se multiplican por cuatro, más o menos se duplican o no
cambian? Elige una respuesta.

**Cómo se comporta la cota cuando estrechas el margen.** Nueve valores del margen ×
cinco semillas, con el entrenamiento repetido desde cero cada vez. La cota crece
como `1/γ²`: la pendiente log-log ajustada es −2.11. Los errores cometidos de verdad
crecen más o menos como `1/γ`, pendiente −1.00. Es un ajuste aproximado: en uno de
los valores, las cinco semillas difieren hasta 8× (de 6 a 47 errores con margen
0.07). Un teorema sobre el peor caso habla del peor caso; no predice lo que harán
tus datos.

![Errores observados y cota según el margen](figures/margin_sweep.png)

**Los mínimos cuadrados son un ángulo recto.** Con tres puntos de datos, `y` es un
vector en ℝ³ y el ajuste `ŷ = Xw*` es el punto más cercano del plano que generan las
columnas de `X`. El residuo es lo que sobra, y es perpendicular a ese plano: eso
*son* las ecuaciones normales, escritas de otra manera.

![La geometría de proyección de los mínimos cuadrados](figures/lstsq_projection.png)

**La misma respuesta, caminando hasta ella en vez de resolverla.** Izquierda: el
descenso de gradiente baja poco a poco por el cuenco de la pérdida hacia el punto que
las ecuaciones normales dan en un solo paso. Derecha: el exceso de pérdida en escala
logarítmica, una línea por tasa de aprendizaje. Por encima de `2/λ_max = 0.344`,
exactamente el mismo código diverge.

![Descenso de gradiente sobre las curvas de nivel de la pérdida de mínimos cuadrados](figures/lstsq_gd_contour.png)

**El muro.** Cuatro puntos, y ninguna recta del mundo acierta más de tres. El
perceptrón responde dando vueltas para siempre: sus pesos vuelven exactamente al
punto de partida cada cuatro actualizaciones. Una sola capa oculta de dos unidades
tanh, nueve parámetros en total, curva el plano y el problema desaparece.

![XOR: ninguna recta sirve, el perceptrón da vueltas, un MLP diminuto lo resuelve](figures/xor_wall.png)

## La teoría en un minuto: por qué se detiene el perceptrón

Añade una constante 1 al final de cada punto, y así el sesgo es un peso más:
`x = [x₁, x₂, 1]`. Supón que un vector unitario `u` (de longitud 1) separa los datos
con margen `γ`: el margen es la menor distancia de un punto a la frontera `u·x = 0`,
así que `yᵢ·(u·xᵢ) ≥ γ` para cada punto. Sea `R = max‖xᵢ‖`. Empieza en `w = 0` y
actualiza solo cuando hay un error.

Cada actualización hace dos cosas a la vez:

- **alinea `w` con `u`.** Con cada error, `u·w` crece en
  `y·(u·x) ≥ γ`. Después de `m` errores, `u·w ≥ mγ`.
- **apenas alarga `w`.** `‖w + yx‖² = ‖w‖² + 2y(w·x) + ‖x‖² ≤ ‖w‖² + R²`,
  porque `y(w·x) ≤ 0` es justo lo que hizo que fuera un error. Después de `m` errores,
  `‖w‖ ≤ R√m`.

Pero `u·w ≤ ‖w‖` para un `u` unitario, así que `mγ ≤ R√m`, así que **`m ≤ (R/γ)²`**.
La cuenta no puede crecer para siempre, así que los errores tienen que acabarse. Esa
es la demostración de Novikoff de 1962 en cinco líneas, y lo único que necesita es
que exista un separador.

```mermaid
flowchart LR
    A["a mistake on xᵢ"] --> B["w ← w + yᵢxᵢ"]
    B --> C["u·w grows by ≥ γ<br/>(progress toward the answer)"]
    B --> D["‖w‖² grows by ≤ R²<br/>(bounded, because it was a mistake)"]
    C --> E["mγ ≤ ‖w‖ ≤ R√m"]
    D --> E
    E --> F["m ≤ (R/γ)²<br/>the mistakes must run out"]
```

Dos advertencias honestas que el módulo te pone delante:

1. **γ no sale gratis.** El mayor margen que puede lograr un separador es la
   distancia del origen a la envolvente convexa de los puntos `yᵢ·xᵢ` (la envolvente
   es el conjunto de todos sus promedios ponderados): un problema de optimización de
   verdad. `src/perceptron/rosenblatt.py` lo resuelve con Frank–Wolfe en veinte
   líneas: cada paso avanza hacia el vértice de la envolvente que apunta cuesta
   abajo con más pendiente desde el punto donde está. Reporta un *intervalo*, dos números que
   encierran el verdadero γ\*: el margen que logra su recta actual, por debajo de
   γ\*, y la distancia a la envolvente, por encima. Para el conjunto de datos
   principal, el intervalo mide 2.5·10⁻⁴ de ancho.
2. **La cota no dice nada cuando no existe un separador.** Entonces γ = 0, así que la
   cota `(R/γ)²` es infinita: no dice nada, y esa es precisamente la situación de
   XOR.

## Los números de este módulo

Todo lo que sigue lo produjeron los scripts de `python/scripts/`; cada uno escribe
además un archivo JSON junto al código, para que la vía Zig, las pruebas y el
explorable puedan compararse con él.

| magnitud | valor | dónde |
|---|---|---|
| conjunto de datos | 200 puntos, margen geométrico ≥ 0.35, semilla 1958 | `src/perceptron/data.py` |
| pesos finales | `[4.611830, 6.361736, −2.0]` | `run_perceptron.json` |
| errores | **12** en 3 épocas (11 · 1 · 0) | `run_perceptron.json` |
| exactitud | 100% | — |
| radio R | 4.169359 | aumentado, `max‖[x,1]‖` |
| margen γ | 0.352921 (cota de la envolvente 0.353170) | Frank–Wolfe |
| cota de Novikoff | **139.57**; la ejecución usó el 8.60% | `(R/γ)²` |
| mínimos cuadrados | ordenada en el origen −0.639556, pendiente +1.714142 | `run_least_squares.json` |
| ecuaciones normales y descenso de gradiente | coinciden hasta `1.8e−15` (400 pasos, tasa 0.05) | — |
| ortogonalidad `max\|Xᵀr\|` | `1.5e−13` | cero de máquina |
| límite de estabilidad del descenso de gradiente | 0.343976 | `2/λ_max` |
| XOR: mejor recta posible | **75%** de 4 puntos | búsqueda exhaustiva |
| XOR: MLP diminuto | 9 parámetros, 4/4 correctos, pérdida `2.5e−32` | `run_xor.json` |

## Recorrido práctico (vía Python)

Todo está en `python/`, un proyecto de `uv`. Primero muévete ahí:

```bash
cd modules/00a-perceptron/python
```

Cablea a mano la neurona de 1943 y confirma que dos capas de esas neuronas forman XOR:

```bash
uv run scripts/mcculloch_pitts.py
```

Entrena el perceptrón, cuenta los errores y calcula la cota que no puede superar:

```bash
uv run scripts/train_perceptron.py
```

Estrecha el margen de nueve maneras y mira cómo se mueven las dos curvas:

```bash
uv run scripts/margin_sweep.py
```

Ajusta la misma recta resolviendo y descendiendo, y dibuja la proyección:

```bash
uv run scripts/least_squares.py
```

Choca con el muro y luego supéralo:

```bash
uv run scripts/xor_wall.py
```

Comprueba cada afirmación con una implementación independiente (los solvers de
numpy, el `Perceptron` de scikit-learn, gradientes por diferencias finitas):

```bash
uv run pytest -q
```

La biblioteca en sí es pequeña y vale la pena leerla de principio a fin:

- `python/src/perceptron/mp_neuron.py` — lógica de umbral, sin aprendizaje
- `python/src/perceptron/rosenblatt.py` — la regla, la traza de errores, R, γ, la cota
- `python/src/perceptron/lstsq.py` — ecuaciones normales, descenso de gradiente, la geometría de la proyección
- `python/src/perceptron/mlp.py` — tanh 2→2→1, pasada hacia delante y pasada hacia atrás en nueve líneas
- `python/src/perceptron/data.py` — todos los conjuntos de datos del módulo, con su semilla

## La vía Zig

El mismo perceptrón en Zig 0.16: 157 líneas de algoritmo más 112 de programa
principal y pruebas, entrenado con *exactamente los mismos* 200 puntos. Como el
algoritmo no tiene tasa de aprendizaje, no baraja los datos y empieza en `w = 0`, las
dos vías no deberían quedar solo cerca: deberían coincidir bit a bit. Y coinciden:
`max |Δw| = 0.000e0`, los mismos 12 errores, las mismas 3 épocas.

`python/scripts/gen_zig_data.py` escribe `zig/data.zig`, que lleva tanto los puntos
como las respuestas de la vía Python, para que `main.zig` pueda verificar la paridad
al ejecutarse.

```bash
uv run scripts/gen_zig_data.py    # optional — a copy is committed
cd ../zig && zig run main.zig
```

O con el script de build, que también tiene un paso de pruebas:

```bash
zig build run
zig build test
```

Tres cosas que Zig hace explícitas y Python esconde:

- **el punto aumentado es un valor, no una vista.** `augment` devuelve un `[3]f64`
  por valor; no hay array que asignar ni fila compartida por referencia.
- **el historial de instantáneas es la única asignación de memoria del programa.** Usa
  la forma de `ArrayList` de la 0.16: `.empty` para crearlo, y cada método que lo hace
  crecer recibe el asignador de memoria como primer argumento, así que la lista no
  guarda ningún asignador.
- **el solver del margen no asigna nada de memoria.** El punto actual de Frank–Wolfe
  son tres floats en la pila; la "envolvente convexa" nunca existe como estructura de
  datos.

Archivos:

- `zig/perceptron.zig` — la regla, el radio, el margen con Frank–Wolfe, la cota
- `zig/main.zig` — el entrenamiento, el informe, las aserciones de paridad, tres pruebas
- `zig/data.zig` — generado: los puntos más las respuestas de Python
- `zig/build.zig` — los pasos `run` y `test`

La salida también cronometra las dos fases con `std.Io.Timestamp`. En un build de
depuración, entrenar con 200 puntos durante 3 épocas termina en bastante menos de un
milisegundo, mientras que el cálculo del margen, de 20 000 iteraciones, tarda decenas
de milisegundos: dos órdenes de magnitud más. Demostrar la garantía cuesta mucho más
que ganársela.

## Ejercicios

Los esqueletos están en `exercises/` (busca `# TODO(you):`) y las respuestas
verificadas en `solutions/`. Ejecútalos desde el directorio `python/`, por ejemplo
`uv run ../exercises/ex1_pocket.py`.

1. **`ex1_pocket.py`** — invierte el 6% de las etiquetas y la garantía desaparece: el
   perceptrón hace 1959 actualizaciones en 60 épocas y nunca se asienta. Implementa el
   **algoritmo pocket** ("del bolsillo": quedarte con los mejores pesos que has visto)
   y recupera un 94.0% de exactitud, lo mejor que logra una recta con estas etiquetas
   (el script lo comprueba con una búsqueda exhaustiva: cada orden de los puntos a lo
   largo de una dirección, y cada corte).
2. **`ex2_ridge.py`** — añade una característica (feature) casi duplicada
   (κ(XᵀX) ≈ 9.3·10⁶) y mira cómo las ecuaciones normales producen coeficientes de
   `+21.5` y `−19.9` que se cancelan. Implementa la regresión **ridge**,
   `(XᵀX + λI)w = Xᵀy`, y mira cómo caen a cerca de `+0.83` cada uno mientras el MSE
   (error cuadrático medio) de entrenamiento pasa de `0.31956` a `0.32029`: se mueve
   el cuarto decimal, y `‖w‖` queda dividida por veinte (de 29.3 a 1.41,
   con el término independiente incluido).
3. **`ex3_margin_bound.py`** — implementa tú mismo `radius` y el `max_margin` de
   Frank–Wolfe, luego verifica que la cota se cumple en ocho conjuntos de datos y
   reporta qué fracción de la garantía usó cada ejecución (va del 0.8% al 14.5%).

## Punto de control: ahora deberías poder…

- [ ] cablear una puerta de McCulloch–Pitts eligiendo los pesos y un umbral;
- [ ] escribir de memoria la regla de actualización del perceptrón y explicar por qué
      el sesgo es solo una característica que siempre vale 1;
- [ ] esbozar la demostración de Novikoff: una cantidad crece al menos linealmente, la
      otra como mucho como una raíz cuadrada;
- [ ] calcular R y γ para un conjunto de datos y evaluar `(R/γ)²`;
- [ ] decir por qué la cota era 139.57 mientras que la ejecución cometió 12 errores,
      sin dar por malo ninguno de los dos números;
- [ ] deducir las ecuaciones normales a partir de "el residuo es ortogonal al espacio
      de columnas";
- [ ] predecir la tasa de aprendizaje a partir de la cual el descenso de gradiente
      diverge en una cuadrática;
- [ ] explicar el obstáculo de XOR en una frase y nombrar el arreglo.

## Dónde reaparece esto

La unidad de umbral del perceptrón es la **neurona** de la red que entrenaste en el
[módulo 02](../02-neural-networks/README.md): el mismo `w·x + b`, con el escalón
brusco cambiado por algo diferenciable para que los gradientes puedan fluir. El arreglo
de XOR que ves aquí, una capa oculta de dos unidades tanh, es literalmente la red del
módulo 02 con menos anchura. Los mínimos cuadrados ponen la otra mitad: una
**pérdida diferenciable**, de las que tienen un gradiente que el
[módulo 01](../01-autograd/README.md) calcula automáticamente, y por cuya pendiente el
explorable del módulo 01 te deja hacer rodar una bola. El módulo 01, por su parte,
entrena con la pérdida bisagra (hinge), `max(0, 1 − y·score)`. En una cuadrática, el
límite de estabilidad `2/λ_max` que mediste aquí es un muro infranqueable, y es una de
las razones por las que la tasa de aprendizaje exige cuidado, en el módulo 02 y en cada
fine-tuning (ajuste fino) del [módulo 06](../06-fine-tuning/README.md). Las redes
neuronales no son cuadráticas: su curvatura cambia mientras entrenan, y el descenso de
gradiente con el conjunto completo como lote se asienta donde la curvatura más fuerte
queda justo en `2/lr`, el "edge of stability" (el borde de la estabilidad; Cohen et
al., 2021), en vez de explotar. Cohen et al. (2025) modelan la trayectoria promedio de
esas ejecuciones. El [módulo 14](../14-how-training-finds-a-solution/README.md) retoma
este tema. Y el margen, la cantidad que hizo funcionar toda la garantía, vuelve como el
objeto que se maximiza en el [módulo 00c](../00c-kernels-hopfield/README.md), donde las
máquinas de vectores de soporte dejan de conformarse con cualquier separador.

## Siguiente

Continúa en la ruta 0 con el [módulo 00b](../00b-bayes-knn-pca/README.md):
probabilidad, vecinos, vectores propios y clústeres. O vuelve al recorrido principal en
el [módulo 04](../04-attention-transformer/README.md).

## Fuentes

- F. Rosenblatt, *The Perceptron: A Probabilistic Model for Information Storage
  and Organization in the Brain* (1958), Psychological Review 65(6) —
  <https://doi.org/10.1037/h0042519>
- W. McCulloch y W. Pitts, *A Logical Calculus of the Ideas Immanent in
  Nervous Activity* (1943), Bulletin of Mathematical Biophysics 5 —
  <https://doi.org/10.1007/BF02478259>
- A. Novikoff, *On Convergence Proofs for Perceptrons* (1962) — la cota de errores que
  mide este módulo.
- M. Minsky y S. Papert, *Perceptrons* (1969) — el obstáculo de XOR, enunciado con toda
  generalidad.
- S. Gallant, *Perceptron-Based Learning Algorithms* (1990), IEEE Transactions on
  Neural Networks 1(2) — el algoritmo pocket del ejercicio 1.
- M. Frank y P. Wolfe, *An Algorithm for Quadratic Programming* (1956) — el método que
  se usa aquí para calcular γ con honestidad.
- J. Cohen, S. Kaur, Y. Li, J. Z. Kolter y A. Talwalkar, *Gradient Descent on
  Neural Networks Typically Occurs at the Edge of Stability* (ICLR 2021),
  arXiv:2103.00065 — <https://arxiv.org/abs/2103.00065>
- J. Cohen, A. Damian, A. Talwalkar, J. Z. Kolter y J. D. Lee, *Understanding
  Optimization in Deep Learning with Central Flows* (ICLR 2025),
  arXiv:2410.24206 — <https://arxiv.org/abs/2410.24206>
- Lectura recomendada: Anil Ananthaswamy, *Why Machines Learn: The Elegant Math
  Behind Modern AI* (Dutton, 2024) — los capítulos sobre el perceptrón y su regla de
  aprendizaje, y sobre los mínimos cuadrados y las ecuaciones normales, cuentan
  en forma de relato la historia que hay detrás de este módulo.
