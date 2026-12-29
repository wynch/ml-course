<!-- i18n: source=README.md sha256=76f871d6f151 -->
# Módulo 14: Cómo el entrenamiento encuentra una solución

El módulo 02 escribió SGD y Adam a mano; los módulos posteriores llaman a un
optimizador y siguen adelante. Este observa lo que hace el optimizador: lo rápido que
cada tipo baja por una pérdida, cómo la tasa de aprendizaje y su planificación cambian
la respuesta, qué aspecto tiene la pérdida alrededor del punto donde el entrenamiento
se detiene, y un caso en el que la respuesta llega mucho después de que la pérdida de
entrenamiento diga que ya está.

**Ruta 5 · Cómo funciona el aprendizaje** pregunta: *¿Qué le hace el entrenamiento a una
red, y cuánto cuesta?* Este módulo observa cómo el optimizador encuentra una solución; el
módulo 15 mide la forma que deja una red entrenada; el módulo 16 entrena un codificador
sin etiquetas y muestra cómo puede colapsar; el módulo 29 mide lo que un modelo olvida
cuando aprende algo nuevo; el módulo 30 mide lo que la retropropagación cuesta en
memoria, y lo que devuelven las reglas que solo van hacia delante y las reglas locales.

Este módulo tiene cuatro secciones, cada una con una figura y los números al lado:

1. **Optimizadores en pérdidas de juguete**: SGD, momentum (inercia) y Adam en dos pérdidas 2-D, pasos hasta una pérdida < 10⁻³.
2. **Los mismos tres en el MLP del módulo 02**: cuatro tasas de aprendizaje cada uno, constante frente a warmup + coseno; después, al estilo de Hugging Face.
3. **La pérdida alrededor de una red entrenada**: cortes 1-D y 2-D y el mayor valor propio del hessiano, lote (batch) pequeño frente a grande.
4. **Grokking**: suma mod 97, weight decay (decaimiento de pesos) 1.0 frente a 0.

Cada número de este README sale de un archivo JSON de [`results/`](results/), escrito
por el script que lo midió.

Este es el primer módulo de la ruta 5, **Cómo funciona el aprendizaje**. Después, el
[módulo 15](../15-geometry-of-representations/README.md) mide la forma que deja una red
entrenada: regiones lineales, dimensión intrínseca y CKA.

**🕹 Interactivo:** [Cómo el entrenamiento encuentra una solución](../../explorables/14-how-training-finds-a-solution.html):
pon a competir los tres optimizadores en una pérdida 2-D desde cualquier punto de
partida, con cualquier tasa; explora la rejilla de tasas de aprendizaje; reproduce
las curvas del grokking paso a paso.

**✅ Cuestionario:** [10 preguntas](../../quizzes/14.html): ponte a prueba cuando hayas ejecutado los cinco scripts.

## Objetivos

Al terminar podrás:

- escribir SGD, momentum y Adam como reglas de actualización, y decir qué añade cada uno;
- decir por qué la mejor tasa de aprendizaje depende del optimizador, y leer un barrido de tasas de aprendizaje;
- escribir un warmup lineal con decaimiento coseno, y configurarlo en `transformers`;
- cortar una superficie de pérdida a lo largo de direcciones normalizadas por filtro;
- calcular el mayor valor propio del hessiano a partir de productos hessiano-vector, y decir qué te dice y qué no;
- ejecutar el grokking y decir qué cambió el weight decay en esta ejecución.

## Preparación

Necesitas FashionMNIST, del módulo 02; no se descarga ningún modelo. Cada script tarda
menos de cinco minutos en un portátil de 16 GB y limita su propia memoria. Puedes leer
la lección sin ejecutar nada. Qué instalar, los tiempos y el pico de memoria están al
principio de [Ejecútalo](#ejecútalo); cómo funciona el límite y una comprobación de MPS
frente a CPU están en las [notas de laboratorio](#notas-de-laboratorio).

## 1 · Optimizadores en pérdidas de juguete

Tres reglas de actualización, para un vector de parámetros p y su gradiente g:

```
SGD        p ← p − lr·g
momentum   v ← 0.9·v + g;            p ← p − lr·v
Adam       m ← β₁·m + (1 − β₁)·g;    s ← β₂·s + (1 − β₂)·g²     # β₁ = 0.9, β₂ = 0.999
           p ← p − lr · m̂ / (√ŝ + 10⁻⁸)   # m̂ = m / (1 − β₁ᵗ), ŝ = s / (1 − β₂ᵗ), t = step count
```

El momentum lleva una suma acumulada de los gradientes pasados, así que los
pasos que coinciden se suman y los que cambian de signo se cancelan. Adam divide el paso
de cada coordenada por el tamaño de sus gradientes recientes, así que todas las
coordenadas avanzan más o menos al mismo ritmo.
(Kingma y Ba, [Adam](https://arxiv.org/abs/1412.6980), 2014.)

`src/optim_toy.py` escribe los tres en NumPy y los ejecuta en dos pérdidas:

- **un cuenco inclinado**: una cuadrática 25 veces más empinada a lo ancho que a lo
  largo, girada 30° para que sus ejes no coincidan con ninguna coordenada (un cuenco
  alineado con los ejes favorecería el escalado por coordenada de Adam); inicio
  (−1.6, 1.4);
- **Rosenbrock**: (1 − x)² + 100 (y − x²)², un valle curvo con su mínimo en (1, 1);
  inicio (−1.2, 1).

Cada optimizador se ejecuta con 37 tasas de aprendizaje, de 10⁻⁴ a 10^0.5, separadas por
un factor de 10^0.125, y contamos los pasos hasta que la pérdida baja por primera vez de
10⁻³, con un tope de 10 000. No hay lotes, así que aquí "SGD" es simple descenso de
gradiente.

![Trayectorias de los tres optimizadores con sus mejores tasas, y pasos hasta el objetivo con cada tasa](figures/optim_toy.png)

| | Cuenco: mejor tasa | Cuenco: pasos | Cuenco: tasas que llegan | Rosenbrock: mejor tasa | Rosenbrock: pasos | Rosenbrock: tasas que llegan |
|---|---|---|---|---|---|---|
| SGD | 0.075 | 43 | 20 de 37 | 0.0018 | 3,660 | 4 de 37 |
| momentum | 0.013 | 18 | 26 de 37 | 0.0032 | 164 | 13 de 37 |
| Adam | 1.78 | 31 | 32 de 37 | 1.33 | 182 | 29 de 37 |

En Rosenbrock, momentum y Adam necesitan unas 20 veces menos pasos que el descenso de
gradiente con su mejor tasa. En el cuenco, los tres están dentro de un factor de 2.5. Lee
con cuidado los números del cuenco: cerca de su mejor tasa, el recuento de momentum salta
de 76 a 18 y luego a 56 en tres tasas vecinas (la gráfica de abajo), así que 18 es una tasa con
suerte, no una tendencia. Otros dos hechos se mantienen en todo el barrido. El descenso
de gradiente es el que llega al objetivo con menos tasas: a partir de 0.1 diverge en el
cuenco, como se espera de una cuadrática cuya mayor curvatura es 25 (el límite es
2/25 = 0.08). Adam es el que llega con más tasas, 32 y 29 de 37, y no diverge con ninguna
de las 37 en ninguna de las dos pérdidas: dividir por el tamaño del gradiente mantiene el
paso de cada coordenada cerca de la tasa (como mucho, unas pocas veces la tasa), sea cual
sea el gradiente.

Qué muestra esto, y qué no: son dos pérdidas de dos dimensiones, un inicio fijo y nada de
ruido. Las pérdidas reales tienen millones de dimensiones y gradientes ruidosos. Tómalo
como una imagen de lo que hace cada regla, no como un ranking.

## 2 · Los mismos tres en el MLP del módulo 02

El módulo 02 construyó un MLP 784 → 256 → 10 en NumPy. `src/common.py` lo reconstruye en
torch, con la misma inicialización de He, y carga FashionMNIST de la misma manera:
20 000 imágenes de entrenamiento sorteadas con la semilla 0, y las 10 000 imágenes de
prueba completas.

`src/optim_mlp.py` lo entrena con `torch.optim.SGD`, SGD con momentum 0.9
y `torch.optim.Adam`, con cuatro tasas de aprendizaje (3 × 10⁻⁴, 3 × 10⁻³, 0.03, 0.3),
lotes de 128 y 10 épocas (1 570 pasos). Todas las ejecuciones parten de los
mismos pesos y ven los lotes en el mismo orden. Cada una se hace dos veces: con una tasa
constante, y con **warmup + coseno**: la tasa sube de 0 a su valor base durante el primer
10% de los pasos (157) y luego baja a 0 siguiendo medio coseno.

```python
def warmup_cosine(step, warmup, total):          # multiplier on the base rate
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))
```

![Exactitud de prueba de las 24 ejecuciones, y exactitud de prueba por época con la mejor tasa de cada optimizador](figures/optim_mlp.png)

Exactitud de prueba tras 10 épocas, semilla 0:

| | lr 3 × 10⁻⁴ | lr 3 × 10⁻³ | lr 0.03 | lr 0.3 |
|---|---|---|---|---|
| SGD, constante | 60.7% | 75.6% | 81.3% | **83.5%** |
| SGD, warmup + coseno | 48.1% | 70.8% | 82.0% | **85.8%** |
| momentum, constante | 75.6% | 83.3% | **85.6%** | 72.8% |
| momentum, warmup + coseno | 70.8% | 82.0% | **85.9%** | 85.3% |
| Adam, constante | 85.4% | **86.1%** | 82.4% | 19.3% |
| Adam, warmup + coseno | 84.1% | **87.2%** | 86.1% | 21.8% |

Cada optimizador tiene su propio intervalo bueno. La mejor tasa es 0.3 para SGD (el extremo superior
de la rejilla, así que una más alta podría ir mejor), 0.03 para momentum y 3 × 10⁻³
para Adam. Momentum con v ← 0.9 v + g da pasos unas 10 veces más largos que SGD con la
misma tasa, lo que encaja con el factor de 10 entre sus mejores tasas. Con 0.3, los pasos
por coordenada de Adam son excesivamente largos y acaba en 19–22%, aunque ninguna ejecución
devolvió NaN.

¿Qué parte de una diferencia es ruido? La mejor celda de cada fila, ejecutada de nuevo con
las semillas 1 y 2 (nuevos pesos iniciales y nuevo orden de los lotes):

| Mejor celda | Semilla 0 | Semilla 1 | Semilla 2 | Variación, antes de redondear |
|---|---|---|---|---|
| SGD, constante, lr 0.3 | 83.5% | 84.4% | 81.2% | 3.1 puntos |
| SGD, warmup + coseno, lr 0.3 | 85.8% | 86.0% | 85.7% | 0.3 |
| momentum, constante, lr 0.03 | 85.6% | 86.3% | 85.8% | 0.7 |
| momentum, warmup + coseno, lr 0.03 | 85.9% | 85.9% | 85.8% | 0.1 |
| Adam, constante, lr 3 × 10⁻³ | 86.1% | 86.3% | 86.8% | 0.7 |
| Adam, warmup + coseno, lr 3 × 10⁻³ | 87.2% | 87.3% | 87.3% | 0.1 |

Con la mejor tasa, warmup + coseno superó a la tasa constante para SGD y Adam con las
tres semillas: 85.7–86.0% frente a 81.2–84.4% para SGD, 87.2–87.3% frente a 86.1–86.8%
para Adam. Para momentum, los dos se solapan. La planificación también redujo la
variación entre semillas en los tres, de 0.7–3.1 puntos a 0.1–0.3. Una razón probable, no
comprobada aquí: la tasa baja a 0 al final, así que los últimos pasos dejan de rebotar.
Con tasas pequeñas la planificación perjudica: con la tasa por debajo de su base durante
la mayor parte de la ejecución, la red simplemente se mueve menos en 10 épocas.

Son tres semillas, una red y un conjunto de datos: es una demostración, no una medición.

**Desde 2024.** Dos opciones más nuevas que te encontrarás en 2026. La planificación
**warmup-stable-decay** (warmup, tramo estable y decaimiento; [Wen et al.,
2024](https://arxiv.org/abs/2410.05192)) mantiene la tasa constante y solo la baja, deprisa,
al final, así que una ejecución no tiene que fijar su duración de antemano; hoy es
habitual en el preentrenamiento de modelos de lenguaje. **Muon** actualiza cada matriz de
pesos en la dirección de una versión ortogonalizada de su momentum; Liu et al. ([2025](https://arxiv.org/abs/2502.16982)),
que lo llevaron a mayor escala, reportan cerca del doble de eficiencia de cómputo que
AdamW en sus ejecuciones de escalado. Este módulo no prueba ninguna de las dos.

### Al estilo de Hugging Face

`transformers` trae la misma planificación y elige el optimizador por su nombre.
`src/hf_way.py` comprueba una contra la otra y luego entrena el mismo MLP con
`Trainer`:

```python
from transformers import Trainer, TrainingArguments, get_cosine_schedule_with_warmup

sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=157, num_training_steps=1570)

args = TrainingArguments(
    optim="sgd", optim_args="momentum=0.9",      # or "sgd", or "adamw_torch"
    learning_rate=0.03, weight_decay=0.0,
    lr_scheduler_type="cosine", warmup_steps=0.1, # a float below 1 is a share of all steps
    num_train_epochs=10, per_device_train_batch_size=128, use_cpu=True,
)
```

`get_cosine_schedule_with_warmup` y nuestra `warmup_cosine` dan la misma tasa en los
1 570 pasos (diferencia máxima 0.0). Su primer paso tiene tasa 0, así que la primera
actualización no cambia nada. Con weight decay 0, `"adamw_torch"`
es simplemente Adam.

| `optim=` | `optim_args=` | Tasa | clase de torch | Exactitud de prueba | Bucle a mano, semillas 0, 1, 2 |
|---|---|---|---|---|---|
| `"sgd"` | ninguno | 0.3 | `SGD` | 85.65% | 85.82%, 85.96%, 85.70% |
| `"sgd"` | `"momentum=0.9"` | 0.03 | `SGD` | 85.54% | 85.86%, 85.92%, 85.81% |
| `"adamw_torch"` | ninguno | 3 × 10⁻³ | `AdamW` | 87.26% | 87.21%, 87.33%, 87.32% |

`Trainer` baraja los lotes a su manera, así que compara con la variación entre semillas,
no con una sola ejecución. Adam cae dentro del intervalo del bucle a mano; SGD queda 0.05
puntos por debajo de él, y momentum 0.3 puntos por debajo. Tres semillas dan un intervalo estrecho,
así que una ejecución que baraja de otra forma puede caer justo fuera; no ejecutamos
`Trainer` con más semillas para comprobarlo.

## 3 · La pérdida alrededor de una red entrenada

¿Dónde se detiene el entrenamiento? Una explicación habitual: los lotes pequeños encuentran
valles anchos y planos, los lotes grandes encuentran valles estrechos y agudos, y los
anchos generalizan mejor (Keskar et al., [On Large-Batch Training for Deep
Learning](https://arxiv.org/abs/1609.04836), 2016). Un resultado más reciente toca el
mismo mando: Marek et al. ([2025](https://arxiv.org/abs/2507.07101)) entrenaron modelos de
lenguaje de forma estable con tamaños de lote que bajaban hasta 1, una vez que la β₂ de Adam se
escalaba con el tamaño del lote. `src/landscape.py` examina un caso.

Dos copias del MLP, con los mismos pesos iniciales, SGD con momentum 0.9 y tasa 0.05: una
con lotes de 32, otra con lotes de 2 048. Cada una se entrena hasta que su pérdida sobre
el conjunto de entrenamiento entero baja por primera vez a 0.25 o menos, comprobada
después de cada época, así que las dos se detienen con más o menos la misma pérdida de
entrenamiento. Después, para cada red:

- **un corte 1-D**: la pérdida en θ + a·d para a de −1 a 1, donde d es una dirección
  aleatoria reescalada filtro por filtro: cada fila de cada matriz de pesos de d recibe la
  norma de la misma fila de θ, y las entradas de sesgo de d son 0 (Li et
  al., [Visualizing the Loss Landscape of Neural
  Nets](https://arxiv.org/abs/1712.09913), 2018). Sin el reescalado, una red con pesos más
  grandes parecería más plana solo por eso;
- **un corte 2-D**: θ + a·d₁ + b·d₂, en una cuadrícula de 31 × 31;
- **el mayor valor propio del hessiano** (la matriz de segundas derivadas de la pérdida):
  la curvatura en la dirección en la que la pérdida más se curva. La iteración de
  potencias devuelve el valor propio de mayor valor absoluto; cerca de un mínimo, ese es
  el mayor.
  El hessiano de 203 530 parámetros tiene 4 × 10¹⁰ entradas, demasiadas para construirlo.
  La iteración de potencias solo necesita productos hessiano-vector, y cada uno cuesta
  más o menos dos cálculos de gradiente: una pasada hacia atrás que conserva su grafo, y
  luego una segunda a través de él. 100 iteraciones; la estimación cambió menos de 10⁻⁵
  en las diez últimas.

Las pérdidas se miden con las mismas 5 000 imágenes de entrenamiento y 5 000 de prueba
para las dos redes.

![Cortes 1-D (entrenamiento y prueba) y cortes 2-D alrededor de las redes de lote pequeño y de lote grande](figures/landscape.png)

| | Lote de 32 | Lote de 2,048 |
|---|---|---|
| Épocas hasta una pérdida de entrenamiento ≤ 0.25 | 21 | 83 |
| Pasos | 13,125 | 830 |
| Pérdida / exactitud de entrenamiento | 0.249 / 90.7% | 0.247 / 91.6% |
| Pérdida / exactitud de prueba | 0.465 / 84.8% | 0.384 / 86.2% |
| Mayor valor propio del hessiano | 2.2 | 35.2 |
| Norma de los pesos | 49.7 | 25.9 |
| Pérdida de entrenamiento en a = −1 / +1 (corte 1-D) | 1.03 / 0.95 | 1.70 / 1.20 |

La primera mitad de esa explicación se cumple aquí: la red de lote grande está donde la pérdida
se curva 16 veces más, y sus cortes suben más rápido por los dos lados. La segunda mitad
no: la red de lote grande tiene la *mejor* exactitud de prueba, 86.2% frente a 84.8%. Un
par de ejecuciones no puede decir en qué sentido va la relación en general; sí puede decir
que la sharpness (agudeza) por sí sola no predijo aquí la exactitud de prueba.

Dos advertencias. Los pesos de la red de lote pequeño son el doble de grandes, y el mayor
valor propio depende de la escala: la misma función escrita con pesos reescalados puede
tener un hessiano muy distinto (Dinh et al., [Sharp Minima Can
Generalize For Deep Nets](https://arxiv.org/abs/1703.04933), 2017). Los cortes están
normalizados por filtro; el valor propio, no. Y los dos valores propios están por debajo
de 2(1 + 0.9) / 0.05 = 76, la curvatura por encima de la cual el descenso de gradiente con
esta tasa y este momentum es inestable en una cuadrática. En la inicialización, el mayor
valor propio era 23.7. La ejecución de lote grande, cuyos pasos llevan poco ruido, acabó
en 35.2, cerca de la mitad de ese límite; la de lote pequeño acabó muy por debajo.
Cohen et al. ([Gradient Descent on Neural Networks Typically Occurs at the
Edge of Stability](https://arxiv.org/abs/2103.00065), 2021) encontraron que el
entrenamiento con el conjunto completo como lote lleva la sharpness hasta el límite;
nosotros no la seguimos durante el entrenamiento.

Un par de ejecuciones, un par de direcciones aleatorias: es una demostración, no una
medición.

## 4 · Grokking

Power et al. ([Grokking](https://arxiv.org/abs/2201.02177), 2022) entrenaron
transformers pequeños con tablas como a + b mod p. La exactitud de entrenamiento llegó
pronto al 100%; la exactitud de prueba se quedó cerca del azar mucho tiempo y luego subió
al 100%. El weight decay hizo que eso ocurriera antes.

`src/grok.py` reproduce el montaje a un tamaño que cabe en menos de 5 minutos. La tarea es
(a + b) mod 97 sobre los 9 409 pares; un 30% fijo (2 823, división con la semilla 0) es el
conjunto de entrenamiento, y los otros 6 586 son el conjunto de prueba. El modelo es un
transformer de una capa sin LayerNorm: d_model 128, 4 cabezas, anchura del MLP 512, ReLU,
posiciones aprendidas; 222 208 parámetros. Lee a y b como dos tokens y responde en la
última posición.

El **weight decay** encoge un poco cada peso en cada paso, en lr × wd × w, así que los
pesos que la pérdida no necesita se desvanecen. AdamW aplica este encogimiento aparte del
paso de gradiente de Adam (Loshchilov y Hutter, [Decoupled
Weight Decay Regularization](https://arxiv.org/abs/1711.05101), 2017); con tasa 10⁻³ y
weight decay 1.0, cada peso pierde un 0.1% por paso.

AdamW con el conjunto completo como lote, tasa 10⁻³, β₁ = 0.9 y β₂ = 0.98 (0.999 en la
sección 1), la misma división y los mismos pesos iniciales en las dos ejecuciones. La
única diferencia: weight decay 1.0 o 0.

**La regla, escrita antes de la primera ejecución.** Una ejecución ha hecho *grokking*
cuando la exactitud de prueba (sobre los 6 586 pares con los que nunca entrena) es de al
menos el 95% en un paso de evaluación. Cada ejecución dura 20 000 pasos, sin parada
temprana. Evaluamos cada 10 pasos hasta el paso 500, y luego cada 100. Para cada ejecución
reportamos el primer paso evaluado en el que la exactitud de entrenamiento es del 100%, y
el primero en el que la exactitud de prueba es de al menos el 95%, o "no en 20k". Fijamos
el criterio y el tope antes de construir este módulo
([notas de laboratorio](#notas-de-laboratorio)).

![Exactitud de entrenamiento y de prueba, pérdida y norma de los pesos a lo largo de 20 000 pasos, weight decay 1.0 y 0](figures/grok.png)

| | Weight decay 1.0 | Weight decay 0 |
|---|---|---|
| Primer 100% de exactitud de entrenamiento | paso **130** | paso **120** |
| Primera exactitud de prueba ≥ 95% | paso **5,900** | **no en 20k** |
| Exactitud de prueba en el paso 2,000 | 7.5% | 2.4% |
| Exactitud de prueba en el paso 20,000 | 100% | 4.5% |
| Norma de los pesos, inicio → pico → paso 20,000 | 36.7 → 57.2 → 32.2 | 36.7 → 80.6 (aún subiendo) |

Con weight decay 1.0, el modelo se ajusta a su conjunto de entrenamiento en el paso 130, y
la exactitud de prueba avanza después muy despacio: 7.5% en el paso 2 000, 15.5% en el
4 000, 30% en el 5 000. Cruza el 50% en el paso 5 400 y el 95% en el paso 5 900, y llega
por primera vez al 100% en el paso 6 600. Generalizó unas 45 veces más tarde de lo que
memorizó. Por el camino, la pérdida de prueba subió a 24.6 en el paso 1 300, muy por
encima del 4.57 de una respuesta uniforme entre 97 opciones: el modelo que memorizaba se
equivocaba con toda confianza en los pares que no había visto. Después del salto, la
ejecución no es del todo tranquila: en el paso 16 500, las exactitudes de entrenamiento y
de prueba cayeron juntas, a 83.8% y 83.3%, durante una evaluación, y luego volvieron al
100%; una caída menor, a 99.9% de exactitud de entrenamiento, llegó en el paso 19 600. Una
causa probable, no comprobada aquí: Adam con una tasa fija sigue dando pasos de más o
menos el tamaño de la tasa incluso cerca del fondo, y de vez en cuando uno se pasa de
largo. La ejecución sin weight decay hace lo mismo: seis evaluaciones sueltas por debajo
del 100% de exactitud de entrenamiento, la más baja de 89.3% en el paso 19 100.

Con weight decay 0, el modelo se ajusta a su conjunto de entrenamiento en el paso 120 y la
exactitud de prueba nunca se despega del suelo: 4.5% en el paso 20 000, frente al 1.03%
del azar. La norma de sus pesos sube en 188 de 245 evaluaciones, hasta 80.6 en el último
paso. Con weight decay 1.0, la norma alcanza un pico de 57.2 y vuelve a bajar a 32.2
mientras la exactitud de prueba sube. Esto encaja con la lectura habitual del grokking:
muchas configuraciones de pesos se ajustan al conjunto de entrenamiento, y el weight decay
sigue empujando hacia las más pequeñas, que aquí son las que calculan la suma. Dos
ejecuciones no pueden demostrar esa lectura. Muestran que, en este montaje y dentro de
20 000 pasos, el weight decay decidió si el modelo llegaba a generalizar.

Esa lectura ya no es toda la historia. Prieto et al. ([Grokking at the
Edge of Numerical Stability](https://arxiv.org/abs/2501.04697), 2025) rastrearon el fallo
sin weight decay hasta los logits: una vez ajustado el conjunto de entrenamiento, la forma
más barata de bajar la pérdida es aumentar la escala de todos los logits, hasta que el
softmax en float32 redondea a 0 y 1 exactos y el gradiente deja de llevar
información ("softmax collapse", colapso del softmax). Con un softmax que no puede
colapsar, o con un gradiente al que se le quita esa parte de escalado, sus modelos
hicieron grokking sin weight decay. Esta ejecución encaja con esa explicación: con weight decay
0, los logits finales van de −2 198 a −366, frente a −115.2 a 11.5 con weight decay 1.0.
La pérdida de entrenamiento registrada no permite distinguir las dos ejecuciones: marca
0.0 con cinco decimales en 157 de 246 pasos evaluados sin weight decay, y en 102 con él.
No probamos el arreglo.

Una semilla por ejecución, y la aritmética de la GPU no es idéntica bit a bit de una
ejecución a otra, así que toma los números de paso como aproximados. Una segunda ejecución
del caso con weight decay 1.0 cruzó el 95% en el paso 6 000 en lugar del 5 900, y sus
caídas de exactitud de entrenamiento se produjeron en otros pasos: las caídas no son un
rasgo fijo de la ejecución ([notas de laboratorio](#notas-de-laboratorio)). Es una
demostración, no una medición.

Nanda et al. ([Progress measures for grokking via mechanistic
interpretability](https://arxiv.org/abs/2301.05217), 2023) abren el modelo que hace
grokking y encuentran que suma mediante rotaciones con unas pocas frecuencias; ese es el
sitio al que ir después.

## Ejecútalo

```bash
cd modules/14-how-training-finds-a-solution/python
```

```bash
uv sync
```

| Qué necesitas | Tamaño | Dónde |
|---|---|---|
| FashionMNIST (`zalando-datasets/fashion_mnist`) | 34 MB | caché de Hugging Face; el módulo 02 ya lo descargó |

No se descarga ningún modelo. Aquí todas las redes se entrenan desde cero.

Cada script registra su tiempo y su pico de memoria (el RSS del proceso, con `getrusage`, y
`torch.mps.driver_allocated_memory()`) en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver de MPS |
|---|---|---|---|
| `src/optim_toy.py` | 0.03 | 0.21 GB | 0 (NumPy, CPU) |
| `src/optim_mlp.py` | 0.49 | 1.10 GB | 0 (CPU) |
| `src/hf_way.py` | 0.11 | 1.15 GB | 0 (CPU) |
| `src/landscape.py` | 0.27 | 1.13 GB | 0 (CPU) |
| `src/grok.py --wd 1.0` | 2.31 | 0.62 GB | 1.05 GB |
| `src/grok.py --wd 0` | 2.29 | 0.50 GB | 1.05 GB |

Medido en un Apple M5 con 16 GB, torch 2.14.1. Los scripts del MLP corren en la CPU con
cuatro hilos: una red 784 → 256 → 10 es demasiado pequeña para que la GPU compense.

Cada script imprime sus números, escribe `results/<name>.json` y, con
`--figures`, vuelve a dibujar su figura.

```bash
uv run python src/optim_toy.py --figures
```

```bash
uv run python src/optim_mlp.py --figures
```

```bash
uv run python src/hf_way.py
```

```bash
uv run python src/landscape.py --figures
```

```bash
uv run python src/grok.py --wd 1.0 --figures
```

```bash
uv run python src/grok.py --wd 0 --figures
```

Vuelve a dibujar todas las figuras a partir de los JSON guardados en el repositorio, sin
entrenar nada:

```bash
uv run python src/figures.py
```

Reescribe el bloque de datos del explorable a partir de los JSON:

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide una predicción antes de
ejecutarlo.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_optimisers.py`**: escribe los pasos de momentum y de Adam en NumPy y
  ponlos a competir en Rosenbrock. La prueba compara los dos con
  `src/optim_toy.py`, y Adam con `torch.optim.Adam`.
- **(b) `exercise_b_schedule.py`**: escribe warmup + coseno. La prueba lo compara con
  `get_cosine_schedule_with_warmup` en los 1 570 pasos.
- **(c) `exercise_c_sharpness.py`**: escribe un producto hessiano-vector y la iteración de
  potencias. La prueba lo comprueba en una cuadrática con valores propios conocidos, y
  contra `src/landscape.py` en un MLP pequeño.

## Pruebas

```bash
uv run pytest
```

Diecinueve pruebas, en unos 6 segundos, sin entrenar nada. Comprueban nuestras soluciones
contra los scripts y `transformers`, los resultados guardados en el repositorio contra el
presupuesto del portátil, los pasos del grokking contra la regla, y el explorable contra
los resultados.

## Punto de control: ahora deberías poder…

- escribir SGD, momentum y Adam, y decir qué añaden momentum y Adam;
- decir por qué cada optimizador tiene su propia mejor tasa de aprendizaje;
- escribir warmup + coseno, y configurarlo con `TrainingArguments`;
- comparar dos ejecuciones con la variación entre semillas antes de interpretar una diferencia;
- cortar una pérdida a lo largo de direcciones normalizadas por filtro, y calcular el mayor valor propio del hessiano sin el hessiano;
- decir qué predijo aquí la explicación de los valles agudos y planos, y en qué falló;
- enunciar una regla de grokking antes de la ejecución, y leer la ejecución según esa regla.

## Siguiente

[Módulo 15](../15-geometry-of-representations/README.md). Este módulo observó el camino
que sigue el entrenamiento; el módulo 15 mide la forma con la que acaba la red entrenada:
regiones lineales, dimensión intrínseca y CKA.

## Enlaces

- Kingma y Ba, [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980) (2014)
- Loshchilov y Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (2017), AdamW
- Loshchilov y Hutter, [SGDR: Stochastic Gradient Descent with Warm Restarts](https://arxiv.org/abs/1608.03983) (2016), planificaciones coseno
- Keskar et al., [On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima](https://arxiv.org/abs/1609.04836) (2016)
- Dinh et al., [Sharp Minima Can Generalize For Deep Nets](https://arxiv.org/abs/1703.04933) (2017)
- Li et al., [Visualizing the Loss Landscape of Neural Nets](https://arxiv.org/abs/1712.09913) (2018)
- Cohen et al., [Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability](https://arxiv.org/abs/2103.00065) (2021)
- Power et al., [Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets](https://arxiv.org/abs/2201.02177) (2022)
- Nanda et al., [Progress measures for grokking via mechanistic interpretability](https://arxiv.org/abs/2301.05217) (2023)
- Wen et al., [Understanding Warmup-Stable-Decay Learning Rates](https://arxiv.org/abs/2410.05192) (2024)
- Liu et al., [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) (2025)
- Prieto et al., [Grokking at the Edge of Numerical Stability](https://arxiv.org/abs/2501.04697) (2025)
- Marek et al., [Small Batch Size Training for Language Models](https://arxiv.org/abs/2507.07101) (2025)
- [Optimizadores y planificaciones de `transformers`](https://huggingface.co/docs/transformers/main_classes/optimizer_schedules)

## Notas de laboratorio

### La protección del portátil

Todos los scripts importan `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` (la GPU de Apple puede tomar como mucho la mitad
del conjunto de trabajo que recomienda Metal, un tope de 5.92 GB en este Mac de 16 GB) y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`. Una ejecución que supera el tope se detiene con un
error en lugar de empujar el Mac al swap. El tiempo y la memoria de cada script están al
principio de [Ejecútalo](#ejecútalo).

### MPS frente a CPU

Al final de cada ejecución de grokking, el modelo final puntúa los 9 409 pares en MPS y
luego en la CPU. Weight decay 1.0: diferencia absoluta máxima en los logits de 2.7 × 10⁻⁵
(los logits van de −115.2 a 11.5); weight decay 0: 8.5 × 10⁻⁴ (los logits van de −2 198 a
−366). La misma respuesta en todos los pares en los dos casos. En
`results/grok_wd1.json` y `grok_wd0.json`, `mps_vs_cpu`.

### Cuándo se fijó la regla del grokking

Fijamos el criterio del 95% y el tope de 20 000 pasos en el plan del curso antes de
construir este módulo. Escribimos el calendario de evaluación y los dos pasos que se
reportan en `src/grok.py` antes de su primera ejecución, pero los guardamos en el
repositorio junto con los resultados, así que el historial por sí solo no puede demostrar
que fueron primero.

### La segunda ejecución de grokking

Una segunda ejecución del caso con weight decay 1.0, con las mismas semillas y la misma
máquina, ya se había separado de esta en el paso 30: la exactitud de entrenamiento volvió
a llegar por primera vez al 100% en el paso 130, la exactitud de prueba cruzó el 95% en el
paso 6 000 en lugar del 5 900, y sus caídas de exactitud de entrenamiento se produjeron en
otros pasos (la más baja de 95.5%, en el paso 19 300). Las caídas no son un rasgo fijo de
la ejecución.
