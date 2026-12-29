<!-- i18n: source=README.md sha256=e251af5ece04 -->
# Módulo 24: Aprendizaje por refuerzo

Hasta aquí, cada aprendiz se ajustaba a datos reunidos antes del entrenamiento:
ejemplos etiquetados, texto en bruto, imágenes sin etiquetas (módulo 16) o las
elecciones de un juez entre dos respuestas (módulo 17). Aquí el aprendiz actúa, y el
mundo responde con un número, la recompensa. Nadie dice qué acción era la correcta;
el aprendiz tiene que probar cosas y quedarse con lo que da recompensa.

**Ruta 9 · Actuar y planificar** pregunta: *¿Cómo mejora un aprendiz sin
etiquetas: con la recompensa, con un modelo de su mundo o con un programa que
comprueba su trabajo?* Este módulo aprende solo de la recompensa; el módulo 25 le da
al agente un modelo de su mundo, planifica con él y descubre que el modelo puede
dejar fuera al agente; el módulo 26 entrena un modelo de lenguaje contra un
programa que comprueba su respuesta; el módulo 35 conserva el verificador y abandona
las actualizaciones de los pesos; el módulo 36 enfrenta un modelo de lenguaje a un
núcleo de demostraciones, solo y en enjambre; el módulo 31 aprende un modelo del
mundo a partir de píxeles y pregunta qué corrige el fallo del módulo 25. Dos hilos se
alternan: los modelos del mundo (25, luego 31) y los verificadores (26, luego 35,
luego 36).

Este módulo construye cuatro aprendices desde cero, cada uno un escalón por encima
del anterior, todos en la CPU y sin biblioteca de RL:

1. **Bandidos** (bandits): una sola elección, repetida: ε-voraz (ε-greedy), UCB1 y muestreo de Thompson, regret (arrepentimiento) a lo largo de 10 000 tiradas, 20 semillas.
2. **Q-learning tabular**: una cuadrícula de 10 × 10 con muros, movimientos hasta la meta a lo largo de 300 episodios, 20 semillas.
3. **REINFORCE** en CartPole, escrito a mano a partir de sus ecuaciones de movimiento, 3 semillas.
4. **PPO** en el mismo CartPole, 3 semillas, con su recorte (clip) a la vista en plena acción.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió.

Este es el primer módulo de la ruta 9, **Actuar y planificar**. Después, el
[módulo 25](../25-world-models-and-planning/README.md) le da al agente un modelo de
su mundo y planifica con él.

**🕹 Interactivo:** [Aprendizaje por refuerzo](../../explorables/24-reinforcement-learning.html):
juega al bandido a mano contra las tres reglas; reproduce un episodio de CartPole ya
entrenado; recorre las curvas de entrenamiento y el recorte.

**✅ Cuestionario:** [10 preguntas](../../quizzes/24.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- decir qué mide el regret, y por qué explorar para siempre lo hace crecer en línea recta;
- escribir ε-voraz, UCB1 y el muestreo de Thompson para un bandido de Bernoulli;
- escribir la actualización de Q-learning y comparar un valor aprendido con la búsqueda en anchura;
- escribir las ecuaciones de movimiento de CartPole y comprobar un paso con un valor calculado a mano;
- escribir REINFORCE: la log-probabilidad de cada acción, ponderada por el retorno que vino después;
- escribir el objetivo recortado de PPO, y decir cuándo el recorte elimina el gradiente;
- leer tres semillas como un intervalo, y no una ejecución como un resultado.

## Preparación

```bash
cd modules/24-reinforcement-learning/python
```

```bash
uv sync
```

No se descarga nada. Todos los aprendices y todos los entornos están escritos aquí;
`torch` contiene las dos pequeñas redes de política.

**La protección del portátil.** Cada script importa `src/common.py` antes que torch. Ese
archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`,
así que una ejecución que crece demasiado se detiene con un error en vez de empujar al
Mac a usar el swap. Nada de esto toca la GPU: las redes tienen menos de 5 000 pesos cada
una, y un paso en la CPU cuesta menos que mover los datos. Cada script anota su tiempo y
su pico de memoria en su archivo de resultados:

| Script | Minutos | Pico de RSS |
|---|---|---|
| `src/bandits.py` | 0.01 | 0.22 GB |
| `src/qlearning.py` | 0.03 | 0.20 GB |
| `src/reinforce.py` | 0.75 | 0.31 GB |
| `src/ppo.py` | 0.37 | 0.30 GB |
| `src/ppo.py --lr 2.5e-3 --name ppo_fast` | 0.38 | 0.30 GB |
| `src/ppo.py --lr 2.5e-3 --no-clip --name ppo_fast_noclip` | 0.36 | 0.30 GB |

El pico de memoria del driver MPS es 0 en todas las ejecuciones.

Medido en un Apple M5 con 16 GB, torch 2.14.1, un solo hilo de CPU para torch.

## 1 · Bandidos

Un bandido es una fila de máquinas tragamonedas. Tira de un brazo y paga 1 con la
probabilidad propia de ese brazo, o 0. Los cinco brazos de aquí pagan con
probabilidades 0.2, 0.4, 0.5, 0.6 y 0.7; el jugador no sabe cuál es cuál. En cada
tirada tiene que elegir entre el brazo que mejor ha pagado hasta el momento (explotar)
y un brazo que conoce menos (explorar).

El **regret** puntúa esa elección. Tras t tiradas es la suma, a lo
largo de las tiradas, de (probabilidad del mejor brazo − probabilidad del brazo
elegido): los premios esperados que se pierden frente a un jugador que conociera el
mejor brazo desde el principio. (Sumamos probabilidades, no los resultados reales de
las monedas, así que la suerte no entra en la puntuación.) Tirar al azar pierde
0.7 − 0.48 = 0.22 por tirada, es decir, 2 200 en 10 000 tiradas.

`src/bandits.py` escribe tres reglas:

```
ε-greedy   with probability 0.1 a random arm; else the best average so far
UCB1       each arm once; then argmax of  mean + sqrt(2 ln t / n)
Thompson   draw p̃ ~ Beta(1 + wins, 1 + losses) for each arm; pull the largest p̃
```

UCB1 (Auer, Cesa-Bianchi y Fischer, 2002) suma una bonificación, grande para un brazo del
que se ha tirado pocas veces (n pequeño) en las t tiradas hechas hasta el momento, y
que se reduce a medida que n crece. El muestreo de Thompson (Thompson, 1933) mantiene
una creencia sobre la probabilidad de cada brazo y actúa según una sola muestra de esa
creencia, así que un brazo del que está poco seguro gana de vez en cuando.

Cada una de las 20 semillas baraja los brazos y genera sus propias monedas. Los cuatro
jugadores (las tres reglas y uno al azar) ven las mismas monedas: el brazo a en la
tirada t paga si u[t, a] < p[a], con una sola tabla u compartida por semilla.

![Regret a lo largo de 10 000 tiradas, 20 semillas: mediana e intervalo, en escalas lineal y log–log](figures/bandits.png)

| Regla | Regret tras 10,000 tiradas, mediana (intervalo entre 20 semillas) | Regret en 1,000 tiradas, mediana | Mejor brazo, últimas 1,000 tiradas, mediana | Tiradas del brazo 0.6, mediana |
|---|---|---|---|---|
| al azar | 2,207 (2,181–2,231) | 219 | 20.3% | 1,993 |
| ε-voraz, ε 0.1 | 237 (213–439) | 39 | 92.2% | 291 |
| UCB1 | 228 (185–279) | 80 | 95.4% | 957 |
| Thompson | 43 (24–89) | 25 | 99.6% | 160 |

Lo que dicen los números:

- **ε-voraz nunca deja de explorar.** Cuando ya conoce el mejor brazo, sigue tirando de
  uno al azar el 10% de las veces, lo que cuesta 0.1 × 0.22 = 0.022 por tirada. En las
  últimas 5 000 tiradas su regret subió 110, como predice esa tasa
  (5 000 × 0.022 = 110).
- **UCB1 explora cada vez menos**: en las últimas 5 000 tiradas su regret subió 47. Aun
  así, gasta mucho al principio. Su mayor costo es el brazo 0.6, a solo 0.1 del mejor:
  957 tiradas, cerca de 96 de sus 228. Desde la tirada 10 hasta la 9 325, el regret
  mediano de UCB1 entre 20 semillas está por encima del de ε-voraz; desde la 9 350 en
  adelante, está por debajo (guardamos todas las tiradas hasta la 100, y luego una de
  cada 25). En la 10 000 los dos intervalos se solapan. Por las pendientes, UCB1
  debería ampliar su ventaja; no hicimos una ejecución más larga para comprobarlo.
- **Thompson** tiene el regret mediano más bajo en todos los puntos que guardamos desde
  la tirada 75, y su intervalo entre 20 semillas, 24–89, queda por debajo del de los
  otros dos.
- El intervalo de ε-voraz es el más ancho, 213–439; no examinamos su peor semilla.

¿Cuánto puede bajar el regret? Lai y Robbins (1985) demostraron que toda regla que
funcione en todos los bandidos de este tipo debe, cuando t crece sin límite, perder al
menos alrededor de C · ln t, donde C es la suma, sobre los brazos perdedores, de
(diferencia) / KL(p, p_best), y KL es la divergencia de Kullback–Leibler entre dos
monedas. Para estos brazos C = 9.2, así que C ln 10 000 = 85. La mediana de Thompson,
43, está por debajo de esa línea. Eso no contradice nada: la cota habla del largo
plazo, y dice poco sobre 10 000 tiradas.

Un solo conjunto de cinco brazos y un solo ε: una demostración, no una medición.

## 2 · Q-learning tabular

El bandido tenía un solo estado. Una cuadrícula tiene muchos, y una acción cambia qué
estado viene después. `src/qlearning.py` construye una cuadrícula de 10 × 10: salida arriba
a la izquierda, meta abajo a la derecha y dos muros con un hueco cada uno, de modo que
el camino corto serpentea por los dos huecos. Cuatro movimientos; un movimiento contra
un muro o fuera de la cuadrícula deja al agente donde está. Cada movimiento cuesta 1
(recompensa −1), sin descuento, así que el valor de una casilla con la mejor política es
su número de movimientos hasta la meta, con signo negativo. La búsqueda en anchura (BFS)
da ese número con exactitud; el camino más corto desde la salida requiere 36
movimientos. La iteración de valores en la misma cuadrícula da los mismos valores en todas
las casillas, lo que comprueba el código de la cuadrícula.

Q-learning (Watkins, 1989) lleva una tabla Q(casilla, movimiento) y, después de cada
movimiento, acerca un poco una entrada a lo que acaba de ver:

```
Q(s, a) ← Q(s, a) + α · (r + max over a' of Q(s', a') − Q(s, a))       α = 0.5
```

Elige los movimientos de forma ε-voraz (ε 0.1) y empieza con Q = 0 en todas partes. Como
cada movimiento cuesta 1, un movimiento que nunca se ha probado parece mejor que
cualquiera ya probado: empezar en 0 hace que el agente busque lo que no ha probado.

![Movimientos por episodio a lo largo de 300 episodios, 20 semillas; valores aprendidos y camino voraz de la semilla 0](figures/qlearning.png)

| | Mediana entre 20 semillas | Intervalo |
|---|---|---|
| Movimientos en el episodio 1 | 640.5 | 438–978 |
| Media de movimientos, últimos 50 episodios | 40.0 | 39.6–40.7 |
| Longitud del camino voraz | 36 en 20 de 20 semillas | |
| Casillas donde el movimiento voraz es uno de los mejores | 100% | 100% en todas las semillas |

La curva de entrenamiento se estabiliza cerca de 40 movimientos, por encima de los 36
del camino más corto: el 10% de movimientos al azar sigue costando algunos desvíos por
episodio. Seguir la tabla de forma voraz, sin movimientos al azar, da el camino más
corto en 20 de 20 semillas, y el movimiento voraz es uno de los mejores en todas las
casillas libres y en todas las semillas. A lo largo del camino voraz, max Q está a menos
de 0.083 de la distancia BFS con signo negativo. Aquí el resultado de cada movimiento no depende del azar, y con
α 0.5 cada actualización lleva Q solo hasta la mitad del camino hacia su objetivo, así
que tras 300 episodios queda un pequeño error. Más episodios deberían reducirlo; no los
ejecutamos.

Una sola cuadrícula y un solo ε: una demostración, no una medición.

## 3 · CartPole, a mano, y REINFORCE

### El entorno

Una barra se sostiene en pie sobre un carro que corre por un riel. En cada paso (0.02 s)
el agente empuja el carro hacia la izquierda o hacia la derecha con 10 N. La recompensa
es 1 por paso; el episodio termina cuando la barra se inclina más de 12°, cuando el
carro se sale del riel (|x| > 2.4 m) o después de 500 pasos. Una política que nunca
falla obtiene 500.

`src/cartpole.py` lo escribe a partir de las ecuaciones de Barto, Sutton y Anderson
([Neuronlike adaptive elements that can solve difficult learning control
problems](https://doi.org/10.1109/TSMC.1983.6313077), 1983), con sus dos términos
de fricción puestos a 0. Para un estado (x, ẋ, θ, θ̇), donde θ es el ángulo de la barra
respecto a la vertical y F = ±10 N:

```
temp = (F + m·l·θ̇²·sin θ) / (M + m)
θ̈    = (g·sin θ − cos θ · temp) / (l · (4/3 − m·cos²θ / (M + m)))
ẍ    = temp − m·l·θ̈·cos θ / (M + m)

x ← x + τ·ẋ,   ẋ ← ẋ + τ·ẍ,   θ ← θ + τ·θ̇,   θ̇ ← θ̇ + τ·θ̈        (Euler, τ = 0.02 s)
```

| Constante | Valor |
|---|---|
| g | 9.8 m/s² |
| M, masa del carro | 1.0 kg |
| m, masa de la barra | 0.1 kg |
| l, la mitad de la longitud de la barra | 0.5 m |
| F | ±10 N |
| τ | 0.02 s |
| límites | 12° (0.2094 rad), 2.4 m, 500 pasos |
| inicio | cada uno de los cuatro números, uniforme en [−0.05, 0.05] |

Las constantes, los límites, el orden de Euler y el estado inicial son los de
CartPole-v1 en Gymnasium (Towers et al., [arXiv:2407.17032](https://arxiv.org/abs/2407.17032),
2024), el sucesor, con mantenimiento activo, del gym de OpenAI, que tomó la dinámica del código C de
Sutton para el artículo de 1983. Florian
([Correct equations for the dynamics of the cart-pole
system](https://coneural.org/florian/papers/05_cart_pole.pdf), 2007) señala un error
en el término de fricción del artículo; con fricción 0, como aquí, no importa.

Tres pruebas de `tests/test_cartpole.py` comprueban el código:

- **Un paso desde el reposo, a mano.** Empuja a la derecha desde (0, 0, 0, 0): temp =
  100/11, θ̈ = −600/41, ẍ = 400/41, así que tras un paso ẋ = 8/41 = 0.19512 m/s
  y θ̇ = −12/41 = −0.29268 rad/s, con x y θ todavía en 0. El código da estos valores con
  una precisión de 10⁻¹⁵. Empujar el carro a la derecha inclina la barra a la izquierda.
  Las fracciones se siguen solo de las ecuaciones; no ejecutamos Gymnasium para
  comparar, ya que el módulo no usa ninguna biblioteca de RL.
- **Una deducción independiente.** Las dos ecuaciones de Euler–Lagrange de un carro con
  una varilla uniforme, resueltas como un sistema lineal de 2 × 2 en 200 estados al azar,
  coinciden con la forma cerrada de arriba con una precisión de 10⁻¹⁰.
- Los límites terminan un episodio donde deben, y la copia vectorizada que usa PPO avanza
  exactamente igual que la simple.

### REINFORCE

La política es una red, 4 → 64 → 2 con tanh, que da la probabilidad de cada empuje.
REINFORCE (Williams, 1992) juega un episodio con ella y luego hace más probable cada
acción tomada, en proporción al retorno que vino después:

```
G_t  = r_t + γ·r_{t+1} + γ²·r_{t+2} + …                  γ = 0.99
loss = − Σ_t log π(a_t | s_t) · (G_t − mean G) / std G
```

Restar el retorno medio del episodio y dividir por su dispersión es un truco común que
mantiene estable el tamaño del paso. No es la línea base de los manuales, que no debe
depender de la acción que puntúa; aquí la media y la dispersión salen de las acciones
del mismo episodio, así que la estimación está sesgada. También cambia lo que se
aprende. Con una recompensa de 1 por paso, G_t baja a lo largo de cada episodio, así que
las primeras acciones reciben un empuje hacia arriba y las últimas, justo antes del
final, uno hacia abajo, dure lo que dure el episodio. Un episodio cortado a los 500 pasos
recibe el mismo trato, aunque nada falló. Liu et al. ([Dr.
GRPO](https://arxiv.org/abs/2503.20783), 2025) encontraron que la división de GRPO por la
dispersión de su grupo también sesga sus actualizaciones, y la eliminaron.
`src/reinforce.py` usa Adam con una tasa de 0.01 y ejecuta 200 000 pasos de entorno por
semilla. Tomamos esa tasa de la práctica común y no la afinamos.

![Retorno a lo largo del entrenamiento, REINFORCE y PPO, 3 semillas cada uno](figures/cartpole.png)

| Semilla | Episodios | Primer episodio de 500 pasos, en el paso | Últimos 20 episodios, retorno medio | Política voraz, media de 20 episodios de prueba |
|---|---|---|---|---|
| 0 | 568 | 9,781 | 121.0 | 121.2 |
| 1 | 595 | 7,804 | 260.2 | 500.0 |
| 2 | 824 | 13,684 | 337.6 | 500.0 |

Las tres semillas alcanzaron un episodio de 500 pasos en 13 684 pasos o menos, y dos
terminaron con una política voraz que sostiene la barra los 500 pasos en cada uno de los
20 episodios de prueba. La semilla 0, no: tras largos tramos en 500, sus retornos
cayeron, y su política voraz final dura unos 121 pasos. La media de 20 episodios de la
semilla 2 también cayó, hasta 75 en un momento, y luego se recuperó en parte. El paso de
REINFORCE sigue los retornos ruidosos de un solo episodio, y nada impide que un mal paso
deshaga una buena política. Ese es el problema que el recorte de PPO pretende corregir.
Si el empuje hacia abajo de los últimos pasos de los episodios cortados contribuye a la
caída de la semilla 0, no lo probamos; una ejecución que se salte esos pasos lo diría.

La prueba voraz (siempre el empuje más probable, 20 episodios por semilla) mide la
política final; la curva de entrenamiento mide la política que muestrea mientras
aprende. Pueden diferir.

## 4 · PPO

PPO (Schulman et al., [Proximal Policy Optimization
Algorithms](https://arxiv.org/abs/1707.06347), 2017) añade tres cosas a REINFORCE.
Una segunda red, el crítico, aprende el valor de cada estado, así que una acción se juzga
por cuánto mejor resultó de lo esperado (la ventaja A, calculada con GAE y λ 0.95). Cada
lote (batch) de experiencia se usa para varios pasos de gradiente, no para uno. Y para
que esos pasos no alejen demasiado la política, recorta el cociente entre la probabilidad
nueva y la antigua:

```
ρ = π_new(a | s) / π_old(a | s)
L = mean( min( ρ·A,  clip(ρ, 1 − 0.2, 1 + 0.2)·A ) )
```

Cuando A > 0, subir ρ más allá de 1.2 no aporta nada, así que el gradiente deja de
empujarlo hacia arriba; cuando A < 0, bajar ρ por debajo de 0.8 no aporta nada. Una muestra que se
movió en el sentido equivocado conserva su gradiente. La **fracción recortada** (clip
fraction) es la parte de las muestras cuyo cociente salió de [0.8, 1.2] durante una
actualización. Una muestra puede contar aquí y aun así conservar su gradiente: con A > 0
y ρ = 0.7, el término sin recortar es el menor.

`src/ppo.py` sigue los valores por defecto del `ppo.py` de CleanRL para CartPole
(Huang et al., [CleanRL](https://github.com/vwxyzjn/cleanrl), 2022): 4
entornos × 128 pasos por lote, 4 épocas de 4 minilotes, Adam a 2.5 ×
10⁻⁴ que baja linealmente hasta 0, bonificación de entropía de 0.01, peso de 0.5 para la
pérdida de valor, norma del gradiente limitada a 0.5, dos capas tanh de 64 unidades para
el actor y para el crítico. Dos cambios: el presupuesto es de 200 000 pasos, el mismo que
el de REINFORCE, no los 500 000 de CleanRL; y la pérdida del crítico no se recorta.

| Configuración | Semilla | Primer episodio de 500 pasos, en el paso | Últimos 20 episodios, media | Política voraz, media de 20 episodios de prueba | Fracción recortada, media de la ejecución |
|---|---|---|---|---|---|
| tasa 2.5 × 10⁻⁴ (CleanRL) | 0 | 23,332 | 500.0 | 500.0 | 0.04% |
| | 1 | 23,292 | 178.7 | 190.2 | 0.05% |
| | 2 | 18,640 | 472.6 | 500.0 | 0.08% |
| tasa 2.5 × 10⁻³ | 0 | 8,864 | 500.0 | 500.0 | 4.6% |
| | 1 | 4,852 | 500.0 | 500.0 | 4.0% |
| | 2 | 7,720 | 500.0 | 500.0 | 3.6% |
| tasa 2.5 × 10⁻³, sin recorte | 0 | 6,136 | 9.1 | 9.7 | 5.7% |
| | 1 | 7,984 | 190.1 | 189.4 | 15.2% |
| | 2 | 10,496 | 108.9 | 110.8 | 13.9% |

Con la tasa de CleanRL, PPO aprendió más despacio que REINFORCE aquí: en 200 000 pasos
solo la media de 20 episodios de la semilla 0 llegó a 500 (a los 160 000 pasos), y la
semilla 1 terminó con una política voraz que dura unos 190 pasos. Su recorte casi nunca
actuó: en promedio, el 0.04–0.08% de las muestras salió de [0.8, 1.2]. Con una tasa tan
pequeña, cuatro épocas apenas mueven la política, y el recorte no tiene nada que frenar.
CleanRL ejecuta 500 000 pasos; nosotros no.

Así que añadimos dos ejecuciones, después de ver esa: el mismo PPO con una tasa diez
veces mayor, con y sin el recorte. Solo probamos esta otra tasa. Con el recorte, las
medias de 20 episodios de las tres semillas llegaron a 500 entre los 40 000 y los 60 000
pasos y terminaron ahí, y la política voraz sostuvo la barra 500 pasos en los 60
episodios de prueba. Alrededor del 4% de las muestras salió de la banda en una
actualización promedio. Sin el recorte, cada semilla también alcanzó pronto un episodio
de 500 pasos, y luego se vino abajo: las medias de 20 episodios terminan en 9, 190 y 109,
y la política voraz de la semilla 0 dura unos 10 pasos, casi como la red sin entrenar, que
empuja a la derecha en cada uno de los 8 pasos de su episodio grabado.

![PPO con dos tasas de aprendizaje, con y sin el recorte: retorno, fracción recortada, dispersión del cociente](figures/ppo_clip.png)

El gráfico de la derecha muestra por qué. En las primeras 100 actualizaciones de la
semilla 0, sin el recorte, alrededor del 11% de las muestras terminó una actualización
con un cociente por debajo de 0.525 y alrededor del 5% por encima de 1.475: una sola
actualización cambiaba algunas probabilidades de acción en alrededor de la mitad o más. Con el
recorte, menos del 0.5% de las muestras llegó tan lejos. La fracción recortada cae a 0
cerca del final de cada ejecución porque ahí la tasa baja a 0. (Sin el recorte, la
"fracción recortada" cuenta las muestras que se habrían recortado.)

Con la tasa más alta, el recorte era la única diferencia entre las dos configuraciones:
con él, las tres semillas terminaron en 500; sin él, las tres se derrumbaron. Las
ejecuciones sin recorte seguían limitando la norma del gradiente a 0.5 y seguían dejando
que la tasa bajara a 0; ambas cosas limitan también el tamaño del paso. Una sola tasa y
tres semillas: eso encaja con la razón por la que se creó PPO, pero no la demuestra en
general.

Tres semillas y un solo presupuesto por configuración, y la tasa de REINFORCE sin afinar:
esta sección muestra qué hace cada método en una tarea, no cuál es mejor. Una
demostración, no una medición.

**Adónde lleva esto.** Los modelos de lenguaje se ajustan ahora con el mismo gradiente de
política. Cada prompt es un estado, cada respuesta una acción, y un verificador o un
modelo de recompensa da la recompensa. GRPO (Shao et al.,
[arXiv:2402.03300](https://arxiv.org/abs/2402.03300), 2024) abandona el crítico de PPO:
muestrea varias respuestas a un mismo prompt y usa la recompensa media del grupo como
línea base. Conserva el recorte de PPO; el resto es REINFORCE con una línea base
construida a partir de muestras. RLOO (Ahmadian et al.,
[arXiv:2402.14740](https://arxiv.org/abs/2402.14740), 2024) deja cada respuesta fuera de
su propia media, lo que evita que la línea base dependa de la acción que puntúa; en sus
pruebas superó a PPO.
El [módulo 26](../26-rl-with-a-checker/README.md) construye GRPO y RLOO a mano, con un GPT
de caracteres que suma números.
El módulo 17 entrena a partir de preferencias; el módulo 22 pregunta qué aporta este tipo
de entrenamiento al razonamiento.

## Ejecútalo

Cada script imprime sus números, escribe `results/<name>.json` y, con
`--figures`, vuelve a dibujar su figura.

```bash
uv run python src/bandits.py --figures
```

```bash
uv run python src/qlearning.py --figures
```

```bash
uv run python src/reinforce.py --figures
```

```bash
uv run python src/ppo.py
uv run python src/ppo.py --lr 2.5e-3 --name ppo_fast
uv run python src/ppo.py --lr 2.5e-3 --no-clip --name ppo_fast_noclip --figures
```

Vuelve a dibujar todas las figuras a partir de los JSON guardados en el repositorio, sin
entrenar:

```bash
uv run python src/figures.py
```

Reescribe el bloque de datos del explorable a partir de los JSON:

```bash
uv run python src/export_explorable.py
```

Todas las ejecuciones tienen semilla fija (generadores de numpy y `torch.manual_seed`), y
las redes corren en un solo hilo de CPU. Una segunda ejecución de `bandits.py`,
`qlearning.py` y `ppo.py` (tasa por defecto) dio los mismos números.

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada ejercicio te pide que predigas antes de
ejecutar.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_bandit_rules.py`**: escribe UCB1 y el muestreo de Thompson para 20
  bandidos a la vez, y ponlos a competir durante 2 000 tiradas. La prueba compara los dos
  con `src/bandits.py`, elección por elección.
- **(b) `exercise_b_cartpole_step.py`**: escribe un paso de CartPole a partir de las
  ecuaciones. La prueba lo compara con las fracciones exactas 8/41 y −12/41 y con
  `src/cartpole.py` en 100 estados al azar.
- **(c) `exercise_c_ppo_clip.py`**: escribe el objetivo recortado de PPO y la fracción
  recortada. La prueba comprueba un caso calculado a mano, donde el gradiente debe
  anularse, y que coincide con `src/ppo.py`.

## Pruebas

```bash
uv run pytest
```

Treinta y una pruebas, en unos 3 segundos, sin entrenar. Comparan CartPole con el paso
calculado a mano y con las ecuaciones de Euler–Lagrange, nuestras soluciones con los scripts,
los resultados guardados en el repositorio con el presupuesto del portátil y con
respuestas conocidas (el regret al azar, la constante de Lai–Robbins, BFS, que cada
estado reproducido se siga del anterior), y el explorable con los resultados.

## Punto de control: ahora deberías poder…

- definir el regret y leer una curva de regret en escalas lineal y logarítmica;
- decir por qué el regret de ε-voraz crece en línea recta y el de UCB1 se curva;
- escribir la actualización de Q-learning, y decir por qué Q = 0 al inicio hace explorar al agente cuando cada movimiento cuesta 1;
- deducir un paso de CartPole a mano;
- escribir REINFORCE, y decir por qué un solo episodio malo puede deshacerlo;
- escribir el objetivo recortado de PPO, y decir para qué muestras el recorte elimina el gradiente;
- leer un resultado con tres semillas como un intervalo.

## Siguiente

[Módulo 25](../25-world-models-and-planning/README.md). Aquí todos los aprendices
aprendieron probando en el mundo mismo; el módulo 25 le da al agente un modelo de su
mundo, para que pueda probar movimientos en su cabeza y planificar.

## Enlaces

- Sutton y Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html), 2.ª edición (2018): bandidos (cap. 2), Q-learning (cap. 6), REINFORCE (cap. 13)
- Thompson, On the likelihood that one unknown probability exceeds another in view of the evidence of two samples, Biometrika (1933)
- Lai y Robbins, Asymptotically efficient adaptive allocation rules, Advances in Applied Mathematics (1985)
- Auer, Cesa-Bianchi y Fischer, Finite-time Analysis of the Multiarmed Bandit Problem, Machine Learning (2002)
- Watkins, Learning from Delayed Rewards, tesis doctoral (1989)
- Barto, Sutton y Anderson, [Neuronlike adaptive elements that can solve difficult learning control problems](https://doi.org/10.1109/TSMC.1983.6313077), IEEE Transactions on Systems, Man, and Cybernetics 13(5), 834–846 (1983)
- Florian, [Correct equations for the dynamics of the cart-pole system](https://coneural.org/florian/papers/05_cart_pole.pdf) (2007)
- Williams, Simple statistical gradient-following algorithms for connectionist reinforcement learning, Machine Learning (1992)
- Schulman et al., [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) (2015)
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017)
- Towers et al., [Gymnasium: A Standard Interface for Reinforcement Learning Environments](https://arxiv.org/abs/2407.17032) (2024)
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024): GRPO
- Ahmadian et al., [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740) (2024): RLOO
- Liu et al., [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (2025): Dr. GRPO
- Huang et al., [CleanRL](https://github.com/vwxyzjn/cleanrl) (2022), y [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) (2022)
