<!-- i18n: source=README.md sha256=09415dc0be10 -->
# Módulo 26: RL con un verificador

Cuando un programa califica la respuesta, ¿qué cambia de verdad el aprendizaje por
refuerzo en un modelo de lenguaje?

El módulo 24 entrenó una política a partir de recompensas en CartPole. El módulo 22
terminó con los modelos de razonamiento, entrenados con aprendizaje por refuerzo y una
regla que comprueba la respuesta final. Este módulo junta las dos cosas a escala de
juguete. Un modelo pequeño suma números de 3 cifras; un programa dice si acertó o falló;
el modelo aprende solo de eso. Tiene cuatro secciones, cada una con una figura y sus
números al lado:

1. **El modelo base**: el char-GPT del módulo 04, entrenado con sumas y detenido pronto, así que acierta el 59% de las veces.
2. **GRPO, Dr. GRPO y RLOO a mano**: tres maneras de convertir las recompensas de un grupo en un empuje, 3 semillas cada una.
3. **Qué cambió, y dos controles**: pass@1 frente a pass@k, la longitud de las respuestas, la distancia al modelo base y recompensas a cara o cruz.
4. **Al estilo de la biblioteca**: el `GRPOTrainer` de TRL con LoRA sobre SmolLM2-360M-Instruct, las mismas sumas, la misma regla.

Cada número de este README sale de un archivo JSON de [`results/`](results/), escrito
por el script que lo midió. Lo que esperábamos se escribió en
[`results/expectations.json`](results/expectations.json) antes de las ejecuciones de las
secciones 2 y 3; las [notas de laboratorio](#notas-de-laboratorio) evalúan cada línea.

Este es el tercer módulo de la ruta 9, **Actuar y planificar**. Va después del
[módulo 25](../25-world-models-and-planning/README.md) en el orden de lectura, y usa el
gradiente de política del [módulo 24](../24-reinforcement-learning/README.md), el techo
de pass@k del [módulo 22](../22-reasoning-at-test-time/README.md), la KL respecto a un modelo
de referencia del [módulo 17](../17-learning-from-preferences/README.md) y el char-GPT del
[módulo 04](../04-attention-transformer/README.md).
Luego, el [módulo 35](../35-evolution-with-an-llm-mutator/README.md) conserva el
verificador y abandona las actualizaciones de los pesos: un modelo de lenguaje propone
programas y el verificador conserva o descarta cada uno.

**🕹 Interactivo:** [RL con un verificador](../../explorables/26-rl-with-a-checker.html):
invierte las recompensas de un grupo y mira las tres ventajas; reproduce las curvas de
entrenamiento; desliza k y compara pass@k antes y después.

**✅ Cuestionario:** [10 preguntas](../../quizzes/26.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- escribir una recompensa de verificador y las ventajas de grupo de GRPO, Dr. GRPO y RLOO;
- decir por qué RLOO y Dr. GRPO entrenan igual con Adam, y qué hace la división por la longitud de GRPO;
- leer pass@k con el estimador insesgado, y decir qué significaría un cruce con el modelo base;
- leer la KL respecto al modelo base como una medida de cuánto movió el entrenamiento la política;
- ejecutar un control con recompensas aleatorias y decir qué descarta;
- ejecutar la misma receta con TRL y LoRA en un modelo de chat real.

## Preparación

```bash
cd modules/26-rl-with-a-checker/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| Nada, para las secciones 1 a 3 | | las sumas, el modelo y el verificador se crean aquí |
| `HuggingFaceTB/SmolLM2-360M-Instruct`, revisión `a10cc151` | ~700 MB | la caché de Hugging Face; el módulo 05 o el 17 ya lo descargó; solo lo necesita la sección 4 |

**La protección del portátil.** Todos los scripts importan `src/common.py` antes que torch.
Ese archivo fija `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`, y fija torch en 4 hilos de CPU.
Las secciones 1 a 3 se ejecutan en la CPU: el modelo tiene 59 376 pesos, y a ese tamaño la
CPU es rápida y repetible. Las ejecuciones de más de unos minutos van en tramos de menos de
cinco, y cada uno sigue donde se detuvo el anterior.
Cada script registra su tiempo y su pico de memoria en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver MPS |
|---|---|---|---|
| `src/sft.py` | 1.69 | 0.85 GB | 0 (CPU) |
| `src/rl.py --base` | 0.88 | 0.79 GB | 0 (CPU) |
| `src/rl.py`, una ejecución de 300 pasos (15 ejecuciones) | 2.08 a 4.13 | 0.93 GB como mucho | 0 (CPU) |
| `src/library.py`, cada etapa o tramo (6 en total) | 1.97 a 4.27 | 0.75 GB como mucho | 2.39 GB como mucho |

Medido en un Apple M5 con 16 GB, Python 3.12, torch 2.14.1, TRL 1.14.2, mientras otros
trabajos compartían la máquina; la mayor parte de la variación en los minutos es esa carga.
Cada ejecución y cada evaluación tiene su semilla; el modelo base salió idéntico byte a
byte al entrenarlo dos veces.

## 1 · El modelo base

[`src/task.py`](python/src/task.py) contiene la tarea y el verificador. Un prompt es
`374+485=`, con los dos números entre 100 y 999. Una respuesta termina en `.` y viene en
uno de dos estilos:

| Estilo | Respuesta | Caracteres |
|---|---|---|
| directo | `859.` | 4 a 5 |
| desarrollado ("worked" en las figuras) | `[4+5=9,7+8+0=15,3+4+1=8]859.` | 27 a 31 |

El estilo desarrollado suma columna por columna desde la derecha, con la llevada incluida,
y luego escribe el resultado: una cadena de pensamiento, puesta por escrito. El **verificador**
lee solo el número que sigue al último `]` (o la respuesta entera cuando no hay ninguno):
recompensa 1 si es el resultado correcto y la respuesta terminó; si no, 0. Nunca califica los
pasos.

[`src/sft.py`](python/src/sft.py) entrena el char-GPT del módulo 04
([`src/gpt.py`](python/src/gpt.py), copiado sin cambios) con la pérdida del siguiente
carácter, sobre ejemplos directos en un 80% y desarrollados en un 20%. Lo hicimos más
pequeño que el del módulo 04, 2 capas de anchura 48, para que siga aprendiendo cuando lo
detenemos: con un entrenamiento lo bastante largo, un modelo de este tamaño aprende por
completo la suma de 3 cifras, y entonces al RL no le queda nada que hacer. 3 000 pasos de
Adam de 256 ejemplos, tasa 10⁻³; 500 sumas de prueba quedan reservadas, fuera de todo
entrenamiento, aquí y en la sección 2.

![Exactitud del modelo base durante el entrenamiento, por estilo; exactitud de cada estilo al detenerlo](figures/base.png)

| Modelo base, 500 sumas de prueba, 128 muestras de cada una a temperatura 1 | Valor |
|---|---|
| Aciertos, una muestra (pass@1) | 59.1% |
| Aciertos, voraz (greedy: siempre el carácter más probable) | 58.4% |
| Muestras en el estilo desarrollado | 24.7% |
| Muestras directas correctas | 48.5% |
| Muestras desarrolladas correctas | 91.2% |
| Longitud media de la respuesta | 10.7 caracteres |

El modelo base ya conoce una manera mejor de responder: las respuestas desarrolladas son
correctas el 91.2% de las veces; las directas, el 48.5%. Pero elige el estilo desarrollado
solo una cuarta parte de las veces, más o menos tan a menudo como aparece en sus datos de
entrenamiento. La decodificación voraz lo elige en el 2% de las sumas (`results/sft.json`).
Esa brecha es lo que el RL puede aprovechar.

## 2 · GRPO, Dr. GRPO y RLOO a mano

[`src/rl.py`](python/src/rl.py) ejecuta un mismo bucle para todos los métodos. En cada uno
de los 300 pasos:

1. saca 32 sumas de entrenamiento;
2. muestrea un **grupo** de G = 8 respuestas para cada una, a temperatura 1;
3. puntúa las 256 respuestas con el verificador;
4. convierte las 8 recompensas de cada grupo en 8 **ventajas**: cuánto empujar cada respuesta hacia arriba o hacia abajo;
5. da un paso de Adam (tasa 5 × 10⁻⁵) sobre la pérdida del gradiente de política: el opuesto de la ventaja, multiplicado por la log-probabilidad de cada carácter de la respuesta.

El punto 5 es el REINFORCE del módulo 24. No hay red de valor: el grupo es la línea base.
Los métodos se diferencian en el punto 4 y en cómo el punto 5 suma los caracteres (el 32 de abajo es la longitud máxima permitida de una respuesta, en caracteres):

| Método | Ventaja de la respuesta i | Los caracteres de una respuesta se |
|---|---|---|
| **GRPO** (Shao et al., 2024) | (rᵢ − media del grupo) / (desviación estándar del grupo + 10⁻⁴) | promedian sobre la longitud de la propia respuesta |
| **Dr. GRPO** (Liu et al., 2025) | rᵢ − media del grupo | suman, y luego se dividen entre 32 en todas las respuestas |
| **RLOO** (Ahmadian et al., 2024) | rᵢ − media de las otras 7 | suman, y luego se dividen entre 32 en todas las respuestas |

De las fórmulas se siguen tres hechos, antes de cualquier ejecución:

- **Un grupo en el que las 8 respuestas puntúan igual no enseña nada**: todas las ventajas son 0. A medida que el modelo mejora, más grupos aciertan por completo, y el empuje se apaga.
- **RLOO es Dr. GRPO por 8/7.** rᵢ − (S − rᵢ)/7 = (8/7)(rᵢ − S/8), donde S es la suma de las recompensas del grupo. Adam divide cada paso entre una media móvil del tamaño del gradiente, así que un factor constante se cancela.
- **El promedio por longitud de GRPO favorece las respuestas erróneas largas.** Una respuesta de 28 caracteres con ventaja −1 recibe, en cada carácter, 1/7 del empuje de una de 4 caracteres. Dr. GRPO quita el promedio, y con él el sesgo (`tests/test_solutions.py` comprueba el 1/7).

El GRPO del artículo de DeepSeekMath también recorta la actualización y añade una
penalización KL. El **recorte** (clip), tomado de PPO (módulo 24), vigila, para cada carácter de una
respuesta, el cociente entre su probabilidad con la política nueva y con la antigua: cuando un lote ya
lo ha empujado más allá de 0.8 o 1.2, ese carácter no recibe más empuje de ese lote.
Nosotros damos un solo paso por lote, así que ese cociente es 1 y el recorte nunca actúa (el
último control de la sección 3 lo activa). No usamos penalización KL, igual que Dr. GRPO y
que TRL por defecto, y en su lugar medimos la KL.
La **KL respecto al modelo base** (divergencia de Kullback-Leibler, módulo 17) es cuánto más
probables le parecen al modelo entrenado sus propias respuestas de lo que le parecen al
modelo base, en promedio, en unidades logarítmicas: 0 cuando los dos coinciden, mayor cuanto
más se separan. La medimos en **nats** (logaritmo natural) por respuesta, sumada sobre los
caracteres de la respuesta.

![Recompensa, proporción de respuestas desarrolladas, KL respecto al modelo base y longitud de las respuestas erróneas a lo largo de 300 pasos](figures/training.png)

| Tras 300 pasos, media de 3 semillas (intervalo) | GRPO | Dr. GRPO | RLOO |
|---|---|---|---|
| pass@1 | 94.0% (93.9–94.2) | 94.9% (94.7–95.1) | 94.9% (94.7–95.1) |
| Voraz | 99.9% | 99.7% | 99.8% |
| Respuestas desarrolladas | 99.2% | 98.4% | 98.4% |
| Respuestas desarrolladas correctas | 94.3% | 95.5% | 95.5% |
| Longitud media de la respuesta | 29.0 | 28.8 | 28.9 |
| Longitud de las respuestas erróneas, pasos 100–290 | **26.4** | 24.2 | 24.1 |
| Grupos con todo correcto o todo erróneo, pasos 100–290 | 55.5% | 61.3% | 60.7% |
| KL respecto al modelo base, nats por respuesta | 1.40 | 1.36 | 1.36 |

Qué muestran las ejecuciones:

- **Los tres métodos suben pass@1 del 59.1% a alrededor del 94–95%.** La mayor parte de la ganancia llega en los primeros 50 pasos.
- **La mayor parte es un cambio de estilo.** La proporción de respuestas desarrolladas pasa del 24.7% a más del 98%, y la respuesta media, de 10.7 caracteres a unos 29. La exactitud dentro del estilo desarrollado se mueve menos: del 91.2% al 94–96%. El RL encontró la manera de responder que al modelo base ya le salía bien, y la convirtió en la habitual. Es una versión en pequeño de las cadenas de R1-Zero, que se alargan durante el entrenamiento (módulo 22, sección 4): ninguna recompensa pedía respuestas más largas; las respuestas más largas acertaban más a menudo.
- **RLOO y Dr. GRPO son aquí un solo método.** Con la misma semilla muestrearon las mismas respuestas, y registraron la misma recompensa del lote en todos los pasos registrados antes de los pasos 110, 180 y 170 de las tres semillas; después, el redondeo de coma flotante hace que una muestra sea distinta y las ejecuciones se separan, con menos de 0.5 puntos de diferencia al final.
- **GRPO mantiene más largas las respuestas erróneas**: 26.4 caracteres frente a 24.2 y 24.1, en los pasos 100 a 290, en las 3 semillas (intervalos 26.2–26.5 frente a 23.5–24.7). Su pass@1 termina unos 0.8 puntos por debajo. Las dos cosas van en la dirección que describen Liu et al. (2025); aquí el efecto es pequeño, porque ninguna respuesta pasa de 31 caracteres.
- **El modelo se alejó unos 1.4 nats por respuesta del modelo base**, y dejó de moverse cuando la mayoría de los grupos ya acertaban por completo.

## 3 · Qué cambió, y dos controles

**pass@1 frente a pass@k.** pass@k es la probabilidad de que al menos uno de k intentos sea
correcto: el "alguna de las n es correcta" del módulo 22. A partir de n = 128 muestras con c
correctas, la estimación insesgada es 1 − C(n − c, k) / C(n, k) (Chen et al., 2021).

Yue et al. (2025) encontraron que los modelos entrenados así ganan en pass@1, pero que su
modelo base sin entrenar gana con k grande: el entrenamiento estrecha el abanico del
modelo a respuestas que ya daba, y pierde algunas que a veces encontraba. Eso se vería aquí como un
cruce: la curva del modelo base pasaría por encima de la del entrenado.

![pass@k del modelo base y de cada brazo; pass@k menos el del modelo base](figures/passk.png)

| pass@k, 500 sumas de prueba | k = 1 | 2 | 4 | 8 | 16 | 128 |
|---|---|---|---|---|---|---|
| Modelo base | 59.1% | 76.3% | 89.0% | 96.8% | 99.56% | 100% |
| GRPO | 94.0% | 99.38% | 99.94% | 99.995% | 100% | 100% |
| Dr. GRPO | 94.9% | 99.50% | 99.93% | 99.99% | 99.999% | 100% |
| RLOO | 94.9% | 99.55% | 99.95% | 99.99% | 99.999% | 100% |
| Recompensa aleatoria | 4.6% | 8.1% | 13.1% | 19.3% | 26.1% | 44.5% |
| Recompensa aleatoria, 4 pasos recortados | 2.4% | 3.9% | 5.9% | 8.6% | 12.1% | 27.7% |

**No hay cruce.** Los modelos entrenados igualan o superan al modelo base en todos los k. El
modelo base acierta cada una de las 500 sumas de prueba al menos una vez en 128 intentos, y
también lo hace cada modelo entrenado: no se pierde ninguna suma. La prueba no puede mostrar
aquí un cruce, por una razón sencilla: con k = 16 el modelo base ya está en el 99.56%, así
que no queda sitio por encima de él. En esta tarea el modelo base "sabe" todas las
respuestas; el RL hizo que dijera primero la correcta. Eso encaja con la lectura de Yue et
al., la del estrechamiento (la ganancia está en elegir, no en respuestas nuevas), sin poner
a prueba su afirmación de que algo se pierde. Para ponerla a prueba hace falta una tarea más
difícil, en la que el modelo base falle algunas sumas incluso con k grande.

**Dos controles con recompensas a cara o cruz.** Si la recompensa no lleva información,
¿sigue ayudando el RL? R. Shao et al. (2025; no es el Shao del artículo de GRPO) hicieron
subir 21.4 puntos a un modelo de matemáticas Qwen2.5 en MATH-500, una prueba de 500 problemas
de competiciones de matemáticas, con recompensas aleatorias, frente a 29.1 con las verdaderas, y
atribuyeron el efecto al recorte de GRPO, que favorece lo que el modelo ya hace a menudo;
otras familias de modelos no mejoraron. Nuestros controles reparten recompensas de 1 al
azar, con la tasa de éxito real del lote, así que dan tantos 1 como daría el verificador, tan
a menudo a las respuestas erróneas como a las correctas:

- **random** (recompensa aleatoria): GRPO, un paso por lote, como arriba;
- **random_clip** (la misma, con recorte): GRPO con 4 pasos de Adam por lote y el recorte de PPO en 0.2, la configuración en la que Shao et al. ven actuar el recorte.

Ninguno ayuda. Los dos destrozan el modelo: pass@1 cae del 59.1% al 4.6% (de 2.0 a
9.2 según la semilla) y al 2.4% (de 1.0 a 4.6), y la KL respecto al modelo base sube a 12.8 y 24.6 nats por
respuesta, de nueve a dieciocho veces la de las ejecuciones con recompensa verdadera. Las
ventajas que reparte una moneda dan cero de media en muchas tiradas, pero cada paso sigue siendo un
paso completo de Adam en una dirección al azar, y nada tira del modelo hacia atrás: no hay
penalización KL y, a diferencia de las ejecuciones con recompensa verdadera, al principio
casi no hay grupos con todas las puntuaciones iguales (el 2% de los grupos en el paso 0,
frente al 17%) que amortigüen los pasos. Luego el daño se alimenta a sí mismo: a medida que
el modelo empeora, la tasa de la moneda baja con la tasa real, y en más grupos todas las
puntuaciones son 0. Lo leemos como un paseo aleatorio; no pusimos a prueba esa lectura.

**Escrito antes de las ejecuciones**
([`results/expectations.json`](results/expectations.json)): seis de ocho expectativas
cumplidas. Las dos fallidas fueron las de los controles con recompensas aleatorias (E6, E7).
Esperábamos que una moneda dejara el modelo cerca del modelo base, y lo destrozó. Las
[notas de laboratorio](#notas-de-laboratorio) evalúan cada línea y dicen qué habíamos visto
antes de escribirlas.

No se cambió nada después de las ejecuciones. Las dos expectativas fallidas son las que más
enseñan: en este modelo, una recompensa que no sigue la verdad no deja el modelo como estaba;
lo destroza. Eso encaja con la observación de los propios Shao et al. de que la ganancia con
recompensas aleatorias depende del modelo; no dice por qué mejoró su modelo Qwen.

**Qué muestra esto, y qué no.** Una tarea, un modelo pequeño, una tasa de aprendizaje, 3
semillas. Muestra, en un modelo cuyos números son todos nuestros, que una recompensa de
verificador puede subir pass@1 en 35 puntos sobre todo eligiendo un estilo que el modelo base
ya tenía, que RLOO y Dr. GRPO coinciden con Adam, y que el promedio por longitud de GRPO deja
respuestas erróneas más largas. No pone a prueba el cruce, y no dice cómo escala nada de esto
a modelos con miles de millones de pesos.

## 4 · Al estilo de la biblioteca

[`src/library.py`](python/src/library.py) ejecuta la misma receta con el `GRPOTrainer` de TRL
y un adaptador LoRA (módulo 06: matrices pequeñas de rango bajo entrenadas junto a pesos
congelados; rango 16 en cada matriz de atención y de MLP) sobre SmolLM2-360M-Instruct, el
modelo de chat de los módulos 05 y 17, en bfloat16 en la GPU. El prompt es un turno de chat,
`What is 374+485? Reply with the number
only.` ("¿Cuánto es 374+485? Responde solo con el
número."); las sumas se sacan de la misma manera, y las 200 sumas de prueba son las primeras
200 de las 500 de la sección 1. Los ajustes siguen la sección 2 donde TRL lo permite:
`loss_type="grpo"`, `scale_rewards="group"`, `beta=0` (sin penalización KL), 8 respuestas por
suma a temperatura 1, 4 sumas por paso, 120 pasos, tasa 10⁻⁴, respuestas cortadas en 16
tokens. El verificador es una función normal de Python a la que TRL llama con cada lote de
respuestas.

**Hubo que cambiar el verificador una vez.** El modelo ignora la indicación "number only"
(solo el número) y repite la pregunta: `865 + 673 = 1548`. Un primer verificador leía el
primer número de la respuesta, así que leía la pregunta, y le dio al modelo sin entrenar un
0.0% con decodificación voraz (`results/library_base_first_number.json`). Ahora el
verificador lee el último número. Dos tramos de entrenamiento habían empezado con el primer
verificador (uno de ellos en float32, antes del cambio a bfloat16); los detuvimos y borramos
los dos. El módulo conserva las dos evaluaciones del modelo sin entrenar. Un programa de
recompensa es código, y necesita pruebas como cualquier otro: `tests/test_solutions.py` lo
comprueba con respuestas escritas a mano.

![Recompensa del verificador durante el entrenamiento; pass@k antes y después, con la exactitud voraz de antes](figures/library.png)

| SmolLM2-360M-Instruct, 200 sumas de prueba, 16 muestras de cada una | Antes | Después de 120 pasos |
|---|---|---|
| pass@1 (una muestra, temperatura 1) | 22.1% | 78.8% |
| pass@4 | 59.9% | 86.9% |
| pass@16 | 91.0% | 91.0% |
| Voraz | 68.5% | 80.5% |
| Longitud de la respuesta, en tokens | 11.4 | 14.5 |
| Sumas acertadas al menos una vez en 16, solo antes / solo después | 16 | 16 |

El entrenamiento tardó 15.0 minutos en cuatro tramos; la recompensa del lote subió del 18% en
el paso 5 al 92% de media en los pasos 105 a 120 (`results/library_train.json`).

Qué muestra la ejecución:

- **La mayor parte de la ganancia en pass@1 cierra la brecha entre muestrear y decodificar de forma voraz.** Muestreado a temperatura 1, el modelo sin entrenar acierta el 22.1% de las veces; con decodificación voraz, el 68.5%. El entrenamiento llevó la respuesta probable de acertar en el 68.5% de las sumas a acertar en el 80.5%, e hizo que las muestras coincidieran con ella.
- **Con k = 16 los dos se encuentran: 91.0% cada uno.** 16 sumas que el modelo base acertó al menos una vez en 16 no se aciertan nunca después del entrenamiento, y otras 16 se aciertan por primera vez. Ese es el estrechamiento que describen Yue et al., a pequeña escala, compensado aquí por otras tantas ganancias; 200 sumas y una semilla son demasiado poco para decir qué lado gana.
- **El formato también se movió.** Después del entrenamiento, las respuestas voraces dicen `865 + 673 = 1538.`: la misma forma, la suma correcta más a menudo.

La sección 2 hizo a mano lo que `GRPOTrainer` hace aquí: muestrear un grupo, llamar a la
función de recompensa, normalizar dentro del grupo, ponderar la log-probabilidad de cada
token. TRL añade la agrupación en lotes, la generación, LoRA, los registros y la reanudación
desde checkpoints, y le pone nombre a cada decisión de la sección 2 en su configuración:
`loss_type="dr_grpo"` con `scale_rewards="none"` sería Dr. GRPO.

## Ejecútalo

Reconstruye el modelo base, cada ejecución y cada número (unos 50 minutos de ejecuciones en
tramos, en la CPU):

```bash
uv run python src/sft.py
```

```bash
uv run python src/rl.py --base
```

```bash
uv run python src/rl.py --all
```

Repite el último comando hasta que imprima `remaining: 0`; se salta las ejecuciones cuyo
archivo ya existe. Después evalúa las ejecuciones y vuelve a dibujar:

```bash
uv run python src/analyse.py --figures
```

Al estilo de la biblioteca, cada comando en menos de cinco minutos; repite `train` hasta que
imprima `remaining steps: 0`:

```bash
uv run python src/library.py base
```

```bash
uv run python src/library.py train
```

```bash
uv run python src/library.py after
```

Vuelve a dibujar las figuras, o reescribe el bloque de datos del explorable, a partir de los
JSON guardados en el repositorio, sin ningún modelo:

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar, y
corre en un segundo, sin entrenamiento.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_advantages.py`**: escribe las tres ventajas e imprímelas para cuatro
  grupos. Predice primero qué recibe, con cada regla, la única respuesta correcta de un grupo
  de 8.
- **(b) `exercise_b_pass_at_k.py`**: escribe el pass@k insesgado y la curva sobre las 500
  sumas de prueba; imprímela para el modelo base y para cada ejecución con la semilla 0, y
  compara con la tabla de la sección 3.
- **(c) `exercise_c_loss.py`**: escribe cómo suma la pérdida los caracteres de una respuesta,
  de las dos maneras. Predice primero cuánto menor es, con GRPO, el empuje sobre cada carácter
  de una respuesta de 28 caracteres.

## Pruebas

```bash
uv run pytest
```

37 pruebas, unos segundos, sin entrenamiento. Comprueban la tarea y los dos verificadores con
casos escritos a mano, nuestras soluciones frente a `src/`, cada pass@k frente a los recuentos por
suma, el resumen frente a las ejecuciones, el presupuesto del portátil y el explorable frente
a los resultados.

## Para ir más lejos

- Añade una penalización KL al brazo de recompensa aleatoria (β = 0.04, como en DeepSeekMath)
  y mira si mantiene el modelo cerca del modelo base. Escribe primero qué esperas.
- Haz la tarea más difícil (sumas de 4 cifras, o un modelo base detenido antes), para que el
  modelo base falle algunas sumas incluso con k = 128, y busca otra vez el cruce.
- Entrena con una sola suma, como hacen Wang et al. (2025) con un solo problema de
  matemáticas, y mide pass@1 en las 500 sumas de prueba.
- Dale al estilo desarrollado una recompensa propia y mira si los pasos se vuelven más exactos,
  o solo más largos.

## Punto de control: ahora deberías poder…

- escribir una recompensa de verificador y las tres ventajas de grupo;
- decir por qué un grupo con todo correcto no enseña nada, y qué efecto tiene eso hacia el final del entrenamiento;
- decir por qué RLOO y Dr. GRPO son un solo método con Adam, y qué hace el promedio por longitud de GRPO;
- leer pass@k frente a pass@1 y decir qué significaría un cruce, y cuándo una prueba no puede mostrarlo;
- decir por qué importa un control con recompensas aleatorias, y qué mostró aquí;
- ejecutar GRPO con TRL y LoRA, y leer sus registros.

## Siguiente

El [módulo 35](../35-evolution-with-an-llm-mutator/README.md) conserva el verificador y
abandona las actualizaciones de los pesos: un modelo de lenguaje propone programas, y solo el
recuento del verificador decide cuáles sobreviven.

## Enlaces

- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024), que presenta GRPO
- Ahmadian et al., [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://arxiv.org/abs/2402.14740) (2024), RLOO
- Liu et al., [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (2025), Dr. GRPO
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025)
- Yue et al., [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) (2025)
- Liu et al., [ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models](https://arxiv.org/abs/2505.24864) (2025), la réplica a Yue et al.
- Shao et al., [Spurious Rewards: Rethinking Training Signals in RLVR](https://arxiv.org/abs/2506.10947) (2025)
- Wang et al., [Reinforcement Learning for Reasoning in Large Language Models with One Training Example](https://arxiv.org/abs/2504.20571) (2025)
- Wang et al., [Tina: Tiny Reasoning Models via LoRA](https://arxiv.org/abs/2504.15777) (2025)
- Chen et al., [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (2021), el estimador insesgado de pass@k
- Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) (2017), el recorte
- [GRPOTrainer de TRL](https://huggingface.co/docs/trl/grpo_trainer) · [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)

## Notas de laboratorio

### Las expectativas, evaluadas

**Escrito antes de las ejecuciones** ([`results/expectations.json`](results/expectations.json),
evaluado en `results/rl.json` → `expectations_met`). Antes de escribirlas habíamos visto el
modelo base y dos ejecuciones piloto de GRPO, semilla 0, que sirvieron para elegir la tasa de
aprendizaje (3 × 10⁻⁴ movía la política 0.9 nats en un paso; 5 × 10⁻⁵ no); las dos se borraron.

| | Expectativa | Resultado |
|---|---|---|
| E1 | todos los brazos con recompensa verdadera llegan a pass@1 ≥ 85%, en todas las semillas | cumplida: 93.9% como mínimo |
| E2 | RLOO y Dr. GRPO terminan a 2 puntos o menos uno del otro | cumplida: 94.9% y 94.9% |
| E3 | las respuestas erróneas de GRPO son más largas que las de Dr. GRPO en ≥ 1 carácter | cumplida: 26.4 frente a 24.2 |
| E4 | proporción de respuestas desarrolladas por encima del 90% en todas las ejecuciones con recompensa verdadera | cumplida: 98.1% como mínimo |
| E5 | sin cruce; como mucho 5 sumas perdidas por ejecución | cumplida, aunque la prueba no dejaba sitio (ver arriba) |
| E6 | random: pass@1 a 5 puntos o menos del 59.1%, KL por debajo de 0.3 | **fallida**: 4.6%, KL 12.8 |
| E7 | random_clip: el estilo directo, más probable, crece; pass@1 cae de 0 a 10 puntos | **fallida**: proporción de respuestas desarrolladas del 32% al 98% según la semilla, pass@1 2.4% |
| E8 | KL respecto al modelo base por encima de 1 nat en todas las ejecuciones con recompensa verdadera | cumplida: 1.32 como mínimo |
