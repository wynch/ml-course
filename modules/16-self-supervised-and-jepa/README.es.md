<!-- i18n: source=README.md sha256=95f1bd481a2c -->
# Módulo 16: Aprendizaje autosupervisado y JEPA

La sección 4 del [módulo 13](../13-inside-vision-and-jepa/README.md) sondeó un
codificador JEPA que venía ya entrenado. Aquí entrenas el tuyo. Este módulo entrena un
codificador de imágenes sin ninguna etiqueta, de tres maneras, una de ellas un pequeño
I-JEPA, y pregunta qué le enseña cada una; después muestra cómo puede fallar un JEPA.
Tiene cuatro secciones, cada una con una figura y los números al lado:

1. **Tres objetivos, un codificador**: SimCLR, la reconstrucción enmascarada y un pequeño I-JEPA, frente a un codificador aleatorio y uno supervisado.
2. **El colapso**: la salida fácil de una pérdida JEPA, mostrada y bloqueada de cuatro maneras.
3. **Qué conserva cada codificador**: sondas para la clase, el color medio y la rotación.
4. **Al estilo de Hugging Face**: una sonda lineal sobre DINOv2-small; LeJEPA, LeVJEPA y V-JEPA en un párrafo.

Cada número de este README sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió.

Para la pregunta de la ruta 5, este módulo mantiene la red y cambia la pérdida. Lo que
un codificador conserva depende de lo que pide su pérdida, y una pérdida que tiene una
salida fácil la toma.

Este es el tercer módulo de la ruta 5, **Cómo funciona el aprendizaje**. Después, el
[módulo 29](../29-learning-new-keeping-old/README.md) pregunta qué olvida un modelo
cuando aprende algo nuevo. Más adelante, el
[módulo 25](../25-world-models-and-planning/README.md) reutiliza el objetivo JEPA de
este módulo para construir un modelo del mundo y planificar en él.

**🕹 Interactivo:** [Aprendizaje autosupervisado y JEPA](../../explorables/16-self-supervised-and-jepa.html):
entrena un JEPA de dos dimensiones en el navegador, activa y desactiva el stop-grad, el
codificador objetivo EMA y el término de varianza, y observa un medidor de la desviación estándar
de los latentes; luego reproduce las ejecuciones de colapso y las sondas de este módulo.

**✅ Cuestionario:** [10 preguntas](../../quizzes/16.html): ponte a prueba cuando hayas ejecutado los scripts.

## Objetivos

Al terminar podrás:

- decir qué es un objetivo autosupervisado, y escribir la pérdida de SimCLR;
- entrenar un pequeño codificador de tres maneras y compararlas de forma justa, frente a un suelo y un techo;
- decir por qué una pérdida JEPA puede colapsar, y nombrar cuatro maneras de impedirlo;
- medir el colapso de dos maneras (la dispersión de los latentes y su rango efectivo) y decir qué se le escapa a cada una;
- sondear un codificador para saber qué conserva más allá de la clase;
- sondear un DINOv2 preentrenado del Hub de Hugging Face.

## Preparación

Necesitas CIFAR-10: 50 000 imágenes de entrenamiento y 10 000 de prueba, de 32 × 32
píxeles, en diez clases. La sección 4 añade DINOv2-small. Ningún script lee una etiqueta
mientras entrena un codificador, salvo para el techo supervisado. Cada script tarda menos
de cinco minutos y limita su propia memoria; puedes leer la lección sin ejecutar nada.
Descargas, tiempos y memoria: [Ejecútalo](#ejecútalo). El límite de memoria y una
comprobación de MPS frente a CPU: [notas de laboratorio](#notas-de-laboratorio).

## 1 · Tres objetivos, un codificador

Un objetivo **autosupervisado** fabrica él mismo, a partir de la entrada, lo que el
modelo debe predecir. Tres familias, un ejemplo de cada una:

- **Contrastivo: SimCLR** (Chen et al., 2020). Transforma cada imagen dos veces: recorte
  aleatorio (20–100% del área), volteo, variación aleatoria del color, a veces paso a
  gris. Las dos vistas de una imagen deben quedar cerca una de otra, y lejos de todas las
  demás vistas del lote (batch). La pérdida, NT-Xent, es una entropía cruzada: cada vista
  debe reconocer a su pareja entre las otras 2B − 1 vistas, por similitud coseno dividida
  por una temperatura τ = 0.2. La comparación se hace después de una pequeña cabeza de
  proyección, que se descarta tras el entrenamiento.
- **Reconstrucción enmascarada** (en el espíritu de MAE, He et al., 2021). Oculta el 60%
  de los 64 parches de 4 × 4 píxeles, poniéndolos a la media del conjunto de datos; el
  codificador ve el resto, y un pequeño decodificador debe redibujar los píxeles ocultos.
  La pérdida es el error cuadrático solo en los píxeles ocultos.
- **Predecir latentes: I-JEPA-lite** (a partir de I-JEPA, Assran et al., 2023). Oculta
  cuatro rectángulos de la cuadrícula de 8 × 8 (cada uno cubre el 15–20%). El codificador
  ve el resto; un predictor debe adivinar, celda por celda, lo que un segundo codificador
  da para las celdas ocultas **de la imagen completa**. El segundo codificador es una
  media móvil lenta del primero (EMA, momentum de 0.996 que sube a 1.0) y no recibe
  gradiente. La pérdida compara latentes, no píxeles.

![Lo que ve cada objetivo para una imagen de prueba](figures/views.png)

**Un solo codificador.** Las cinco ejecuciones usan la misma CNN (`ssl_core.Encoder`,
295 104 parámetros): cinco convoluciones de 3 × 3 con GroupNorm y ReLU, dos de ellas con
stride 2, y luego una convolución de 1 × 1 que da 128 números por celda de un mapa de
8 × 8. La media de ese mapa, 128 números, es lo que leen las sondas. GroupNorm normaliza
los canales de cada imagen por grupos (aquí 8), usando solo los números de esa imagen. Se
usa aquí en lugar de BatchNorm: BatchNorm mezcla estadísticas de todo el lote, y eso por
sí solo puede impedir que un JEPA colapse, lo que ocultaría la sección 2. Las cabezas
difieren (la proyección de SimCLR 65 920 parámetros, el decodificador 198 723, el
predictor 313 344) y se descartan.

**Qué ve cada objetivo.** SimCLR recibe sus dos vistas muy transformadas. Los demás
objetivos, incluido el techo supervisado, reciben una sola vista ligera por imagen: un
recorte aleatorio del 60–100% del área y un volteo (`ssl_core.light_view`). Sin variación
del color y sin rotación, lo que importa para la sección 3.

**Un solo presupuesto.** Cada objetivo entrena durante 250 segundos de tiempo
transcurrido en MPS: AdamW, tasa de aprendizaje 10⁻³ × lote / 256, weight decay
(decaimiento de pesos) 0.05, warmup en el primer 5% del tiempo y luego coseno hasta cero.
No son cinco minutos completos: 250 segundos mantienen cada script, con la carga de datos
y las sondas incluidas, por debajo del límite de 5 minutos del portátil. Los mismos
segundos compran cantidades distintas de entrenamiento:

| Objetivo | Lote | Pasos | Imágenes vistas |
|---|---|---|---|
| supervisado | 256 | 7,029 | 1,799,424 |
| SimCLR | 512 (dos vistas de cada una) | 1,737 | 889,344 |
| reconstrucción enmascarada | 256 | 3,264 | 835,584 |
| I-JEPA-lite | 256 | 4,655 | 1,191,680 |

**La sonda.** Congela el codificador, toma los latentes promediados de las 50 000
imágenes de entrenamiento, estandariza cada uno de los 128 números y ajusta un
clasificador lineal (Adam, 100 épocas, en la CPU, para que dé la misma respuesta cada
vez). Reporta su exactitud en las 10 000 imágenes de prueba. Dos referencias la
enmarcan: el **suelo**, el mismo codificador con sus pesos iniciales aleatorios, y el
**techo**, el mismo codificador entrenado con las etiquetas durante los mismos 250
segundos.

**Adivina primero.** Antes de mirar: ¿dónde crees que queda el codificador aleatorio,
si el azar da un 10%?

![Exactitud de la sonda lineal para cada objetivo](figures/probes.png)

| Codificador | Sonda de clase, 50 000 imágenes de entrenamiento | Sonda de clase, 10 000 |
|---|---|---|
| pesos aleatorios (suelo) | 41.8% | 40.1% |
| reconstrucción enmascarada | 47.4% | 45.2% |
| I-JEPA-lite | 50.1% | 47.9% |
| SimCLR | 59.8% | 57.9% |
| supervisado (techo) | 82.9% | 82.5% |

Los tres objetivos superan el suelo; ninguno se acerca al techo. Una CNN aleatoria ya
extrae características (features) aceptables en CIFAR-10 (41.8%, frente al 10% del azar), así que el
suelo importa: la reconstrucción enmascarada le suma 5.5 puntos, I-JEPA-lite 8.3, SimCLR
18.0.

**Qué muestra esto, y qué no.** Muestra hasta dónde llega cada objetivo en cuatro minutos
en un portátil, con una sola semilla y ajustes que no optimizamos. No ordena los
métodos de mejor a peor. Las ejecuciones publicadas entrenan durante cientos de épocas; las nuestras
vieron el equivalente a unas 17 a 36 épocas de imágenes, y de I-JEPA en particular se sabe
que necesita un entrenamiento largo. La ejecución supervisada tenía las etiquetas y cuatro
veces los pasos de optimizador de SimCLR. Lee las distancias al suelo, y no te aferres
demasiado a ellas.

Una elección se hizo mirando la sonda. I-JEPA pasa sus latentes objetivo por una layer
norm; I-JEPA-lite no. Unas pocas ejecuciones piloto de 60 segundos, puntuadas con esta
misma sonda en el conjunto de prueba, favorecían quitarla. Así que el número de
I-JEPA-lite tuvo una pequeña ronda de ajuste sobre la prueba que lo puntúa; tenlo en
cuenta al valorar sus 2.7 puntos de ventaja sobre la reconstrucción enmascarada.

## 2 · El colapso

Una pérdida JEPA compara dos salidas del mismo codificador. Lleva todas las imágenes a un
solo punto y la predicción es perfecta: la pérdida es cero y el codificador no ha
aprendido nada. Eso es el **colapso**. Una forma más leve, el **colapso dimensional**,
mantiene separados los latentes, pero solo a lo largo de unas pocas direcciones.

Dos medidores, sobre los latentes promediados de 2 048 imágenes de prueba:

- **desviación estándar normalizada**: normaliza cada latente en L2, toma la desviación
  estándar de cada uno de los 128 números a lo largo de las imágenes, promedia y
  multiplica por √128. Cerca de 1 cuando los latentes se reparten por la esfera; 0 cuando
  todos apuntan en la misma dirección. Ignora el tamaño, así que encoger no basta para
  engañarla.
- **rango efectivo**: los valores propios de la covarianza de los latentes, normalizados
  para que sumen 1; luego exp(entropía). 128 cuando todas las direcciones llevan la misma
  varianza, 1 cuando la lleva una sola. También ignora el tamaño, pero de otra manera: una
  nube encogida hasta un punto diminuto sigue teniendo un rango. RankMe (Garrido et al.,
  [2022](https://arxiv.org/abs/2210.02885)) es la misma idea, tomada de los valores
  singulares de los latentes en vez de los valores propios de la covarianza, y sus autores
  la usan para elegir ajustes sin etiquetas: entre ejecuciones de un mismo método, un
  rango más alto iba acompañado de una sonda mejor. Las ejecuciones de abajo muestran dónde falla
  eso.

`src/collapse.py` entrena el objetivo I-JEPA-lite de la sección 1 de cinco maneras, 120
segundos cada una, con el mismo codificador, predictor, máscaras, optimizador y semilla:

| Variante | Objetivo para las celdas ocultas | Término añadido |
|---|---|---|
| no stop-grad (sin stop-grad) | la salida del propio codificador para la imagen completa; el gradiente entra en ella | ninguno |
| stop-grad | la misma, separada del gradiente | ninguno |
| EMA | una media móvil del codificador (el I-JEPA-lite de la sección 1) | ninguno |
| VICReg var | como en no stop-grad | la bisagra (hinge) de varianza de VICReg sobre los latentes promediados: media sobre las dimensiones de max(0, 1 − desviación estándar) |
| SIGReg | como en no stop-grad | SIGReg sobre los latentes promediados, peso λ = 0.1: pérdida = 0.9 × predicción + 0.1 × SIGReg |

**SIGReg** (Balestriero y LeCun, [LeJEPA](https://arxiv.org/abs/2511.08544), 2025) pide
que los latentes se parezcan a una gaussiana estándar en todas las direcciones. Los
proyecta sobre 256 direcciones unitarias aleatorias y compara cada proyección con N(0, 1)
mediante el estadístico de Epps-Pulley: la distancia entre la función característica
empírica de la proyección y exp(−t²/2), ponderada e integrada sobre t. `ssl_core.sigreg`
ocupa unas diez líneas; lo escribes en el ejercicio (c).

**Adivina primero.** Antes de mirar la tabla: ¿cuál de las cinco variantes, si es que hay
alguna, acabará con una sonda de clase por encima del 40.1% del codificador aleatorio?

![Desviación estándar normalizada, rango efectivo y pérdida de predicción durante 120 segundos, cinco variantes](figures/collapse.png)

| Variante | Pasos | Pérdida de predicción al final | Desviación estándar normalizada | Rango efectivo (de 128) | Sonda de clase, 10 000 imágenes |
|---|---|---|---|---|---|
| no stop-grad | 1,598 | 0.00001 | 0.0015 | 17.8 | 38.1% |
| stop-grad | 2,272 | 0.055 | 0.138 | 2.9 | 35.3% |
| EMA | 2,207 | 0.038 | 0.461 | 5.6 | 44.8% |
| VICReg var | 1,529 | 0.011 | 0.882 | 1.0 | 20.3% |
| SIGReg | 1,375 | 0.285 | 0.968 | 7.8 | 22.1% |
| codificador aleatorio, sin entrenar | | | 0.162 | 16.0 | 40.1% |

Qué muestran las ejecuciones:

- **Sin stop-grad, el codificador colapsa.** En seis segundos la desviación estándar normalizada cae de
  0.16 a 0.005, y la pérdida de predicción a 0.0005; a los 120 segundos están en 0.0015 y
  10⁻⁵. Todos los latentes apuntan en la misma dirección. El rango efectivo, 17.8, no lo
  ve: mide la forma de la diminuta dispersión que queda e ignora su tamaño. La sonda
  todavía lee un 38.1%, porque reescala cada número antes de clasificar; la información
  que queda está en el quinto dígito.
- **El stop-grad por sí solo** conserva algo de dispersión en los latentes, pero usa unas tres direcciones; su
  sonda (35.3%) está por debajo del suelo.
- **La EMA** dispersa los latentes menos que los dos términos añadidos, en unas seis
  direcciones, y es la única variante cuya sonda acaba por encima del suelo (44.8% frente
  a 40.1%).
- **El término de varianza por sí solo** mantiene la desviación estándar cerca de 0.88 pero pone
  todos los latentes en una misma recta: rango efectivo 1.0 desde el primer registro, a los
  seis segundos. La bisagra quiere que cada número varíe; no le importa que los 128 varíen
  juntos. VICReg añade un término de covarianza contra eso; esta ejecución lo omite a
  propósito.
- **SIGReg** da la mayor dispersión de los latentes (0.968) y, de las cuatro defensas, el mayor número de
  direcciones (7.8); su pérdida de predicción es la más alta. Su sonda, 22.1%, está muy
  por debajo del suelo: dispersión no es lo mismo que utilidad. En el último paso registrado
  (1 300 de 1 375), el término SIGReg es unas 5.7 veces el término de predicción en la
  pérdida (0.1 × SIGReg ≈ 1.46 frente a 0.9 × 0.285 ≈ 0.26), así que esta ejecución
  entrena sobre todo los latentes promediados para que parezcan gaussianos. La pérdida
  multiplica el estadístico SIGReg por el tamaño del lote (`ssl_core.sigreg`), de modo que
  λ = 0.1 es aquí un peso grande. Un λ menor bien podría dar una sonda mejor; no lo
  barrimos.

**Los medidores no pueden elegir la ejecución.** Si eliges solo por los medidores, te
equivocas: la ejecución con el rango efectivo más alto (no stop-grad, 17.8) ha colapsado,
y, entre las defensas, la que más dispersa los latentes (SIGReg, 0.968) tiene una sonda del 22.1%. La
única por encima del suelo, EMA, no tiene ni lo uno ni lo otro. Los autores de RankMe
comparan ejecuciones de un mismo método, entrenadas hasta el final, que difieren en sus
ajustes; unas ejecuciones de dos minutos con defensas distintas son otro escenario. Aquí
solo la sonda, que tiene las etiquetas, distingue las ejecuciones.

**Es una demostración, no una medición.** Una semilla, 120 segundos, un solo peso por
término, y ajustes tomados de recetas para ViT, no afinados para esta CNN. El colapso de
la ejecución sin defensa es claro; el orden de las cuatro defensas según la sonda podría
cambiar con más tiempo u otros pesos. LeJEPA reporta que el entrenamiento
con SIGReg funciona bien a gran escala; dos minutos aquí no ponen eso a prueba.

## 3 · Qué conserva cada codificador

Una sonda de clase hace una pregunta. Aquí van dos más, sobre los mismos latentes
congelados:

- **color medio**: regresión ridge de los 128 números al rojo, verde y azul medios de la
  imagen; R² en el conjunto de prueba (1 = exacto);
- **rotación**: gira cada imagen 0°, 90°, 180° o 270°; un clasificador lineal debe decir
  cuánto (azar: 25%). Entrenado con 10 000 imágenes de entrenamiento en cuatro ángulos,
  probado con las 10 000 imágenes de prueba en cuatro ángulos.

**Adivina primero.** Antes de mirar: ¿qué codificador conservará mejor el color medio?

![Sondas de clase, color medio y rotación para cada codificador](figures/keeps.png)

| Codificador | Clase | R² del color medio | Rotación |
|---|---|---|---|
| pesos aleatorios | 41.8% | 0.921 | 47.4% |
| reconstrucción enmascarada | 47.4% | 0.987 | 49.2% |
| I-JEPA-lite | 50.1% | 0.938 | 48.1% |
| SimCLR | 59.8% | 0.775 | 53.1% |
| supervisado | 82.9% | 0.665 | 52.8% |
| DINOv2-small (sección 4) | 96.6% | 0.845 | 82.6% |

- **Color.** Una CNN aleatoria conserva bien el color medio (0.921). La reconstrucción
  enmascarada, que debe redibujar píxeles, es la que mejor lo conserva (0.987).
  Balestriero y LeCun ([2024](https://arxiv.org/abs/2402.11337)) explican por qué: una
  pérdida sobre píxeles gasta la capacidad del modelo en las direcciones en que más varían
  los píxeles, y el color medio está entre ellas; esas direcciones ayudan poco a nombrar
  el objeto. Littwin et al. ([2024](https://arxiv.org/abs/2407.03475)) muestran, en redes
  lineales profundas, que un JEPA favorece en cambio las características que mejor predicen
  el resto de la entrada. SimCLR, entrenado para dar la misma respuesta aunque varíe el
  color, conserva menos (0.775), y el codificador supervisado, que solo necesita el color
  en la medida en que ayuda a nombrar la clase, es el que menos conserva (0.665). Cada
  objetivo conserva lo que su tarea recompensa.
- **Rotación.** Ningún codificador pequeño distingue los ángulos mucho mejor que el
  aleatorio: de 47.4% a 53.1%. Ninguno vio una imagen girada en el entrenamiento, y la
  media del mapa conserva poco de dónde está cada cosa; puede que sea por eso. DINOv2
  llega al 82.6%.

La lectura del color encaja con lo que pide cada pérdida. Con una sola semilla por
codificador no podemos decir cuánto de las diferencias de 0.1 a 0.3 sobreviviría a una
nueva ejecución.

## 4 · Al estilo de Hugging Face

En el Hub hay codificadores autosupervisados entrenados a gran escala, listos para
sondear. [DINOv2](https://arxiv.org/abs/2304.07193) (Oquab et al., 2023) entrena un ViT
con dos pérdidas autosupervisadas, la autodestilación a partir de un maestro EMA (DINO) y
la predicción enmascarada en el espacio latente (iBOT), con 142 millones de imágenes
seleccionadas. El pequeño tiene 22 millones de parámetros:

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
h = model(pixel_values=x)                     # x: (B, 3, 224, 224), ImageNet-normalised
feats = torch.cat([h.pooler_output, h.last_hidden_state[:, 1:].mean(1)], 1)   # (B, 768)
```

`src/dinov2_probe.py` amplía las imágenes de CIFAR-10 de 32 a 224 píxeles (bicúbica),
toma el token CLS y la media de los tokens de parche (768 números), y ajusta la sonda de
la sección 1. Para que el script tarde menos de cinco minutos, usa las primeras 10 000
imágenes de entrenamiento (compáralo con la columna de 10 000 imágenes de la sección 1);
la sonda de rotación usa 2 000 imágenes de entrenamiento y 2 000 de prueba, cada una en
cuatro ángulos.

| | Valor |
|---|---|
| Sonda de clase, 10 000 imágenes de entrenamiento | 96.6% |
| R² del color medio | 0.845 |
| Sonda de rotación | 82.6% |

96.6% frente al 82.5% de nuestro codificador supervisado con las mismas 10 000 imágenes.
Los dos difieren en todo lo que importa (75 veces los parámetros, 7 veces el lado de la
imagen, 142 millones de imágenes de entrenamiento), así que esto es una referencia, no una
competición. Muestra lo que la misma sonda lee en un codificador autosupervisado entrenado
a gran escala.

[DINOv3](https://arxiv.org/abs/2508.10104) (Siméoni et al., 2025) amplía DINOv2 en datos y
en tamaño del modelo y añade el **Gram anchoring** (anclaje de Gram), una pérdida que evita
que las características de cada parche se degraden durante un entrenamiento largo. Es la
versión que un lector encuentra primero en 2026. Este módulo se queda con DINOv2-small: es
pequeño, y su revisión está fijada.

**LeJEPA, LeVJEPA y V-JEPA.** [V-JEPA](https://arxiv.org/abs/2404.08471) (Bardes et al.,
2024) y [V-JEPA 2](https://arxiv.org/abs/2506.09985) (Assran et al., 2025) llevan I-JEPA al
vídeo: ocultar bloques de un clip en el espacio y el tiempo, y predecir sus latentes a
partir del resto con un codificador objetivo EMA, como en la sección 1.
[LeJEPA](https://arxiv.org/abs/2511.08544) (Balestriero y LeCun, 2025) prescinde de la EMA,
el stop-grad y las planificaciones, e impide el colapso solo con SIGReg, como en la última
variante de la sección 2. [LeVJEPA](https://arxiv.org/abs/2608.27395) (Kuhn et al., 2026)
aplica el objetivo de LeJEPA al vídeo, con un solo codificador, un proyector y SIGReg, y
reporta que iguala o supera a V-JEPA 2 con entre 5.6 y 20.8 veces menos cómputo de
preentrenamiento, a igual número de épocas y con los mismos datos. Esa última afirmación es
de los propios autores, en un preprint. Este módulo no ejecuta ningún modelo de vídeo: sus
pesos son grandes, y una API que no hemos probado sería código sin probar.

## Ejecútalo

```bash
cd modules/16-self-supervised-and-jepa/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| CIFAR-10 (`uoft-cs/cifar10`, revisión `0b27149`) | 144 MB de parquet; un `.npz` de 185 MB con las imágenes decodificadas | caché de Hugging Face; el `.npz` en `~/.cache/huggingface/mlcourse/`, en la primera ejecución |
| DINOv2-small (`facebook/dinov2-small`, revisión `ed25f3a`) | 88 MB (`model.safetensors` y `config.json`) | caché de Hugging Face, en la primera ejecución de `dinov2_probe.py` |

Cada objetivo entrena con un presupuesto fijo de **tiempo transcurrido**, así que otra
tarea en la GPU le quitaría pasos; los pasos que alcanzó cada ejecución están en su JSON.

Cada script anota su tiempo y su pico de memoria (RSS del proceso según `getrusage`, y
`torch.mps.driver_allocated_memory()`) en su archivo de resultados:

| Script | Minutos | Pico de RSS | Pico del driver MPS |
|---|---|---|---|
| `src/pretrain.py --objective random` | 0.14 | 0.87 GB | 1.59 GB |
| `src/pretrain.py --objective supervised` | 4.34 | 0.64 GB | 1.61 GB |
| `src/pretrain.py --objective simclr` | 4.69 | 0.66 GB | 2.04 GB |
| `src/pretrain.py --objective mae` | 4.30 | 0.92 GB | 1.61 GB |
| `src/pretrain.py --objective jepa` | 4.30 | 0.91 GB | 1.61 GB |
| `src/collapse.py`, cada una de las cinco variantes | 2.04 a 2.06 | 0.64 a 0.70 GB | 1.04 a 2.04 GB |
| `src/dinov2_probe.py` | 3.15 | 0.76 GB | 2.16 GB |

Medido en un Apple M5 con 16 GB, torch 2.14.1, un script a la vez.

Cada script imprime sus números, escribe `results/<name>.json` y, con `--figures`, vuelve a
dibujar todas las figuras cuando ya existen todos los resultados. Ejecútalos de uno en uno.

```bash
uv run python src/pretrain.py --objective random
```

```bash
uv run python src/pretrain.py --objective supervised
```

```bash
uv run python src/pretrain.py --objective simclr
```

```bash
uv run python src/pretrain.py --objective mae
```

```bash
uv run python src/pretrain.py --objective jepa
```

```bash
uv run python src/collapse.py --variant no-stop-grad    # also stop-grad, ema, vicreg-var, sigreg
```

```bash
uv run python src/dinov2_probe.py --figures
```

Para un vistazo rápido, `--budget 30 --no-write` entrena durante 30 segundos y no escribe
nada.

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
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar. Los
tres corren en la CPU en un segundo.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_nt_xent.py`**: escribe la pérdida de SimCLR. Predice su valor cuando
  todos los embeddings son el mismo vector.
- **(b) `exercise_b_meters.py`**: escribe la desviación estándar normalizada, el rango
  efectivo y la bisagra de varianza de VICReg, y ejecútalos con tres nubes: una gaussiana,
  un punto con un ruido diminuto y una recta. Predice qué medidor ve qué colapso.
- **(c) `exercise_c_sigreg.py`**: escribe la prueba de Epps-Pulley de SIGReg. Predice el
  orden de tres nubes por puntuación.

## Pruebas

```bash
uv run pytest
```

Veinticuatro pruebas, menos de 5 segundos, sin cargar ningún modelo. Comparan nuestras
soluciones con `src/ssl_core.py` y los resultados guardados con el presupuesto del
portátil; comprueban que cada objetivo entrenó el mismo codificador durante los mismos
segundos y que el suelo aleatorio está ahí; y comparan el explorable con los resultados.

## Para ir más lejos

- Entrena más tiempo. `--budget` acepta cualquier número de segundos; las diferencias entre
  sondas de la sección 1 pueden crecer o reducirse.
- Añade el término de covarianza de VICReg a la variante `VICReg var`, y observa el rango
  efectivo.
- Para la rotación, sondea el mapa de 8 × 8 en lugar de su media: la media descarta la
  disposición. Las características de cada parche son lo que protege el Gram anchoring de
  DINOv3.
- Barre el λ de SIGReg (0.005, 0.02, 0.05, 0.1), y mira si el rango efectivo elige el mismo
  λ que la sonda.
- Balestriero y LeCun, [Learning by Reconstruction Produces Uninformative Features for Perception](https://arxiv.org/abs/2402.11337) (2024), y Littwin et al., [How JEPA Avoids Noisy Features](https://arxiv.org/abs/2407.03475) (2024): por qué predecir píxeles y predecir latentes lleva a conservar cosas distintas.
- [solo-learn](https://github.com/vturrisi/solo-learn) y
  [lightly](https://github.com/lightly-ai/lightly) implementan muchos métodos
  autosupervisados; la documentación de lightly tiene un ejemplo de LeJEPA.

## Punto de control: ahora deberías poder…

- escribir la pérdida de SimCLR y decir qué hace la temperatura;
- decir por qué un JEPA puede colapsar, y cómo se oponen a ello el stop-grad, un codificador objetivo EMA, un término de varianza y SIGReg;
- leer la desviación estándar normalizada y el rango efectivo, y dar un caso que se le escapa a cada uno;
- explicar por qué un codificador aleatorio es el suelo adecuado para una sonda;
- decir qué conserva la reconstrucción enmascarada que SimCLR pierde, y por qué;
- sondear DINOv2 desde el Hub, y decir por qué su número es una referencia, no un rival.

## Siguiente

[Módulo 29](../29-learning-new-keeping-old/README.md). Todos los codificadores entrenados
aquí partieron de pesos aleatorios. El módulo 29 parte de un modelo que ya sabe algo, le
enseña algo nuevo y mide lo que pierde.

## Enlaces

- Chen et al., [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709) (SimCLR, 2020)
- He et al., [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) (MAE, 2021)
- Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243) (I-JEPA, 2023)
- Grill et al., [Bootstrap Your Own Latent](https://arxiv.org/abs/2006.07733) (BYOL, 2020), el codificador objetivo EMA
- Chen y He, [Exploring Simple Siamese Representation Learning](https://arxiv.org/abs/2011.10566) (SimSiam, 2020), el stop-grad y el medidor de la desviación estándar normalizada
- Bardes et al., [VICReg](https://arxiv.org/abs/2105.04906) (2021)
- Balestriero y LeCun, [LeJEPA](https://arxiv.org/abs/2511.08544) (2025), SIGReg
- Garrido et al., [RankMe](https://arxiv.org/abs/2210.02885) (2022), el rango efectivo como puntuación sin etiquetas
- Oquab et al., [DINOv2](https://arxiv.org/abs/2304.07193) (2023); Siméoni et al., [DINOv3](https://arxiv.org/abs/2508.10104) (2025)
- Bardes et al., [V-JEPA](https://arxiv.org/abs/2404.08471) (2024); Assran et al., [V-JEPA 2](https://arxiv.org/abs/2506.09985) (2025)
- Kuhn et al., [LeVJEPA](https://arxiv.org/abs/2608.27395) (2026)

## Notas de laboratorio

### La protección del portátil

Cada script importa `src/common.py` antes que torch. Ese archivo fija
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5` y `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4`: la GPU de
Apple puede tomar como mucho la mitad de lo que recomienda Metal, y una ejecución que pasa
de ahí se detiene con un error en lugar de empujar al Mac al swap. El tiempo y la memoria de
cada script están en [Ejecútalo](#ejecútalo).

### MPS frente a CPU

Una pasada hacia delante de DINOv2-small con ocho imágenes de prueba, en la CPU y luego en
MPS: diferencia absoluta máxima de 4.4 × 10⁻⁵ en la salida CLS de 384 números (las salidas
llegan hasta 10.7), similitud coseno más baja de 0.9999999. En `results/dinov2.json`,
`mps_vs_cpu`.
