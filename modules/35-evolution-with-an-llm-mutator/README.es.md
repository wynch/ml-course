<!-- i18n: source=README.md sha256=d33f015aaf3c -->
# Módulo 35: Evolución con un LLM como mutador

¿Puede un modelo de lenguaje pequeño, ejecutado en un portátil, mejorar un algoritmo de
manual si un programa comprueba cada una de sus propuestas?

El bucle es el de FunSearch, en miniatura (Romera-Paredes et al., 2024). El problema es
el **empaquetado en contenedores en línea** (online bin packing): los objetos llegan de uno
en uno y cada uno debe ir, en el acto y para siempre, a un contenedor con espacio. Una
heurística es una función corta de Python, `priority(item, bins)`, que puntúa los
contenedores abiertos; el objeto va al de mayor puntuación. Un LLM escribe versiones nuevas
de esa función; un sandbox ejecuta cada una en instancias fijas y cuenta los contenedores.
Solo ese recuento decide qué sobrevive. El módulo tiene cinco secciones:

1. **El problema y el verificador**: las instancias, la cota inferior L1, first fit y best fit, el sandbox.
2. **El bucle**: una base de datos de programas con islas, padres sorteados según su puntuación, un prompt, el LLM, el descarte de duplicados.
3. **Con el mismo presupuesto, sin el bucle**: el LLM sin selección, y una búsqueda aleatoria sin LLM.
4. **Sin el verificador**: cada hijo se acepta sin probarlo.
5. **Al estilo de la biblioteca**: el mismo problema con OpenEvolve, una copia abierta del bucle de AlphaEvolve.

Cada número de este README sale de un archivo JSON de [`results/`](results/), escrito por
el script que lo midió, o de un registro de ejecución de
[`results/runs/`](results/runs/), con una línea por candidato. Lo que esperábamos se
escribió en [`results/expectations.json`](results/expectations.json) antes de las
ejecuciones; las [notas de laboratorio](#notas-de-laboratorio) evalúan cada línea.

Este módulo pertenece a la ruta 9, **Actuar y planificar**. En el orden de lectura va
después del [módulo 26](../26-rl-with-a-checker/README.md): el módulo 26 cambiaba los pesos
de un modelo con un programa que comprueba sus respuestas; aquí los pesos no cambian nunca,
y el mismo tipo de verificador guía, en su lugar, una búsqueda entre programas. Usa el
muestreo por lotes en MLX del [módulo 22](../22-reasoning-at-test-time/README.md). Luego,
el [módulo 36](../36-proofs-a-machine-can-check/README.md) enfrenta a un modelo de lenguaje
con un núcleo de demostraciones, solo y en enjambre.

**🕹 Interactivo:** [Evolución con un LLM como mutador](../../explorables/35-evolution-with-an-llm-mutator.html):
un recorrido de cinco diapositivas, una predicción, la repetición de una ejecución prompt a
prompt, y los primeros 150 objetos de una instancia reservada empaquetados con cuatro reglas.

**✅ Cuestionario:** [10 preguntas](../../quizzes/35.html): ponte a prueba cuando hayas leído las cinco secciones.

## Objetivos

Al terminar podrás:

- escribir un empaquetador en línea, su cota inferior L1 y una puntuación verificada: el suelo L1 y la comprobación del empaquetado detectan una regla que pierde objetos o llena de más los contenedores, y el sandbox impide que el código toque el verificador;
- ejecutar en un subproceso código que no es de confianza, escrito por un modelo, con un filtro, un límite de tiempo y comprobaciones de la salida;
- construir una base de datos de programas con islas, clústeres y padres sorteados según su puntuación;
- decir qué es la presión de selección, y medir qué gana el bucle frente a solo muestrear y frente a la búsqueda aleatoria, con el mismo presupuesto;
- decir por qué el verificador hace que el bucle funcione, y mostrar qué hace el bucle sin él;
- leer una ganancia en el conjunto de evolución junto a una en el conjunto reservado, y decir por qué difieren.

## Preparación

Necesitas el entorno de Python y, para ejecutar el bucle, Qwen3-4B-Instruct-2507 en MLX.
MLX no tiene límite de memoria, así que los scripts solo la miden: cada tramo tardó de 0.26
a 4.74 minutos de cómputo y usó como mucho 3.17 GB de memoria de Metal donde se midió.
Puedes leer la lección sin ejecutar nada: todos los números se reconstruyen a partir de los
registros guardados en el repositorio, sin ningún modelo. Qué instalar está al principio de
[Ejecútalo](#ejecútalo); el registro de las ejecuciones, en las
[notas de laboratorio](#notas-de-laboratorio).

## 1 · El problema y el verificador

[`src/task.py`](python/src/task.py) crea tres conjuntos de instancias a partir de semillas
fijas:

| Conjunto | Objetos | Tamaños | Contenedor | Instancias | ¿Lo ve el bucle? |
|---|---|---|---|---|---|
| evolución (evolve) | 1 000 en cada una | Weibull, forma 3, escala 45, redondeados, recortados a 1..100 | 100 | 4 (semillas 0-3) | sí |
| reservado (held-out) | 1 000 en cada una | los mismos | 100 | 10 (semillas 100-109) | nunca |
| desplazado (shift) | 500 en cada una | enteros uniformes 20..100 | 150 | 5 (semillas 200-204) | nunca |

FunSearch reporta resultados con instancias Weibull y con las uniformes de OR-Library
(Romera-Paredes et al., 2024, "Online bin packing"); las nuestras son muestras propias de
esos mismos dos tipos, más pequeñas.

**La puntuación** es el exceso sobre la cota inferior L1, en porcentaje, promediado entre
las instancias de un conjunto: 100 × (contenedores usados − L1) / L1, con
L1 = ⌈tamaño total / capacidad⌉. Ningún empaquetado baja de L1, así que 0% es un suelo que
una regla no puede traspasar, y cualquier truco que "gane" perdiendo objetos o llenando de
más los contenedores se detecta: el empaquetador comprueba que ningún contenedor supere su
capacidad y que todos los objetos se hayan colocado (`task.check_packing`). Un contenedor
en una instancia de evolución equivale a unos 0.24 puntos.

| Regla | evolución | reservado | desplazado |
|---|---|---|---|
| first fit (primer ajuste): el contenedor más antiguo con espacio | 5.340% | 4.854% | 5.409% |
| best fit (mejor ajuste): el contenedor al que le quede menos espacio | **4.781%** | **4.382%** | **5.012%** |

**El sandbox** ([`src/sandbox.py`](python/src/sandbox.py)). El candidato nunca toca el
empaquetador ni el verificador: el proceso padre empaqueta y comprueba cada instancia, y al
candidato solo le pide `priority(item, bins)`, una llamada cada vez, por una tubería (pipe).
Todo lo que no sea una respuesta bien formada cuenta como un fallo, así que un candidato no
puede modificar `np.argmax` ni imprimir un resultado falso. Alrededor de eso:

- un **filtro** analiza el código: debe definir `priority`, solo puede importar
  `numpy` y `math`, nunca con `import *`, y no puede usar ningún nombre ni
  atributo que empiece por `_`, ni `open`, `eval`, `exec` y similares,
  ni las puertas de numpy a los archivos, a la red y a funciones externas (`lib`, `ctypeslib`,
  `save`, `load`, `loadtxt`, `fromfile`, `memmap`, `DataSource`, ...);
- el **proceso hijo** es un `python -I -B` recién arrancado, con una lista corta de funciones
  integradas, un límite de 6 segundos de CPU, la petición de un límite de 1 GB de datos
  (macOS puede ignorarla), una carpeta temporal vacía como directorio de trabajo y ninguna
  variable de entorno; corre bajo el
  `sandbox-exec` de macOS con un perfil que prohíbe la red, los procesos nuevos,
  escribir fuera de esa carpeta y leer fuera de la instalación de Python, el
  venv, esa carpeta y el propio `sandbox.py` (los nombres y tamaños de los archivos siguen
  siendo visibles; su contenido, no);
- el **proceso padre** impone un plazo de 10 segundos y un límite de 1 GB de memoria
  residente, y mata al proceso hijo si los supera (macOS ignora la mayoría de los límites de
  memoria);
- el **verificador** rechaza una puntuación que sea NaN o tenga la forma equivocada, y
  comprueba cada empaquetado.

`tests/test_sandbox.py` prueba escapes conocidos, a través del filtro y rodeándolo: un
comando de shell mediante `np.lib._datasource.os`, `np.savetxt` fuera de la
carpeta, `DataSource().open(url)` a un servidor local, modificar `np.argmax` y
`np.isclose`, una línea de resultado falsa seguida de `os._exit`, una reserva de 16 GB de
memoria, `from numpy import *` y luego `loadtxt` de un archivo de tu carpeta
personal, y `np.fromfile('~/.zshrc')`. Todos fracasan. Esto es defensa en profundidad para
código que escribió un modelo local, no una garantía frente a un atacante decidido;
ejecuta en una máquina virtual el código que venga de otra parte.

Todos los candidatos registrados que llegaron al evaluador se volvieron a ejecutar en este
sandbox y conservaron su estado y sus recuentos de contenedores; las
[notas de laboratorio](#notas-de-laboratorio) dicen por qué.

## 2 · El bucle

[`src/evolve.py`](python/src/evolve.py), [`src/database.py`](python/src/database.py),
[`src/prompt.py`](python/src/prompt.py). Una vuelta:

1. **Elige una isla** al azar entre 4, y luego **dos padres** de ella. Dentro de una isla,
   los programas que usan el mismo número de contenedores en cada instancia de evolución
   forman un clúster. Un clúster se sortea con una probabilidad proporcional a
   exp(−exceso / T), con T = 0.25 puntos; luego se sortea un programa dentro de él, con más
   probabilidad para los más cortos. La base de datos de FunSearch funciona así
   (Romera-Paredes et al., 2024, Methods); su planificación de la temperatura y sus tamaños
   son otros.
2. **Prompt**: los dos padres, primero el peor, con los nombres `priority_v0` y
   `priority_v1`, y la petición de una `priority_v2` "that you expect to use
   fewer bins than every version above" (que esperes que use menos contenedores que todas
   las versiones anteriores). El "best-shot prompting" de FunSearch tiene esta forma.
3. **Muestrea** 4 respuestas en un lote, con temperatura 1.0, top-p 0.95 y un máximo de
   512 tokens cada una.
4. **Descarta duplicados**: quita comentarios y docstrings, analiza el código y compáralo con
   todos los programas vistos en la ejecución; una repetición exacta se salta y no cuesta
   ninguna llamada al evaluador.
5. **Comprueba** el resto en el sandbox; un hijo válido entra en la isla.
6. Cada 25 prompts (100 candidatos), **vacía las dos peores islas** y vuelve a empezar cada
   una con el mejor programa de una superviviente.

Cada isla empieza con first fit y best fit. Cada ejecución dispone de **400 candidatos
muestreados** (100 prompts); 3 semillas.

| Evolución, por semilla | 0 | 1 | 2 | media ± de |
|---|---|---|---|---|
| Programa conservado, conjunto de evolución | 4.159% | 4.781% | 4.469% | 4.470 ± 0.311 |
| Ganancia sobre best fit, conjunto de evolución (puntos) | 0.622 | 0.000 | 0.312 | 0.311 ± 0.311 |
| Ganancia sobre best fit, reservado | 0.520 | 0.000 | 0.517 | 0.346 ± 0.300 |
| Ganancia sobre best fit, desplazado | 1.111 | 0.000 | 0.312 | 0.474 ± 0.573 |
| Hijos válidos | 74% | 67% | 79% | 73% |
| Repeticiones exactas, saltadas | 25% | 30% | 19% | 25% |
| Llamadas al evaluador | 299 | 279 | 323 | |
| Comportamientos distintos entre los hijos válidos | 17 | 26 | 35 | |
| Minutos de cómputo, todos los tramos | 4.98 | 4.13 | 6.33 | |

Dos semillas de tres superan a best fit ("de" es la desviación estándar); la semilla 1 no lo
logró nunca, y conservó un hijo que empaqueta exactamente igual que él. Las ganancias son
pequeñas: 0.62 puntos en el conjunto de evolución son unos 10 contenedores de 1 700. La
mayoría de los hijos son best fit reescrito: con la semilla 0 funcionaron 296 hijos y solo
salieron 17 recuentos de contenedores distintos. El modelo conoce la regla de manual y
vuelve a ella.

![El mejor programa hasta el momento según los candidatos muestreados, todos los brazos y semillas](figures/curves.png)

## 3 · Con el mismo presupuesto, sin el bucle

Dos controles reciben los mismos 400 candidatos y el mismo verificador:

- **LLM, sin selección** (`noselect`): cada prompt muestra los dos programas
  iniciales. El LLM muestrea alrededor de best fit; ningún hijo llega nunca a ser
  padre. Se conserva el mejor hijo válido.
- **Búsqueda aleatoria, sin LLM** ([`src/random_search.py`](python/src/random_search.py)):
  árboles de expresiones al azar, de profundidad 3 como mucho, sobre `item`, `bins`,
  `bins - item` y unas pocas constantes, con `+ − × ÷`, cuadrado, raíz cuadrada,
  log, exp y 1/(1+|x|). Van envueltos para devolver siempre una puntuación por contenedor.
  El mismo sandbox, el mismo descarte de duplicados.

| Brazo (400 candidatos cada uno) | Semillas | Conjunto de evolución | Reservado | Desplazado |
|---|---|---|---|---|
| best fit, sin búsqueda | | 4.781% | 4.382% | 5.012% |
| LLM, sin selección | 2 | 4.781 ± 0.000 | 4.382 ± 0.000 | 5.012 ± 0.000 |
| búsqueda aleatoria, sin LLM | 3 | 4.613 ± 0.158 | 4.268 ± 0.111 | 7.108 ± 3.136 |
| evolución, padres según su puntuación | 3 | **4.470 ± 0.311** | **4.037 ± 0.300** | **4.537 ± 0.573** |
| evolución, padres uniformes | 1 | 4.035 | 3.764 | 4.002 |

Media ± desviación estándar del programa conservado en cada ejecución, elegido solo con el
conjunto de evolución. Teníamos previstas 3 semillas del control sin selección; el reposo del Mac (ver
las [notas de laboratorio](#notas-de-laboratorio)) solo dejó tiempo para 2.

**Sin selección no se encontró nada.** Las dos ejecuciones conservaron un hijo igual a best
fit: si solo ve first fit y best fit, el modelo no deja de escribir best fit, y el 37.5% de
sus candidatos fueron repeticiones exactas. La evolución lo superó por 0.31 puntos en el
conjunto de evolución. Esa diferencia es lo que vale dejar que los hijos se conviertan en
padres.

**La búsqueda aleatoria quedó mejor que el LLM sin selección, y peor que la evolución en
promedio**: 0.17 puntos sobre best fit en el conjunto de evolución, frente a 0.31. Dos de
sus tres semillas superan a best fit, con fórmulas de una línea que nadie escribiría a mano.
Con 3 semillas y una desviación estándar tan grande como la media, no podemos decir que la
evolución supere a la búsqueda aleatoria; sí podemos decir que aquí no perdió contra ella.

![El programa conservado de cada ejecución en el conjunto de evolución y en dos conjuntos que nunca vio](figures/heldout.png)

**En el conjunto reservado.** Las ganancias se mantuvieron. Los programas conservados de la
evolución ganaron 0.35 ± 0.30 puntos en las 10 instancias reservadas, frente a 0.31 ± 0.31
en las 4 con las que se eligieron: la brecha, ganancia en evolución menos ganancia en
reservado, es de −0.03 ± 0.16. Con 1 000 objetos por instancia y una regla de una o dos
líneas, hay poco que sobreajustar. El conjunto desplazado cuenta otra historia para la búsqueda
aleatoria: la regla de su semilla 0 puntuó un 10.71% con tamaños uniformes en contenedores
de 150, frente al 5.01% de best fit. Se había ajustado a los tamaños Weibull, no al problema
de empaquetar. Los programas de la evolución también ganaron en el conjunto desplazado (0.47 ±
0.57): más que en el reservado con la semilla 0, menos con la semilla 2 y nada en ninguno
de los dos con la semilla 1. Esperábamos que la ganancia se redujera con al menos dos
semillas (E5); se redujo con una. La búsqueda
de harness (el código que rodea al modelo) muestra la misma trampa a gran escala:
ganancias en el conjunto de evolución que no sobreviven en otra batería de pruebas (Xia et
al., 2026, §1, §4.2).

![Llenado de cada contenedor, best fit frente a la mejor regla evolucionada, instancia reservada 0](figures/fill.png)

**Qué hacen las reglas.** Los mejores programas de la evolución y de la búsqueda aleatoria
comparten una idea, que se ve claramente en su código. Los tamaños son números enteros, así
que tras un ajuste exacto el espacio que queda es 0, y un término como `1 / (room left + 1e-8)`
(room left: el espacio que queda) le da a ese contenedor una puntuación cercana a 10⁸;
cualquier otro contenedor recibe de él 1 como mucho. Los términos añadidos,
`0.1 * sqrt(bins)` o `log(bins + 1)`, favorecen después a los contenedores con más
espacio. Es decir: un ajuste exacto si lo hay; si no, un contenedor con más espacio que el
que elegiría best fit. La regla de la semilla 0 de la evolución:

```python
def priority(item, bins):
    remaining = bins - item
    return 1.0 / (remaining + 1e-8) + 0.1 * np.log(1 + remaining)
```

Medimos que ayuda en estas instancias; no comprobamos por qué.

**Presión de selección.** La temperatura T fija con qué fuerza se inclina la base de datos
hacia los mejores clústeres: en un sorteo con T = 0.25 puntos, el clúster de best fit
(4.781%) le gana al de first fit (5.340%) 9 veces de cada 10. Pero cada prompt toma dos
padres de dos clústeres distintos
([`database.py`](python/src/database.py), `sample_parents`), así que mientras una
isla tiene solo dos clústeres siempre salen los dos y T no hace nada.
La presión empieza con tres clústeres. Al reproducir los registros, la isla sorteada
tenía tres o más en el 66%, el 66% y el 74% de los prompts de las ejecuciones con padres
según su puntuación (mediana de 4 a 5 clústeres; `clusters_at_prompt` en el análisis), desde
algún punto entre el tercer y el quinto prompt. Así que la selección actuó en unos dos de cada tres
prompts, y las comparaciones de abajo se mantienen, con esa dilución. Una ejecución
adicional sorteó los clústeres de manera uniforme (`evolve_flat`, semilla 0). Fue la mejor
de todas: 4.035% en el conjunto de evolución, 3.764% en el reservado y 52 comportamientos
distintos, frente a entre 17 y 35 en las ejecuciones con padres según su puntuación.
Esperábamos lo contrario (E9). Una semilla prueba poco, pero encaja con la historia de la
semilla 1: una presión fuerte mantuvo esa ejecución dando vueltas alrededor de best fit
durante 400 candidatos. FunSearch equilibra las dos cosas con islas y una temperatura de
clústeres que cambia con el número de programas de una isla (Romera-Paredes et al., 2024,
Methods); con 400 candidatos, nuestras islas tuvieron poco margen para actuar.

![Qué pasó con cada candidato muestreado, por brazo](figures/status.png)

**Expectativas evaluadas**, de [`results/scored.json`](results/scored.json):
3 cumplidas, 6 fallidas. Las [notas de laboratorio](#notas-de-laboratorio) enumeran las
nueve. Ten presentes tres de las fallidas: la semilla 1 nunca superó a best fit (E1), la
ganancia se redujo en el conjunto desplazado con una sola semilla (E5) y los padres uniformes
fueron los mejores (E9).

## 4 · Sin el verificador

`noverifier`: el sandbox sigue ejecutando cada hijo, pero solo para que este README pueda
mostrar las puntuaciones; el bucle nunca las lee, y tampoco descarta duplicados. Cada hijo
se acepta tal cual y se convierte en el siguiente padre.

| Sin verificador, por semilla | 0 | 1 |
|---|---|---|
| Hijos muestreados | 356 | 288 |
| Hijos que no funcionan | 84% | 13.5% |
| Mejor hijo, puntuado después de la ejecución | 4.781% | **4.345%** |
| Dónde acaba el bucle | puntuaciones NaN, falla | puntuaciones NaN, falla |
| Todos los hijos fallan a partir del hijo | 310 | 281 |

La semilla 0 muestra el fallo habitual. El prompt pide una versión mejor que la última; sin
nada que diga "peor", el modelo va subiendo sus propios números: una potencia de 12, luego de
400 (hijo 80), luego de 10 000 (hijo 160), constantes de 10¹⁸ y después de 10⁷⁰⁰. Las
puntuaciones se desbordan (overflow), y más o menos desde el hijo 57 casi todos los
hijos devuelven NaN. La semilla 1 es una noticia peor, aunque más discreta: en el hijo 83 escribió una regla
con un 4.345%, mejor que best fit y que dos de las tres semillas de la evolución, y nada la
conservó. El hijo siguiente la reemplazó, y la ejecución terminó en el mismo desbordamiento.
El modelo no es la parte que mejora la regla; el modelo propone. El verificador conserva lo
que funciona y tira lo que no, y es esa pareja la que sube.

Detuvimos las dos ejecuciones antes de los 400 hijos: aquí cada hijo es largo (unos
250 tokens, frente a unos 70 en la evolución), el Mac estuvo en reposo la mayor parte de la
noche y el resultado ya estaba claro. El último hijo válido de la semilla 0 fue el 309; el de
la semilla 1, el hijo 280.

![Sin verificador: cada hijo aceptado; sus puntuaciones, ocultas para el bucle, se muestran aquí](figures/noverifier.png)

## 5 · Al estilo de la biblioteca: OpenEvolve

No hay ninguna biblioteca de Hugging Face para esto. [OpenEvolve](https://github.com/codelion/openevolve)
0.4.0, una reimplementación abierta de AlphaEvolve, cumple ese papel
([`src/library.py`](python/src/library.py)). Habla con cualquier servidor con interfaz al
estilo de OpenAI, así que el script arranca `mlx_lm.server` con el mismo modelo de 4 bits y
conecta OpenEvolve a él. El evaluador es nuestro
([`src/oe_evaluator.py`](python/src/oe_evaluator.py)): el mismo sandbox y el mismo
conjunto de evolución, puntuación = menos el exceso. Configuración: 100 iteraciones,
reescrituras completas (no diffs, que un modelo de 4B escribe mal), 4 islas, temperatura 1.0,
2 programas de los mejores y 1 distinto de ellos (diverse) en cada prompt.

| OpenEvolve, 100 iteraciones | |
|---|---|
| Programas que guardó | 103 |
| Válidos | 68 |
| Puntuaciones distintas entre los válidos | 1: todos en el 4.781% de best fit |
| Mejor programa | el best fit de partida, sin cambios |

De [`results/library.json`](results/library.json). En 100 iteraciones, OpenEvolve no lo hizo
mejor que nuestro control sin selección: todos los programas válidos que guardó empaquetaban
exactamente igual que best fit. Su registro también muestra reescrituras rechazadas por ser
"identical to the parent" (idénticas al padre). Es una sola ejecución corta con un cuarto de
nuestro presupuesto, no un veredicto sobre la herramienta; los resultados de AlphaEvolve
vienen de modelos y presupuestos mucho mayores (Novikov et al., 2025, §2).

## Qué muestra esto y qué no

En un portátil, un modelo de 4B con un verificador mejoró un poco una regla de manual: en
0.35 ± 0.30 puntos en instancias reservadas, con 2 de 3 semillas y 400 candidatos. La
búsqueda aleatoria entre fórmulas de una línea, con el mismo verificador, quedó cerca. Sin el
verificador, el mismo modelo derivó hacia el desbordamiento, y se perdió una regla mejor que
había llegado a escribir. El verificador sostiene el resultado; el LLM hace que las propuestas
sean mejores que el azar, pero no por mucho a este tamaño.

No muestra que la evolución supere a la búsqueda aleatoria en general (3 semillas, una
desviación estándar tan grande como la diferencia), ni que una selección fuerte ayude (una
ejecución uniforme lo hizo mejor), ni nada sobre modelos y presupuestos grandes, con los que
FunSearch y AlphaEvolve encontraron resultados nuevos (Romera-Paredes et al., 2024; Novikov
et al., 2025). Nuestras instancias son muestras propias; la mejor ejecución con
padres según su puntuación gana unos 10 contenedores de 1 700.

## Ejecútalo

```bash
cd modules/35-evolution-with-an-llm-mutator/python
```

```bash
uv sync
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| `mlx-community/Qwen3-4B-Instruct-2507-4bit`, revisión `50d42775` | 2.1 GB | caché de Hugging Face, en la primera ejecución de `evolve.py` |
| Las instancias | | las crea `src/task.py` a partir de semillas fijas |
| Los registros de ejecución | 2.6 MB | guardados en el repositorio: `results/runs/` |

El mutador es Qwen3-4B-Instruct-2507 (Apache-2.0) con pesos de 4 bits, ejecutado en
MLX con `mlx-lm`. Este modelo instruct no tiene modo de pensamiento. No se usó ninguna
clave de API en ninguna parte: cada llamada al modelo corre en el Mac. Un modelo más grande
lo haría mejor, muy probablemente; FunSearch usó Codey, un modelo ajustado para código, y
sacó muchas más muestras por ejecución que nosotros (Romera-Paredes et al., 2024,
Methods). Nuestras ejecuciones sacan 400 cada una.

**Los muros del sistema operativo solo existen en macOS.** `sandbox-exec` solo existe en
macOS. En cualquier otro sistema, los scripts se niegan a ejecutar candidatos. Si añades
`--unsafe-no-os-sandbox` a la línea de comandos de un script, los ejecuta de todos modos, con
un aviso: el filtro, los límites y el verificador del proceso padre siguen en pie, pero el
proceso hijo puede entonces leer tus archivos y llegar a la red si logra pasar el filtro. En
Linux, el lugar para eso es un contenedor de software o una máquina virtual.
Las pruebas que necesitan los muros se saltan fuera de macOS.

**La protección del portátil.** MLX no tiene un límite de memoria como el de torch para MPS
(el watermark), así que los scripts solo miden: el tiempo, el pico de RSS del proceso y el
pico de memoria de Metal de MLX. `evolve.py` se detiene tras 4.5 minutos y sigue desde su
registro cuando lo vuelves a ejecutar; cada elección al azar tiene como semilla (semilla,
número de prompt), así que una ejecución reanudada reconstruye la misma base de datos.

| Script | Tramos | Minutos por tramo | Pico de RSS | Pico de Metal |
|---|---|---|---|---|
| `src/evolve.py evolve`, 3 ejecuciones | 5 | 0.43 a 4.55 | 2.46 GB | 3.11 GB |
| `src/evolve.py evolve_flat`, 1 ejecución | 2 | 0.42 a 4.53 | 2.46 GB | 3.02 GB |
| `src/evolve.py noselect`, 2 ejecuciones | 3 | 0.82 a 4.50 | 2.46 GB | 2.93 GB |
| `src/evolve.py noverifier`, 2 ejecuciones | 3 registrados | 4.54 a 4.74 | 2.46 GB | 3.17 GB |
| `src/random_search.py`, 3 ejecuciones | 3 | 0.26 a 0.34 | 0.03 GB | 0 |
| `src/library.py`, 5 tramos de 20 iteraciones | 5 | 1.20 a 2.23 | 0.08 GB | sin medir |

De `results/runs/*.guards.jsonl` y `results/library.json`. Dos tramos sin verificador no
tienen fila: los detuvimos a mano (sección 4). La protección de la vía de la biblioteca solo
mide el cliente; el modelo corre en un proceso aparte de
`mlx_lm.server`, que carga el mismo modelo de 4 bits que nuestro bucle y
que no medimos.

Reconstruye todos los números, las expectativas evaluadas, las figuras y los datos del
explorable a partir de los registros guardados en el repositorio, sin ningún modelo:

```bash
uv run python src/analyse.py
```

```bash
uv run python src/figures.py
```

```bash
uv run python src/export_explorable.py
```

Vuelve a ejecutar el bucle (cada llamada corre 4.5 minutos como mucho; repítela hasta que
imprima 400/400). Para empezar una ejecución de nuevo, borra antes sus archivos
`.jsonl`, `.guards.jsonl` y `.resets.jsonl`:

```bash
uv run python src/evolve.py evolve --seed 0
```

```bash
uv run python src/evolve.py noselect --seed 0
```

```bash
uv run python src/evolve.py noverifier --seed 0
```

```bash
uv run python src/evolve.py evolve_flat --seed 0
```

```bash
uv run python src/random_search.py --seed 0
```

OpenEvolve, en tramos de 20 iteraciones, y luego su puntuación:

```bash
uv run python src/library.py
```

```bash
uv run python src/library.py --score
```

## Ejercicios

Los esqueletos con `# TODO(you):` están en [`exercises/`](exercises/); las soluciones de
referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de ejecutar, y
ninguno necesita el modelo.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_pack.py`**: escribe el empaquetador en línea y la cota L1.
  La prueba del ejercicio empaqueta las instancias de evolución y las desplazadas con first fit y
  best fit, y compara con `src/task.py`.
- **(b) `exercise_b_sample.py`**: escribe las probabilidades de los clústeres. Predice
  primero qué parte de los sorteos va al clúster de best fit frente al de first
  fit con T = 0.25, y con T = 2.5.
- **(c) `exercise_c_dedupe.py`**: escribe el normalizador y cuenta las repeticiones
  exactas en el registro de la semilla 0 de la evolución. Predice primero la proporción.

## Pruebas

```bash
uv run pytest
```

65 pruebas, unos segundos, sin ningún modelo. Comprueban que el sandbox frena los
escapes enumerados en la sección 1, nuestras soluciones frente a `src/`, las
líneas base, que cada ejecución está completa y dentro del presupuesto del portátil, que los
recuentos de estados y las curvas de la mejor puntuación hasta el momento se recalculan a
partir de los registros, que el bucle sin verificador nunca leyó una puntuación, que cada
duplicado saltado repite un programa anterior, que los programas conservados puntúan lo mismo
al ejecutarlos de nuevo, las expectativas evaluadas, los datos del explorable y el archivo del
cuestionario.

## Para ir más lejos

- Sube el presupuesto, muy por debajo del de FunSearch pero bastante por encima de 400. Mira
  si las curvas del conjunto de evolución y del reservado se separan.
- Cambia el mutador por un modelo de código, o por uno más grande, y deja igual el resto.
- Puntúa con más instancias por evaluación, o con instancias nuevas cada vez, y mira
  si se reduce la brecha con el conjunto reservado.
- Añade un segundo objetivo, como la longitud del código, y mantén un frente de Pareto.

## Punto de control: ahora deberías poder…

- decir qué frena el suelo L1, qué comprueba el empaquetador y por qué el verificador debe correr fuera del proceso del candidato;
- decir qué atrapa cada capa del sandbox;
- explicar las islas, los clústeres y la temperatura, y para qué sirve vaciar islas;
- comparar un bucle con sus controles con el mismo presupuesto, y decir qué descarta cada control;
- decir qué hace el bucle sin un verificador, y por qué;
- leer lado a lado una ganancia en el conjunto de evolución y una en el reservado.

## Siguiente

El [módulo 36](../36-proofs-a-machine-can-check/README.md) sigue el hilo del verificador
y toma el más estricto que existe: un núcleo de demostraciones, Lean 4,
juzga las demostraciones que escribe un modelo pequeño, solo y en enjambre.

## Enlaces

- Romera-Paredes et al., [Mathematical discoveries from program search with large language models](https://doi.org/10.1038/s41586-023-06924-6), Nature 625 (2024): FunSearch, cap sets y empaquetado en contenedores en línea
- Novikov et al., [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131) (2025)
- Du et al., [MLEvolve](https://arxiv.org/abs/2606.06473) (2026): la misma familia, con memoria y búsqueda en grafos
- Xia et al., [Regularized Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2609.24972) (2026): el sobreajuste al conjunto de evolución, y baterías de pruebas reservadas como comprobación
- [OpenEvolve](https://github.com/codelion/openevolve) 0.4.0 (autor "codelion" en PyPI), una reimplementación abierta de AlphaEvolve (Apache-2.0)
- Coffman, Garey y Johnson, "Approximation algorithms for bin packing: a survey" (1996), first fit y best fit
- MIT MAS.S62, [How to AI an AI for (Almost) Anything](https://mit-mi.github.io/how2ai-course/fall2026/), otoño de 2026: un curso que cubre este tema; aquí no se ha tomado nada de él
- [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notas de laboratorio

### La máquina, y el reposo del Mac

Medido en un Apple M5 con 16 GB, MLX 0.32.4, mlx-lm 0.32.2, mientras los trabajos con modelos
del módulo 34 compartían la máquina. El Mac, además, estuvo en reposo la mayor parte de la
noche que duraron las ejecuciones, y despertaba más o menos un minuto de cada quince; la
protección cuenta el tiempo con `time.perf_counter`, que se detiene durante el reposo, así que
los minutos de [Ejecútalo](#ejecútalo) son tiempo de cómputo. El campo `wall` (tiempo
transcurrido) de cada fila del registro muestra los huecos.

### El sandbox anterior

Las ejecuciones de este README usaron un sandbox anterior, que ejecutaba el empaquetador y el
verificador dentro del proceso hijo y solo tenía el filtro y los límites. Todos los
candidatos registrados que llegaron al evaluador, 3 207 en total, se volvieron a ejecutar
en el nuevo: cada uno obtuvo el mismo estado y, si era válido, los mismos recuentos de
contenedores, así que ningún número de este README cambió. Se volvieron a ejecutar después de
cada una de las dos rondas de correcciones de la revisión, con el mismo resultado.

### Las expectativas, evaluadas

De [`results/scored.json`](results/scored.json):
3 cumplidas, 6 fallidas.

| | Expectativa | Resultado |
|---|---|---|
| E1 | la evolución supera a best fit con todas las semillas, media ≤ 4.30% | fallida: la semilla 1 conservó best fit; media 4.470% |
| E2 | la evolución supera a la ausencia de selección por ≥ 0.2 puntos | cumplida: 0.31 (2 semillas sin selección) |
| E3 | la evolución supera a la búsqueda aleatoria por ≥ 0.2 puntos | fallida: 0.14 |
| E4 | cada semilla mantiene la mitad de su ganancia en el conjunto reservado | cumplida con 2 semillas; la semilla 1 no tenía ganancia que mantener |
| E5 | la ganancia se reduce o cambia de signo en el conjunto desplazado, frente al reservado, con ≥ 2 semillas | fallida: se redujo con 1 semilla (creció con la semilla 0; la semilla 1 no tenía ganancia) |
| E6 | sin verificador: acaba peor o roto con ≥ 2 semillas, fallan ≥ 20% de los hijos | fallida: las dos acabaron rotas, pero en la semilla 1 falló el 13.5% |
| E7 | ≥ 60% de los hijos de la evolución son válidos | cumplida: 73% |
| E8 | menos del 10% de repeticiones exactas | fallida: 25% |
| E9 | los padres uniformes acaban peor que la media de los padres según su puntuación | fallida: 4.035% frente a 4.470% |
