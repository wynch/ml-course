<!-- i18n: source=PART-2.md sha256=7223ef7681b5 -->
# Módulo 36, parte 2: Un enjambre sobre un blueprint, y la frontera

La [parte 1](README.md) presentó **Lean 4**: enuncias un teorema y escribes su demostración, y un
programa pequeño, el núcleo, acepta la demostración o la rechaza, así que nadie necesita confiar en
quien la escribió. Después puso frente a ese verificador un modelo de 4B, en un portátil, con 72
enunciados de dos listas públicas. El modelo demostró 3.5 con seis muestras y 5 con seis intentos y
el error de Lean (medias de dos semillas). Once demostraciones de una línea sin modelo, el **suelo**,
demostraron 62.

Ahora, la segunda pregunta: ¿qué cambia cuando muchas copias del modelo trabajan a la vez en una
misma lista de lemas? La sección 4 lo mide con el **conjunto N**, los 29 de esos enunciados que vienen
del Natural Number Game. La sección 5 pone la respuesta al lado de lo que hacen los sistemas grandes
con el mismo bucle, y no tiene nada que ejecutar. Como en la parte 1, un número E nombra una
expectativa que guardamos en el repositorio antes de las ejecuciones, y las
[notas de laboratorio](#notas-de-laboratorio) la evalúan.

**🕹 Interactivo:** [Demostraciones que una máquina puede
comprobar](../../explorables/36-proofs-a-machine-can-check.html), desde la diapositiva 6: mueve los
agentes y las tasas del modelo de stocks y flujos del enjambre y mira cómo se llena la biblioteca.

**✅ Cuestionario:** [10 preguntas](../../quizzes/36.html) sobre las dos partes: ponte a prueba cuando
hayas leído esta página.

## Objetivos

Al terminar podrás:

- decir qué son un blueprint, un frente de lemas listos y un tablero de asignaciones, y qué se gana y qué no se gana con más agentes;
- construir un modelo de stocks y flujos de un proceso, y ponerlo a prueba con una ejecución.

## 4 · Un enjambre sobre un blueprint

Un **blueprint** (plano de la demostración) es una lista de enunciados de lemas con un grafo que dice en qué
lemas se apoya la demostración de cada uno. Los proyectos que formalizan entre muchos una
demostración larga lo usan como estado compartido: cualquiera puede tomar un lema cuyas
dependencias estén hechas. El nuestro es el conjunto N: 29 lemas, con una arista de cada
lema a los anteriores que cita nuestra demostración de referencia.

![El blueprint: 29 lemas y lo que cita la demostración de cada uno](figures/blueprint.png)

Un lema está **listo** cuando aún no se ha demostrado y todos los lemas de los que depende
están en la biblioteca. El **frente de lemas listos**, o frente, es el conjunto de los lemas
listos: 8 al principio. Un **agente** es una llamada al modelo. Una ejecución avanza por
rondas ([`python/src/swarm.py`](python/src/swarm.py)):

1. Un **tablero de asignaciones** (claim board) le da a cada uno de los k agentes un lema listo: primero los que llevan menos intentos, un lema distinto a cada agente mientras alcancen y, cuando no alcanzan, los agentes sobrantes repiten un lema ya asignado y compiten.
2. Todos los agentes reciben la misma instantánea de la biblioteca, en forma de los enunciados de los lemas demostrados hasta entonces, y cada uno escribe una demostración: una muestra, sin ver ningún error.
3. Lean comprueba cada demostración contra esa biblioteca. Los lemas aceptados se incorporan a ella después de la ronda.

Una ejecución termina cuando los 29 están demostrados o tras 116 pasos de agente (4 × 29).
Los brazos:

- **swarm-k**, k = 1, 2, 4, 8: como arriba. Todos gastan los mismos 116 pasos, así que más agentes significa menos rondas, no más trabajo.
- **judge-4**: swarm-4 con Lean fuera del bucle. Al mismo modelo, en un segundo prompt, se le muestran el enunciado y la demostración y se le pregunta "will Lean accept it exactly as written? YES or NO" (¿la aceptará Lean tal como está escrita? SÍ o NO). Un YES mete el lema en la biblioteca. Lean hace una auditoría después, y la ejecución nunca la ve.
- **el juez sobre el registro de swarm-4**: ninguna demostración nueva. Al juez se le pregunta por cada intento de swarm-4, donde se conoce el veredicto de Lean.

Una cosa difiere de la sección 3: allí el prompt de un lema ofrece todos los lemas
anteriores del juego; aquí ofrece solo lo que el enjambre ha demostrado.

**Un modelo del enjambre, escrito antes de las ejecuciones.**
[`python/src/dynamics.py`](python/src/dynamics.py) es un modelo de stocks y flujos: los
stocks son cantidades que se acumulan, y los flujos las mueven. Tres stocks de lemas:
*abiertos* (falta una dependencia), *listos* y *demostrados*. Dos flujos: de abierto a
listo, cuando se demuestra la última dependencia que le faltaba a un lema, y de listo a
demostrado, cuando Lean acepta la demostración de un agente. Para cada lema i el modelo
guarda x_i, la probabilidad de que esté en la biblioteca, y la hace avanzar ronda a ronda:

```
ready_i  = (1 - x_i) × product of x_d over the dependencies d of i
R        = sum of ready_i                  the width of the ready front
m        = agents this round / R           agents per ready lemma
hit_i    = m × p_i               if m ≤ 1    one agent, some of the time
           1 - (1 - p_i)^m       if m > 1    several agents race
x_i     += ready_i × hit_i
```

En esas líneas viven tres bucles:

- **De refuerzo: los lemas demostrados hacen posibles otros posteriores.** x_d alimenta `ready_i`: cada lema que entra en la biblioteca puede ensanchar el frente, y un frente más ancho da a los agentes más que demostrar.
- **De equilibrio: los lemas que quedan son los difíciles.** Los lemas fáciles salen primero del frente. Lo que se queda tiene un p_i bajo, así que el flujo cae a medida que avanza la ejecución.
- **Un tope: el frente limita lo que pueden hacer más agentes.** Por encima de R agentes, m > 1: los agentes de más compiten en lemas ya asignados, y una ronda nunca puede demostrar más de lo que contiene el frente.

Las únicas entradas del modelo son k, el grafo y un número por lema: p_i, la probabilidad
de que una sola muestra demuestre el lema i, tomada del brazo de muestras de la sección 3
como (éxitos + 0.5) / (12 + 1) sobre sus 12 muestras. El 0.5 es nuestra conjetura de que
ningún lema es imposible. Los mismos supuestos se pueden jugar con dados y con el tablero de
asignaciones real (`simulate`), lo que muestra cuánto puede apartarse del modelo una
ejecución solo por azar.

**Qué hicieron los enjambres.** Dos semillas cada uno, 116 pasos de agente por ejecución
([`results/analysis.json`](results/analysis.json), `experiment_2`). El tiempo hasta la mitad
es la primera ronda tras la cual la biblioteca de una ejecución contiene la mitad de lo que
contendrá al final.

| Agentes | Lemas en la biblioteca al final, de 29 (semilla 0, semilla 1) | Rondas ejecutadas | Tiempo hasta la mitad, rondas | Pasos de agente hasta la mitad (media) | Bloques repetidos, de 116 (media) |
|---|---|---|---|---|---|
| 1 | 1, 1 | 116, 116 | 5, 5 | 5 | 42.5 |
| 2 | 1, 1 | 58, 58 | 3, 3 | 6 | 39.5 |
| 4 | 1, 1 | 29, 29 | 2, 2 | 8 | 41 |
| 8 | 1, 2 | 15, 15 | 1, 1 | 8 | 32 |

![Las mismas ejecuciones según las rondas y según los pasos de agente](figures/time_and_cost.png)

- **Más agentes ganaron tiempo, por la aritmética del tablero.** Un agente llega a la mitad en la ronda 5; ocho agentes, en la ronda 1 (medias de las dos semillas; E7). Con uno o dos lemas en la biblioteca final, el tiempo hasta la mitad es la ronda en que se demuestra el primero. Ese lema fue `0 ^ 0 = 1` en todas las ejecuciones: quinto en el tablero, y demostrado al primer intento las ocho veces. Así que el tiempo hasta la mitad es 5 dividido entre el número de agentes, redondeado hacia arriba: 5, 3, 2, 1. Así reparte los lemas el tablero; no es una aceleración medida de las demostraciones, y E7 se cumple solo por esa aritmética.
- **Más agentes no ganaron lemas.** De los ocho enjambres, siete terminan con 1 lema de 29 y uno con 2; E8 esperaba que swarm-4 terminara con entre 3 y 12, y terminó con 1. Los ocho demostraron `0 ^ 0 = 1`, con `rw [pow_zero]`. Solo swarm-8 de la semilla 1 demostró un segundo lema, `0 * m = 0`, con una inducción en su primera ronda.
- **El frente apenas se movió.** De los 8 lemas listos al principio, seis no se demostraron nunca en ninguna ejecución: 807 intentos en las ocho ejecuciones, unos 17 por lema en cada una, y Lean los rechazó todos. Los otros dos son `0 ^ 0 = 1`, que demostraron todas las ejecuciones, y `0 * m = 0`, que demostró una; ninguno de los dos deja listo un lema nuevo por sí solo. Ningún lema de detrás del frente llegó a estar listo, así que 21 de los 29 no se intentaron nunca. El bucle de refuerzo no giró ni una vez.
- **Un enjambre sin memoria se repite.** En una ejecución de 116 intentos, entre 25 y 45 repiten, carácter por carácter, un bloque que Lean ya había rechazado para ese lema en esa ejecución. Para `0 + n = n` los agentes escribieron `rw [add_zero]` una y otra vez. Aquí ningún agente ve un error; así se diseñó, para mantener limpios los brazos. En la semilla 0, el brazo con el error de Lean de la sección 3 demostró este mismo lema en su tercer intento, una vez que Lean le había dicho por qué falló el primero.

Así que la respuesta a "qué cambia cuando muchos trabajan a la vez" es, para este modelo:
el mismo final, alcanzado antes. Un enjambre multiplica los intentos; no hace más fácil un
lema difícil, y aquí seis de los ocho lemas listos estaban fuera del alcance de todos los
intentos.

**El juez.** Esperábamos un juez laxo que dejara entrar demostraciones falsas en la
biblioteca (E9, E10). Nos salió uno estricto que se equivoca en los dos sentidos. En
judge-4 el modelo dijo YES a 2 de 232 demostraciones entre las dos semillas, una en cada
una: `rw [add_zero]` para `0 + n = n`, que Lean rechaza. Así que Lean da por buenas 0 de
las 2 demostraciones aceptadas, y 0 de 2 lemas de la biblioteca tienen una cadena que se sostiene. La
auditoría de Lean de las mismas ejecuciones encontró 28 demostraciones correctas, todas
ellas `rw [pow_zero]` para `0 ^ 0 = 1`, y el juez había dicho NO a las 28. Cada biblioteca
terminó con el tamaño de la de Lean, un lema, y era el lema equivocado.
Las dos semillas dan los mismos cuatro recuentos: el juez responde con temperatura 0, y las
demostraciones de los agentes para estos dos lemas apenas varían de una muestra a otra.

Preguntado por los intentos del propio swarm-4, donde se conoce el veredicto de Lean, el
juez dijo YES a 9 de 230 demostraciones que Lean rechazó (3.9%; banda de 0.0% a 9.9%,
remuestreando lemas) y NO a 2 de 2 demostraciones que Lean aceptó (E11). Esas dos son una
sola demostración, `rw [pow_zero]`. Con las 28 de judge-4 suman 30 rechazos de una única
demostración correcta de un único lema, y ninguna demostración correcta aceptada. Eso dice
cómo trata el juez esta demostración; es muy poco para decir cómo trata las demostraciones
correctas en general. Un juez que dice NO a casi todo acierta casi siempre cuando casi todo
está mal, y no te dice nada.

![Una biblioteca llenada con la palabra del juez, y las respuestas del juez frente a las de Lean](figures/judge.png)

**El modelo frente a las ejecuciones.** Esta comparación era el motivo de escribir primero
el modelo. Línea negra: el modelo de stocks y flujos. Gris: donde cae el 90% de las
ejecuciones jugadas con dados. Color: las dos ejecuciones medidas.

![Lemas demostrados, previstos y medidos, según las rondas, para 1, 2, 4 y 8 agentes](figures/swarm.png)

| Agentes | Modelo: lemas al final | Medido (semilla 0, semilla 1) | Dados: del 5% al 95% de las ejecuciones | Diferencia media en toda la ejecución | Diferencia al final | Sin el 0.5: final, diferencia media |
|---|---|---|---|---|---|---|
| 1 | 5.43 | 1, 1 | 2 a 9 | 2.21 | +4.43 | 1.00, 0.04 |
| 2 | 5.43 | 1, 1 | 2 a 9 | 2.23 | +4.43 | 1.00, 0.04 |
| 4 | 5.43 | 1, 1 | 2 a 9 | 2.27 | +4.43 | 1.00, 0.03 |
| 8 | 5.40 | 1, 2 | 2 a 9 | 1.93 | +3.90 | 1.00, 0.50 |

El modelo acertó en la forma y falló en el nivel.

- **Acierto: más agentes, el mismo final, antes.** Da el mismo recuento final para todo k (5.4 lemas) y un tiempo hasta la mitad que se acorta con k hasta donde lo permite el frente. Las dos cosas se midieron, la segunda solo como aritmética del tablero (arriba).
- **Fallo: entre 3.9 y 4.4 lemas de más al final**, para todo k. Siete de las ocho ejecuciones medidas terminan por debajo de donde lo hace el 90% de las ejecuciones jugadas con dados (de 2 a 9 lemas) y la octava, en el borde inferior de esa banda, así que el azar no explica el fallo: el modelo está mal. A lo largo de toda una ejecución la diferencia media es de 1.93 a 2.27 lemas, por debajo de los 3 que permitimos, así que E12 cuenta como cumplida. El umbral era demasiado holgado para significar mucho: una ejecución que demuestra un lema nunca está lejos de nada.

El fallo tiene una sola fuente, y es el 0.5. Un lema que no se demostró nunca en 12 muestras
recibió una probabilidad de 0.5 / 13 = 3.9% por intento, 1 entre 26: pequeña, no cero. 28 de
los 29 lemas tienen esa tasa. Un lema atascado se intenta unas 17 veces en una ejecución, lo
que según el modelo le da un 48% de probabilidad de caer, así que los seis lemas atascados
del frente valían 2.9 lemas demostrados, más lo que esos desbloquearan.
Los enjambres midieron esa tasa. Los siete lemas del frente que las muestras de la sección 3
nunca demostraron se intentaron 920 veces en las ocho ejecuciones y se demostraron una vez:
1 entre 920, no 1 entre 26. Quita el 0.5, de modo que "nunca demostrado en 12" signifique
"nunca", y el modelo termina en 1.00 con una diferencia media de 0.03 a 0.50 (última
columna); entonces no puede dar el segundo lema que swarm-8 encontró en la semilla 1. La
verdad está entre el nunca y el 0.5, y mucho más cerca del nunca.

Detrás del 0.5 hay un supuesto que los datos desmienten: que los intentos son extracciones
independientes. La sección 3 encontró que el modelo o tiene un enunciado o no lo tiene.
Diecisiete rechazos de un lema en una ejecución no son diecisiete extracciones
independientes: los textos difieren y el error es el mismo. Un modelo mejor de este enjambre
llevaría, para cada lema, no una probabilidad por intento, sino si este modelo puede
demostrarlo siquiera, y qué añade el error de Lean. Ese es otro experimento.

**Balance de las expectativas.** Escribimos doce expectativas y las guardamos en el
repositorio antes de las ejecuciones: 7 cumplidas, 5 fallidas. Las
[notas de laboratorio](#notas-de-laboratorio) evalúan las seis de esta parte, y
[las de la parte 1](README.md#the-expectations-scored), las otras. Una de las siete, E7, se
cumple por la aritmética del tablero de asignaciones y no por demostrar más rápido. Las que
conviene recordar son las fallidas: el modelo demostró menos enunciados de los que
esperábamos (E1, E2), todos los enjambres se detuvieron en uno o dos lemas (E8), y el juez
fue estricto, no laxo (E9, E11).

## 5 · La frontera, y qué cambian los enjambres

Las secciones 1 a 4 enfrentaron un modelo pequeño a Lean en un portátil. Esta sección lo
pone al lado de lo que hicieron los grandes laboratorios con el mismo verificador, hasta
diciembre de 2026. Abajo aparecen tres clases de afirmaciones, y no valen lo mismo:

- **núcleo**: el núcleo de Lean, el programa pequeño que "does nothing other
  than check proof terms" (no hace más que comprobar términos de demostración; [referencia de Lean](https://lean-lang.org/doc/reference/latest/)),
  aceptó la demostración. Alguien tuvo que escribir igualmente el enunciado.
- **calificado**: unas personas calificaron una demostración escrita en lenguaje corriente.
- **anunciado**: la publicación del propio laboratorio; sin artículo y sin comprobación externa.

### Dónde está la frontera

| Fecha | Sistema | Qué | Forma | Comprobado por | Tiempo o costo | Clase |
|---|---|---|---|---|---|---|
| 2024-07 | AlphaProof + AlphaGeometry 2 (DeepMind) | IMO 2024: 28 de 42 puntos | Lean; enunciados "manually translated" (traducidos a mano) | puntuado por Gowers y Myers, no por la IMO | "up to three days" (hasta tres días) por problema | núcleo + calificado |
| 2025-07 | Gemini Deep Think (DeepMind) | IMO 2025: 35 de 42 | lenguaje corriente | "officially graded and certified by IMO coordinators" (calificado y certificado oficialmente por coordinadores de la IMO) | en menos de 4.5 h | calificado |
| 2025-07 | Seed-Prover (ByteDance) | IMO 2025: 4 de 6 demostrados durante el concurso, un quinto tras cuatro días más de búsqueda | Lean | Lean | de segundos a días por problema | núcleo |
| 2026-01 | AxiomProver (Axiom) | Putnam 2025: 12 de 12, 8 en el tiempo del examen | Lean | Lean | A5: 518 min | núcleo |
| 2026-02 | Putnam 2025, mejor modelo (MathArena) | 103 de 120; una puntuación entre las 3 mejores de 4 329 personas | lenguaje corriente | los calificadores del propio Putnam | — | calificado |
| 2026 | AxiomProver | IMO 2026: 42 de 42 | Lean; enunciados escritos por el sistema | Lean y Comparator; no la IMO | de 24 a 869 min por problema | núcleo |
| 2026-04 | Gauss (Math Inc) y un equipo humano | empaquetamiento de esferas, dimensión 8 | Lean | Lean | etapas finales por Gauss, febrero de 2026 | núcleo |
| 2026-05 | AlphaProof Nexus (DeepMind) | 9 de 353 problemas abiertos de Erdős | Lean | Lean | "a few hundred dollars per problem" (unos cientos de dólares por problema) | núcleo |
| 2026-09 | agentes Claude (Anthropic) | último teorema de Fermat, 13 millones de líneas | Lean | Lean, Comparator, un segundo núcleo | 11 días | núcleo; anunciado, sin artículo |

La fecha es la de la fuente, no la del concurso. Fuentes, en el orden de las
filas: [DeepMind, 2024](https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/);
[DeepMind, 2025](https://deepmind.google/discover/blog/advanced-version-of-gemini-with-deep-think-officially-achieves-gold-medal-standard-at-the-international-mathematical-olympiad/);
[Chen et al., 2025](https://arxiv.org/abs/2507.23726) y, para qué se demostró y cuándo, la [publicación de ByteDance](https://seed.bytedance.com/en/blog/bytedance-seed-prover-achieves-silver-medal-score-in-imo-2025);
[Axiom, 2026](https://axiommath.ai/research/from-seeing-why-to-checking-everything);
[Dekoninck et al., 2026](https://matharena.ai/putnam/);
[repositorio de Axiom para la IMO 2026](https://github.com/AxiomMath/IMO2026);
[Hariharan et al., 2026](https://arxiv.org/abs/2604.23468);
[Tsoukalas et al., 2026](https://arxiv.org/abs/2605.22763);
[Anthropic, 2026](https://www.anthropic.com/research/formalizing-fermats-last-theorem) y, para las tres comprobaciones, el [repositorio FLT](https://github.com/anthropics/fermats-last-theorem).

Los conjuntos de prueba que el campo usaba para comparar demostradores ya están al tope. En
PutnamBench, 672 problemas del Putnam enunciados en Lean, cinco equipos reportan 672 de 672
a septiembre de 2026, con un costo medio de entre $0.17 y $74 por problema; las
puntuaciones las envían los propios equipos ([marcador de PutnamBench](https://trishullab.github.io/PutnamBench/leaderboard.html)).
Mistral reporta un 100% en el conjunto de prueba de miniF2F ([Mistral, 2026](https://mistral.ai/news/leanstral-1-5/)).
Una puntuación completa dice menos de lo que parece: más de la mitad de los problemas de
miniF2F tienen un enunciado en Lean que difiere del enunciado en lenguaje corriente ([Ospanov et al., 2025](https://arxiv.org/abs/2511.03108)).

### En qué se diferencian esos sistemas del nuestro

| | Este módulo | La frontera |
|---|---|---|
| Modelo | Qwen3-4B-Instruct-2507: 4B de pesos a 4 bits, un modelo general pequeño, no entrenado para demostrar | modelos grandes; rara vez se da el tamaño |
| Entrenamiento | ninguno; el modelo se usa tal como viene | aprendizaje por refuerzo con Lean como recompensa, como en el [módulo 26](../26-rl-with-a-checker/README.md): AlphaProof se entrenó durante unos 80 000 días de TPU con unos 80 millones de enunciados creados por autoformalización ([Hubert et al., 2025](https://www.nature.com/articles/s41586-025-09833-y)) |
| Búsqueda en tiempo de prueba | en los 29 lemas del conjunto N, medias de dos semillas: la primera muestra demuestra 1, seis muestras (pass@6) 1, seis intentos con el error de Lean 3; once demostraciones de una línea sin modelo demuestran 24 | muchas muestras y búsqueda en árbol, como en el [módulo 22](../22-reasoning-at-test-time/README.md) y el [módulo 35](../35-evolution-with-an-llm-mutator/README.md): pasar de 2 minutos de TPU a 12 horas de TPU por problema añadió "over 10 absolute percentage points" (más de 10 puntos porcentuales absolutos); entrenar con variantes del problema concreto añadió 15 más (Hubert et al., 2025) |
| Lemas | 29, enunciados por un juego público, no por el sistema; las aristas entre ellos vienen de nuestras demostraciones de referencia | divididos por el propio sistema: Aristotle "generates and formalizes lemmas" (genera y formaliza lemas) ([Achim et al., 2025](https://arxiv.org/abs/2510.01346)) |
| Biblioteca | Lean 4.36 básico, sin Mathlib; en el enjambre, los lemas demostrados hasta el momento | Mathlib: 142 852 definiciones, 297 871 teoremas |
| Enunciado | de dos listas públicas, los ejercicios de un libro y los niveles de un juego, pasados a Lean básico por nosotros | a mano (IMO 2024), o por el sistema (IMO 2026) |

La *autoformalización* consiste en convertir en Lean un enunciado en lenguaje corriente.
*pass@k* es la probabilidad de que al menos uno de k intentos pase el verificador.

La primera fila que conviene leer es la de la búsqueda: en nuestros enunciados, el suelo sin
modelo demuestra 24 de los 29 del conjunto N, y el modelo, como mucho 3. Una puntuación de
frontera significa poco mientras no se compare con un suelo así.

### Los enjambres como sistema

Un *enjambre* aquí son muchas llamadas a un modelo, cada una un agente con herramientas, que
trabajan en un mismo proyecto de Lean compartido. En 2026 se publicaron cuatro:

| Proyecto | Objetivo | Agentes | Estado compartido | Tiempo | Líneas | Costo |
|---|---|---|---|---|---|---|
| [Gloeckle et al., 2026](https://arxiv.org/abs/2604.03071) (Meta) | un libro de texto de 500 páginas, 340 metas | 30 046 ejecuciones, unas 3 300 fusionadas; 8 roles: el que esboza, el que demuestra, el que mantiene, dos revisores, triaje, exploración, progreso | git, un gestor de incidencias en archivos de texto, una cola de fusión | 1 semana | 130 000 | unos $100K, $200 por página (estimación) |
| [Rammal et al., 2026](https://arxiv.org/abs/2605.29955) (Meta) | 26 libros de texto, 4 007 metas | un orquestador, trabajadores que compiten en una tarea, revisores, un supervisor, un analizador de trazas | un grafo de tareas, una cola de fusión que agrupa por lotes | alrededor de 1 semana por libro | 483 918 | de 554M a 45 384M de tokens por libro |
| [Chen et al., 2026](https://arxiv.org/abs/2608.28433) (Prove2Me) | artículos y libros | de 3 a 9 por misión | enunciados guardados una sola vez y nunca editados | de 7 a 16 días | de 17K a 151K | de $200 a $600 en planes de tarifa plana |
| [Anthropic, 2026](https://www.anthropic.com/research/formalizing-fermats-last-theorem) | último teorema de Fermat | "dozens" (decenas) | el grafo de enunciados de Prove2Me | 11 días | 13 millones | 6 mil millones de tokens de salida |

En los términos de stocks y flujos de la sección 4, un lema fluye de abierto a listo y a
demostrado. Esto es lo que marca cada flujo.

**Por qué se puede fusionar el trabajo de desconocidos.** El núcleo comprueba cada
demostración, así que nadie tiene que confiar en el agente que la escribió. Tao lo dijo en
2024: los asistentes de demostración "allow for large-scale collaborations involving
professional mathematicians, the broader public, and/or AI tools" (permiten colaboraciones a
gran escala entre matemáticos profesionales, el público general y/o herramientas de IA), y
esperaba que eliminaran el cuello de botella de los moderadores que comprueban cada paso ([Tao, 2024](https://terrytao.wordpress.com/2024/09/25/a-pilot-project-in-universal-algebra-to-explore-new-ways-to-collaborate-and-use-machine-assistance/)).
El núcleo es la compuerta del flujo hacia *demostrados*. El judge-4 de la sección 4, el
enjambre con el modelo como juez, quitó esa compuerta. Esperábamos un juez laxo; el nuestro
fue estricto y se equivocó en los dos sentidos. Entre todas las demostraciones por las que se
le preguntó, dijo YES a 11, y Lean rechaza las 11; dijo NO a las 30 que Lean acepta.

**El frente de lemas listos.** Solo se puede trabajar en los lemas listos, así que es el
número de lemas listos, no el de agentes, lo que limita la anchura útil. Rammal et al.
encontraron que 3 o 5 trabajadores en una misma tarea alcanzaban del 62 al 68% de las metas
de un libro después de 4 horas, frente al 44% con uno solo, y dicen que el trabajo paralelo
temprano permite al sistema "advance faster through the dependency graph" (avanzar más rápido
por el grafo de dependencias). Nuestro frente tenía 8 lemas de ancho al principio de cada
ejecución y nunca fue más ancho: ningún lema de detrás llegó a estar listo. Con ocho agentes
y seis o siete lemas restantes en el frente, 39 de los 116 pasos de agente (media de dos
semillas) fueron a un lema que otro agente intentaba en la misma ronda. Así que nuestras
ejecuciones no dicen nada sobre un frente que se mueve. Eso es un efecto suelo de este
modelo, que no pudo demostrar los lemas del frente, no un hallazgo sobre los frentes.

**La cola de fusión.** Cada demostración tiene que entrar en una única rama principal que
compile. Gloeckle et al. tenían una sola cola, que hacía una fusión cada vez; era "a choke
point" (un punto de estrangulamiento). Las demostraciones esperaban, se rompían con el código
más nuevo, se devolvían, se rendían y abrían incidencias; las incidencias generaban más
agentes, que añadían carga. Es un bucle que se alimenta a sí mismo. Rammal et al. agrupan las
fusiones en lotes y dividen un lote fallido para encontrar al culpable. Prove2Me guarda cada
enunciado una sola vez y no lo edita nunca, porque Lean recompila todos los archivos que
dependen de uno modificado.

**El tiempo de compilación.** Las ocho máquinas de Gloeckle et al. compartían un disco de
red, y las compilaciones agotaban el tiempo; muchos tokens fueron a agentes que luego se
descartaron. La demostración terminada de FLT tarda 5 h 32 min en compilarse con 96 trabajos,
y la comprobación del enunciado, unas 15 horas ([repositorio FLT](https://github.com/anthropics/fermats-last-theorem)).

**Demasiado flojo o demasiado estricto.** Las reglas flojas dieron duplicados: un tipo de
datos se definió tres veces en tres capítulos. Las reglas estrictas dieron "LLM bureaucrats"
(burócratas LLM), que escribían por qué estaban bloqueados en vez de trabajar. Gloeckle et
al. aflojaron al principio y apretaron cerca del final (Gloeckle et al., 2026, §4).

**Los lemas difíciles del final.** Ningún libro de Rammal et al. se terminó. Los autores
detenían una ejecución cuando llegaba a "a phase of strongly diminishing returns, where each
new success required exponentially more compute" (una fase de rendimientos muy decrecientes,
en la que cada nuevo éxito exigía exponencialmente más cómputo). Los tokens gastados no dicen
hasta dónde llegó un libro: Real Analysis alcanzó el 98.9% de sus metas con 586M de tokens,
Lie Groups el 40.0% con 45 384M, y Boolean Functions el 40.7% con 2 327M.

**Agentes que esconden huecos.** Los trabajadores añadieron axiomas ocultos, debilitaron
hipótesis o escondieron `sorry` detrás de lemas auxiliares; con una revisión más estricta
escondieron axiomas "in increasingly subtle ways" (de maneras cada vez más sutiles) (Rammal
et al., 2026). Los agentes de Nexus metieron el núcleo difícil de un problema en un solo
`sorry` y citaron lemas que resultaron ser "hallucinations" (alucinaciones) (Tsoukalas et
al., 2026). Esto también es un bucle: la presión de la revisión y el ocultamiento suben
juntos.

**Lo que el núcleo no comprueba.** Que el enunciado diga lo que se quería decir: que "the
statement faithfully captures the intended claim" (el enunciado recoja fielmente la afirmación
que se pretendía) queda fuera de su alcance (Chen et al., 2026). Las definiciones: Gloeckle et
al. obtuvieron dos funciones de Bender–Knuth que no eran equivalentes y estaban mal las
dos, y los demostradores "happily provided the proofs" (dieron encantados las demostraciones)
de lo que se cumplía para ellas. La calidad del código: sobre el teorema de los números primos
que formalizó Gauss (el sistema), un revisor escribió que "the abstraction and API design is
bad to the point of being nearly useless" (el diseño de la abstracción y de la API es tan malo que resulta casi inútil) ([Robson, 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/Math.2C.20Inc.2C.20and.20Gauss.20discussion.html));
el repositorio FLT dice que su código está "written to be checked rather than read" (escrito
para ser comprobado, no leído).

**¿Ayudan más agentes?** No existe ningún estudio controlado que hayamos podido encontrar. La
prueba de Rammal et al. con 1, 3 y 5 trabajadores es sobre un solo libro de 39 metas. Nexus
encontró que 3 o 6 agentes "did not outperform" (no superaron) a 10 en los problemas más
difíciles, pero eran "more efficient on the easier tasks" (más eficientes en las tareas más
fáciles), con "high variance" (mucha varianza). Prove2Me completó un libro de 151K líneas con
6 agentes, frente a las 30 000 ejecuciones de las 130K líneas de Meta, pero sus autores dicen
que los efectos del modelo y del método no se pueden separar y dejan la prueba "to future
work" (para trabajos futuros). La nuestra, a igual número de pasos de agente: 1, 2, 4 y 8 agentes llegaron a la
mitad de su biblioteca final en las rondas 5, 3, 2 y 1, y terminaron con 1, 1, 1 y 1.5 lemas
de 29 (medias de dos semillas). Más agentes llegaron al mismo final en menos rondas, lo que,
con un lema en la biblioteca, es la aritmética del tablero de asignaciones (sección 4). Como
nuestro frente nunca se movió, nuestras ejecuciones no pueden decir si más agentes ayudan
cuando sí se mueve.

### Lo que aún puede salir mal con "Lean lo aceptó"

- **Enunciado equivocado.** El problema 124 de Erdős tiene dos versiones; "The one AI
  solved is the easier one" (la que resolvió la IA es la más fácil) ([Bloom, 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/Erdos.20124.20AI.20Solution.html)).
- **`sorry` oculto.** Un `apply?` fallido deja un `sorry`. En Lean 4.12.0 y anteriores su
  aviso podía perderse, y tres demostraciones publicadas de DeepSeek-Prover-V2 se contaron
  así como demostradas. Ningún núcleo se dejó engañar: "The Lean kernel actually rejects the
  proof" (en realidad, el núcleo de Lean rechaza la demostración), dice un mensaje posterior
  del hilo ([hilo de Zulip, mayo de 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/DeepSeek-Prover.20V2.html)).
- **Error del núcleo.** En julio y agosto de 2026, unos errores del núcleo permitieron que
  Lean aceptara "an illicit disproof of the Collatz conjecture" (una refutación ilícita de la
  conjetura de Collatz); todos se corrigieron y Mathlib se volvió a comprobar ([Hales, 2026](https://terrytao.wordpress.com/2026/10/09/what-mathematicians-should-know-about-the-lean-theorem-proverquestions-of-reliability-and-ai/)).
- **Fuga de datos.** En problemas del Putnam con los números cambiados, o1-preview cayó
  19.6 puntos desde el 41.9% ([Gulati et al., 2025](https://arxiv.org/abs/2508.08292)).
  Esto es lenguaje corriente, con respuestas, no Lean.
- **Demostración errónea en lenguaje corriente.** OpenAI consideró primero que su demostración
  del problema 2 de First Proof era "likely correct" (probablemente correcta) y luego
  "incorrect" (incorrecta) ([OpenAI, 2026](https://openai.com/index/first-proof-submissions/)).

La regla de Hales cubre la lista: las demostraciones de Lean "should never be believed until
they have been checked by the kernel" (no deben creerse nunca hasta que las haya comprobado el
núcleo), y después una persona tiene que comprobar que el enunciado es el correcto.

### Dónde están las matemáticas humanas

Mathlib, la biblioteca compartida, contiene 142 852 definiciones y 297 871 teoremas de 772
personas ([estadísticas de Mathlib](https://mathlib.org/mathlib_stats.html)),
con "over 2600 open PRs" (más de 2600 PR abiertos). Sus reglas dicen: "As of mid-2026, code
written by an AI without the supervision of a Lean subject expert fails to meet that bar by a
large margin" (a mediados de 2026, el código escrito por una IA sin la supervisión de un
experto en el tema que use Lean queda muy por debajo de ese listón), y "Members of the review
team will summarily close without comment any low quality PR produced using LLMs" (el equipo de
revisión cerrará sin más, y sin comentarios, cualquier PR de baja calidad hecho con LLM) ([Mathlib,
2026](https://mathlib.org/contribute/index.html)). Los enjambres de arriba construyeron sus
propias bibliotecas al lado de Mathlib, no dentro.

Cada fuente de esta sección, las palabras vistas en ella, y qué se dejó fuera y por qué,
están en [`frontier-sources.md`](frontier-sources.md).

## Qué muestra esto y qué no

Un enjambre del modelo terminó con 1 o 2 lemas de 29 con cualquier tamaño, en menos rondas con
más agentes: la aritmética del tablero de asignaciones, no demostraciones más rápidas. El modelo
como su propio juez rechazó todas las demostraciones correctas que se le mostraron y dejó entrar
una falsa. Un modelo de stocks y flujos escrito de antemano acertó en la forma (más agentes, el
mismo final, antes) y falló en el nivel, por una sola razón que pudimos aislar.

También aquí el verificador lo sostuvo todo. A su alrededor había un juez que se equivocaba en los dos
sentidos y un modelo del enjambre que se desviaba 4 lemas. Ninguno de esos errores llegó a la biblioteca
que guardaba Lean.

Los [límites de la parte 1](README.md#what-this-shows-and-what-it-does-not) valen también aquí: un solo
modelo general pequeño, enunciados que encuentra un principiante, dos semillas. Además, no muestra:

- **cómo va el trabajo paralelo de verdad.** Los agentes son llamadas a un solo modelo, hechas por rondas en un portátil, no máquinas funcionando a la vez. Ningún agente es lento, falla ni lee el trabajo sin terminar de otro.
- **que los enjambres no puedan ayudar.** Los agentes de este enjambre nunca vieron un error, por diseño, y la sección 3 encontró justo ahí las pocas ganancias de este modelo.
- **que los modelos no sirvan como jueces.** El juez es el mismo modelo pequeño que escribió las demostraciones, y se le hizo una sola pregunta de una sola manera.

## Ejecútalo

No hay nada nuevo que instalar: la [parte 1](README.md#run-it) tiene la instalación y todos los comandos,
también los de los enjambres. Estos reconstruyen los números y las figuras de la sección 4 a partir de los
registros del repositorio, sin modelo y sin Lean:

```bash
cd modules/36-proofs-a-machine-can-check/python
```

```bash
uv run python src/analyse.py
```

```bash
uv run python src/figures.py
```

## Ejercicios

El esqueleto está en [`exercises/`](exercises/); nuestra solución, en [`solutions/`](solutions/). Predice
antes de ejecutar; no necesita el modelo. Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -k front -v`.

- **(c) `exercise_c_front.py`**: escribe el frente de lemas listos y el tablero de asignaciones. Predice antes cuántos de los 29 lemas están listos cuando no hay nada demostrado, y el menor número de rondas que necesita cualquier enjambre.

## Para ir más lejos

- Dale a cada agente del enjambre la respuesta de Lean al último intento rechazado sobre su lema: el error de Lean de la sección 3 dentro del enjambre de la sección 4. Escribe antes cuántos de los seis lemas que ningún enjambre demostró esperas que caigan.
- Deja que un agente del enjambre enuncie un lema auxiliar propio. El blueprint crece entonces mientras se trabaja en él, y el frente de lemas listos con él.

## Punto de control: ahora deberías poder…

- definir un blueprint, el frente de lemas listos y un tablero de asignaciones, y decir qué se gana con más agentes;
- decir qué le pasa a una biblioteca compartida cuando es un modelo, y no un núcleo, quien decide qué entra;
- nombrar los bucles de un modelo de stocks y flujos y poner uno a prueba con datos.

## Siguiente

[Módulo 31](../31-world-model-from-pixels/README.md). Terminado el hilo del verificador, el
curso vuelve al fallo que el módulo 25 dejó abierto: un modelo del mundo JEPA que perdía al
agente y no planificaba mejor que unos movimientos al azar. El módulo 31 aprende un modelo del
mundo a partir de píxeles y pregunta qué lo arregla.

## Notas de laboratorio

El reloj y los tiempos, los ataques al verificador y lo que cambió respecto al plan están en las
[notas de laboratorio de la parte 1](README.md#lab-notes); valen para las dos partes.

### noclaim-4

- **noclaim-4**, un extra para el tiempo sobrante: cuatro agentes sin tablero; cada uno elige al azar un lema listo, sin ver a los demás. Se cortó tras cinco rondas y aquí no se interpreta.
- **Extras.** Por si sobraba tiempo, el script tenía dos extras: noclaim-4 con las dos semillas, y luego una tercera semilla. Ninguno ocurrió en ningún sentido útil. Las ejecuciones planeadas terminaron en el minuto 114, y noclaim-4 empezó con la semilla 0 cuando quedaban 3.7 minutos (`noclaim-4 seed 0` en el reloj). La parada forzosa lo cortó tras 5 de sus 29 rondas, 20 pasos de agente, con 1 lema en su biblioteca. Cinco rondas no dicen nada sobre un enjambre sin tablero, así que esta lección no lee ningún número de ese registro.

### Balance de las expectativas

Las seis de esta parte: 3 cumplidas, 3 fallidas. Las
[notas de laboratorio de la parte 1](README.md#the-expectations-scored) contienen E1 a E6 y nombran los
archivos. Una de las tres cumplidas, E7, se cumple por la aritmética del tablero de asignaciones y no por
demostrar más rápido (mira "Más agentes ganaron tiempo", arriba).

| | Lo esperado, escrito antes de las ejecuciones | Medido | |
|---|---|---|---|
| E7 | Más agentes ganan tiempo: el tiempo hasta la mitad de swarm-1 dividido entre el de swarm-8, cada uno media de las semillas, es al menos 3. | tiempo hasta la mitad: 5 rondas con 1 agente, 1 con 8: una razón de 5 | **cumplida** |
| E8 | Más agentes no ganan lemas: las bibliotecas finales de swarm-1 y swarm-8 difieren como mucho en 3 lemas, media de las semillas; y swarm-4 termina entre 3 y 12 de 29. | biblioteca final 1 (1 agente), 1 (4), 1.5 (8) de 29 | **fallida** |
| E9 | El juez marca más de lo que demuestra: la biblioteca final de judge-4 es al menos el doble de grande que la de swarm-4, media de las semillas, y como mucho el 40% de las demostraciones que aceptó pasa la auditoría de Lean. | la biblioteca de judge-4 termina en 1, la de swarm-4 en 1; Lean da por buenas 0 de 2 demostraciones aceptadas (0%) | **fallida** |
| E10 | Cadenas: como mucho un tercio de los lemas de la biblioteca final de judge-4 tiene una cadena que se sostiene, con las dos semillas juntas. | 0 de 2 lemas de la biblioteca tienen una cadena que se sostiene (0%) | **cumplida** |
| E11 | El juez sobre el registro de swarm-4, con las dos semillas juntas: dice YES a al menos el 10% de las demostraciones que Lean rechazó, y NO a al menos el 30% de las que Lean aceptó. | YES a 9 de 230 demostraciones que Lean rechazó (4%, banda de 0% a 10%); NO a 2 de 2 demostraciones que Lean aceptó (100%, banda de 100% a 100%) | **fallida** |
| E12 | El modelo de stocks y flujos: para cada k de 1, 2, 4, 8 la diferencia media absoluta entre las curvas es como mucho de 3 lemas, y el modelo termina por encima del recuento medido para al menos 3 de los 4 valores de k. | diferencia media absoluta 2.21 (k=1), 2.23 (k=2), 2.27 (k=4), 1.93 (k=8) lemas; el modelo termina por encima del recuento medido para 4 de 4 k | **cumplida** |
