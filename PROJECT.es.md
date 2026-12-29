<!-- i18n: source=PROJECT.md sha256=1280b6875d33 -->
# Haz tu propio experimento

El curso te ha enseñado muchos resultados. Esta última página te pide uno tuyo:
una pregunta pequeña, una predicción, una ejecución y una página de notas. La
primera parte basta para empezar: las tres primeras preguntas de abajo no
necesitan nada más.

## Qué hace que una pregunta sea lo bastante pequeña

- **Cambia una sola cosa**: una línea o una opción. Todo lo demás se queda igual.
- **Lees un solo número**, y lo eliges antes de la ejecución.
- **Se ejecuta en unos minutos** en un portátil, así que puedes repetirla.
- **Las dos respuestas te enseñarían algo.** Si una de ellas te deja
  indiferente, haz otra pregunta.

## Los pasos

1. **Haz la pregunta** en una frase, y elige el número y los datos que la
   responderán ([laboratorio 05½](modules/05a-data-evaluation/README.md)).
2. **Escribe tu predicción antes de la ejecución**, con un número, y el
   resultado que te haría cambiar de opinión.
3. **Ejecuta el control**: la ejecución con la que comparas la tuya. Aquí es el
   mismo código, sin cambiar nada; el
   [módulo 32](modules/32-is-the-explanation-real/README.md#3--the-random-weight-control)
   usó un modelo con pesos aleatorios.
4. **Mide el ruido**: prueba con otras semillas
   ([módulo 32](modules/32-is-the-explanation-real/README.md#4--a-second-seed)).
   Una diferencia que no supera la que hay entre dos semillas todavía no te dice
   nada.
5. **Cambia esa única cosa y ejecuta.**
6. **Pon el resultado al lado de la predicción**, y conserva los fallos.
   El [módulo 25](modules/25-world-models-and-planning/README.md#3--planning-by-random-shooting)
   predijo que su planificador JEPA alcanzaría entre el 20% y el 50% de las metas.
   Alcanzó el 3.7%, no mejor que unas acciones al azar. La lección da las dos cifras y
   dice por qué.
7. **Di lo que no muestra**: otros tamaños, otros datos, otras semillas
   ([módulo 35](modules/35-evolution-with-an-llm-mutator/README.md#what-this-shows-and-what-it-does-not)).

## Seis preguntas para empezar

Los scripts sobrescriben `results/`, `figures/` y los modelos guardados, así que
trabaja sobre una copia de la carpeta del módulo, con un nombre nuevo para cada
pregunta:

```bash
cp -R modules/08-vision my-experiment
```

Desde su carpeta `python/`, ejecuta el script sin cambios: ese es tu control, y su
número debería quedar cerca del de la lección. Después haz el cambio. Hemos
ejecutado cada pregunta para asegurarnos de que funciona; las respuestas no
están aquí. Los tiempos son de una ejecución en un Apple M5.

Para el paso 4, la semilla está en el mismo archivo: el argumento `seed` en las
preguntas 1 y 2, `SEED` en la 3, `INIT_SEED` en la 4 y `TEST_SEED` en la 6 (usa 4
o más: los modelos se entrenaron con la semilla 1). La pregunta 5 ya ejecuta 20
semillas.

**Con la primera parte**

1. **¿Necesita una CNN que los píxeles vecinos sigan siendo vecinos para aprender?**
   [Módulo 08](modules/08-vision/README.md), `src/cnn.py`. En
   `train_tiny_cnn`, justo después de `load_fashion_subset`, baraja los píxeles,
   en el mismo orden para todas las imágenes:

   ```python
   order = torch.randperm(784, generator=torch.Generator().manual_seed(0))
   xtr, xte = (x.flatten(1)[:, order].view(-1, 1, 28, 28) for x in (xtr, xte))
   ```

   Compara la exactitud de validación final para `seed` 0, 1 y 2. Unos
   15 segundos por ejecución.
2. **¿Cuánto cuestan las etiquetas equivocadas?**
   [Módulo 02](modules/02-neural-networks/README.md), `train_fashion.py`. Justo
   después de `train_val_split`, pon una etiqueta al azar al 20% de las imágenes
   de entrenamiento:

   ```python
   noise = np.random.default_rng(1)
   y_tr = np.where(noise.random(len(y_tr)) < 0.2, noise.integers(0, 10, len(y_tr)), y_tr)
   ```

   Compara la exactitud de test final. Unos 15 segundos.
3. **¿Cuatro cabezas ganan a una?**
   [Módulo 04](modules/04-attention-transformer/README.md), `src/config.py`:
   pon `N_HEAD` a 1. El número de pesos sigue siendo el mismo. Compara la pérdida
   de validación final de `scripts/train.py`. Unos 4 minutos.

**Con la segunda parte**

4. **¿Sigue haciendo grokking el modelo con menos ejemplos?**
   [Módulo 14](modules/14-how-training-finds-a-solution/README.md#4--grokking),
   `src/grok.py --wd 1.0`: pon `TRAIN_FRAC` a 0.2. Compara el paso en el que la
   exactitud de test llega al 95%. Unos dos minutos y medio.
5. **¿Tiene que moverse al azar un agente para aprender?**
   [Módulo 24](modules/24-reinforcement-learning/README.md#2--tabular-q-learning),
   `src/qlearning.py`: pon `EPSILON` a 0. Compara cuántas de las 20 semillas
   acaban con el camino más corto, 36 movimientos. Unos
   segundos.
6. **¿Mirar más lejos permite llegar a más metas?**
   [Módulo 25](modules/25-world-models-and-planning/README.md#3--planning-by-random-shooting),
   `src/plan.py`: pon `HORIZON` a 16. Compara la tasa de éxito del planificador
   `onehot`. Unos 15 segundos.

## Una página para copiar

- **Pregunta**: una frase, con sus signos de interrogación.
- **Predicción**: un número, y la fecha en que lo escribiste.
- **Qué me haría cambiar de opinión**: el resultado que demostraría que la
  predicción era errónea.
- **Preparación**: el archivo, la línea cambiada, el comando, la máquina.
- **Control**: la ejecución sin cambios, y su número para cada semilla.
- **Resultado**: la ejecución con el cambio, y su número para cada semilla.
- **Frente a la predicción**: cumplida o fallida, y por cuánto.
- **Lo que esto no muestra**: lo que no hiciste variar.
- **Después**: la pregunta que esta abre.

## Júzgalo tú

- ¿Escribiste la predicción, con su número, antes de la ejecución?
- ¿Hay una sola diferencia entre el control y la ejecución?
- ¿Dices si la diferencia es mayor que la que hay entre semillas?
- ¿Podría otra persona repetirlo solo con tu página?
- ¿Dices lo que no muestra?

Cinco síes, y el experimento es un éxito completo. Un "mi predicción era
errónea" bien claro vale tanto como una predicción cumplida.

## Para llegar más lejos

La [agenda de investigación de IA en el dispositivo](research/agenda.html) reúne
once preguntas abiertas en las que una sola persona puede trabajar con un
portátil. Cada una trae un primer experimento, escrito antes de cualquier código.
