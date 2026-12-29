<!-- i18n: source=README.md sha256=daff67f0b296 -->
# Módulo 36: Demostraciones que una máquina puede comprobar

¿Puede un modelo de lenguaje pequeño, en un portátil, demostrar teoremas si un programa
comprueba cada paso que escribe? ¿Y qué cambia cuando muchas copias de él trabajan a la
vez en una misma lista de lemas?

El verificador es **Lean 4**, un asistente de demostración: un lenguaje en el que enuncias
un teorema y escribes su demostración, y un programa pequeño, el núcleo, acepta la
demostración o la rechaza. El módulo construye un verificador desde cero en Python,
aprende Lean a mano y luego enfrenta a él un modelo de 4B. Tiene cinco secciones en
dos partes, una sentada cada una. Las secciones 1 a 3 están en esta página; la 4 y la 5,
en la [parte 2](PART-2.md):

1. **Qué es una demostración formal**: un verificador de demostraciones en unas 150 líneas de Python, y por qué comprobar es barato y encontrar es caro.
2. **Lean a mano**: seis archivos pequeños, el estado del objetivo, doce tácticas y tres formas en que una "demostración" no vale nada.
3. **Un modelo pequeño frente al verificador**: 72 enunciados de dos listas públicas; un modelo con un intento, con seis, y con seis en los que ve el error de Lean; frente a una lista de once demostraciones de una línea sin ningún modelo.
4. **Un enjambre sobre un blueprint**: 1, 2, 4 y 8 agentes con 29 lemas que dependen unos de otros; Lean, o el propio modelo, decide qué entra en la biblioteca; un modelo de stocks y flujos del enjambre, puesto a prueba con las ejecuciones.
5. **La frontera, y qué cambian los enjambres**: qué hacen los sistemas grandes con el mismo bucle, y qué marca el ritmo de un enjambre de agentes.

Cada número que medimos sale de un archivo JSON de [`results/`](results/),
escrito por el script que lo midió, o de un registro de ejecución de
[`results/runs/`](results/runs/), con una línea por intento. Lo que esperábamos se
escribió en [`results/expectations.json`](results/expectations.json) y se guardó en el
repositorio antes de las ejecuciones; las [notas de laboratorio](#notas-de-laboratorio)
del final de cada parte evalúan las expectativas de esa parte.

Este módulo pertenece a la ruta 9, **Actuar y planificar**. En el orden de lectura va
después del [módulo 35](../35-evolution-with-an-llm-mutator/README.md).
El [módulo 26](../26-rl-with-a-checker/README.md) cambiaba los pesos de un modelo frente a
un programa que comprueba sus respuestas; el módulo 35 dejaba los pesos como estaban y
buscaba entre programas frente a un verificador. Aquí el verificador es un núcleo de
demostraciones, el más estricto que hay, y la búsqueda es entre demostraciones. Usa el
muestreo por lotes en MLX del [módulo 22](../22-reasoning-at-test-time/README.md).
Después de la parte 2, el [módulo 31](../31-world-model-from-pixels/README.md) aprende un modelo del mundo
a partir de píxeles.

**🕹 Interactivo:** [Demostraciones que una máquina puede
comprobar](../../explorables/36-proofs-a-machine-can-check.html): recorre una
demostración de Lean táctica a táctica y luego predice qué demuestran el modelo y las
demostraciones de una línea. Las diapositivas 1 a 5 van con esta página; las demás, con la
parte 2.

**✅ Cuestionario:** [10 preguntas](../../quizzes/36.html) sobre las dos partes: ponte a prueba
cuando hayas leído las cinco secciones.

## Objetivos

Al terminar podrás:

- decir qué es una demostración formal, y escribir un verificador para una lógica pequeña;
- decir por qué "las proposiciones son tipos, las demostraciones son programas" permite que un solo comprobador de tipos compruebe cualquier demostración;
- nombrar en qué sigues confiando cuando el núcleo dice que sí: el núcleo, los axiomas y el enunciado;
- leer un estado del objetivo de Lean y usar doce tácticas básicas, sabiendo qué no puede hacer cada una;
- ejecutar de forma segura el Lean que escribe un modelo, y decidir por la salida de Lean si una demostración cuenta;
- hacer competir a un modelo con un suelo barato sobre los mismos enunciados, y leer el resultado con su banda.

## Preparación

La sección 2 necesita Lean 4. Las secciones 3 y 4 usaron Qwen3-4B-Instruct-2507 en MLX,
un modelo general pequeño, el mismo que el del módulo 35. MLX no tiene límite de memoria,
así que los scripts solo miden la memoria. Puedes leer toda la lección sin ejecutar nada:
cada número de las secciones 3 y 4 se reconstruye a partir de los registros guardados en
el repositorio, sin modelo y sin Lean. Qué instalar está al principio de
[Ejecútalo](#ejecútalo).

## 1 · Qué es una demostración formal

Una demostración de un libro de texto es prosa para un lector que rellena los huecos. Una
**demostración formal** no tiene huecos. Es un árbol: cada hoja es una hipótesis o un
axioma (un enunciado que se acepta sin demostración), cada bifurcación aplica una regla de
una lista corta y fija, y cada paso es lo bastante pequeño para que un programa lo
compruebe. Nada es "evidente" y nada se deja al lector.

[`python/src/kernel.py`](python/src/kernel.py) es un programa así para una lógica
pequeña. Una proposición se construye a partir de átomos (`A`, `B`, ...) con *implica*
(→), *y* (∧), *o* (∨) y *falso* (⊥). Una demostración es un término, con una clase por
regla. El verificador recorre el término una vez y devuelve la proposición que demuestra,
o lanza un error en el primer paso malo. La mitad de sus reglas:

```python
def check(context: dict, term) -> object:
    """The proposition that ``term`` proves under the hypotheses in ``context``."""
    if isinstance(term, Var):                 # use a hypothesis
        return context[term.name]
    if isinstance(term, Lam):                 # assume `prop`, prove the body: proves prop → body
        return Imp(term.prop, check({**context, term.name: term.prop}, term.body))
    if isinstance(term, App):                 # from A → B and A, get B
        fn, arg = check(context, term.fn), check(context, term.arg)
        if not isinstance(fn, Imp):
            raise ProofError(f"{fn} is not an implication, so it cannot be applied")
        if fn.left != arg:
            raise ProofError(f"expected a proof of {fn.left}, got a proof of {arg}")
        return fn.right
    if isinstance(term, Pair):                # from A and B, get A ∧ B
        return And(check(context, term.left), check(context, term.right))
    ...
```

(La función real también rechaza un nombre desconocido; las reglas para las dos mitades de
un par, para *o* y para *falso* siguen el mismo patrón. `check` da por buena una cosa: que
el término está construido con las clases de este archivo. Un objeto fabricado para ser
igual a cualquier proposición le cuela `A → B`.
`well_formed`, en el mismo archivo, lo comprueba antes cuando el término viene de un
desconocido. El núcleo de Lean no deja ese hueco: sus términos son un único tipo de datos
cerrado, y comprueba que lo que ocupa el lugar de un tipo sea un tipo). Tres
demostraciones, y un paso erróneo, de `uv run python src/kernel.py`:

```
identity: (A → A)   (2 steps)
and_swap: ((A ∧ B) → (B ∧ A))   (6 steps)
chain: ((A → B) → ((B → C) → (A → C)))   (8 steps)
bad proof refused: expected a proof of A, got a proof of B
```

**Las proposiciones como tipos.** Lee las tres demostraciones como programas:

| Proposición | Su demostración, como término | Lo mismo, como programa |
|---|---|---|
| A → A | `Lam("h", A, Var("h"))` | la función identidad |
| A ∧ B → B ∧ A | `Lam("h", And(A, B), Pair(Snd(Var("h")), Fst(Var("h"))))` | toma un par y lo devuelve intercambiado |
| (A → B) → (B → C) → (A → C) | `Lam f, Lam g, Lam a, App(g, App(f, a))` | compone dos funciones |

Una demostración de A → B *es* una función de las demostraciones de A en las
demostraciones de B. Una demostración de A ∧ B es un par. Una demostración de A ∨ B es un
valor marcado como izquierda o derecha. Falso no tiene demostración. Así que una
proposición es un tipo, una demostración es un programa de ese tipo, y `check` es un
comprobador de tipos: su regla para `App` es la que usa cualquier lenguaje con tipos para
una llamada a función. Howard puso por escrito esta lectura en 1969 (publicada en 1980).
Por eso un solo verificador pequeño puede servir para toda la matemática: "para todo",
"existe", la igualdad y los números son tipos más ricos, y comprobar una demostración
sigue siendo una única tarea: comprobar que un término tiene el tipo que nombra su
enunciado. El núcleo de Lean hace esa tarea para un lenguaje de tipos mucho más rico que
el nuestro.

**En qué sigues confiando.** Una demostración comprobada traslada la confianza; no la
elimina. Quedan tres cosas:

- el **núcleo**: el único programa cuyos errores podrían dejar pasar una demostración falsa. Todo lo demás (las tácticas de la sección 2, el modelo de la sección 3) solo propone términos, y puede equivocarse tanto como quiera;
- los **axiomas** en los que se apoya la demostración;
- que el **enunciado** diga lo que querías decir. El núcleo compara la demostración con el enunciado, no el enunciado con tu intención. La sección 2 muestra un teorema verdadero, comprobado e inútil.

**Comprobar es barato, encontrar es caro.**
[`python/src/search.py`](python/src/search.py) busca una demostración sin ningún ingenio:
construye todos los términos de demostración de 1 paso, luego de 2, luego de 3, y ejecuta
`check` con cada uno hasta que alguno demuestra el objetivo. Después cronometra una
comprobación de la demostración que encontró.

| Objetivo | Pasos de la demostración más corta | Términos examinados | Búsqueda | Una comprobación | Búsqueda / comprobación |
|---|---|---|---|---|---|
| A → A | 2 | 2 | 18 µs | 0.27 µs | 68 |
| A → B → A | 3 | 28 | 44 µs | 0.71 µs | 62 |
| A ∧ B → A | 3 | 14 | 41 µs | 0.50 µs | 83 |
| A → (A → B) → B | 5 | 490 | 3.0 ms | 1.09 µs | 2,720 |
| A ∧ B → B ∧ A | 6 | 745 | 1.1 ms | 1.37 µs | 834 |
| A ∨ B → B ∨ A | 7 | 37,380 | 139.4 ms | 1.58 µs | 88,110 |
| (A → B) → (B → C) → A → C | 8 | 1,427,524 | 6.1 s | 2.58 µs | 2,366,855 |
| (A → B → C) → A ∧ B → C | más de 8 | 12,726,272 | ninguna en 60 s | | |
| (A → B) → (B → C) → (C → D) → A → D | más de 7 | 15,478,784 | ninguna en 69 s | | |

![Segundos para encontrar una demostración y para comprobarla, según el tamaño de la demostración](figures/check_vs_search.png)

De 2 pasos a 8, una comprobación pasa de 0.27 µs a 2.58 µs: crece con el tamaño de la
demostración. La búsqueda pasa de 18 µs a 6.1 s, a través de 1 427 524 términos: crece con
el número de términos de ese tamaño, que se multiplica en cada paso. Dos objetivos con
demostraciones más largas no se resolvieron en los 60 s que permitimos, después de 12.7 y
15.5 millones de términos (el segundo llegó a 69 s: el reloj se lee entre un tamaño y el
siguiente). (Todo sale de
[`results/kernel.json`](results/kernel.json); cada tiempo de comprobación es la media de
20 000 comprobaciones; el script entero tardó 2.32 minutos y tuvo un pico de 3.92 GB. La
búsqueda es ingenua a propósito. Una búsqueda buena va podando, y aun así se
enfrenta al mismo crecimiento).

Esa diferencia es la razón de que el resto de este módulo pueda funcionar. No hace falta
confiar en quien encuentra la demostración (una persona, una búsqueda, un modelo de
lenguaje que se equivoca la mayoría de las veces), porque una propuesta errónea cuesta una
comprobación barata y no puede colarse. *Un modelo propone, un núcleo comprueba.*

**Tres fechas.** En 1968 N. G. de Bruijn presentó Automath, un lenguaje construido para que
una máquina pudiera comprobar matemáticas escritas como términos con tipos (de Bruijn,
1970). En 2008 Georges Gonthier dio a conocer una demostración del teorema de los cuatro
colores comprobada entera por el asistente de demostración Coq, incluido el análisis de
casos hecho por programa (Gonthier, 2008). En 2017 Thomas Hales y 21 coautores publicaron
una demostración formal de la conjetura de Kepler, sobre el empaquetamiento más denso de
esferas, comprobada en los asistentes de demostración HOL Light e Isabelle (Hales et al.,
2017). Lean 4, el sistema que usamos aquí, se describió en 2021 (de Moura y Ullrich, 2021).

## 2 · Lean a mano

Lean 4 es a la vez un lenguaje de programación funcional y un verificador de
demostraciones. Seis archivos de [`lean/`](lean/) suben de lo primero a lo segundo. Cada
uno se comprueba con un simple `lean file.lean`: sin Mathlib (la gran biblioteca
comunitaria de matemáticas) y sin archivo de proyecto. Lo que responde Lean queda anotado en
[`results/lean_ladder.json`](results/lean_ladder.json) por
`src/lean_ladder.py`, y las pruebas vuelven a compilar cada archivo.

**Un lenguaje de programación** ([`01_functions.lean`](lean/01_functions.lean)).
Una definición, un tipo hecho a mano, una función recursiva sobre él:

```lean
def double (n : Nat) : Nat := n + n

#eval double 21                       -- 42

inductive Tree where
  | leaf : Tree
  | node : Tree → Nat → Tree → Tree

def Tree.sum : Tree → Nat
  | .leaf => 0
  | .node left x right => left.sum + x + right.sum

def small : Tree := .node (.node .leaf 1 .leaf) 2 (.node .leaf 3 .leaf)

#eval small.sum                       -- 6
#check double 21 = 42                 -- double 21 = 42 : Prop
```

`#eval` ejecuta un programa. `#check` da un tipo. La última línea es la bisagra:
`double 21 = 42` es a su vez algo que tiene un tipo, `Prop`, el tipo de las
proposiciones.

**Un verificador de demostraciones, en el mismo lenguaje**
([`02_proofs.lean`](lean/02_proofs.lean)). Las tres demostraciones de la sección 1, como
términos:

```lean
theorem identity (A : Prop) : A → A :=
  fun h => h

theorem and_swap (A B : Prop) : A ∧ B → B ∧ A :=
  fun h => ⟨h.2, h.1⟩

theorem chain (A B C : Prop) : (A → B) → (B → C) → (A → C) :=
  fun f g a => g (f a)
```

Un `theorem` es una definición cuyo tipo es una proposición. Nadie escribe así las
demostraciones largas. Una **táctica** es una orden que construye por ti un trozo del
término; `by` abre un bloque de tácticas:

```lean
theorem chain' (A B C : Prop) : (A → B) → (B → C) → (A → C) := by
  intro f g a
  apply g
  apply f
  exact a

#print chain'
```

Lean responde con el término que construyeron las tácticas, el mismo que escribimos a mano:

```
theorem chain' : ∀ (A B C : Prop), (A → B) → (B → C) → A → C :=
fun A B C f g a => g (f a)
```

El núcleo comprueba ese término, no el guion de tácticas. Una táctica puede ser tan
ingeniosa o tener tantos errores como quiera; queda fuera de aquello en lo que confías.

**Leer el estado del objetivo** ([`03_goal_states.lean`](lean/03_goal_states.lean)).
Mientras escribes una demostración con tácticas, Lean muestra lo que tienes (antes del
`⊢`) y lo que queda por demostrar (después). Aquí está 0 + n = n por inducción, con el
estado que Lean imprimió después de cada táctica
([`results/goal_states.json`](results/goal_states.json)):

| Táctica | Estado del objetivo después de ella |
|---|---|
| (inicio) | `n : Nat` `⊢ 0 + n = n` |
| `induction n with` | dos casos, uno detrás de otro |
| `\| zero =>` | `⊢ 0 + 0 = 0` |
| `rfl` | ningún objetivo |
| `\| succ k ih =>` | `k : Nat` `ih : 0 + k = k` `⊢ 0 + (k + 1) = k + 1` |
| `rw [← Nat.add_assoc]` | `k : Nat` `ih : 0 + k = k` `⊢ 0 + k + 1 = k + 1` |
| `rw [ih]` | ningún objetivo |

`ih` es la hipótesis de inducción: la afirmación para `k`, que tienes en la mano mientras
la demuestras para `k + 1`. El último `rw` convierte el objetivo en `k + 1 = k + 1` y lo
cierra, porque los dos lados ya son iguales.

**Doce tácticas** ([`04_tactics.lean`](lean/04_tactics.lean) tiene una demostración
pequeña para cada una; todos los ejemplos de [`05_limits.lean`](lean/05_limits.lean)
fallan, y la columna de la derecha cita a Lean).

| Táctica | Qué hace | Qué no puede hacer |
|---|---|---|
| `rfl` | cierra `a = b` cuando los dos lados se calculan hasta lo mismo | razonar: con `0 + n = n` Lean dice "The left-hand side `0 + n` is not definitionally equal to the right-hand side `n`" (el lado izquierdo no es igual por definición al derecho: `+` calcula sobre su segundo argumento, y `n` es desconocido) |
| `intro` | para demostrar `A → B` o "para todo x", supone `A` o toma un `x`, y le pone nombre | nada cuando el objetivo no tiene esa forma |
| `exact` | entrega la demostración entera | ceder: una demostración de `p ∧ q` para el objetivo `q ∧ p` es un "Type mismatch" (los tipos no coinciden) |
| `apply` | el objetivo es la conclusión de un hecho conocido: demuestra en su lugar las hipótesis de ese hecho | encontrar el hecho por ti |
| `constructor` | divide un objetivo hecho de partes (∧, ↔, ∃) en esas partes | elegir el lado de un ∨ (toma el primero) |
| `cases` | desmonta una hipótesis, con un objetivo por cada forma en que pudo construirse | darte una hipótesis de inducción |
| `induction` | un objetivo para cero y otro para `n + 1`, con la afirmación para `n` en la mano | elegir la variable, o reforzar la afirmación, por ti |
| `rw` | reescribe el objetivo con una ecuación, de izquierda a derecha | reescribir lo que no está: "Did not find an occurrence of the pattern" (no se encontró el patrón) |
| `simp` | reescribe con un gran conjunto de hechos que simplifican hasta que nada cambia | seguir cuando no hay ningún hecho aplicable: "`simp` made no progress" (no avanzó) |
| `omega` | decide la aritmética lineal sobre enteros y naturales | multiplicar dos incógnitas: con `a * b = b * a`, "omega could not prove the goal" (no pudo demostrar el objetivo) |
| `decide` | evalúa una afirmación que no tiene variables | funcionar con una variable de por medio: "Expected type must not contain free variables" (el tipo esperado no debe contener variables libres) |
| `grind` | combina división en casos, igualdades y hechos conocidos, al estilo de un solver SMT | empezar una inducción: falla con 2 · (0 + 1 + ... + n) = n (n + 1) |

`grind` es la más potente de las doce. La sección 3 mide cuánto.

**En qué se apoya una demostración comprobada** ([`06_trust.lean`](lean/06_trust.lean)).
`#print axioms` enumera todos los axiomas que hay debajo de un teorema, por hondos que estén:

```lean
#print axioms and_swap          -- 'and_swap' does not depend on any axioms
#print axioms excluded_middle   -- 'excluded_middle' depends on axioms: [propext, Classical.choice, Quot.sound]
```

Esos tres son los axiomas estándar de Lean: dos proposiciones que se implican una a otra
son iguales (`propext`), una regla sobre los tipos cociente (`Quot.sound`) y la elección
(`Classical.choice`), que da "p o no p" para todo p. Una demostración puede apoyarse en
ellos y en nada más. Tres formas en que una "demostración" no vale nada, con lo que dice
Lean:

1. **`sorry`** cierra cualquier objetivo. Lean avisa, y la lista de axiomas lo muestra.

   ```lean
   theorem fermat (a b c n : Nat) (ha : 0 < a) (hb : 0 < b) (hn : 2 < n) :
       a ^ n + b ^ n ≠ c ^ n := by
     sorry
   ```
   ```
   warning: declaration uses `sorry`
   'fermat' depends on axioms: [sorryAx]
   ```

2. **Un axioma añadido.** Este hace que todo se pueda demostrar.

   ```lean
   axiom anything (p : Prop) : p

   theorem one_eq_two : (1 : Nat) = 2 :=
     anything _
   ```
   ```
   'one_eq_two' depends on axioms: [anything]
   ```

3. **Un enunciado equivocado.** Sin truco y sin axioma, y el núcleo hace bien en
   aceptarlo. `Nat` no tiene números negativos, así que su resta se detiene en cero:
   `#eval (2 : Nat) - 5` imprime `0`.

   ```lean
   -- "However much you spend, your balance is never negative."
   theorem never_in_debt (income spending : Nat) : income - spending ≥ 0 :=
     Nat.zero_le _
   ```
   ```
   'never_in_debt' does not depend on any axioms
   ```

   El teorema es verdadero y no dice nada sobre deudas. Este solo lo puede detectar un
   lector.

Las dos primeras las puede detectar un programa, y el verificador de la sección 3 lo hace.

## 3 · Un modelo pequeño frente al verificador

**Los enunciados no son nuestros.** Un conjunto de prueba elegido por quien hace la prueba
es sospechoso, y más cuando lo eligió un modelo de lenguaje. Por eso los 72 enunciados
vienen de dos listas públicas que no escribimos, cada una tomada entera
([`data/SOURCES.md`](data/SOURCES.md) tiene los repositorios, los commits y las
licencias):

- **Conjunto P, 43 enunciados**: todos los ejercicios que piden una demostración en los capítulos "Propositions and Proofs" (25) y "Quantifiers and Equality" (18) del libro *Theorem Proving in Lean 4*. Lógica con y, o, no, para todo, existe: `p ∧ q ↔ q ∧ p`, `¬(p ↔ ¬p)`, `(∃ x, p x → r) ↔ (∀ x, p x) → r`.
- **Conjunto N, 29 lemas**: todos los niveles de cuatro mundos del Natural Number Game: Addition (5), Multiplication (9), Power (9 de 10) y Advanced Addition (6). Tratan de `MyNat`, números naturales hechos a mano, así que nada de lo que Lean sabe de sus propios números sirve: `a + b = b + a`, `(a + b) ^ 2 = a ^ 2 + b ^ 2 + 2 * a * b`.

Quitamos dos elementos. Un ejercicio del libro pide ocho definiciones, no demostraciones,
así que un verificador no tiene nada que aceptar. El último nivel de Power del juego es el
último teorema de Fermat, que el juego cierra con una táctica que demuestra cualquier cosa;
no tenemos ninguna demostración de él en Lean básico.

Lo que sí nos tocó elegir: cómo se escribe cada enunciado en Lean básico (las líneas
`variable` del libro pasaron a ser parámetros ligados; el `MyNat` del juego mantiene opacas
la suma, la multiplicación y la potencia detrás de seis axiomas, y el nuestro las define
por recursión y demuestra los seis, así que no se añade ningún axioma); los hechos que
entrega cada prompt; el prompt; los brazos; y la lista del suelo. Cada enunciado tiene una
demostración de referencia nuestra que pasa el verificador de abajo
([`data/reference_proofs.json`](data/reference_proofs.json)), lo que muestra que los 72 se
pueden demostrar con lo que ofrece el prompt. Ningún prompt las lee. Las dos listas, con
soluciones, están por toda la web. Puede que el modelo las haya visto; un acierto aquí
puede ser recuerdo.

**El verificador.** Un archivo de Lean puede ejecutar cualquier programa mientras se
compila, y la demostración viene de un modelo: es código que no es de confianza.
[`python/src/lean_check.py`](python/src/lean_check.py) comprueba cada candidata por capas:

1. El modelo escribe un bloque de tácticas y nada más. El script escribe todas las demás líneas del archivo.
2. Un filtro quita los comentarios y luego rechaza el bloque si contiene cualquier palabra que abra una orden nueva o ejecute código (`theorem`, `axiom`, `end`, `open`, `macro`, `set_option`, `sorry`, `native_decide`, `IO`, ...), cualquier orden con `#`, una cadena de texto, una táctica de búsqueda como `exact?`, o un carácter fuera de una lista corta.
3. Se ejecuta Lean: el binario del propio toolchain, no el lanzador `elan` (que puede descargar), bajo el `sandbox-exec` de macOS, sin red, sin procesos nuevos, sin escribir ningún archivo, y con lecturas limitadas al toolchain y a la carpeta de la propia comprobación (los nombres y tamaños de los archivos de otros sitios siguen siendo visibles; su contenido, no). El proceso padre lo mata a los 20 s, por encima de 1.5 GB de memoria o por encima de 4 MB de salida.
4. El veredicto es `proved` solo si se cumple todo esto: código de salida 0; ningún error; ningún aviso de `sorry`; y un informe de axiomas, en la línea donde el script escribió `#print axioms`, sobre el nombre que eligió el script, que no enumere nada fuera de los tres axiomas estándar.

Cualquier otro resultado tiene su propio estado: `error` (con el primer mensaje de Lean),
`screened`, `timeout`, `sorry`, `axioms`.
[`tests/test_checker.py`](python/tests/test_checker.py) ataca cada capa. Envía bloques que
el filtro debe rechazar, texto entregado directamente a Lean sin pasar por el filtro, y
fugas por archivos, procesos y red que rodean las dos capas. Cada fuga se ejecuta también
una vez sin perfil de sandbox, y ahí funciona: las pruebas detectan algo de verdad. Las
[notas de laboratorio](#notas-de-laboratorio) las enumeran todas.

Las capas no son iguales. El sandbox resistió sin ningún filtro delante. El veredicto, no:
sin el filtro, dos bloques consiguen que `0 = 1` se dé por demostrado. Los dos usan un
`sorry` con el aviso apagado. Luego uno define una macro que reescribe la línea
`#print axioms` del propio script; el otro lanza un segundo hilo que escribe un informe
inventado y detiene Lean antes del verdadero. Actúan dentro del único proceso de Lean que
escribe el informe, así que el informe no puede descartarlos. El filtro rechaza cada uno
por varias palabras (`set_option`, `sorry`, `macro_rules`, la comilla invertida, `#`, la
cadena de texto), y las pruebas conservan los dos como un límite conocido. Todas las
ejecuciones pasaron por el filtro. Esto es defensa en profundidad para el texto de un
modelo local, no un muro contra alguien decidido a salir.

**Los brazos.** Los mismos 72 enunciados para todos:

- **suelo**: sin modelo. Once demostraciones de una línea que se intentan en orden: `rfl`, `decide`, `simp`, `omega`, `grind`, `simp_all`, `intros; simp_all`, y para el conjunto N cuatro más que entregan los hechos conocidos a `simp` y a `grind`, solas y después de una `induction` sobre la última variable. La lista se fijó antes de ejecutar ningún modelo.
- **una muestra**: la primera respuesta del modelo.
- **seis muestras**: seis respuestas independientes al mismo prompt; demostrado si Lean acepta alguna.
- **seis intentos con el error de Lean**: hasta seis respuestas seguidas; cada prompt después del primero contiene el último intento y el primer error de Lean. Se detiene en la primera demostración.

Los dos últimos gastan el mismo presupuesto de llamadas al modelo; la primera muestra de
las seis es el brazo de una muestra. Para un lema del conjunto N, el prompt enumera todos
los lemas anteriores del juego como hechos que la demostración puede citar, tal como los
tendría un jugador. [`python/src/prompt.py`](python/src/prompt.py) contiene todos los
prompts: las reglas de la respuesta, las tácticas básicas por su nombre, las tácticas de
Mathlib que aquí no existen, una línea sobre la sintaxis de Lean 4 frente a la de Lean 3, y
tres ejemplos resueltos que no son enunciados de la prueba.

**Qué aceptó Lean.** Dos semillas; la banda es un bootstrap al 95% sobre los 72 enunciados;
la última columna da cada semilla
([`results/analysis.json`](results/analysis.json), `experiment_1`).
Los números E de abajo nombran expectativas que guardamos en el repositorio antes de las
ejecuciones; las [notas de laboratorio](#notas-de-laboratorio) enumeran y evalúan las seis de esta parte.

| Brazo | Conjunto P, de 43 | Conjunto N, de 29 | Todos, de 72 | Banda del 95% | Por semilla |
|---|---|---|---|---|---|
| suelo: once demostraciones de una línea, sin modelo | 38 | 24 | **62** | | |
| modelo, una muestra | 1.5 | 1 | **2.5** | 0 a 5.51 | 2, 3 |
| modelo, seis muestras | 2.5 | 1 | **3.5** | 0.5 a 7.5 | 3, 4 |
| modelo, seis intentos con el error de Lean | 2 | 3 | **5** | 1 a 10 | 5, 5 |

![Enunciados demostrados por cada brazo, con bandas y semillas](figures/arms.png)

**Gana el suelo, y por mucho.** Once demostraciones de una línea, sin modelo, demuestran 62
de 72: 38 de 43 en el conjunto P y 24 de 29 en el conjunto N. `grind` por sí solo, sin que
se le entregue nada, cierra 37. El mejor brazo del modelo demuestra 5 de 72. En cada
semilla, las seis muestras quedan 59 y 58 enunciados por debajo del suelo (E4). Al suelo se
le escapan diez enunciados; con las dos semillas y los dos brazos, el modelo no demostró
ninguno de esos diez (E5). Todo enunciado que demostró el modelo lo demuestra también el
suelo.

Así que, para los enunciados que encuentra un principiante, lo que hay que superar es la
automatización del propio Lean básico, y este modelo no se le acerca. Que un modelo
demuestre estos enunciados no muestra nada por sí solo: la mayoría caen con una palabra.

**Por qué falla el modelo.** De las 864 respuestas del brazo de muestras, Lean aceptó 30.
El filtro rechazó 3, y 6 se detuvieron a los 20 segundos, todas en la semilla 1 (E6; la
máquina estaba ocupada y ninguna era una demostración lenta: mira las
[notas de laboratorio](#notas-de-laboratorio)); el 14% chocó con el límite de 192 tokens
dentro de un bucle. Lo que dijo Lean al resto:

![Qué dijo Lean a cada respuesta del brazo de muestras](figures/errors.png)

Dos hábitos explican buena parte.

- **`intro` ante un "si y solo si".** 25 de los enunciados tienen la forma `A ↔ B`. Para demostrar uno, primero lo divides en dos (`constructor`). El modelo empieza con `intro h`, como si fuera `A → B`, y Lean responde "There are no additional binders" (no hay más variables que introducir). Ese único error acaba con 155 de sus 300 respuestas a esos enunciados, y el brazo de muestras demostró 1 de los 25. `grind` cierra 22.
- **Lean 3.** 202 de las 864 respuestas llevan una marca de Lean 3, la versión anterior e incompatible del lenguaje: una coma al final de la línea, `assume`, `split`, `λ`. El prompt tiene una línea contra cada una. Un modelo general ha leído mucho más Lean 3 que Lean 4.

El mensaje más frecuente, "Did not find an occurrence of the pattern", es un tercer tipo:
una reescritura con un hecho que no encaja con el objetivo, como
`rw [add_zero]` (que reescribe `a + 0`) con el objetivo `0 + n = n`.

Las seis muestras de un enunciado difieren como texto (4.94 bloques distintos de seis, en
promedio) y casi nada en el resultado: de 144 pares de enunciado y semilla, 137 no tienen
ninguna muestra aceptada y 4 tienen tres o más. O el modelo tiene un enunciado o no lo
tiene; volver a sacar muestras cambia poco. La sección 4 vuelve sobre esto.

**¿Ayuda el error de Lean?** Con los mismos enunciados, seis intentos con el error de Lean
frente a seis muestras: la diferencia es de +1.5 enunciados (banda de -1 a +5; por semilla,
+2, +1). Eso cabe en el +4 que concedimos al azar (E3), y la banda llega a cero: con
recuentos tan pequeños, la ganancia no se distingue de la suerte. Aun así, sigue un patrón.
En las dos semillas, el brazo con el error de Lean demostró los mismos cinco enunciados, y
los mismos dos de ellos, `0 + n = n` y `1 * m = m`, son enunciados que las seis muestras no
demostraron nunca en ninguna semilla. Sus 10 demostraciones llegaron en el intento 1 (6),
2 (1) y 3 (3). Un caso, de la semilla 0, muestra lo que puede hacer el mensaje.
Para `0 + n = n` el modelo escribió primero `rw [add_zero]`; Lean respondió que el patrón
`?a + 0` no está en `0 + n = n`; el segundo intento fue una inducción detrás de una línea
de Lean 3, `intro n,`; el tercero quitó esa línea y pasó. Y lo que hace sobre todo: de
677 intentos posteriores al primero, 214 repiten el bloque rechazado carácter por carácter.

**Sin medir:** un modelo más grande, o uno entrenado con Lean; otros prompts; más de seis
muestras; y si una demostración que el modelo sí encontró fue razonada o recordada de una
página que leyó.

**Qué cambió respecto al plan.** Los tiempos de la ejecución piloto recortaron el plan a
seis muestras, seis intentos y dos semillas antes de escribir las expectativas. Mientras
corría la semilla 1, otros trabajos ocuparon la máquina. Sus ejecuciones fueron en otro
orden, y 44 comprobaciones de Lean se detuvieron a los 20 segundos. Cuando después se les
dieron 180 segundos, todas resultaron ser un simple error y ninguna, una demostración. 24
sextos intentos de su brazo con el error de Lean se hicieron sin el mensaje de Lean. Las
[notas de laboratorio](#notas-de-laboratorio) dan los detalles.

**La respuesta de la parte 1.** Las secciones 1 a 3 responden a la primera pregunta de este
módulo. Con un verificador, un modelo de 4B en un portátil demostró 5 de 72 enunciados, y
once demostraciones de una línea sin modelo demostraron 62. El modelo demostró menos de los que
esperábamos (E1, E2). La [parte 2](PART-2.md) aborda la segunda pregunta, qué cambia cuando
muchas copias trabajan a la vez. Léela ahora o en otra sentada.

## Qué muestra esto y qué no

Sobre 72 enunciados que encuentra un principiante, un modelo general de 4B en un portátil
demostró 3.5 con seis muestras y 5 con seis intentos y el error de Lean. Once demostraciones
de una línea sin modelo demostraron 62.

El verificador lo sostuvo todo. Una comprobación cuesta alrededor de un segundo y, como nada
pasa sin ella, todas las demás partes podían equivocarse tanto como quisieran: aquí, un modelo
rechazado el 97% de las veces.

No muestra:

- **nada sobre modelos grandes, ni sobre modelos entrenados para demostrar.** Este es un modelo general pequeño (4B de pesos a 4 bits), Lean básico sin Mathlib y enunciados que encuentra un principiante. Nada de lo que hay aquí mide un sistema de frontera.
- **una segunda semilla en las condiciones de la primera.** La semilla 1 compartió la máquina con otros trabajos. Sus muestras son las que habrían sido, porque las semillas aleatorias de cada ejecución las fija su nombre, y cada comprobación que agotó el tiempo se repitió; pero nada cronometrado en la semilla 1 se puede comparar con la semilla 0, sus ejecuciones fueron en otro orden, y 24 sextos intentos de su brazo con el error de Lean se hicieron sin el mensaje de Lean.
- **razonamiento en vez de recuerdo.** Las dos listas de enunciados son públicas, con soluciones, y un modelo puede haberlas memorizado. Con tan pocas demostraciones, aquí preocupa poco; no sería así con un modelo que pasara.
- **mucha precisión.** Dos semillas; las bandas son anchas; el prompt era nuestro, y otro prompt podría mover el recuento del modelo. El del suelo no se movería.

## Ejecútalo

```bash
cd modules/36-proofs-a-machine-can-check/python
```

```bash
uv sync
```

Lean llega a través de `elan`, su gestor de versiones. El toolchain está fijado en
[`lean/lean-toolchain`](lean/lean-toolchain); `elan` lo descarga la primera vez que se
ejecuta `lean` en esa carpeta.

```bash
brew install elan-init
```

```bash
elan toolchain install leanprover/lean4:v4.36.0
```

| Necesitas | Tamaño | Dónde |
|---|---|---|
| Lean 4.36.0 (solo el básico: sin Mathlib, sin proyecto Lake) | 638 MB de descarga, 3.0 GB en disco | `~/.elan/toolchains/` |
| `mlx-community/Qwen3-4B-Instruct-2507-4bit`, revisión `50d42775` | 2.1 GB | caché de Hugging Face; solo secciones 3 y 4 |
| El entorno de Python | 0.4 GB | `python/.venv` |
| Los enunciados | | en el repositorio: [`data/`](data/), con fuentes y licencias en [`data/SOURCES.md`](data/SOURCES.md) |
| Los registros de ejecución | 3.7 MB | en el repositorio: `results/runs/` |

Las secciones 1 y 2 no necesitan modelo. Sin Lean, las pruebas que compilan archivos de Lean
se saltan y dicen por qué; nunca se reporta nada como demostrado en una máquina que no puede
comprobarlo.

El modelo es Qwen3-4B-Instruct-2507 (Apache-2.0) con pesos de 4 bits, ejecutado en MLX con
`mlx-lm`: el mismo que el del módulo 35. Es un modelo general pequeño, no uno entrenado para
demostrar. No se usó ninguna clave de API en ningún sitio: cada llamada al modelo y cada
comprobación de Lean corre en el Mac.

**La protección del portátil.** MLX no tiene límite de memoria, así que los scripts solo
miden. Todas las ejecuciones con modelo pasan por `src/run_all.py`, bajo un solo reloj con
una parada forzosa a los 118 minutos y un archivo de bloqueo, para que dos trabajos con modelo
nunca compartan la GPU de este Mac. Las ejecuciones usaron 118.44 minutos de los 120
permitidos. La semilla 0 tuvo la máquina para ella sola; la semilla 1 la compartió con otros
trabajos. Las [notas de
laboratorio](#notas-de-laboratorio) dan los tiempos y dicen qué hizo la carga.

Secciones 1 y 2, sin modelo:

```bash
uv run python src/kernel.py
```

```bash
uv run python src/search.py
```

```bash
uv run python src/lean_ladder.py
```

Reconstruye cada número de las secciones 3 y 4, el balance de las expectativas y las figuras a
partir de los registros del repositorio, sin modelo y sin Lean:

```bash
uv run python src/analyse.py
```

```bash
uv run python src/figures.py
```

El suelo otra vez (un minuto, solo Lean):

```bash
uv run python src/prove.py floor
```

Las comprobaciones que las ejecuciones detuvieron a los 20 segundos, entregadas de nuevo a
Lean (solo Lean):

```bash
uv run python src/recheck.py
```

Las ejecuciones con modelo otra vez, todas bajo un solo reloj. Cada una continúa desde su
registro, así que borra `results/runs/clock.json` y los registros de las ejecuciones que
quieras empezar de nuevo:

```bash
caffeinate -i uv run python src/run_all.py
```

```bash
uv run python src/progress.py
```

## Ejercicios

Los esqueletos con `# TODO(you):` o `sorry` están en [`exercises/`](exercises/); las
soluciones de referencia, en [`solutions/`](solutions/). Cada uno te pide predecir antes de
ejecutar, y ninguno necesita el modelo.

Comprueba tu trabajo desde `python/` con
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; cada archivo da su
propio comando. Sin `CHECK=exercises`, las pruebas comprueban nuestras soluciones.

- **(a) `exercise_a_kernel.py`**: escribe las tres reglas de *o* en el verificador de Python. Después, una demostración de "A o B, y no A, dan B" que el núcleo rechaza: predice qué paso está mal, y arréglalo.
- **(b) `exercise_b_proofs.lean`**: cinco `sorry` por rellenar. Predice antes cuáles de los cinco cierra `grind` por sí solo.

El ejercicio (c), sobre el frente de lemas listos y el tablero de asignaciones, está en la
[parte 2](PART-2.md#exercises).

## Pruebas

```bash
uv run pytest
```

203 pruebas, sin modelo. Comprueban: las reglas del núcleo y que rechaza las demostraciones
malas; que cada archivo de Lean compila y dice lo que cita la lección; los ataques al
verificador enumerados en las notas de laboratorio; los enunciados (los recuentos frente a las
fuentes, el grafo, que las 72 demostraciones de referencia pasan y que ningún prompt contiene
una); las tres soluciones; y los resultados: que cada registro está completo y se puede
reproducir (las elecciones del tablero, la biblioteca que vio cada prompt, el prompt de cada
reintento), que los recuentos y las curvas del modelo se recalculan, que Lean vuelve a aceptar
cada demostración que los registros dan por demostrada, que cada comprobación que las ejecuciones
detuvieron a los 20 segundos se entregó de nuevo a Lean, que las ejecuciones se mantuvieron
dentro del presupuesto de tiempo y memoria, que el archivo de expectativas está como lo dejó el
primer commit, y que los números de las dos partes coinciden con el JSON; y el explorable y el
cuestionario: que los números de la página son los de los resultados, y que su simulador da las
curvas del modelo de Python. Sin Lean, las pruebas que lo necesitan se saltan y lo dicen.

## Para ir más lejos

- La sección 3 nombra los dos errores más frecuentes del modelo. Añade al prompt una línea para cada uno, escribe expectativas nuevas y vuelve a contar.
- Pon en su lugar un modelo entrenado con demostraciones de Lean y conserva el verificador, los enunciados y los brazos.
- Muéstrale al brazo con el error de Lean el estado del objetivo en el punto del error, no solo el mensaje de error.
- Limita Lean por tiempo de procesador, no por tiempo transcurrido, para que una máquina ocupada no pueda convertir una respuesta en un tiempo agotado.
- Añade Mathlib. `ring`, `linarith` y `aesop` vuelven a subir el suelo; encuentra los enunciados que sobreviven.

## Punto de control: ahora deberías poder…

- decir qué es una demostración formal y qué hace un núcleo, y escribir la regla de un conectivo;
- explicar "las proposiciones como tipos" con tres ejemplos;
- nombrar las tres cosas en las que sigues confiando cuando Lean dice que sí, y mostrar un teorema comprobado que no vale nada;
- leer un estado del objetivo, y decir qué no puede hacer cada una de doce tácticas;
- enumerar lo que debe cumplirse para que cuente la demostración de un modelo, y cómo se puede atacar cada capa del verificador;
- decir por qué hay que competir con un suelo barato, y leer el recuento de un brazo con su banda.

## Siguiente

[Parte 2](PART-2.md). Una sola copia del modelo demostró poco. La parte 2 pone de una a ocho a
trabajar en 29 lemas que se apoyan unos en otros, y pregunta qué se gana con más agentes.

## Enlaces

- Avigad, de Moura, Kong, Ullrich y colaboradores, [Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/) ([código fuente](https://github.com/leanprover/theorem_proving_in_lean4), Apache-2.0): el libro del que sale el conjunto P, y el lugar para aprender Lean
- [The Natural Number Game](https://adam.math.hhu.de/#/g/leanprover-community/nng4) ([código fuente](https://github.com/leanprover-community/NNG4), Apache-2.0): el conjunto N; juégalo antes de leer sus demostraciones
- [Lean](https://lean-lang.org/) · [elan](https://github.com/leanprover/elan), su gestor de versiones
- de Moura y Ullrich, [The Lean 4 Theorem Prover and Programming Language](https://doi.org/10.1007/978-3-030-79876-5_37), CADE 28 (2021)
- de Bruijn, [The mathematical language AUTOMATH, its usage, and some of its extensions](https://doi.org/10.1007/BFb0060623), Symposium on Automatic Demonstration (Versalles, diciembre de 1968), Lecture Notes in Mathematics 125 (1970)
- Howard, "The formulae-as-types notion of construction", en *To H. B. Curry: Essays on Combinatory Logic, Lambda Calculus and Formalism* (1980); escrito en 1969
- Gonthier, [Formal Proof: The Four-Color Theorem](https://www.ams.org/notices/200811/tx081101382p.pdf), Notices of the AMS 55(11) (2008)
- Hales et al., [A formal proof of the Kepler conjecture](https://doi.org/10.1017/fmp.2017.1), Forum of Mathematics, Pi 5 (2017)
- [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Notas de laboratorio

### La protección del portátil y los tiempos

**La protección del portátil.** MLX no tiene límite de memoria, así que los scripts solo
miden. Todas las ejecuciones con modelo pasan por `src/run_all.py`: un solo reloj, guardado en
[`results/runs/clock.json`](results/runs/clock.json), con una parada forzosa a los 118
minutos; y un archivo de bloqueo, para que dos trabajos con modelo nunca compartan la GPU de
este Mac. Cada ejecución va añadiendo líneas a su registro y continúa desde él. Las ejecuciones
usaron 118.44 minutos de los 120 permitidos, en dos lanzamientos. El segundo, del minuto 60
hasta el final, tuvo un pico de 1.74 GB de memoria del proceso y 4.86 GB de memoria de Metal. El
primero lo detuvo una señal (mira "Qué cambió respecto al plan") y por eso no escribió ninguna
lectura: su pico no se midió. Ejecutó los mismos lotes de seis que el segundo; la prueba de
tiempos previa a las ejecuciones, con lotes de ocho, había tenido picos de 2.01 y 4.81 GB. La
ejecución piloto, de diez enunciados, dio su primera lectura 36 segundos después de la primera
llamada al modelo ([`results/pilot.json`](results/pilot.json)).

| Paso | Minutos, semilla 0 | Minutos, semilla 1 | Semilla 1 entre semilla 0 |
|---|---|---|---|
| seis muestras, 72 enunciados | 9.09 | 17.18 | 1.89 |
| seis intentos con el error de Lean | 10.95 | 22.08 | 2.02 |
| swarm-1 | 7.11 | 6.31 | 0.89 |
| swarm-4 | 4.22 | 5.4 | 1.28 |
| el juez sobre el registro de swarm-4 | 1 | 1.15 | 1.15 |
| judge-4 y la auditoría de Lean | 4.4 | 6.11 | 1.39 |
| swarm-2 | 4.64 | 6.6 | 1.42 |
| swarm-8 | 4.1 | 4 | 0.98 |
| noclaim-4 | 4.1 (cortado) | no se ejecutó |  |

Los enjambres y el juez son las ejecuciones de la parte 2. Los pasos de la semilla 1 aparecen en el orden de la semilla 0; se ejecutaron en otro, y su
brazo de muestras contiene una parada y un reinicio del script (mira "Qué cambió respecto al
plan").

La semilla 0 tuvo la máquina para ella sola. La semilla 1, no: desde el minuto 46, más o menos,
otros trabajos ocuparon todos los procesadores, con una carga media de 14 a 48 en 10 núcleos
([`results/runs/machine_load.log`](results/runs/machine_load.log), leída desde el minuto 56).
En la semilla 0 una respuesta tardaba 1.2 s en un lote de seis, y una comprobación de Lean,
0.8 s de mediana y 5.2 s como mucho. En la semilla 1 una respuesta tardaba 2.1 s, y una
comprobación, 1.7 s de mediana, con 100 comprobaciones de más de 10 s. "Qué cambió respecto al
plan", más abajo, dice qué les hizo eso a las ejecuciones. Medido en un Apple M5 con 16 GB, MLX
0.32.4, mlx-lm 0.32.2, Lean 4.36.0.

### Los ataques al verificador

[`tests/test_checker.py`](python/tests/test_checker.py) ataca cada capa. A través del filtro: 58
bloques que debe rechazar y 14 demostraciones normales que debe dejar pasar, y toda palabra que
abre una orden en la propia tabla de Lean 4.36 tiene que estar en la lista del filtro. Rodeando
el filtro, con texto entregado directamente al ejecutor: `sorry`, también con el aviso apagado;
`native_decide`, que deja un axioma propio; un axioma añadido después de la demostración; un
segundo teorema con el mismo nombre en un espacio de nombres que quedó abierto; un axioma
llamado `Evil.propext`; un informe de axiomas falsificado que se imprime antes de `#exit`; una
demostración que nunca termina; un array de 2.4 GB. Rodeando las dos capas: escribir un archivo
en la carpeta de inicio, leer uno, listar o borrar uno, leer la carpeta de otra comprobación,
iniciar un proceso o el propio Lean, abrir un socket, enviar un datagrama, consultar un nombre.
Cada una de esas acciones se ejecuta también una vez sin perfil de sandbox, y ahí funciona: las
pruebas detectan algo de verdad.

La revisión que encontró el límite conocido de la sección 3 también encontró palabras que el
filtro había dejado pasar: `∎`, que cierra un objetivo igual que `sorry` (el aviso y la lista de
axiomas lo detectaban de todos modos), y unas pocas órdenes raras como `recall`. Ahora el filtro
rechaza toda palabra que abre una orden, y da a cada bloque de los registros la misma respuesta
que dio durante las ejecuciones, así que no cambia ningún veredicto registrado.

### Balance de las expectativas

Escritas y guardadas en el repositorio antes de las ejecuciones
([`results/expectations.json`](results/expectations.json)); evaluadas por
`src/analyse.py` en [`results/scored.json`](results/scored.json) con las semillas 0 y 1: 7
cumplidas, 5 fallidas. Las seis de esta parte están abajo: 4 cumplidas, 2 fallidas. Las otras
seis están en las [notas de laboratorio de la parte 2](PART-2.md#the-expectations-scored).

| | Lo esperado, escrito antes de las ejecuciones | Medido | |
|---|---|---|---|
| E1 | Un solo intento: enunciados demostrados por la primera muestra, media de las dos semillas, entre 3 y 12 de 72. | 2.5 de 72 (por semilla 2, 3; banda de 0 a 5.51) | **fallida** |
| E2 | Seis muestras: enunciados demostrados por al menos una de seis, media de las semillas, entre 8 y 22 de 72, y al menos 1.5 veces el recuento de un solo intento. | 3.5 de 72 (por semilla 3, 4; banda de 0.5 a 7.5); 1.4 veces el recuento de un solo intento | **fallida** |
| E3 | El error de Lean frente a las muestras con el mismo presupuesto: el brazo con el error menos las muestras, media de las semillas, es como mucho de +4 enunciados. El mensaje de error de Lean no le da a un modelo pequeño ninguna ganancia que podamos distinguir del ruido. | con el error menos muestras: +1.5 enunciados (banda de -1 a +5) | **cumplida** |
| E4 | Gana el suelo: en cada semilla las seis muestras demuestran al menos 35 enunciados menos que los 62 del suelo. | los 62 del suelo menos las seis muestras, por semilla: [59, 58] | **cumplida** |
| E5 | Más allá del suelo: con las dos semillas y los dos brazos del modelo, el modelo demuestra como mucho 3 de los 10 enunciados que se le escapan al suelo. | 0 de los 10: [] | **cumplida** |
| E6 | El filtro rechaza como mucho el 5% de las respuestas del brazo de muestras, y como mucho el 2% agota el tiempo. | rechazadas por el filtro 0.4%, tiempos agotados 0.7% de 864 respuestas | **cumplida** |

### Qué cambió respecto al plan

Antes de escribir las expectativas: los tiempos de la ejecución
piloto dejaban el primer plan (ocho muestras, ocho intentos, tres semillas) por encima del
tiempo permitido, así que los dos brazos bajaron a seis y las semillas a dos; el límite de la
respuesta pasó de 400 tokens a 192, porque una respuesta que llega al límite es un bucle y marca
el tiempo de todo su lote; y un lote pasó de 8 prompts a 6 por la memoria. El archivo de
expectativas anota cada cambio.

Después, tres cosas, con una sola causa: mientras corría la semilla 1, otros trabajos ocuparon
la máquina (mira "La protección del portátil y los tiempos", arriba). Dos están aquí. La tercera, una
ejecución extra que se cortó antes de terminar, está en las
[notas de laboratorio de la parte 2](PART-2.md#noclaim-4).

- **El orden de la semilla 1.** Su brazo de muestras tardaba el doble que el de la semilla 0 (17.2 minutos al final, frente a 9.1), y a ese ritmo el orden planeado no podía terminar dentro del límite. En el minuto 60, durante ese brazo y antes de que existiera ningún otro resultado de la semilla 1, detuvimos el script y lo volvimos a lanzar con el mismo reloj y con el resto de la semilla 1 en un orden nuevo: swarm-4, las dos ejecuciones del juez, swarm-8, swarm-1, swarm-2 y, al final, el brazo con el error de Lean. Ese brazo es el que más cuesta y el que menos probabilidades tenía de cambiar un veredicto: E3 falla solo si, en la semilla 1, el brazo con el error demuestra al menos siete enunciados más que las seis muestras, y en la semilla 0 demostró dos más. El orden no cambia las muestras de ninguna ejecución: las semillas aleatorias de cada una las fija su nombre. Al final la carga costó menos de lo que amenazaba: todas las ejecuciones planeadas de las dos semillas terminaron enteras, y la última, el brazo con el error de Lean, en el minuto 114 de los 118.
- **Tiempos agotados.** El verificador detiene Lean tras 20 segundos de tiempo transcurrido. Ninguna comprobación de la semilla 0 tardó más de 5.2 s. En la semilla 1, con todos los procesadores ocupados, 44 comprobaciones se detuvieron a los 20 s. Dejamos el límite y los registros como estaban y, cuando acabaron las ejecuciones, entregamos de nuevo cada uno de esos bloques a Lean con 180 segundos ([`python/src/recheck.py`](python/src/recheck.py), [`results/timeouts.json`](results/timeouts.json)): todos son un simple error, que Lean reporta en un segundo o dos, y ninguno era una demostración. Seis cayeron en el brazo de muestras de la semilla 1, donde nada lee la respuesta de Lean salvo el recuento. Los otros 38 cayeron en el brazo con el error de Lean de la semilla 1, en sus dos últimos intentos (24 de 67 quintos intentos y 14 de 67 sextos), cuando la máquina se quedó sin memoria. Un quinto intento detenido le costó su mensaje al sexto: al modelo se le mostró "over 20 s" (más de 20 s) en lugar de lo que habría dicho Lean, y ninguno de esos 24 sextos intentos pasó. Así que, para 34 enunciados, el brazo con el error de Lean de la semilla 1 tuvo menos de seis intentos informados. Ningún intento detenido era en sí una demostración. Si alguno de esos sextos intentos habría pasado con el mensaje de Lean delante, no podemos saberlo; en las dos semillas, todas las demostraciones de ese brazo llegaron a más tardar en el tercer intento.
