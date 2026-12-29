<!-- i18n: source=SETUP.md sha256=bc72e0b193a5 -->
# Preparación

Este curso está pensado para un **Mac con Apple silicon**. Todo lo que sigue se
ejecuta en local. Recorre esta página una vez antes del módulo 01; cada
comprobación debería mostrar una versión o una confirmación. Si falta un
comando, instala la herramienta desde el enlace de su sección y vuelve a lanzar
la comprobación. Aquí todas las rutas parten de la carpeta del curso, la que
contiene esta página: vuelve a ella antes de cada `cd`.

Las herramientas de referencia con las que se construyó este curso:

- **uv** 0.11.28
- **Zig** 0.16.0
- **CLI `hf`** 1.24.0 (con sesión iniciada)

---

## Abre el lector del curso

El lector, sin dependencias, es la forma más fácil de moverse por el material.
Incluye búsqueda de texto completo, progreso local, cuestionarios y todos los
explorables interactivos. Constrúyelo con la biblioteca estándar de Python y
sírvelo en local:

```bash
python3 scripts/build_reader.py
python3 -m http.server 8000 --directory reader
```

Con [Node](https://nodejs.org) en la máquina, el comando crea también los
archivos de preguntas de la página **Para repasar hoy**, la lista que trae de
vuelta las preguntas de cuestionario que fallas; sin él, solo vuelven ahí los
cuestionarios 34 a 36.

Luego abre <http://localhost:8000>. Después de la primera visita, la aplicación
web instalada puede volver a abrir el lector sin conexión. Para preparar también
las cachés de modelos y conjuntos de datos, sigue [la guía de paquetes sin conexión](OFFLINE.md).

---

## Comprueba tus herramientas

**[uv](https://docs.astral.sh/uv/)** — entorno de Python y lanzador de scripts.

```bash
uv --version
```

**[Zig](https://ziglang.org/download/)** — la vía de sistemas, escrita desde cero.

```bash
zig version
```

**[CLI `hf`](https://huggingface.co/docs/huggingface_hub/guides/cli)** — cliente del Hub de Hugging Face.

```bash
hf version
```

Confirma que has iniciado sesión en el Hub (hace falta para `datasets`, las
descargas de modelos y la vía en la nube):

```bash
hf auth whoami
```

Si `hf auth whoami` indica que no has iniciado sesión, ejecuta `hf auth login` y
pega un token de <https://huggingface.co/settings/tokens>.

---

## Cómo se usa uv en cada módulo

Cada módulo es su **propio proyecto de uv**: sus dependencias están fijadas en
el `python/pyproject.toml` de ese módulo, aisladas de todos los demás módulos.
Nunca gestionas un entorno global ni activas un virtualenv a mano.

Entra en la carpeta `python/` del módulo y ejecuta un script; uv resuelve e
instala las dependencias del módulo la primera vez y luego lo ejecuta. El módulo
02 tiene uno rápido, que comprueba sus gradientes:

```bash
cd modules/02-neural-networks/python
uv run python gradcheck.py   # GRADCHECK: PASS
```

Crea o actualiza el entorno de un módulo de forma explícita (opcional: `uv run`
lo hace por ti):

```bash
uv sync
```

Ejecuta los comandos **desde la carpeta `python/` del módulo**: ahí busca uv el
archivo de proyecto, no en la carpeta del módulo, un nivel más arriba.

---

## Instalaciones opcionales para módulos posteriores

**No** las necesitas para el módulo 01. Instálalas cuando un módulo las pida.

**PyTorch** (del módulo 04 en adelante) y **mlx-lm** (la vía de entrenamiento e
inferencia para Apple silicon del módulo 06, en su carpeta `mlx/`, y de algunos
módulos posteriores): no hay nada que hacer. Los módulos que los usan los
declaran en su archivo de proyecto, y `uv run` los instala.

**graphviz `dot`**: opcional para el módulo 01; solo sirve para colocar los nodos
en la imagen del grafo de cómputo del autograd. Sin él, el módulo dibuja el mismo
grafo con matplotlib; instálalo si quieres un dibujo más ordenado:

```bash
brew install graphviz
```

**Lean 4**: el verificador de demostraciones del módulo 36; solo lo necesita el
módulo 36. [`elan`](https://github.com/leanprover/elan) es el gestor de
versiones de Lean (4.5.0 aquí); instala la cadena de herramientas que el módulo
fija en `modules/36-proofs-a-machine-can-check/lean/lean-toolchain`. Solo el
núcleo de Lean: sin Mathlib.

```bash
brew install elan-init
elan toolchain install leanprover/lean4:v4.36.0
cd modules/36-proofs-a-machine-can-check/lean && lean --version   # Lean (version 4.36.0, ...)
```
