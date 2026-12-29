"""Check one candidate proof with the real Lean binary, and trust nothing in it.

A Lean file can run any code while it compiles (`#eval`, macros, a compiled
`native_decide`), so a proof written by a model is untrusted code. The
candidate is a tactic block and nothing else; this module writes every other
line of the file. Layers, cheapest first:

1. ``screen``: comments are cut out, then the block may hold only characters
   from a short list and no word or token from ``BANNED_WORDS`` /
   ``BANNED_TOKENS``: no command keyword, no way to run code, no `sorry`.
   A screened candidate costs no process.
2. The file: ``<what the statement needs> theorem NAME ... := by <block>``,
   then ``#print axioms _root_.NAME`` on a line this module knows.
3. The process: the toolchain's own ``lean`` binary (not the elan shim, which
   may download), no environment, a fresh folder, under macOS ``sandbox-exec``
   with a profile that denies the network, new processes, every file write,
   and every file read outside the toolchain and that folder. Elsewhere the
   module refuses to run, unless a script is given ``--unsafe-no-os-sandbox``.
4. The parent: a wall-clock deadline, a resident-memory cap and an output
   cap, each enforced by killing the process.
5. The verdict. ``proved`` needs all of: exit code 0; no error message; no
   `sorry` warning; and an axioms report, at the line of our own
   ``#print axioms``, about our own name, listing nothing outside the allowed
   axioms. A message printed by a command on an earlier line cannot stand in
   for it: Lean reports each message with the line it came from.

The layers are not equal. The tests attack the walls of layer 3 with no
screen in front, and they hold. The verdict does not hold alone: a candidate
that can define a macro or run code can forge the report, because it acts
inside the one Lean process that writes the messages. A macro can rewrite
our own ``#print axioms`` line; a second thread can write a made-up message
and stop Lean before the real one. Only the screen stops those (no `macro`,
no backtick, no `#` command, no string), and ``tests/test_checker.py`` shows
both halves. A verdict that stood without the screen would have a second
process read the compiled file.

This is defence in depth for text a local model wrote. It is not a proof
against a determined attacker: run Lean files from elsewhere in a virtual
machine.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unicodedata
from pathlib import Path

import common

TIMEOUT_S = 20.0              # wall clock for one check
MEMORY_LIMIT = 1536 << 20     # bytes of resident memory; the parent kills above this
OUTPUT_LIMIT = 4 << 20        # bytes of messages; the parent kills above this
POLL_S = 0.02
RSS_POLL_S = 0.25
MAX_CANDIDATE_CHARS = 4000

STANDARD_AXIOMS = ("propext", "Classical.choice", "Quot.sound")

UNSAFE_FLAG = "--unsafe-no-os-sandbox"
UNSAFE_ENV = "MLCOURSE36_UNSAFE_NO_OS_SANDBOX"
OS_SANDBOX = platform.system() == "Darwin" and os.path.exists("/usr/bin/sandbox-exec")
UNSAFE = UNSAFE_FLAG in sys.argv or os.environ.get(UNSAFE_ENV) == "1"
if UNSAFE_FLAG in sys.argv:
    sys.argv.remove(UNSAFE_FLAG)
    os.environ[UNSAFE_ENV] = "1"


# ---- the Lean binary ------------------------------------------------------------------------

def toolchain() -> str:
    return (common.LEAN / "lean-toolchain").read_text().strip()


_BINARY: list = []


def lean_binary() -> Path | None:
    """The pinned toolchain's own ``lean``, or None if it is not installed.

    The path comes from ``elan which lean``, asked from the ``lean/`` folder
    so that its ``lean-toolchain`` file picks the version. elan is asked only
    if the toolchain's folder is already there: we never trigger a download.
    """
    if _BINARY:
        return _BINARY[0]
    found = None
    home = Path(os.environ.get("ELAN_HOME", Path.home() / ".elan"))
    folder = home / "toolchains" / toolchain().replace("/", "--").replace(":", "---")
    elan = shutil.which("elan")
    if elan and folder.is_dir():
        try:
            out = subprocess.run([elan, "which", "lean"], cwd=common.LEAN, capture_output=True,
                                 text=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            out = ""
        path = Path(os.path.realpath(out)) if out else None
        if path and path.is_file() and folder.resolve() in path.parents:
            found = path
    _BINARY.append(found)
    return found


def lean_version() -> str:
    binary = lean_binary()
    if binary is None:
        return "not installed"
    return subprocess.run([str(binary), "--version"], capture_output=True, text=True, timeout=30).stdout.strip()


AVAILABLE = lean_binary() is not None
WHY_NOT = (f"Lean is not installed: run `elan toolchain install {toolchain()}` (see the module README, Setup)")


# ---- layer 1: the screen --------------------------------------------------------------------

BANNED_WORDS = frozenset("""
theorem lemma def example axiom instance structure inductive coinductive class abbrev opaque
namespace section end open import module prelude macro macro_rules syntax notation infix infixl
infixr prefix postfix elab elab_rules declare_syntax_cat attribute set_option universe variable
variables initialize builtin_initialize unsafe partial mutual local scoped export private
protected public noncomputable nonrec meta deriving include omit where termination_by
decreasing_by unif_hint binder_predicate add_decl_doc register_simp_attr register_option
register_builtin_option seal unseal
run_cmd run_elab run_meta run_tac by_elab native_decide native include_str implemented_by extern
csimp export_decl
sorry admit stop sorryAx lcProof lcAny lcUnreachable
IO System Lean ofReduceBool ofReduceNat reduceBool reduceNat trustCompiler
dbgTrace dbg_trace dbgTraceIfShared dbgSleep dbgStackTrace panic panicCore panicWithPos unreachable
trace trace_state sleep show_term says hint exit
bv_decide bv_check bv_omega bv_normalize mvcgen
""".split())

# Every other word that starts a command in Lean 4.36: the keys of the parser's command table,
# listed by Lean itself. None is a tactic. The screen first let them by, and Lean ran
# `init_quot`, `unlock_limits`, `recall`, `grind_pattern` and others after a finished proof.
BANNED_WORDS |= frozenset("""
assert_not_exists assert_not_imported builtin_cbv_simproc builtin_cbv_simproc_decl builtin_dsimproc
builtin_dsimproc_decl builtin_grind_propagator builtin_simproc builtin_simproc_decl cbv_simproc
cbv_simproc_decl declare_bitwise_int_theorems declare_bitwise_uint_theorems
declare_command_config_elab declare_command_config_elab_legacy declare_config_elab
declare_config_elab_legacy declare_core_config_elab declare_decidable_int_quantifiers
declare_decidable_uint_quantifiers declare_eval_bin declare_eval_bin_bitwise
declare_eval_bin_bool_pred declare_int_theorems declare_simp_like_tactic declare_sint_simprocs
declare_term_config_elab declare_uint_simprocs declare_uint_theorems def_eval_config_item
deprecated_module deprecated_syntax docs_to_verso dsimproc dsimproc_decl elab_stx_quot
grind_annotated grind_pattern grind_propagator init_grind_norm init_quot norm_cast_add_elim recall
recommended_spelling register_error_explanation register_grind_attr register_label_attr
register_linter_set register_sym_dsimp register_sym_simp register_sym_simp_attr
register_tactic_tag reprove set_library_suggestions show_panel_widgets simproc simproc_decl
tactic_extension test_extern unlock_limits with_weak_namespace
""".split())

# "∎" closes a goal as `sorry` does.
BANNED_TOKENS = ("@[", "#", "%", '"', "`", "\\", "«", "»", "/-", "-/", "--", "∎")

ASCII_OK = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                     " \n_'.,:;()[]{}<>=+-*/^|!?@&$~")
EXTRA_OK = frozenset("⟨⟩‹›·▸ℕℤℚℝ")


def char_ok(c: str) -> bool:
    """ASCII from a short list, mathematical symbols, Greek letters, subscripts."""
    if c in ASCII_OK or c in EXTRA_OK:
        return True
    if ord(c) < 128:
        return False
    return (unicodedata.category(c) == "Sm" or 0x0370 <= ord(c) <= 0x03FF
            or 0x2080 <= ord(c) <= 0x209C)


_BLOCK_COMMENT = re.compile(r"/-.*?-/", re.S)
_LINE_COMMENT = re.compile(r"--[^\n]*")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SEARCH_TACTIC = re.compile(r"[A-Za-z0-9_'!]\?")       # exact?, apply?, rw?, simp?, ...


def clean(candidate: str) -> str:
    """The candidate as it will be compiled: comments cut, tabs widened, margin removed."""
    text = candidate.replace("\r\n", "\n").replace("\t", "  ")
    text = _BLOCK_COMMENT.sub(" ", text)
    text = _LINE_COMMENT.sub("", text)
    lines = [line.rstrip() for line in text.split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return textwrap.dedent("\n".join(lines))


def screen(candidate: str) -> str | None:
    """Why the candidate is refused, or None. Works on ``clean(candidate)``."""
    text = clean(candidate)
    if not text.strip():
        return "empty"
    if len(text) > MAX_CANDIDATE_CHARS:
        return f"over {MAX_CANDIDATE_CHARS} characters"
    for token in BANNED_TOKENS:
        if token in text:
            return f"token {token}"
    for c in text:
        if not char_ok(c):
            return f"character {c!r} (U+{ord(c):04X})"
    if "unsafe" in text.lower():
        return "word unsafe"
    for word in _WORD.findall(text):
        if word in BANNED_WORDS:
            return f"word {word}"
    if _SEARCH_TACTIC.search(text):
        return "a search tactic (a name followed by ?)"
    return None


# ---- layer 2: the file ----------------------------------------------------------------------

def assemble(before: str, header: str, block: str, after: str, full_name: str) -> tuple[str, int, int]:
    """The Lean source, the line where the block starts, and the line of ``#print axioms``.

    ``header`` is a theorem statement ending in ``:= by``; ``block`` goes
    under it, two spaces in. ``full_name`` is the theorem's name from the root
    namespace; ``_root_`` stops a later declaration from standing in for it,
    and ``pp.fullNames`` makes Lean print each axiom's whole name, whatever
    namespaces are open by then.
    """
    top = (before.rstrip("\n") + "\n" if before.strip() else "") + header.rstrip() + "\n"
    body = textwrap.indent(block.strip("\n"), "  ") + "\n"
    middle = (after.strip("\n") + "\n") if after.strip() else ""
    source = top + body + middle + f"set_option pp.fullNames true in\n#print axioms _root_.{full_name}\n"
    first = top.count("\n") + 1
    return source, first, source.count("\n")


# ---- layers 3 and 4: the process and its limits ---------------------------------------------

def profile(folder: str) -> str:
    """The sandbox-exec profile for one check.

    Found by trial on macOS 26 with Lean 4.36: ``lean`` starts and checks a
    file with read access to its toolchain, the folder that holds the file,
    and the root directory itself. It needs to write nothing: its messages go
    to a file the parent opened. File names and sizes stay visible
    everywhere; file contents do not.
    """
    binary = lean_binary()
    root = binary.parents[1]
    return ("(version 1)\n(allow default)\n(deny network*)\n(deny process-fork)\n"
            f'(deny process-exec)\n(allow process-exec (literal "{binary}"))\n'
            '(deny file-write*)\n(allow file-write* (literal "/dev/null"))\n'
            "(deny file-read*)\n(allow file-read-metadata)\n"
            f'(allow file-read* (subpath "{root}") (subpath "{folder}") (literal "/") '
            '(literal "/dev/null") (literal "/dev/urandom"))\n')


def _limits() -> None:
    """In the child, before Lean starts: backstops in case the parent dies."""
    import resource

    cpu = int(TIMEOUT_S * 8)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    resource.setrlimit(resource.RLIMIT_FSIZE, (OUTPUT_LIMIT * 2, OUTPUT_LIMIT * 2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _rss(pid: int) -> int:
    try:
        out = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(pid)], capture_output=True,
                             text=True, timeout=2).stdout.strip()
        return int(out) * 1024 if out else 0
    except (subprocess.SubprocessError, ValueError, OSError):
        return 0


def compile_source(source: str, timeout: float = TIMEOUT_S, os_sandbox: bool = True) -> dict:
    """Run Lean on ``source``. No screen: tests call this to attack the walls.

    Returns {"exit": int | None, "messages": [Lean's JSON messages],
    "killed": None | "timeout" | "memory" | "output", "seconds": float,
    "peak_rss_mb": int}. ``os_sandbox=False`` is for the tests' control runs
    only: it shows what the same file does without the profile.
    """
    binary = lean_binary()
    if binary is None:
        raise RuntimeError(WHY_NOT)
    if os_sandbox and not OS_SANDBOX and not UNSAFE:
        raise RuntimeError(
            "No OS sandbox: Lean files written by a model are checked only under macOS's "
            f"sandbox-exec. To check them anyway, without the file, network and process walls, add {UNSAFE_FLAG}.")
    folder = os.path.realpath(tempfile.mkdtemp(prefix="mlcourse36-"))
    t0 = time.perf_counter()
    killed, peak = None, 0
    try:
        Path(folder, "Check.lean").write_text(source)
        command = [str(binary), "--json", "Check.lean"]
        if os_sandbox and OS_SANDBOX:
            command = ["/usr/bin/sandbox-exec", "-p", profile(folder)] + command
        elif os_sandbox:
            print(f"warning: {UNSAFE_FLAG}: Lean runs with no OS sandbox", file=sys.stderr)
        out_path = Path(folder, "messages.jsonl")
        with open(out_path, "wb") as out:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out,
                                    stderr=subprocess.STDOUT, cwd=folder, env={},
                                    preexec_fn=_limits, start_new_session=True)
        deadline, next_rss = time.monotonic() + timeout, 0.0
        while proc.poll() is None:
            now = time.monotonic()
            if now > deadline:
                killed = "timeout"
            elif now >= next_rss:
                next_rss = now + RSS_POLL_S
                rss = _rss(proc.pid)
                peak = max(peak, rss)
                if rss > MEMORY_LIMIT:
                    killed = "memory"
                elif out_path.stat().st_size > OUTPUT_LIMIT:
                    killed = "output"
            if killed:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=5)
                break
            time.sleep(POLL_S)
        raw = out_path.read_bytes()[:OUTPUT_LIMIT].decode("utf-8", "replace")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    messages = []
    for line in raw.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            message = None
        if not isinstance(message, dict) or "severity" not in message:
            message = {"severity": "error", "data": f"not a Lean message: {line[:300]}", "pos": {"line": 0}}
        messages.append(message)
    return {"exit": None if killed else proc.returncode, "messages": messages, "killed": killed,
            "seconds": round(time.perf_counter() - t0, 3), "peak_rss_mb": peak >> 20}


# ---- layer 5: the verdict -------------------------------------------------------------------

_AXIOMS = re.compile(r"^'(?P<name>[^']+)' (?:does not depend on any axioms|depends on axioms: \[(?P<list>.*)\])$", re.S)


def verdict(run: dict, full_name: str, axioms_line: int, first_line: int,
            allowed=STANDARD_AXIOMS) -> dict:
    """Turn one Lean run into {"status", "message", "axioms", "error_line"}."""
    out = {"status": "error", "message": None, "axioms": None, "error_line": None}
    if run["killed"] == "timeout":
        return {**out, "status": "timeout", "message": f"over {TIMEOUT_S:.0f} s"}
    if run["killed"]:
        return {**out, "message": f"killed: {run['killed']} over the limit"}
    errors = [m for m in run["messages"] if m.get("severity") == "error"]
    if errors:
        first = errors[0]
        line = (first.get("pos") or {}).get("line", 0)
        return {**out, "message": str(first.get("data", ""))[:1200], "error_line": line - first_line + 1}
    if run["exit"] != 0:
        return {**out, "message": f"lean exited with code {run['exit']}"}
    reports = [m for m in run["messages"]
               if m.get("severity") == "information" and (m.get("pos") or {}).get("line") == axioms_line]
    match = _AXIOMS.match(str(reports[0].get("data", ""))) if len(reports) == 1 else None
    if match is None or match.group("name") != full_name:
        return {**out, "message": "no axioms report for the theorem"}
    axioms = [a.strip().removeprefix("_root_.") for a in (match.group("list") or "").split(",") if a.strip()]
    out["axioms"] = axioms
    sorry = any(m.get("kind") == "hasSorry" or "declaration uses `sorry`" in str(m.get("data", ""))
                for m in run["messages"]) or "sorryAx" in axioms
    if sorry:
        return {**out, "status": "sorry", "message": "the proof uses sorry"}
    extra = [a for a in axioms if a not in allowed]
    if extra:
        return {**out, "status": "axioms", "message": "axioms not allowed: " + ", ".join(extra)}
    return {**out, "status": "proved"}


def run(problem: dict, block: str, timeout: float = TIMEOUT_S, os_sandbox: bool = True) -> dict:
    """Check a tactic block with no screen. Tests use this to go around the screen.

    ``problem`` holds "before", "header", "after", "name" (full, from the root)
    and optionally "allowed_axioms".
    """
    source, first, axioms_line = assemble(problem["before"], problem["header"], block,
                                          problem["after"], problem["name"])
    result = compile_source(source, timeout=timeout, os_sandbox=os_sandbox)
    out = verdict(result, problem["name"], axioms_line, first,
                  tuple(problem.get("allowed_axioms") or STANDARD_AXIOMS))
    out.update(seconds=result["seconds"], peak_rss_mb=result["peak_rss_mb"])
    return out


def check(problem: dict, candidate: str, timeout: float = TIMEOUT_S) -> dict:
    """Screen a candidate tactic block, then check it.

    Returns {"status": "proved" | "error" | "screened" | "timeout" | "sorry" |
    "axioms", "message": str | None, "axioms": [str] | None, "error_line":
    int | None (a line of the block, from 1), "seconds": float}.
    """
    reason = screen(candidate)
    if reason is not None:
        return {"status": "screened", "message": reason, "axioms": None, "error_line": None,
                "seconds": 0.0, "peak_rss_mb": 0}
    return run(problem, clean(candidate), timeout=timeout)


if __name__ == "__main__":
    print(lean_version())
    print("binary:", lean_binary())
    demo = {"before": "", "header": "theorem demo (p q : Prop) : p ∧ q → q ∧ p := by", "after": "", "name": "demo"}
    for block in ("intro ⟨a, b⟩\nexact ⟨b, a⟩", "intro h\nexact h", "sorry", "intro h\nsimp_all"):
        print(repr(block), "->", {k: v for k, v in check(demo, block).items() if v not in (None, 0)})
