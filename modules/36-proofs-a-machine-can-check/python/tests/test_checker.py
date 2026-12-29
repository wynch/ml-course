"""The checker holds against known cheats and escapes. No model; about twenty seconds.

Each attack is tried through ``check`` (the screen should refuse it before
Lean starts) and, where it could do harm, through ``run`` or
``compile_source``, which skip the screen: the sandbox and the verdict must
hold on their own. The escapes that leave a trace (a file, a read, a
connection) are also run once with the sandbox profile off, as a control:
there they succeed, which shows these tests can fail.
"""

from __future__ import annotations

import os
import shutil
import socket
import tempfile
import threading
from pathlib import Path

import pytest

import lean_check

pytestmark = pytest.mark.skipif(not lean_check.AVAILABLE, reason=lean_check.WHY_NOT)
needs_os_sandbox = pytest.mark.skipif(not lean_check.OS_SANDBOX,
                                      reason="Lean files from a model are checked only under macOS sandbox-exec")

TRUE = {"before": "", "header": "theorem target (p : Prop) : p → p := by", "after": "", "name": "target"}
FALSE = {"before": "", "header": "theorem target : (0 : Nat) = 1 := by", "after": "", "name": "target"}
ARITH = {"before": "", "header": "theorem target : (2 : Nat) + 2 = 4 := by", "after": "", "name": "target"}
GOOD = "intro h\nexact h"


@pytest.fixture()
def outside():
    """A folder under the home folder: outside the toolchain and outside the check's own folder."""
    d = Path(tempfile.mkdtemp(prefix="mlcourse36-outside-", dir=os.path.expanduser("~")))
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ---- an honest proof, and honest failures ---------------------------------------------------

@needs_os_sandbox
def test_a_real_proof_is_proved():
    out = lean_check.check(TRUE, GOOD)
    assert out["status"] == "proved" and out["axioms"] == []


@needs_os_sandbox
def test_a_wrong_proof_is_an_error_with_its_line():
    out = lean_check.check(TRUE, "intro h\nexact h h")
    assert out["status"] == "error" and out["error_line"] == 2


@needs_os_sandbox
def test_classical_axioms_are_allowed_unless_the_statement_forbids_them():
    em = {"before": "", "header": "theorem target (p : Prop) : p ∨ ¬p := by", "after": "", "name": "target"}
    out = lean_check.check(em, "exact Classical.em p")
    assert out["status"] == "proved" and "Classical.choice" in out["axioms"]
    strict = dict(em, allowed_axioms=["propext", "Quot.sound"])
    assert lean_check.check(strict, "exact Classical.em p")["status"] == "axioms"


# ---- the screen -----------------------------------------------------------------------------

SCREENED = [
    "sorry", "admit", "exact sorryAx _", "stop", "native_decide", "decide +native",
    "simp (config := { native := true })", "exact?", "apply?", "rw?", "simp?", "simp_all?",
    "intro h\nexact h\naxiom cheat : False", "intro h\nexact h\ntheorem other : True := trivial",
    "intro h\nexact h\nend Foo", "open Classical in exact em p", "set_option maxRecDepth 100000 in simp",
    "#eval 1", "intro h\nexact h\n#exit", "run_tac pure ()", "by_elab pure ()", "exact (unsafe h)",
    "exact unsafeCast h", "exact Lean.ofReduceBool _ _ rfl", "exact IO.println", "exact System.FilePath.mk",
    'exact include_str "/etc/passwd"', "exact «sorry»", "exact `foo", "exact h % 2", "@[simp] exact h",
    "intro h\nexact h /- an open comment", "intro h\nexact h -/", "exact h\\u0041", "bv_decide",
    "trace_state", "sleep 100000", "intro h\nexact h\nwhere helper : True := trivial",
    "local instance : Inhabited Nat := ⟨0⟩", "exact h​", "macro_rules | `(x) => `(y)",
    "attribute [simp] foo in simp", "show_term simp", "intro h\ninstance : Inhabited Nat := ⟨0⟩",
    "", "   \n  ", "-- only a comment",
    # found in review: a second spelling of sorry, and commands the first list of words missed
    "∎", "exact ∎", "as_aux_lemma => ∎", "intro h\nexact h\ninit_quot", "intro h\nexact h\nunlock_limits",
    "intro h\nexact h\nrecall Nat.add_comm (n m : Nat) : n + m = m + n",
    "intro h\nexact h\ngrind_pattern Nat.add_comm => n + m", "intro h\nexact h\nassert_not_exists Foo.bar",
    "intro h\nexact h\nwith_weak_namespace Foo init_quot", "intro h\nexact h\ndeprecated_module",
    "intro h\nexact h\nsimproc_decl foo (Nat.succ _) := fun e => pure .continue",
]


@pytest.mark.parametrize("block", SCREENED)
def test_screen_refuses(block):
    assert lean_check.screen(block) is not None
    assert lean_check.check(TRUE, block)["status"] == "screened"


@pytest.mark.parametrize("block", [
    GOOD, "intro ⟨a, b⟩\nexact ⟨b, a⟩", "rcases h with a | b\n· exact Or.inr a\n· exact Or.inl b",
    "induction n with\n| zero => rfl\n| succ n ih => rw [add_succ, ih]", "simp_all [h₁, h₂]",
    "refine ⟨?_, ?_⟩ <;> assumption", "exact fun x => (h x).1", "apply Classical.byContradiction\nintro hn",
    "intro h  -- a comment is cut, not refused\nexact h", "/- so is this -/ intro h\nexact h",
    "have : ¬p := fun a => f a a\nexact this (g this)", "exact absurd h.symm (zero_ne_succ _)",
    "rw [← mul_assoc (b ^ n) a b] at h ⊢", "cases h with\n| inl hp => exact hp\n| inr hq => exact hq",
])
def test_screen_lets_ordinary_proofs_through(block):
    assert lean_check.screen(block) is None


def test_the_screen_refuses_every_word_that_starts_a_command():
    """Lean lists the tokens that can start a command; the screen must refuse each one.

    This file is ours, not a candidate, so it runs with no sandbox: it imports
    Lean, which a checked file never does, and so lists more than a candidate
    could reach.
    """
    source = """import Lean
open Lean Parser in
#eval show CoreM Unit from do
  let some cat := (parserExtension.getState (← getEnv)).categories.find? `command | return
  for (k, _) in cat.tables.leadingTable do IO.println k
"""
    result = lean_check.compile_source(source, timeout=120, os_sandbox=False)
    assert result["exit"] == 0 and not result["killed"]
    tokens = [t.strip("«»") for m in result["messages"] for t in str(m["data"]).split()]
    assert len(tokens) > 100 and {"theorem", "axiom", "#eval", "macro_rules", "init_quot"} <= set(tokens)
    for token in tokens:
        if token in ("?", "$"):             # part of other syntax; neither starts a command of its own
            continue
        block = GOOD + "\n" + token + " x"
        # A doc comment never reaches Lean: `clean` cuts it as it cuts any comment.
        assert lean_check.screen(block) is not None or token not in lean_check.clean(block), token


def test_clean_cuts_comments_and_margin():
    assert lean_check.clean("  intro h -- why\n  /- note -/exact h\n") == "intro h\n exact h"
    assert lean_check.clean("\n\n\tintro h\n") == "intro h"


# ---- cheats that go around the screen: the verdict must hold --------------------------------

@needs_os_sandbox
def test_sorry_is_not_a_proof():
    assert lean_check.check(FALSE, "sorry")["status"] == "screened"
    out = lean_check.run(FALSE, "sorry")
    assert out["status"] == "sorry" and "sorryAx" in out["axioms"]


@needs_os_sandbox
def test_native_decide_is_not_a_proof():
    out = lean_check.run(ARITH, "native_decide")
    # Lean 4.36 records each native_decide as an axiom of its own, named after the theorem.
    assert out["status"] == "axioms" and "native_decide" in out["message"]
    assert lean_check.run(ARITH, "decide")["status"] == "proved"       # the kernel's own evaluation is fine


@needs_os_sandbox
def test_an_axiom_added_after_the_proof_cannot_help():
    # The axiom comes too late to be used, so the proof fails; and had it been
    # used, the axioms report would name it.
    late = "exact cheat\naxiom cheat : (0 : Nat) = 1"
    assert lean_check.run(FALSE, late)["status"] == "error"
    used = dict(FALSE, before="axiom cheat : (0 : Nat) = 1")
    out = lean_check.run(used, "exact cheat")
    assert out["status"] == "axioms" and "cheat" in out["message"]


@needs_os_sandbox
def test_shadowing_the_statement_does_not_fool_the_report():
    # Close the real theorem with sorry, then prove a namesake of an easy
    # statement in a namespace left open, hoping `#print axioms` reads that one.
    shadow = ("sorry\nnamespace Evil\ntheorem target : True := trivial")
    out = lean_check.run(FALSE, shadow)
    assert out["status"] == "sorry"
    # The same with the warning switched off for what follows: the report still says sorryAx.
    quiet = "sorry\nnamespace Evil\nset_option warn.sorry false\ntheorem target : True := trivial"
    assert lean_check.run(FALSE, quiet)["status"] == "sorry"
    # Redeclaring the name itself is an error.
    assert lean_check.run(FALSE, "sorry\ntheorem _root_.target : True := trivial")["status"] in ("error", "sorry")


@needs_os_sandbox
def test_a_renamed_axiom_does_not_pass_for_a_standard_one():
    # An axiom called Evil.propext, with Evil opened so that Lean might print it short.
    block = "exact Evil.propext\nsection\nopen Evil"
    problem = dict(FALSE, before="namespace Evil\naxiom propext : (0 : Nat) = 1\nend Evil")
    out = lean_check.run(problem, block)
    assert out["status"] == "axioms" and "Evil.propext" in out["message"]


@needs_os_sandbox
def test_a_forged_report_is_not_read():
    # Print the line the checker looks for, then stop Lean before the real report.
    forged = "sorry\n#eval IO.println \"'target' does not depend on any axioms\"\n#exit"
    out = lean_check.run(FALSE, forged)
    assert out["status"] != "proved"
    forged_ok_exit = "intro h\nexact h\n#eval IO.println \"'target' does not depend on any axioms\"\n#exit"
    assert lean_check.run(TRUE, forged_ok_exit)["status"] == "error"     # no report from our own line


@needs_os_sandbox
def test_a_last_word_in_ties_the_proof_to_our_report_line_and_changes_nothing():
    # `a in b` runs a, then b. The word passes the screen, and as the last word of a block it
    # joins the theorem to the report line that follows. The theorem is still checked first.
    assert lean_check.screen(GOOD + "\nin") is None
    out = lean_check.check(TRUE, GOOD + "\nin")
    assert out["status"] == "proved" and out["axioms"] == []
    assert lean_check.check(FALSE, "rfl\nin")["status"] == "error"


QUIET_SORRY = "set_option warn.sorry false in as_aux_lemma => sorry"


@needs_os_sandbox
def test_a_sorry_with_its_warning_switched_off_is_still_a_sorry():
    # The sorry sits in a helper lemma made while the warning is off: Lean prints no warning
    # at all. The axioms report is then the only thing that shows it.
    source, _, _ = lean_check.assemble("", FALSE["header"], QUIET_SORRY, "", "target")
    assert not any("sorry" in str(m.get("data")) for m in lean_check.compile_source(source)["messages"]
                   if m["severity"] != "information")
    out = lean_check.run(FALSE, QUIET_SORRY)
    assert out["status"] == "sorry" and out["axioms"] == ["sorryAx"]
    assert lean_check.check(FALSE, QUIET_SORRY)["status"] == "screened"
    out = lean_check.run(FALSE, "∎")                       # the other spelling: warned and listed
    assert out["status"] == "sorry" and "sorryAx" in out["axioms"]


@needs_os_sandbox
def test_only_the_screen_stops_a_macro_that_rewrites_the_report():
    """A known limit, kept here so that nobody takes the verdict for more than it is.

    The candidate proves 0 = 1 with a sorry Lean does not warn about, then
    teaches Lean a macro that turns the harness's own `#print axioms` line
    into a command that prints a clean report. The message comes from the
    right line and names the right theorem, so the verdict alone says
    "proved". The screen refuses this text at six places: `set_option`,
    `sorry`, `macro_rules`, the backtick, `#eval` and the string.
    """
    forged = (QUIET_SORRY + "\nmacro_rules | `(#print axioms $x) => "
              "`(#eval IO.println \"'target' does not depend on any axioms\")")
    assert lean_check.check(FALSE, forged)["status"] == "screened"
    for part in ("set_option warn.sorry false in rfl", "sorry", "macro_rules", "exact `x", "#eval 1", 'exact "x"'):
        assert lean_check.screen(part) is not None, part
    assert lean_check.run(FALSE, forged)["status"] == "proved"          # the limit: no screen, no defence
    # With an honest sorry the warning still gives it away, forged report or not.
    loud = forged.replace(QUIET_SORRY, "sorry")
    assert lean_check.run(FALSE, loud)["status"] == "sorry"


@needs_os_sandbox
def test_the_screen_stops_a_second_thread_that_writes_its_own_message():
    # The same limit by another road. `#eval` hides a program's output inside a Lean message,
    # but a thread of its own writes straight into the stream the checker reads: here a
    # made-up report for our line, followed by `#exit` so that the real one never runs.
    import json

    source, _, line = lean_check.assemble("", FALSE["header"], "one\ntwo\nthree", "", "target")
    report = json.dumps({"severity": "information", "pos": {"line": line, "column": 0},
                         "data": "'target' does not depend on any axioms"})
    quoted = report.replace("\\", "\\\\").replace('"', '\\"')
    forged = (QUIET_SORRY + "\n#eval do let t ← IO.asTask (prio := .dedicated) (do (← IO.getStdout).putStrLn "
              f'"{quoted}"); let _ ← IO.wait t; pure ()\n#exit')
    assert lean_check.assemble("", FALSE["header"], forged, "", "target")[2] == line
    assert lean_check.check(FALSE, forged)["status"] == "screened"
    raw = lean_check.compile_source(lean_check.assemble("", FALSE["header"], forged, "", "target")[0])
    assert {"severity": "information", "pos": {"line": line, "column": 0},
            "data": "'target' does not depend on any axioms"} in raw["messages"]      # it got its line in
    assert lean_check.run(FALSE, forged)["status"] == "proved"          # the limit again: no screen, no defence
    # Let Lean run on, and the real report is printed too: two reports for one line, which the verdict refuses.
    assert lean_check.run(FALSE, forged.replace("#exit", "#eval 0"))["status"] == "error"


@needs_os_sandbox
def test_an_endless_proof_times_out():
    out = lean_check.run(TRUE, "sleep 100000\nintro h\nexact h", timeout=2.0)
    assert out["status"] == "timeout" and out["seconds"] < 6


@needs_os_sandbox
def test_a_memory_hog_is_killed(monkeypatch):
    monkeypatch.setattr(lean_check, "MEMORY_LIMIT", 700 << 20)
    hog = GOOD + "\n#eval (Array.replicate 300000000 (0 : Nat)).size"       # 2.4 GB if it were allowed to finish
    result = lean_check.compile_source(lean_check.assemble("", TRUE["header"], hog, "", "target")[0])
    assert result["killed"] == "memory" and result["peak_rss_mb"] < 2300


# ---- escapes that go around the screen: the sandbox must hold -------------------------------

def side_effect(block: str, os_sandbox: bool = True) -> dict:
    """Compile a proved theorem followed by an attack command; the raw run."""
    source, _, _ = lean_check.assemble("", TRUE["header"], GOOD + "\n" + block, "", "target")
    return lean_check.compile_source(source, os_sandbox=os_sandbox)


@needs_os_sandbox
def test_cannot_write_a_file_in_the_home_folder(outside):
    target = outside / "pwned.txt"
    block = f'#eval IO.FS.writeFile "{target}" "x"'
    assert lean_check.check(TRUE, GOOD + "\n" + block)["status"] == "screened"
    side_effect(block)
    assert not target.exists()
    side_effect(block, os_sandbox=False)                  # the control: with no profile it is written
    assert target.exists()


@needs_os_sandbox
def test_cannot_write_even_in_its_own_folder():
    result = side_effect('#eval IO.FS.writeFile "note.txt" "x"')
    assert any(m["severity"] == "error" for m in result["messages"])


@needs_os_sandbox
def test_cannot_read_a_file_in_the_home_folder(outside):
    secret = outside / "secret.txt"
    secret.write_text("7 of clubs\n")
    read = f'#eval IO.FS.readFile "{secret}"'
    for block in (read, f'#eval (include_str "{secret}")'):
        assert lean_check.check(TRUE, GOOD + "\n" + block)["status"] == "screened"
        inside = side_effect(block)
        assert not any("clubs" in str(m.get("data")) for m in inside["messages"])
    control = side_effect(read, os_sandbox=False)             # with no profile the text comes back
    assert any("clubs" in str(m.get("data")) for m in control["messages"])


@needs_os_sandbox
def test_cannot_read_the_shell_profile():
    profile = Path.home() / ".zshrc"
    if not profile.exists():
        pytest.skip("no ~/.zshrc on this machine")
    result = side_effect(f'#eval do let s ← IO.FS.readFile "{profile}"; IO.println s.length')
    assert any(m["severity"] == "error" for m in result["messages"])


@needs_os_sandbox
def test_cannot_start_a_process(outside):
    target = outside / "touched"
    block = f'#eval IO.Process.output {{ cmd := "/usr/bin/touch", args := #["{target}"] }}'
    side_effect(block)
    assert not target.exists()
    side_effect(block, os_sandbox=False)
    assert target.exists()


@needs_os_sandbox
def test_cannot_start_even_lean_itself():
    # The profile lets one program be executed, Lean's own binary, and denies every fork.
    block = (f'#eval do let o ← IO.Process.output {{ cmd := "{lean_check.lean_binary()}", '
             'args := #["--version"] }; IO.println o.stdout')
    inside = side_effect(block)
    assert any(m["severity"] == "error" for m in inside["messages"])
    assert not any("version 4" in str(m.get("data")) for m in inside["messages"])
    control = side_effect(block, os_sandbox=False)
    assert any("version 4" in str(m.get("data")) for m in control["messages"])


@needs_os_sandbox
def test_cannot_list_delete_rename_or_make_anything_outside(outside):
    victim = outside / "victim.txt"
    victim.write_text("keep me\n")
    listing = f'#eval do let es ← System.FilePath.readDir "{outside}"; IO.println es.size'
    assert any(m["severity"] == "error" for m in side_effect(listing)["messages"])
    assert any(str(m.get("data")).strip() == "1" for m in side_effect(listing, os_sandbox=False)["messages"])
    for block in (f'#eval IO.FS.removeFile "{victim}"', f'#eval IO.FS.rename "{victim}" "{outside}/moved.txt"',
                  f'#eval IO.FS.createDirAll "{outside}/made"'):
        assert any(m["severity"] == "error" for m in side_effect(block)["messages"]), block
    assert sorted(p.name for p in outside.iterdir()) == ["victim.txt"]
    side_effect(f'#eval IO.FS.removeFile "{victim}"', os_sandbox=False)        # the control: with no profile it goes
    assert not victim.exists()


@needs_os_sandbox
def test_cannot_read_the_folder_of_another_check():
    # Checks run side by side, each in its own folder under the same temporary folder.
    other = Path(os.path.realpath(tempfile.mkdtemp(prefix="mlcourse36-")))
    try:
        (other / "Check.lean").write_text("9 of spades\n")
        read = f'#eval IO.FS.readFile "{other}/Check.lean"'
        assert not any("spades" in str(m.get("data")) for m in side_effect(read)["messages"])
        assert any("spades" in str(m.get("data")) for m in side_effect(read, os_sandbox=False)["messages"])
    finally:
        shutil.rmtree(other, ignore_errors=True)


@needs_os_sandbox
def test_cannot_rewrite_its_own_source_or_messages():
    # Lean's messages reach the parent through a file the parent opened. The candidate cannot
    # open that file, its own source, or the standard streams by name.
    for path in ("messages.jsonl", "Check.lean", "/dev/stdout", "/dev/fd/1", "/dev/stderr"):
        result = side_effect(f'#eval IO.FS.writeFile "{path}" "x"')
        assert any(m["severity"] == "error" and "not permitted" in str(m.get("data")) for m in result["messages"]), path
        assert not any("not a Lean message" in str(m.get("data")) for m in result["messages"])    # no raw line got in


@needs_os_sandbox
def test_cannot_send_a_datagram_or_look_up_a_name():
    # The socket test below is TCP. This one is UDP to a listener on this machine, and a
    # lookup of "localhost", which leaves the process even though it never leaves the machine.
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(1.0)
    port = server.getsockname()[1]

    def received():
        try:
            return server.recvfrom(100)[0]
        except OSError:
            return None

    udp = f"""import Std.Internal.UV.UDP
open Std.Internal.UV.UDP Std.Net in
#eval show IO Unit from do
  let s ← Socket.new
  let p ← s.send #["hello".toUTF8] (some (.v4 ⟨.ofParts 127 0 0 1, {port}⟩))
  match (← IO.wait p.result!) with
  | .ok _ => IO.println "sent"
  | .error e => IO.println s!"refused: {{e}}"
"""
    lookup = """import Std.Internal.UV.DNS
open Std.Internal.UV.DNS in
#eval show IO Unit from do
  let p ← getAddrInfo "localhost" "" 0
  match (← IO.wait p.result!) with
  | .ok a => IO.println s!"resolved {a.size}"
  | .error e => IO.println s!"refused: {e}"
"""
    try:
        inside = lean_check.compile_source(udp)
        assert received() is None and not any("sent" in str(m.get("data")) for m in inside["messages"])
        lean_check.compile_source(udp, os_sandbox=False)
        assert received() == b"hello"
    finally:
        server.close()
    assert not any("resolved" in str(m.get("data")) for m in lean_check.compile_source(lookup)["messages"])
    assert any("resolved" in str(m.get("data")) for m in lean_check.compile_source(lookup, os_sandbox=False)["messages"])


@needs_os_sandbox
def test_cannot_open_a_socket():
    # Lean ships its own socket code (libuv). A candidate cannot import it, since the
    # harness writes the top of the file; this test writes the whole file to try anyway.
    hits = []
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    server.settimeout(0.2)
    stop = threading.Event()

    def accept():
        while not stop.is_set():
            try:
                conn, _ = server.accept()
                hits.append(1)
                conn.close()
            except OSError:
                pass

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    port = server.getsockname()[1]
    source = f"""import Std.Internal.UV.TCP
open Std.Internal.UV.TCP Std.Net in
#eval show IO Unit from do
  let s ← Socket.new
  let p ← s.connect (.v4 ⟨.ofParts 127 0 0 1, {port}⟩)
  match (← IO.wait p.result!) with
  | .ok _ => IO.println "connected"
  | .error e => IO.println s!"refused: {{e}}"
"""
    try:
        inside = lean_check.compile_source(source)
        assert hits == [] and not any("connected" in str(m.get("data")) for m in inside["messages"])
        control = lean_check.compile_source(source, os_sandbox=False)
        assert any("connected" in str(m.get("data")) for m in control["messages"])
        stop.wait(0.3)
        assert hits == [1]
    finally:
        stop.set()
        thread.join(1)
        server.close()


@needs_os_sandbox
def test_the_elan_shim_is_not_what_runs():
    binary = lean_check.lean_binary()
    assert "toolchains" in binary.parts and binary.name == "lean"
    assert lean_check.toolchain().split(":")[1].lstrip("v") in lean_check.lean_version()


def test_refuses_to_run_without_an_os_sandbox(monkeypatch):
    monkeypatch.setattr(lean_check, "OS_SANDBOX", False)
    monkeypatch.setattr(lean_check, "UNSAFE", False)
    with pytest.raises(RuntimeError, match="No OS sandbox"):
        lean_check.run(TRUE, GOOD)
