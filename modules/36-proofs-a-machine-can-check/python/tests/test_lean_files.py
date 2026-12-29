"""Every Lean file of the module compiles and says what the README says it says.

Skipped, with the reason, on a machine without Lean. The recorded answers
in results/lean_ladder.json are checked against a fresh compile.
"""

from __future__ import annotations

import pytest

import common
import lean_check
import lean_ladder

needs_lean = pytest.mark.skipif(not lean_check.AVAILABLE, reason=lean_check.WHY_NOT)

# file -> (exit code, errors, warnings, information messages)
EXPECTED = {
    "01_functions.lean": (0, 0, 0, 4),
    "02_proofs.lean": (0, 0, 0, 2),
    "03_goal_states.lean": (0, 0, 0, 4),
    "04_tactics.lean": (0, 0, 0, 0),
    "05_limits.lean": (1, 7, 0, 0),
    "06_trust.lean": (0, 0, 1, 6),
}


def test_every_lean_file_is_listed():
    assert sorted(p.name for p in common.LEAN.glob("*.lean")) == sorted(EXPECTED)
    assert (common.LEAN / "lean-toolchain").read_text().strip() == "leanprover/lean4:v4.36.0"


@needs_lean
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_ladder_file(name):
    report = lean_ladder.compile_file(common.LEAN / name)
    severities = [m["severity"] for m in report["messages"]]
    got = (report["exit"], severities.count("error"), severities.count("warning"), severities.count("information"))
    assert got == EXPECTED[name], [m["text"][:80] for m in report["messages"]]
    recorded = common.read_results("lean_ladder")["files"][name]
    assert [(m["line"], m["severity"], m["text"]) for m in recorded["messages"]] == \
           [(m["line"], m["severity"], m["text"]) for m in report["messages"]]


@needs_lean
def test_what_lean_answers():
    files = common.read_results("lean_ladder")["files"]

    def texts(name):
        return [m["text"] for m in files[name]["messages"]]

    assert texts("01_functions.lean")[:2] == ["42", "6"]
    trust = texts("06_trust.lean")
    assert any("sorryAx" in t for t in trust)                       # a proof with a hole
    assert any("[anything]" in t for t in trust)                    # an axiom we added
    assert any(t.strip() == "0" for t in trust)                     # 2 - 5 on the naturals
    assert sum("does not depend on any axioms" in t for t in trust) >= 2
    assert any("Classical.choice" in t for t in trust)
    limits = files["05_limits.lean"]["messages"]
    assert all(m["severity"] == "error" for m in limits)


@needs_lean
def test_goal_states():
    steps = common.read_results("goal_states")["steps"]
    assert len(steps) == 7
    assert steps[0]["state"].endswith("⊢ 0 + n = n")
    assert "ih : 0 + k = k" in steps[4]["state"]
    assert steps[-1]["state"] == "no goals"


def test_lean_is_pinned_where_it_is_absent():
    # Without Lean the checker says why, and nothing is reported proved.
    if lean_check.AVAILABLE:
        assert lean_check.lean_version().startswith("Lean (version 4.36.0")
    else:
        assert lean_check.WHY_NOT
