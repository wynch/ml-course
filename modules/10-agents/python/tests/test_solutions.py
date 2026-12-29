"""Offline tests for the exercises (pure-Python parts only).

By default the tests check the reference solutions, so they pass on a fresh
checkout. Set CHECK=exercises to check your files in exercises/ instead:

    CHECK=exercises uv run pytest tests/test_solutions.py -v
"""

import importlib
import os
import sys
from pathlib import Path

CHECK = os.environ.get("CHECK", "solutions")
if CHECK not in ("solutions", "exercises"):
    raise ValueError("CHECK must be 'solutions' or 'exercises'")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / CHECK))


def load(name: str):
    """Import e.g. solution_a_unit_tool, or exercise_a_unit_tool when CHECK=exercises."""
    prefix = "solution" if CHECK == "solutions" else "exercise"
    return importlib.import_module(f"{prefix}_{name}")


def test_unit_converter_km_mi():
    out = load("a_unit_tool").unit_converter.forward(10, "km", "mi")
    assert "6.214" in out or "6.21" in out


def test_unit_converter_c_f():
    out = load("a_unit_tool").unit_converter.forward(100, "c", "f")
    assert "212" in out


def test_unit_converter_kg_lb():
    out = load("a_unit_tool").unit_converter.forward(1, "kg", "lb")
    assert "2.205" in out or "2.20" in out


def test_unit_converter_unsupported():
    out = load("a_unit_tool").unit_converter.forward(1, "km", "kg")
    assert out.startswith("Error")


def test_recovery_rule_is_added_to_the_prompt():
    """Only that a rule is there, after the default prompt: running the exercise shows if it works."""
    from handrolled import SYSTEM_PROMPT

    prompt = load("b_break_fix").FIXED_SYSTEM_PROMPT
    assert "TODO(you)" not in prompt, "exercise_b_break_fix.py: the recovery rule is not written yet"
    assert prompt.startswith(SYSTEM_PROMPT) and prompt[len(SYSTEM_PROMPT):].strip()


def test_memory_agent_carries_state(monkeypatch):
    # Verify the MEMORY mechanism without a model: fake run_react to echo the
    # injected prompt so we can assert the recap is present on the 2nd call.
    sc = load("c_memory")
    seen_prompts = []

    class FakeTrace:
        def __init__(self, ans):
            self.answer = ans

    def fake_run_react(task, system_prompt=None, **kw):
        seen_prompts.append(system_prompt or "")
        return FakeTrace("42" if "6 * 7" in task else "420")

    monkeypatch.setattr(sc, "run_react", fake_run_react)
    agent = sc.MemoryAgent()
    agent.run("Use the calculator to compute 6 * 7.")
    agent.run("Use the calculator to multiply that result by 10.")
    # First prompt has no recap; second prompt recalls the first answer.
    assert "Conversation so far" not in seen_prompts[0]
    assert "Conversation so far" in seen_prompts[1] and "42" in seen_prompts[1]
