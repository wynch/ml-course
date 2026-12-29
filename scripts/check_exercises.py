#!/usr/bin/env python3
"""Check that a learner can test their own exercise, and not only our solution.

    python3 scripts/check_exercises.py

For every module with a tests/test_solutions.py:

- the tests honour CHECK=exercises: they read the variable, refuse a wrong
  value, and never test a solution whatever it says;
- each exercise gives the command that checks it, in its own file or in its
  lesson, and the word after -k picks every test that loads that exercise and
  none that loads another.

It reads the files and runs nothing.
"""

from __future__ import annotations

import ast
from pathlib import Path
import re

MODULES = Path(__file__).resolve().parent.parent / "modules"
COMMAND = "CHECK=exercises uv run pytest tests/test_solutions.py"

# No test covers these: the file says how the learner knows it is right.
SELF_CHECKED = {
    "08-vision/exercises/exercise_b_your_photo.py",       # a label that fits the photo, and the overlay
    "08-vision/exercises/exercise_c_swap_dataset.py",     # the accuracy it prints
}


def exercise_name(file: Path) -> str:
    """a_hooks, from exercise_a_hooks.py or ex_a_hooks.py."""
    return re.sub(r"^(exercise|ex)_", "", file.stem)


def tests_of(source: str) -> dict[str, set[str]]:
    """Each test, and the exercises it loads, itself or through the helpers,
    fixtures and constants of its file: load("a_hooks"), or a choice between
    "solution_b_proofs.lean" and the learner's file."""
    top: dict[str, ast.AST] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            top[node.name] = node
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            top[node.targets[0].id] = node

    def held(name: str, seen: set[str]) -> set[str]:
        seen.add(name)
        found = set()
        for leaf in ast.walk(top[name]):
            if isinstance(leaf, ast.Constant) and isinstance(leaf.value, str):
                found.add(re.sub(r"^solution_|\.\w+$", "", leaf.value))
            used = leaf.id if isinstance(leaf, ast.Name) else leaf.arg if isinstance(leaf, ast.arg) else None
            if used in top and used not in seen:
                found |= held(used, seen)
        return found

    return {name: held(name, set()) for name in top if name.startswith("test_")}


def check_tests(source: str, tests: dict[str, set[str]]) -> list[str]:
    errors = []
    if 'os.environ.get("CHECK"' not in source:
        errors.append("never reads CHECK, so it only ever tests our solutions")
    elif not re.search(r"raise ValueError\(.*CHECK", source):
        errors.append("accepts any value of CHECK")
    if not re.search(r'"solution" if CHECK == "solutions" else "ex(ercise)?"', source):
        errors.append("load() picks the file whatever CHECK says")
    if not re.search(r"sys\.path\.insert\(.*/ CHECK\)", source):
        errors.append("sys.path does not follow CHECK")
    if re.search(r"import_module\([\"']solution_", source):
        errors.append("imports a solution by its name whatever CHECK says")
    for node in ast.parse(source).body:
        loaded = tests.get(getattr(node, "name", ""), set())
        for name in re.findall(r"^\s*(?:import|from) solution_(\w+)", ast.get_source_segment(source, node), re.M):
            if name not in loaded:       # a test may read our data, if it runs the learner's code on it
                errors.append(f"line {node.lineno} imports solution_{name} whatever CHECK says")
    return errors


def check_exercise(file: Path, lesson: str, tests: dict[str, set[str]], others: set[str]) -> list[str]:
    name = exercise_name(file)
    loads = {test for test, held in tests.items() if name in held}
    if not loads:
        return ["no test loads it"]
    text = file.read_text(encoding="utf-8")
    if re.search(r"(?<!CHECK=exercises )uv run pytest tests/test_solutions", text):
        return ["its command tests our solution: put CHECK=exercises before it"]
    own = re.search(re.escape(COMMAND) + r"(?: -k (\w+))?", text)
    if not own:
        return [] if COMMAND in lesson else ["neither it nor its lesson gives a command that checks it"]
    word = own[1] or ""
    return ([f"-k {word} leaves out {test}" for test in sorted(loads) if word not in test]
            + [f"-k {word} also picks {test}, a test of another exercise"
               for test, held in tests.items() if word and word in test and test not in loads and held & others])


def main() -> int:
    errors, files = [], 0
    test_files = sorted(MODULES.glob("*/python/tests/test_solutions.py"))
    for test_file in test_files:
        module = test_file.parents[2]
        source = test_file.read_text(encoding="utf-8")
        lesson, tests = (module / "README.md").read_text(encoding="utf-8"), tests_of(source)
        errors += [f"{test_file.relative_to(MODULES)}: {error}" for error in check_tests(source, tests)]
        exercises = sorted(file for folder in (module / "exercises", module / "python/exercises")
                           for file in folder.glob("ex*.*") if file.suffix in (".py", ".lean", ".zig"))
        names = {exercise_name(file) for file in exercises}
        for file in exercises:
            files += 1
            key = str(file.relative_to(MODULES))
            if key not in SELF_CHECKED:
                others = names - {exercise_name(file)}
                errors += [f"{key}: {error}" for error in check_exercise(file, lesson, tests, others)]
    errors += [f"SELF_CHECKED names {key}, which does not exist" for key in sorted(SELF_CHECKED)
               if not (MODULES / key).exists()]
    for error in errors:
        print(f"error: {error}")
    print(f"exercise check: {'FAIL' if errors else 'PASS'} ({files} exercises in {len(test_files)} modules, "
          f"{len(errors)} errors)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
