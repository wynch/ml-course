"""The two statement sets, and how one statement becomes a Lean file.

Set P: the exercise lists of two chapters of Theorem Proving in Lean 4.
Set N: four worlds of the Natural Number Game, on the hand-made ``MyNat`` of
``data/mynat.lean``; its lemmas and their dependencies are the blueprint.
Both lists were fetched from their repositories (``data/SOURCES.md``); the
reference proofs in ``data/reference_proofs.json`` are ours and never reach
a prompt.
"""

from __future__ import annotations

import json
from functools import lru_cache

import common


@lru_cache(maxsize=None)
def _load(name: str) -> dict:
    return json.loads((common.DATA / f"{name}.json").read_text())


def set_p() -> list[dict]:
    return _load("set_p")["statements"]


def set_n() -> list[dict]:
    return _load("set_n")["lemmas"]


def everything() -> list[dict]:
    return set_p() + set_n()


def by_id(sid: str) -> dict:
    return next(s for s in everything() if s["id"] == sid)


def reference_proof(sid: str) -> str:
    return _load("reference_proofs")["proofs"][sid]


@lru_cache(maxsize=None)
def mynat() -> str:
    return (common.DATA / "mynat.lean").read_text()


def is_n(statement: dict) -> bool:
    return statement["id"].startswith("N")


def signature(statement: dict) -> str:
    """``theorem NAME binders : statement``, with no proof."""
    name = statement["name"] if is_n(statement) else statement["id"]
    binders = f" {statement['binders']}" if statement["binders"] else ""
    return f"theorem {name}{binders} : {statement['statement']}"


def earlier(statement: dict) -> list[str]:
    """Ids of the blueprint lemmas that come before this one in the game."""
    ids = [s["id"] for s in set_n()]
    return ids[: ids.index(statement["id"])]


def problem(statement: dict, library: list[str] | None = None) -> dict:
    """What ``lean_check`` needs to check a proof of ``statement``.

    For a blueprint lemma, ``library`` lists the ids of the lemmas the proof
    may cite: each enters the file as its statement with our reference proof,
    so a library lemma is always a proved fact. Default: every earlier lemma.
    """
    header = signature(statement) + " := by"
    if not is_n(statement):
        classical = statement.get("open_classical")      # as in the book's block, and closed again
        out = {"before": "section\nopen Classical" if classical else "", "header": header,
               "after": "end" if classical else "", "name": statement["id"]}
    else:
        library = earlier(statement) if library is None else library
        parts = [mynat(), "namespace MyNat", ""]
        for sid in library:
            lemma = by_id(sid)
            proof = "\n".join("  " + line for line in reference_proof(sid).split("\n"))
            parts.append(f"{signature(lemma)} := by\n{proof}\n")
        out = {"before": "\n".join(parts), "header": header, "after": "end MyNat",
               "name": f"MyNat.{statement['name']}"}
    if statement.get("allowed_axioms"):
        out["allowed_axioms"] = statement["allowed_axioms"]
    return out
