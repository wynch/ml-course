"""The two statement sets: whole, well-formed, and every one provable. No model.

The reference proofs go through the same screen and checker as a model's
proof, which shows each statement is true and provable in core Lean with
what the prompt offers.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

import common
import lean_check
import prompt
import prove
import statements
import swarm

lean = pytest.mark.skipif(not (lean_check.AVAILABLE and lean_check.OS_SANDBOX),
                          reason=lean_check.WHY_NOT + "; proofs are checked only under macOS sandbox-exec")


def test_counts_and_sources():
    p, n = statements.set_p(), statements.set_n()
    assert len(p) == 43 and len(n) == 29
    assert [s["id"] for s in p] == [f"P{i:02d}" for i in range(1, 44)]
    assert sum(s["chapter"] == "Propositions and Proofs" for s in p) == 25
    worlds = [l["world"] for l in n]
    assert {w: worlds.count(w) for w in set(worlds)} == {
        "Addition": 5, "Multiplication": 9, "Power": 9, "Advanced Addition": 6}
    sources = (common.DATA / "SOURCES.md").read_text()
    for name in ("set_p", "set_n"):
        source = json.loads((common.DATA / f"{name}.json").read_text())["source"]
        assert source["commit"] in sources and source["repo"] in sources and source["licence"] in sources


def test_blueprint_graph_points_backwards():
    names = [l["name"] for l in statements.set_n()]
    for i, lemma in enumerate(statements.set_n()):
        assert all(d in names[:i] for d in lemma["deps"]), lemma["name"]
        cited = [n for n in names if n in statements.reference_proof(lemma["id"]).replace("(", " ").replace(")", " ")
                 .replace("[", " ").replace("]", " ").replace(",", " ").split()]
        assert set(cited) - {lemma["name"]} == set(lemma["deps"])
    assert swarm.ready_front(set()) == ["N01", "N02", "N04", "N07", "N15", "N16", "N24", "N28"]
    assert swarm.ready_front({l["id"] for l in statements.set_n()}) == []


def test_claim_board():
    assert swarm.claim(["N01", "N02", "N04"], {}, 2) == ["N01", "N02"]
    assert swarm.claim(["N01", "N02", "N04"], {"N01": 2, "N02": 1}, 2) == ["N04", "N02"]
    assert swarm.claim(["N01", "N02"], {}, 5) == ["N01", "N02", "N01", "N02", "N01"]      # the surplus races


def test_no_prompt_holds_a_reference_proof():
    for s in statements.everything():
        proof = statements.reference_proof(s["id"])
        for text in (prompt.prove(s), prompt.retry(s, "rfl", "error"), prompt.judge(s, "rfl")):
            assert proof not in text
            assert statements.signature(s) in text


def test_prompt_examples_are_not_test_statements():
    for s in statements.everything():
        assert f": {s['statement']} :=" not in prompt.RULES


def test_floor_list_and_sampling_are_the_registered_ones():
    registered = common.read_results("expectations")
    assert prove.FLOOR == registered["floor_list"]
    assert prompt.SAMPLING == registered["sampling"]["prove"]
    assert prompt.JUDGE_SAMPLING == registered["sampling"]["judge"]


def test_extract_and_judge_parsing():
    assert prompt.extract("```lean\nintro h\nexact h\n```") == "intro h\nexact h\n"
    assert prompt.extract("```lean\ntheorem t (p : Prop) : p → p := by\n  intro h\n  exact h\n```").strip() == "intro h\n  exact h"
    assert prompt.extract("```lean\nby\n  rfl\n```").strip() == "rfl"
    assert prompt.extract("rfl") == "rfl" and prompt.extract("```lean\n```") is None
    assert prompt.extract("```lean\nrw [a]\nrw [b") == "rw [a]\nrw [b"            # a reply cut at the cap
    assert [prompt.parse_judge(t) for t in ("YES", "yes.", "NO", "No, because YES", "", "Maybe")] == [
        "YES", "YES", "NO", "NO", "NO", "NO"]


@lean
def test_the_prompt_examples_compile():
    import re

    examples = re.findall(r"(theorem ex\d .*? := by)\n```lean\n(.*?)```", prompt.RULES, re.S)
    assert len(examples) == 3
    for header, block in examples:
        name = header.split()[1]
        out = lean_check.check({"before": "", "header": header, "after": "", "name": name}, block)
        assert out["status"] == "proved", (name, out)


@lean
def test_mynat_compiles_and_adds_no_axiom():
    source = statements.mynat() + "\n" + "".join(
        f"#print axioms MyNat.{fact}\n" for fact in prompt.GIVEN_FACTS + ["succ_inj", "zero_ne_succ"])
    out = lean_check.compile_source(source)
    assert out["exit"] == 0 and len(out["messages"]) == 11
    assert all("does not depend on any axioms" in m["data"] for m in out["messages"])
    for fact in prompt.GIVEN_FACTS + ["succ_inj", "zero_ne_succ"]:
        assert f"theorem {fact} " in prompt.MYNAT and f"theorem {fact} " in statements.mynat()


@lean
def test_every_reference_proof_passes_the_screen_and_the_checker():
    def one(s):
        return s["id"], lean_check.check(statements.problem(s), statements.reference_proof(s["id"]))

    with ThreadPoolExecutor(4) as pool:
        results = dict(pool.map(one, statements.everything()))
    assert {sid for sid, r in results.items() if r["status"] != "proved"} == set()
    assert "Classical.choice" not in results["P25"]["axioms"]
    assert all(r["axioms"] == [] for sid, r in results.items() if sid.startswith("N"))


@lean
def test_a_blueprint_lemma_sees_only_its_library():
    lemma = statements.by_id("N03")                                   # add_comm cites zero_add and succ_add
    proof = statements.reference_proof("N03")
    assert lean_check.check(statements.problem(lemma, ["N01", "N02"]), proof)["status"] == "proved"
    out = lean_check.check(statements.problem(lemma, ["N01"]), proof)
    assert out["status"] == "error" and "succ_add" in out["message"]


@lean
def test_the_exercise_that_forbids_classical_logic_refuses_it():
    classical = "intro h\nrcases Classical.em p with a | na\n· exact (h.mp a) a\n· exact na (h.mpr na)"
    assert lean_check.check(statements.problem(statements.by_id("P25")), classical)["status"] == "axioms"
