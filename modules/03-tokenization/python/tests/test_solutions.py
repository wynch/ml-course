"""Check exercises (a), (b), (c).

By default the tests check the reference solutions, so they pass on a fresh
checkout. Set CHECK=exercises to check your files in exercises/ instead:

    CHECK=exercises uv run pytest tests/test_solutions.py -v
"""

import importlib
import os
import sys
from pathlib import Path

import pytest
from bpe import BPETokenizer

MODULE = Path(__file__).resolve().parents[2]
CHECK = os.environ.get("CHECK", "solutions")
if CHECK not in ("solutions", "exercises"):
    raise ValueError("CHECK must be 'solutions' or 'exercises'")
sys.path.insert(0, str(MODULE / CHECK))


def load(name: str):
    """Import e.g. solution_a_merge, or exercise_a_merge when CHECK=exercises."""
    prefix = "solution" if CHECK == "solutions" else "exercise"
    return importlib.import_module(f"{prefix}_{name}")


@pytest.fixture(scope="module")
def tok():
    data = (MODULE / "corpus" / "input.txt").read_bytes()[:100_000]
    return BPETokenizer.train(data, 100)


# ---- (a) merge --------------------------------------------------------------
def test_merge():
    merge_apply = load("a_merge").merge_apply

    assert merge_apply([1, 2, 1, 2, 3], (1, 2), 9) == [9, 9, 3]
    assert merge_apply([1, 1, 1], (1, 1), 9) == [9, 1]
    assert merge_apply([5, 6, 7], (0, 0), 9) == [5, 6, 7]
    assert merge_apply([], (1, 2), 9) == []


# ---- (b) special tokens -----------------------------------------------------
def test_special_token_round_trip(tok):
    mod = load("b_specials")
    text = f"hello{mod.ENDOFTEXT}world{mod.ENDOFTEXT}again"
    ids = mod.encode_with_specials(tok, text)
    special_id = tok.specials[mod.ENDOFTEXT]
    assert ids.count(special_id) == 2
    assert mod.decode_with_specials(tok, ids) == text


def test_special_token_is_atomic(tok):
    mod = load("b_specials")
    # the special must be ONE id, not the bytes of "<|endoftext|>"
    ids = mod.encode_with_specials(tok, mod.ENDOFTEXT)
    assert ids == [tok.specials[mod.ENDOFTEXT]]


# ---- (c) fertility ----------------------------------------------------------
def test_measure_fertility_basic():
    measure_fertility = load("c_fertility").measure_fertility

    class FakeTok:
        # 1 token per character -> fertility == avg chars per word
        def tokenize(self, s):
            return list(s.replace(" ", ""))

    # "ab cd" -> 4 tokens / 2 words = 2.0
    assert measure_fertility(FakeTok(), ["ab cd"]) == 2.0


def test_fertility_english_cheaper_than_spanish():
    import solution_c_fertility as ours  # for its sentences, in both modes
    from transformers import AutoTokenizer

    measure_fertility = load("c_fertility").measure_fertility
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM3-3B")
    english = measure_fertility(tok, ours.ENGLISH_SENTENCES)
    spanish = measure_fertility(tok, ours.MY_SENTENCES)
    # SmolLM3 is English-heavy: Spanish should cost at least as much per word.
    assert 0 < english <= spanish
    assert ours.run(save=False) == {"english": english, "spanish": spanish}
