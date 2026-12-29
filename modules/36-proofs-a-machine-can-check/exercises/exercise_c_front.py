"""Exercise (c): the ready front and the claim board.

A blueprint is a list of lemmas and, for each, the earlier lemmas its proof
needs. A lemma is ready when it is not proved yet and everything it needs
is. The claim board hands each agent one ready lemma.

Predict first: the module's blueprint has 29 lemmas (data/set_n.json). With
nothing proved, how many are ready? And once the two lemmas `zero_add` and
`succ_add` are proved, which lemma joins the front?

Check your work, from python/ (the test imports this file):

    CHECK=exercises uv run pytest tests/test_solutions.py -k front -v
"""

from __future__ import annotations


def ready_front(deps: dict[str, list[str]], proved: set[str]) -> list[str]:
    """The lemmas not yet proved whose dependencies are all proved, in the order of ``deps``."""
    # TODO(you)
    raise NotImplementedError("exercise_c_front.py: ready_front is not written yet")


def claim(ready: list[str], attempts: dict[str, int], k: int) -> list[str]:
    """One ready lemma for each of k agents.

    Lemmas with the fewest attempts so far come first (ties: by name); the
    agents take distinct lemmas while there are enough, and start again from
    the top of the list when there are not.
    """
    # TODO(you)
    raise NotImplementedError("exercise_c_front.py: claim is not written yet")


def width_profile(deps: dict[str, list[str]]) -> list[int]:
    """How wide the front is if every ready lemma is proved in each round: one width per round."""
    # TODO(you): loop until everything is proved, using ready_front.
    raise NotImplementedError("exercise_c_front.py: width_profile is not written yet")
