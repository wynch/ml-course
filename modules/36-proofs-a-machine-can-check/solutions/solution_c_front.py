"""Solution to exercise (c).

With nothing proved, 8 of the 29 lemmas are ready. Proving `zero_add` and
`succ_add` brings in `add_comm` (and `mul_one`, which needs `zero_add`
alone). If every ready lemma fell in each round the fronts would be 8, 4, 6,
2, 2, 3, 2, 1, 1 wide: nine rounds at the very least, however many agents
work, and never more than 8 agents with a lemma of their own.
"""

from __future__ import annotations


def ready_front(deps: dict[str, list[str]], proved: set[str]) -> list[str]:
    return [name for name, needs in deps.items()
            if name not in proved and all(d in proved for d in needs)]


def claim(ready: list[str], attempts: dict[str, int], k: int) -> list[str]:
    order = sorted(ready, key=lambda name: (attempts.get(name, 0), name))
    return [order[j % len(order)] for j in range(k)]


def width_profile(deps: dict[str, list[str]]) -> list[int]:
    proved: set[str] = set()
    widths = []
    while len(proved) < len(deps):
        front = ready_front(deps, proved)
        widths.append(len(front))
        proved |= set(front)
    return widths
