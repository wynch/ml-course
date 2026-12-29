"""A stock-and-flow model of the swarm, to be tested against the measured runs.

Three stocks of lemmas: *open* (a dependency is still missing), *ready*
(every dependency is in the library, the lemma is not) and *proved*. Two
flows: open -> ready when the last missing dependency is proved, and
ready -> proved when an agent's proof is accepted. For the judge arm a
fourth stock holds lemmas accepted on a wrong proof.

The model tracks, for each lemma i, the chance x_i that it is in the
library after a round. Its inputs are k, the blueprint graph, and one number
per lemma: p_i, the chance that one model sample proves it, taken from
experiment 1 (a different run, with every earlier lemma on offer).

    ready_i  = (1 - x_i) * product of x_d over the dependencies d of i
    R        = sum of ready_i                  the width of the ready front
    m        = agents this round / R           agents per ready lemma
    hit_i    = m * p_i               if m <= 1   (one agent, some of the time)
               1 - (1 - p_i) ** m    if m > 1    (several agents race)
    x_i     += ready_i * hit_i

Three loops live in these lines. Proved lemmas make more lemmas ready
(reinforcing: x_d feeds ready_i). The easy lemmas leave the ready stock
first, so what stays is hard (balancing: the mean p_i of the front falls).
And m is capped by the front: past R agents, more agents only race.

``simulate`` plays the same assumptions with dice and the real claim board,
many times over, to show how far one run can stray by luck alone.

    uv run python src/dynamics.py       # needs results/analysis.json
"""

from __future__ import annotations

import numpy as np

import swarm


def smoothed_rate(successes: int, samples: int) -> float:
    """A lemma never proved in n samples still gets a small chance: (x + 0.5) / (n + 1)."""
    return (successes + 0.5) / (samples + 1)


def _graph():
    lemmas = swarm.lemmas()
    ids = [l["id"] for l in lemmas]
    by_name = {l["name"]: i for i, l in enumerate(lemmas)}
    deps = [[by_name[d] for d in l["deps"]] for l in lemmas]
    return ids, deps


def stock_flow(p: dict[str, float], k: int, budget: int | None = None,
               false_accept: float | None = None, false_reject: float = 0.0) -> dict:
    """The model's curves, one value per round, round 0 being the empty library.

    With ``false_accept`` set, a judge stands where Lean stood: a right proof
    enters with chance 1 - false_reject, a wrong one with chance false_accept.
    "proved" then counts every lemma in the library, "wrong" those that got
    in on a wrong proof.
    """
    ids, deps = _graph()
    budget = swarm.budget() if budget is None else budget
    rate = np.array([p[i] for i in ids])
    if false_accept is None:
        accept, sound = rate, np.ones(len(ids))
    else:
        accept = rate * (1 - false_reject) + (1 - rate) * false_accept
        sound = np.divide(rate * (1 - false_reject), accept, out=np.zeros(len(ids)), where=accept > 0)
    x, wrong = np.zeros(len(ids)), np.zeros(len(ids))
    out = {"round": [0], "agent_steps": [0], "open": [], "ready": [], "proved": [0.0], "wrong": [0.0]}
    used = 0
    while True:
        ready = (1 - x) * np.array([np.prod(x[d]) if d else 1.0 for d in deps])
        width = float(ready.sum())
        out["ready"].append(width)
        out["open"].append(len(ids) - float(x.sum()) - width)
        agents = min(k, budget - used)
        if agents <= 0 or width < 1e-9:
            break
        m = agents / width
        hit = m * accept if m <= 1 else 1 - (1 - accept) ** m
        gain = ready * hit
        x = x + gain
        wrong = wrong + gain * (1 - sound)
        used += agents
        out["round"].append(len(out["round"]))
        out["agent_steps"].append(used)
        out["proved"].append(float(x.sum()))
        out["wrong"].append(float(wrong.sum()))
    return out


def simulate(p: dict[str, float], k: int, runs: int = 2000, seed: int = 0,
             budget: int | None = None) -> np.ndarray:
    """Lemmas proved after each round, for ``runs`` dice-played runs: shape (runs, rounds + 1).

    Same claim board as the real swarm; each attempt on lemma i succeeds with
    chance p_i, independent of everything else. A run that ends early keeps
    its last count.
    """
    ids, _ = _graph()
    budget = swarm.budget() if budget is None else budget
    rounds = -(-budget // k)
    rng = np.random.default_rng(seed)
    out = np.zeros((runs, rounds + 1))
    for run in range(runs):
        library: set[str] = set()
        attempts: dict[str, int] = {}
        used = 0
        for t in range(1, rounds + 1):
            if len(library) < len(ids):
                agents = min(k, budget - used)
                picks = swarm.claim(swarm.ready_front(library), attempts, agents)
                won = {sid for sid in picks if rng.random() < p[sid]}
                for sid in picks:
                    attempts[sid] = attempts.get(sid, 0) + 1
                library |= won
                used += agents
            out[run, t] = len(library)
    return out


def curve_gap(model_curve: list[float], measured: list[list[float]]) -> dict:
    """How far the model sits from the mean measured curve, in lemmas.

    Curves are lemmas in the library after each round, round 0 first. Each is
    carried forward at its last value to the longest length among them.
    """
    length = max(len(model_curve), *(len(c) for c in measured))

    def pad(c):
        return np.array(list(c) + [c[-1]] * (length - len(c)), dtype=float)

    mean = np.mean([pad(c) for c in measured], axis=0)
    diff = pad(model_curve) - mean
    return {"mean_abs_gap": float(np.abs(diff[1:]).mean()), "max_abs_gap": float(np.abs(diff).max()),
            "final_gap": float(diff[-1]), "mean_signed_gap": float(diff[1:].mean()), "rounds": length - 1}


if __name__ == "__main__":
    import common

    analysis = common.read_results("analysis")
    rates = {sid: row["p_smoothed"] for sid, row in analysis["one_shot_by_statement"].items() if sid.startswith("N")}
    for k in (1, 2, 4, 8):
        curve = stock_flow(rates, k)
        print(f"k={k}: the model ends at {curve['proved'][-1]:.1f} lemmas after {curve['round'][-1]} rounds")
