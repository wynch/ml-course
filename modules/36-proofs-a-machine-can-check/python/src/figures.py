"""Draw the module's figures from the JSON files in results/.

    uv run python src/figures.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

import common  # noqa: E402
import swarm  # noqa: E402

BLUE, ORANGE, GREEN, RED, PURPLE, GREY = "#1d6fb8", "#c2410c", "#15803d", "#b3261e", "#7e22ce", "0.45"
K_COLORS = {"1": PURPLE, "2": GREEN, "4": BLUE, "8": ORANGE}
SEED_STYLE = {0: "-", 1: "--", 2: ":"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def save(fig, name: str) -> None:
    common.FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(common.FIGURES / name, dpi=150)
    plt.close(fig)
    print(f"wrote figures/{name}")


def check_vs_search() -> None:
    k = common.read_results("kernel")
    found = [r for r in k["goals"] if r["found"]]
    lost = [r for r in k["goals"] if not r["found"]]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot([r["proof_steps"] for r in found], [r["search_seconds"] for r in found], "o-", color=ORANGE,
            label="finding the proof (brute-force search)")
    ax.plot([r["proof_steps"] for r in found], [r["check_seconds"] for r in found], "o-", color=BLUE,
            label="checking the proof once found")
    cap = k["time_cap_seconds"]
    for r in lost:                 # the search ran out of time: the proof has more steps than it finished
        ax.plot([r["sizes_finished"] + 1], [cap], "x", color=ORANGE, ms=8, mew=2)
    if lost:
        ax.text(max(r["sizes_finished"] for r in lost) + 1.25, cap,
                f"two goals: no proof found\nin {cap:.0f} s (more steps than these)", color=ORANGE,
                fontsize=8.5, va="center")
    ax.set_yscale("log")
    ax.set_xlabel("rule steps in the proof")
    ax.set_ylabel("seconds (log scale)")
    ax.set_title("Checking a proof is cheap; finding one is not")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlim(1.5, max([r["proof_steps"] for r in found] + [r["sizes_finished"] + 1 for r in lost]) + 2.5)
    style(ax)
    save(fig, "check_vs_search.png")


def arms(a: dict) -> None:
    e = a["experiment_1"]
    rows = [("floor: 11 one-line proofs, no model", a["floor"]["proved"], None, None, GREY)]
    for key, label, color in (("one_shot", "model, one sample", PURPLE),
                              ("samples", f"model, {e['samples_per_statement']} samples", BLUE),
                              ("feedback", f"model, {e['tries_per_statement']} tries with Lean's error", ORANGE)):
        if "mean" in e[key]:
            seeds = [v["proved"] for v in e[key]["by_seed"].values()]
            rows.append((label, e[key]["mean"], e[key]["band"], seeds, color))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for y, (label, value, band, seeds, color) in enumerate(reversed(rows)):
        ax.barh(y, value, color=color, alpha=0.85, height=0.6)
        if band:
            ax.plot(band, [y, y], color="black", lw=1.5)
            ax.scatter(seeds, [y] * len(seeds), color="white", edgecolor="black", s=22, zorder=3)
        ax.text(max(value, band[1] if band else 0) + 1, y, f"{value:g}", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=9)
    ax.set_xlim(0, a["statements"]["all"])
    ax.set_xlabel(f"statements proved, of {a['statements']['all']} (black line: 95% band over statements; dots: seeds)")
    ax.set_title("Experiment 1: what Lean accepted")
    style(ax)
    save(fig, "arms.png")


def errors(a: dict) -> None:
    e = a["experiment_1"]
    if "sample_replies" not in e:
        return
    kinds = e["sample_replies"]["kinds"]
    top = list(kinds.items())[:10]
    rest = sum(kinds.values()) - sum(v for _, v in top)
    if rest:
        top.append(("everything else", rest))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    labels = [k for k, _ in reversed(top)]
    values = [v for _, v in reversed(top)]
    ax.barh(labels, values, color=[GREEN if l == "proved" else GREY for l in labels])
    for y, v in enumerate(values):
        ax.text(v + 3, y, str(v), va="center", fontsize=9)
    ax.set_xlabel(f"replies, of {e['sample_replies']['replies']} in the sample arm (seeds 0 and 1)")
    ax.set_title("What Lean said to each reply")
    ax.tick_params(axis="y", labelsize=9)
    style(ax)
    save(fig, "errors.png")


def swarm_curves(a: dict) -> None:
    e, d = a["experiment_2"], a["dynamics"]
    if not d:
        return
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True)
    top = 1
    for ax, k in zip(axes, ("1", "2", "4", "8")):
        entry = d["by_k"][k]
        t = np.arange(len(entry["model"]["proved"]))
        dice_t = np.arange(len(entry["dice"]["p05"]))
        ax.fill_between(dice_t, entry["dice"]["p05"], entry["dice"]["p95"], color=GREY, alpha=0.2,
                        label="model played with dice, 5% to 95%")
        ax.plot(t, entry["model"]["proved"], color="black", lw=1.6, label="stock-and-flow model")
        top = max(top, max(entry["dice"]["p95"]))
        for name, run in e["runs"].items():
            if run["arm"] == f"swarm-{k}":
                ax.step(range(len(run["curve"])), run["curve"], where="post", color=K_COLORS[k], lw=1.8,
                        ls=SEED_STYLE.get(run["seed"], ":"), label=f"measured, seed {run['seed']}")
                top = max(top, run["final"])
        ax.set_title(f"{k} agent{'s' if k != '1' else ''}", fontsize=10)
        ax.set_xlabel("rounds")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        style(ax)
    axes[0].set_ylabel(f"lemmas in the library, of {e['lemmas']}")
    axes[0].set_ylim(0, top + 2)
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.suptitle(f"Predicted and measured: lemmas proved against rounds, {e['budget']} agent-steps per run", fontsize=10)
    save(fig, "swarm.png")


def time_and_cost(a: dict) -> None:
    e = a["experiment_2"]
    if not e["by_k"]:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for name, run in e["runs"].items():
        if not name.startswith("swarm-") or run["seed"] not in a["scored_seeds"]:
            continue
        k = str(run["k"])
        label = f"{k} agent{'s' if k != '1' else ''}" if run["seed"] == 0 else None
        axes[0].step(range(len(run["curve"])), run["curve"], where="post", color=K_COLORS[k],
                     ls=SEED_STYLE[run["seed"]], lw=1.6, label=label)
        axes[1].step(run["steps"], run["curve"], where="post", color=K_COLORS[k],
                     ls=SEED_STYLE[run["seed"]], lw=1.6, label=label)
    axes[0].set_xscale("symlog", linthresh=10)
    axes[0].set_xlabel("rounds (time; log scale past 10)")
    axes[1].set_xlabel("agent-steps (cost: one step is one model call and one Lean check)")
    axes[0].set_ylabel(f"lemmas in the library, of {e['lemmas']}")
    axes[0].set_ylim(-0.1, max(r["final"] for n, r in e["runs"].items() if n.startswith("swarm-")) + 1.6)
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_title("Against time", fontsize=10)
    axes[1].set_title("Against cost", fontsize=10)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    for ax in axes:
        style(ax)
    fig.suptitle("The same runs twice (solid: seed 0, dashed: seed 1)", fontsize=10)
    save(fig, "time_and_cost.png")


def judge(a: dict) -> None:
    e = a["experiment_2"]
    runs = [r for r in e["runs"].values() if r["arm"] == "judge-4" and r.get("audited")]
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for run in runs:
        ls = SEED_STYLE.get(run["seed"], ":")
        first = run["seed"] == runs[0]["seed"]
        ax.step(range(len(run["curve"])), run["curve"], where="post", color=RED, ls=ls, lw=1.8,
                label="judge-4: in the library on the judge's word" if first else None)
        ax.step(range(len(run["sound_curve"])), run["sound_curve"], where="post", color=GREEN, ls=ls, lw=1.8,
                label="... of which the whole chain passes Lean" if first else None)
        lean = e["runs"].get(swarm.run_name("swarm-4", run["seed"]))
        if lean:
            ax.step(range(len(lean["curve"])), lean["curve"], where="post", color=BLUE, ls=ls, lw=1.4,
                    label="swarm-4: Lean decides" if first else None)
    ax.set_xlabel("rounds of 4 agents")
    ax.set_ylabel(f"lemmas, of {e['lemmas']}")
    ax.set_title("A library filled on the judge's word", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, loc="center right")
    style(ax)
    axes[0].set_ylim(-0.1, max(max(r["curve"]) for r in runs) + 1.6)
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax = axes[1]
    both = e.get("judge_both_ways")
    if both:
        groups = [("proofs Lean accepts", both["lean_accepts"], GREEN, RED),
                  ("proofs Lean refuses", both["lean_refuses"], RED, GREEN)]
        for y, (label, cell, yes_color, no_color) in enumerate(groups):
            total = cell["judge_yes"] + cell["judge_no"]
            ax.barh(y, cell["judge_yes"] / total, color=yes_color, alpha=0.85, height=0.5)
            ax.barh(y, cell["judge_no"] / total, left=cell["judge_yes"] / total, color=no_color, alpha=0.85, height=0.5)
            ax.text(0.5, y + 0.36, f"{label}: the judge said YES to {cell['judge_yes']} and NO to {cell['judge_no']}",
                    ha="center", fontsize=8.5)
        ax.set_yticks([])
        ax.set_ylim(-0.6, 1.8)
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of answers (green: agrees with Lean; red: does not)")
        ax.set_title("The judge against Lean, proof by proof", fontsize=10)
    style(ax)
    save(fig, "judge.png")


def blueprint(a: dict) -> None:
    lemmas = swarm.lemmas()
    by_name = {l["name"]: l for l in lemmas}
    depth: dict[str, int] = {}

    def level(name: str) -> int:
        if name not in depth:
            depth[name] = 1 + max((level(d) for d in by_name[name]["deps"]), default=-1)
        return depth[name]

    for l in lemmas:
        level(l["name"])
    columns: dict[int, list[str]] = {}
    for l in lemmas:
        columns.setdefault(depth[l["name"]], []).append(l["name"])
    pos = {}
    for x, names in columns.items():
        for j, name in enumerate(names):
            pos[name] = (x, (len(names) - 1) / 2 - j)
    runs = [r for n, r in a["experiment_2"]["runs"].items() if n.startswith("swarm-") and r["seed"] in a["scored_seeds"]]
    wins = {l["name"]: sum(l["id"] in r["library"] for r in runs) for l in lemmas}
    floor_ids = set(a["floor"]["ids"])
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for l in lemmas:
        for d in l["deps"]:
            (x0, y0), (x1, y1) = pos[d], pos[l["name"]]
            ax.plot([x0, x1], [y0, y1], color="0.75", lw=0.8, zorder=1)
    for l in lemmas:
        x, y = pos[l["name"]]
        share = wins[l["name"]] / len(runs) if runs else 0
        ax.scatter([x], [y], s=260, color=plt.cm.Greens(0.15 + 0.75 * share) if share else "white",
                   edgecolor="black" if l["id"] in floor_ids else RED, linewidth=1.4, zorder=2)
        ax.text(x, y - 0.33, l["name"], ha="center", va="top", fontsize=7)
        if runs and wins[l["name"]]:
            ax.text(x, y, str(wins[l["name"]]), ha="center", va="center", fontsize=8)
    ax.set_xticks(sorted(columns))
    ax.set_xticklabels([f"depth {x}" for x in sorted(columns)], fontsize=8)
    ax.set_yticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    title = "The blueprint: 29 lemmas, each drawn to the right of what its proof cites"
    if runs:
        title += f"\nnumber and shade: Lean-checked swarm runs (of {len(runs)}) that proved it; red ring: the floor misses it"
    ax.set_title(title, fontsize=10)
    ax.margins(y=0.12)
    save(fig, "blueprint.png")


def main() -> None:
    check_vs_search()
    a = common.read_results("analysis")
    arms(a)
    errors(a)
    swarm_curves(a)
    time_and_cost(a)
    judge(a)
    blueprint(a)


if __name__ == "__main__":
    main()
