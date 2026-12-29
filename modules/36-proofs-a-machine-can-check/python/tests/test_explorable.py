"""The explorable page and the quiz: data, no network, and the simulator's port.

The page holds one JSON block that ``src/export_explorable.py`` writes from
the results files, and one script block of pure functions, the swarm model
in JavaScript. These tests check the first against the results as they
stand, and run the second under node against the Python it was ported from.
No model, no Lean.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import common
import dynamics
import export_explorable
import statements
import swarm

COURSE = common.MODULE.parents[1]
PAGE = export_explorable.PAGE.read_text()
A = common.read_results("analysis")
DATA = json.loads(re.search(re.escape(export_explorable.OPEN) + r"(.*?)</script>", PAGE, re.S).group(1))

NODE = shutil.which("node") or next(
    (str(p) for p in [Path.home() / ".nvm/versions/node/v24.14.0/bin/node"] if p.exists()), None)
node = pytest.mark.skipif(NODE is None, reason="node is not installed: the JavaScript port cannot be run")

LEMMAS = statements.set_n()
IDS = [l["id"] for l in LEMMAS]
INDEX = {l["name"]: i for i, l in enumerate(LEMMAS)}
DEPS = [[INDEX[d] for d in l["deps"]] for l in LEMMAS]
RATES = A["dynamics"]["rates"]
JUDGE = A["experiment_2"]["judge_on_swarm_4_log"]["scored"]


def run_js(driver: str, **inputs) -> dict:
    """Run the page's simulator block under node, then ``driver``; ``inp`` holds the inputs."""
    block = re.search(r"<!-- sim:start -->\s*<script id=\"sim\">(.*?)</script>\s*<!-- sim:end -->", PAGE, re.S)
    assert block, "the simulator block is not between its markers"
    code = (block.group(1) + "\nconst inp = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
            + driver + "\nprocess.stdout.write(JSON.stringify(out));\n")
    done = subprocess.run([NODE, "-e", code], input=json.dumps(inputs), capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout)


# ---- the data ---------------------------------------------------------------------------------

def test_data_block_is_what_the_script_writes_today():
    assert export_explorable.inline(PAGE, export_explorable.build()) == PAGE


def test_data_block_holds_the_results():
    assert DATA["predict"]["floor"] == A["floor"]["proved"]
    assert DATA["predict"]["best_arm"] == A["experiment_1"]["feedback"]["mean"]
    assert DATA["predict"]["swarm_8"] == A["experiment_2"]["by_k"]["8"]["final_mean"]
    found = {g["goal"]: g for g in common.read_results("kernel")["goals"]}
    assert DATA["predict"]["search"] == found[DATA["kernel"]["shown"]]["candidates_tried"]
    assert DATA["dynamics"]["rates"] == RATES
    for k in export_explorable.KS:
        for s in A["scored_seeds"]:
            run = f"swarm-{k}_s{s}"
            assert DATA["swarm"]["runs"][run]["curve"] == A["experiment_2"]["runs"][run]["curve"]
        assert DATA["dynamics"]["by_k"][str(k)]["proved"] == A["dynamics"]["by_k"][str(k)]["model"]["proved"]
    assert [l["id"] for l in DATA["blueprint"]] == IDS
    assert [[IDS.index(d) for d in l["deps"]] for l in DATA["blueprint"]] == DEPS


def test_what_the_page_says_in_words_holds():
    """Sentences the page states without a number in them, checked against the results."""
    e1, e2, d = A["experiment_1"], A["experiment_2"], A["dynamics"]
    assert not e1["beyond_floor"]["model_proved"]                  # every proof of the model's, the floor has too
    low, high = e1["feedback_minus_samples"]["band"]
    assert low < 0 < high                                          # the gain cannot be told from luck
    assert e1["feedback"]["mean"] == max(e1[arm]["mean"] for arm in ("one_shot", "samples", "feedback"))
    halves = [e2["by_k"][str(k)]["half_time_mean"] for k in export_explorable.KS]
    assert halves == sorted(halves, reverse=True) and halves[0] > halves[-1]     # sooner with more agents
    for k in export_explorable.KS:                                 # the real runs end at or below the dice band
        assert max(e2["by_k"][str(k)]["final_by_seed"]) <= d["by_k"][str(k)]["dice_final_p05_p95"][0]
    judge = DATA["judge"]
    assert e2["judge_4"]["final_by_seed"] == e2["by_k"]["4"]["final_by_seed"]    # one lemma long, like Lean's
    assert len(judge["let_in"]) == 1 and judge["let_in"][0]["n"] == len(e2["judge_4"]["seeds"])
    assert len(judge["right"]) == 1 and judge["chain_holds"] == 0
    assert JUDGE["no_on_passed"] == JUDGE["passed"]                # NO to every right proof
    assert judge["let_in"][0]["block"] == DATA["exchange"]["tries"][0]["block"]  # "the first try of slide 5"
    assert [t["status"] == "proved" for t in DATA["exchange"]["tries"]] == [False, False, True]
    depth: list[int] = []
    for deps in DEPS:
        depth.append(1 + max((depth[j] for j in deps), default=-1))
    assert max(depth) + 1 == 9 and len(swarm.ready_front(set())) == 8


# ---- the page ---------------------------------------------------------------------------------

def test_page_is_a_learnkit_deck():
    for meta in ('name="lk-app" content="ml-course"', 'name="lk-build" content="dev"', 'name="lk-sw" content="../sw.js"'):
        assert meta in PAGE
    assert 'href="../learnkit/lk.css"' in PAGE and '"../learnkit/lk.js"' in PAGE
    for tag in ("<lk-deck", "<lk-predict", "<lk-stepper", "<lk-calibration"):
        assert tag in PAGE
    ids = re.findall(r'<lk-predict id="([^"]+)"', PAGE)
    assert len(ids) == len(set(ids)) >= 5 and all(i.startswith("ml-course-36-") for i in ids)
    assert len(re.findall(r"^  <section>", PAGE, re.M)) == 11


def test_page_calls_no_network():
    """Nothing is fetched from outside: every outside address is a link for the reader to follow."""
    outside = re.findall(r"""(\w+)=["']https?://""", PAGE)
    assert outside and set(outside) == {"href"}
    assert len(re.findall(r'<a href="https?://', PAGE)) == len(re.findall(r"https?://", PAGE))
    for call in ("fetch(", "XMLHttpRequest", "WebSocket", "EventSource", "sendBeacon", "importScripts", "@import", "url("):
        assert call not in PAGE, call
    assert re.findall(r'<link[^>]*rel="stylesheet"[^>]*>', PAGE) == ['<link rel="stylesheet" href="../learnkit/lk.css">']
    assert re.findall(r"<script[^>]*\ssrc=", PAGE) == []
    assert re.findall(r'\bimport\b[^;\n]*from\s+"([^"]+)"', PAGE) == ["../learnkit/lk.js"]


def test_simulator_is_labelled_a_model():
    slide = re.search(r"<!-- 9 -->(.*?)<!-- 10 -->", PAGE, re.S).group(1)
    assert "a model, not a measurement" in slide.split("</h2>")[0]
    assert slide.count('class="tag model"') >= 5 and 'class="tag measured"' not in slide
    assert "In this model, with these settings" in PAGE


# ---- the JavaScript port ------------------------------------------------------------------------

@node
def test_js_stock_flow_matches_python():
    out = run_js("""
        const out = { lean: {}, judge: null };
        for (const k of inp.ks) out.lean[k] = Swarm.stockFlow(inp.p, inp.deps, k);
        out.judge = Swarm.stockFlow(inp.p, inp.deps, 4, { falseAccept: inp.fa, falseReject: inp.fr });
        out.limitless = Swarm.stockFlow(inp.p, inp.deps, 4, { budget: inp.budget, board: true, mergeLimit: Infinity });
    """, p=[RATES[i] for i in IDS], deps=DEPS, ks=list(export_explorable.KS), budget=swarm.budget(),
                 fa=JUDGE["false_accept"], fr=JUDGE["false_reject"])
    keys = ("round", "agent_steps", "open", "ready", "proved", "wrong")
    for k in export_explorable.KS:
        py, js = dynamics.stock_flow(RATES, k), out["lean"][str(k)]
        for key in keys:
            assert js[key] == pytest.approx(py[key], abs=1e-9), (k, key)
        assert js["holds"] == pytest.approx(py["proved"], abs=1e-9)        # with Lean, every chain holds
        # the curve slide 7 draws, which the results file keeps to three decimals
        assert js["proved"] == pytest.approx(A["dynamics"]["by_k"][str(k)]["model"]["proved"], abs=1e-3)
    py = dynamics.stock_flow(RATES, 4, false_accept=JUDGE["false_accept"], false_reject=JUDGE["false_reject"])
    for key in keys:
        assert out["judge"][key] == pytest.approx(py[key], abs=1e-9), key
    assert out["limitless"]["proved"] == out["lean"]["4"]["proved"]        # "no limit" changes nothing
    assert max(out["limitless"]["waiting"]) == 0


@node
def test_js_board_and_front_match_python():
    cases = [(set(), {}, 8), ({"N01", "N15"}, {"N02": 3, "N04": 1}, 5), ({"N15"}, {"N01": 2}, 20),
             (set(IDS[:12]), {i: n % 4 for n, i in enumerate(IDS)}, 3)]
    out = run_js("""
        const out = inp.cases.map((c) => {
          const ready = Swarm.readyFront(inp.deps, c.done);
          return { ready, picks: Swarm.claim(ready, c.attempts, c.k) };
        });
    """, deps=DEPS, cases=[{"done": [i in lib for i in IDS], "attempts": [att.get(i, 0) for i in IDS], "k": k}
                           for lib, att, k in cases])
    for (lib, att, k), js in zip(cases, out):
        ready = swarm.ready_front(lib)
        assert [IDS[i] for i in js["ready"]] == ready
        assert [IDS[i] for i in js["picks"]] == swarm.claim(ready, att, k)


@node
def test_js_dice_agree_with_the_model_and_the_python_dice():
    out = run_js("""
        const out = {};
        for (const k of inp.ks) out[k] = Swarm.dice(inp.p, inp.deps, k, {}, 1500, 36 + k, Math.ceil(inp.budget / k));
    """, p=[RATES[i] for i in IDS], deps=DEPS, ks=list(export_explorable.KS), budget=swarm.budget())
    for k in export_explorable.KS:
        ours, theirs = out[str(k)], A["dynamics"]["by_k"][str(k)]
        assert len(ours["mean"]) == len(theirs["dice"]["mean"])
        assert ours["mean"][-1] == pytest.approx(theirs["dice_final_mean"], abs=0.35)
        assert ours["p05"][-1] == pytest.approx(theirs["dice_final_p05_p95"][0], abs=1)
        assert ours["p95"][-1] == pytest.approx(theirs["dice_final_p05_p95"][1], abs=1)


@node
def test_js_knobs_beyond_the_module_behave():
    """The reader's what-ifs: not measured, but they must do what their labels say."""
    out = run_js("""
        const strong = Swarm.lift(inp.p, 1, 0.9), same = Swarm.lift(inp.p, 0, 0.9);
        const end = (m) => m.proved[m.proved.length - 1];
        const run = (k, opts) => Swarm.stockFlow(strong, inp.deps, k, opts);
        const judged = run(8, { falseAccept: 0.1, falseReject: 0 });
        const queued = run(8, { mergeLimit: 1 });
        const played = Swarm.play(strong, inp.deps, 8, { falseAccept: 0.3, falseReject: 0.1, mergeLimit: 2 }, Swarm.rng(7));
        const out = {
          same, strongMin: Math.min(...strong), rounds: [1, 8, 32].map((k) => run(k, { budget: 1e6 }).round.length - 1),
          boardOn: end(run(4, { budget: 40 })), boardOff: end(run(4, { budget: 40, board: false })),
          judged: [end(judged), judged.holds[judged.holds.length - 1], judged.wrong[judged.wrong.length - 1]],
          queued: [Math.max(...queued.waiting), queued.round.length, run(8).round.length],
          sums: queued.open.map((o, t) => o + queued.ready[t] + queued.waiting[t] + queued.proved[t]),
          played: { library: played.curve[played.curve.length - 1], merged: played.rows.map((r) => r.merged.length),
                    holds: played.holds[played.holds.length - 1], chain: played.chain.filter(Boolean).length },
        };
    """, p=[RATES[i] for i in IDS], deps=DEPS)
    assert out["same"] == [RATES[i] for i in IDS] and out["strongMin"] >= 0.9 - 1e-12
    assert min(out["rounds"]) >= 9 and out["rounds"][0] > out["rounds"][1]      # the blueprint is 9 lemmas deep
    assert out["boardOff"] < out["boardOn"]                                     # blind agents collide
    library, holds, wrong = out["judged"]
    assert holds < library and wrong > 0 and holds <= library - wrong + 1e-9    # a wrong lemma hollows what leans on it
    worst, rounds_queued, rounds_free = out["queued"]
    assert worst > 1 and rounds_queued > rounds_free                            # proofs pile up, and the run takes longer
    assert out["sums"] == pytest.approx([len(IDS)] * len(out["sums"]), abs=1e-9)
    assert max(out["played"]["merged"]) <= 2 and out["played"]["holds"] == out["played"]["chain"] <= out["played"]["library"]


# ---- the quiz ---------------------------------------------------------------------------------

def test_quiz():
    quiz = json.loads((COURSE / "quizzes" / "36.json").read_text())
    assert quiz["id"] == "ml-course-36" and quiz["title"]
    qs = quiz["questions"]
    assert len(qs) == 10 and len({q["id"] for q in qs}) == 10
    for q in qs:
        assert set(q) == {"id", "kind", "topic", "text", "options", "answer", "explain"}
        assert q["kind"] == "single" and len(q["options"]) == 4 and len(set(q["options"])) == 4
        assert 0 <= q["answer"] < 4 and "ection" in q["explain"]               # the explanation names its section
    answers = [q["answer"] for q in qs]
    assert set(answers) == {0, 1, 2, 3} and max(answers.count(a) for a in range(4)) <= 3
    longest = sum(len(q["options"][q["answer"]]) == max(map(len, q["options"])) for q in qs)
    assert longest <= 4                                                         # the right answer is not the long one
    page = (COURSE / "quizzes" / "36.html").read_text()
    assert 'src="36.json"' in page and 'QUIZ_ID = "36"' in page
    assert "http" not in re.sub(r'<a href="[^"]*"', "", page)
