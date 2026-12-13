"""Experiment 3 — how well does the least-squares Research Solver find the hidden word?
(This was the in-game bot before; it is now research-only. See exp_human_bot.py.)

For a hidden word and the first k revealed hints, the bot ranks ~8,000 candidate
nouns by squared error between predicted and shown similarity (src/bot.py).
We record whether the hidden word is the top-1 guess / inside the top 10.

  (1) broadcast hints, broadcast similarity values (the bot sees another AI's numbers)
  (2) broadcast hints, our engine's similarity values (consistent model)
  (3) self-play: our bot gives the hints (1~2 medium hints, then one >= 95 hint)
Baseline: a random guess from the same candidate list.

    python src/experiments/exp_bot.py            (about 5 minutes)
    python src/experiments/exp_bot.py --replot   (redraw the figure from results/bot_accuracy.json)
"""
import json
import random
import sys

from common import DATA, RESULTS, load_broadcast, save_json  # noqa: I001  (sets sys.path first)
from game import HIT_THRESHOLD
from research_solver import ResearchSolver as GuessModel
from similarity import SimilarityEngine
from svgplot import Chart

MID_BAND = (80.0, HIT_THRESHOLD)       # the old bot setter's "medium hint" range
MAX_K = 6
TOP = 10
SEED = 11


def hit_curve(model, cases):
    """cases: list of (hidden, [(hint, shown score), ...]). Returns per-k top1/top10 rates."""
    curve = []
    for k in range(1, MAX_K + 1):
        top1 = top10 = 0
        for hidden, hints in cases:
            ranked = model.rank(hints[:k])
            top1 += ranked[:1] == [hidden]
            top10 += hidden in ranked[:TOP]
        curve.append({"k": k, "top1": top1 / len(cases), "top10": top10 / len(cases), "n": len(cases)})
    return curve


def broadcast_cases(sim, use_our_scores):
    cases = []
    for rnd in load_broadcast()["rounds"]:
        for turn in rnd["turns"]:
            hidden = turn["word"]
            hints = [(h, s) for ph in turn["phases"] for h, s in ph["hints"] if sim.has(h)]
            if not sim.has(hidden) or not hints:
                continue
            if use_our_scores:
                hints = [(h, sim.score(hidden, h)) for h, _ in hints]
            cases.append((hidden, hints))
    return cases


def selfplay_cases(sim, rng):
    cases = []
    for hidden in sim.hidden_candidates:
        scored = [(w, sim.to_score(hidden, c)) for w, c in sim.neighbors[hidden] if sim.has(w)]
        mid = [x for x in scored if MID_BAND[0] <= x[1] < MID_BAND[1]]
        strong = [x for x in scored if x[1] >= HIT_THRESHOLD]
        hints = rng.sample(mid, min(len(mid), rng.randint(1, 2))) + strong[-1:]
        # later phases: more medium hints, as a stubborn setter would give
        hints += [x for x in rng.sample(mid, min(len(mid), MAX_K)) if x not in hints]
        cases.append((hidden, [(w, round(s, 1)) for w, s in hints[:MAX_K]]))
    return cases


def plot(curves, cases, baseline):
    ch = Chart("AI 추리 봇: 공개된 힌트 수에 따른 정답 적중률", "공개된 힌트 수 k [개]", "정답이 상위 10개 후보에 든 비율 [%]",
               xlim=(1, MAX_K), ylim=(0, 100), legend="mr")
    for name, curve in curves.items():
        ch.line([c["k"] for c in curve], [100 * c["top10"] for c in curve], f"{name} (n={cases[name]})", markers=True)
    ch.hline(100 * baseline, f"무작위 추측 ({100 * baseline:.2f}%)")
    ch.save(RESULTS / "bot_top10_accuracy.svg")


def main():
    if "--replot" in sys.argv:
        saved = json.loads((RESULTS / "bot_accuracy.json").read_text(encoding="utf-8"))
        plot(saved["curves"], saved["cases"], saved["random_top10"])
        return
    sim = SimilarityEngine(DATA)
    model = GuessModel(sim)
    rng = random.Random(SEED)
    candidates = set(model.candidates)
    sets = {
        "방송 힌트 + 방송 유사도": broadcast_cases(sim, use_our_scores=False),
        "방송 힌트 + 우리 엔진 유사도": broadcast_cases(sim, use_our_scores=True),
        "자체 대국 (AI 출제자)": selfplay_cases(sim, rng),
    }
    sets = {k: [c for c in v if c[0] in candidates] for k, v in sets.items()}
    curves = {}
    for name, cases in sets.items():
        curves[name] = hit_curve(model, cases)
        print(name, [(c["k"], round(c["top1"], 2), round(c["top10"], 2)) for c in curves[name]])
    baseline = TOP / len(model.candidates)
    save_json("bot_accuracy.json", {"candidates": len(model.candidates), "random_top10": baseline,
                                    "curves": curves, "cases": {k: len(v) for k, v in sets.items()}})

    plot(curves, {k: len(v) for k, v in sets.items()}, baseline)


if __name__ == "__main__":
    main()
