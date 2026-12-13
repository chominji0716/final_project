"""Experiment 5 — human-like AI (EASY / NORMAL / HARD) vs. the Research Solver.

Hidden words: the 314 game candidates, split ONCE (seed 2026) into a tuning set (114)
and a final test set (200). Temperatures are tuned on the tuning set only; every number
reported in results/ comes from the test set.

Hints come from an evaluation setter that is independent of the bots: it plays like a
person — 1~3 indirect hints (neighbour rank 10~60) and then closer hints (rank 0~20)
until one reaches 95 %, for up to 3 phases. Shown similarities are the real game scores.

Measured (test set, several seeds):
  * Top-1 (the answer actually submitted), Top-5 / Top-10 of the bot's ranking after k hints
  * game-rule success: correct after phase 1 / 2 / 3 (wrong answers are revealed and excluded)
  * how related the WRONG answers are to the hidden word (game score, vs. random nouns)
  * decision time, answer diversity of 5 independent bots on identical hints
  * AI-vs-AI full games (EASY vs NORMAL vs HARD) with the real game engine
There is no human play data yet, so nothing here claims "human-level"; the targets below
are design assumptions to be re-calibrated after play-testing.

    python src/experiments/exp_human_bot.py            (about 15~25 minutes)
    python src/experiments/exp_human_bot.py --quick    (fewer words/seeds, for a smoke test)
"""
import csv
import json
import random
import statistics
import sys
import time

from common import DATA, RESULTS, save_json  # noqa: I001  (sets sys.path first)
import bot
from game import HIT_THRESHOLD, MAX_HINT_PHASES, MAX_HINTS_PER_PHASE, Game, Stage
from research_solver import ResearchSolver
from similarity import SimilarityEngine
from svgplot import Chart, bar_chart

QUICK = "--quick" in sys.argv
SPLIT_SEED = 2026
N_TUNE = 114
TEST_SEEDS = [1, 2, 3] if QUICK else [11, 12, 13, 14, 15]
RESEARCH_SEEDS = TEST_SEEDS[:1] if QUICK else TEST_SEEDS[:2]
TEST_LIMIT = 40 if QUICK else 200
TUNE_LIMIT = 30 if QUICK else N_TUNE
PREFIXES = [1, 2, 3, 4, 5, 6]
DIVERSITY_WORDS = 20 if QUICK else 60
TOURNAMENT_GAMES = 4 if QUICK else 24
# design assumptions (NOT measured on humans): share of hidden words a bot solves within 3 phases
TARGET_SUCCESS = {"easy": 0.25, "normal": 0.45, "hard": 0.6}
TEMPERATURE_GRID = {"easy": [0.04, 0.08, 0.12, 0.2], "normal": [0.02, 0.04, 0.07, 0.12],
                    "hard": [0.01, 0.02, 0.04, 0.07]}
LEVELS = list(bot.LEVELS)
NAMES = {"easy": "EASY", "normal": "NORMAL", "hard": "HARD", "research": "Research Solver"}


# ---------------------------------------------------------------- evaluation setter
def make_turn(sim, hidden, rng):
    """Hints of one hidden word, split into phases exactly like the game rules."""
    neigh = [w for w, _ in sim.neighbors[hidden] if sim.has(w) and hidden not in w and w not in hidden]
    used, phases = set(), []
    for phase in range(MAX_HINT_PHASES):
        hints = []
        n_ind = rng.randint(1, 3) - (1 if phase else 0)
        while len(hints) < MAX_HINTS_PER_PHASE:
            lo, hi = (10, 60) if len(hints) < n_ind else (0, 20)
            pool = [w for w in neigh[lo:hi] if w not in used] or [w for w in neigh if w not in used]
            if not pool:
                break
            w = rng.choice(pool)
            used.add(w)
            s = sim.score(hidden, w)
            hints.append((w, s))
            if s >= HIT_THRESHOLD:
                break
        phases.append(hints)
    return phases


# ---------------------------------------------------------------- players under test
class HumanBotPlayer:
    def __init__(self, level, sim, profiles, rng):
        assoc = bot.shared_associator(sim, profiles)
        self.g = bot.HumanLikeGuesser(assoc, profiles[level])
        self.rng = rng

    def ranking(self, hints, wrong=()):
        info = bot.PublicInfo(tuple(hints), 1, 1, 1, False, frozenset(wrong))
        return [c for c, _ in self.g.rank(info)]

    def answer(self, hints, wrong, phase, pieces, piece_used):
        info = bot.PublicInfo(tuple(hints), phase, 1, pieces, piece_used, frozenset(wrong))
        return self.g.decide(info, self.rng)[0]


class ResearchPlayer:
    def __init__(self, solver):
        self.s = solver

    def ranking(self, hints, wrong=()):
        return self.s.rank(hints, exclude=wrong)

    def answer(self, hints, wrong, phase, pieces, piece_used):
        r = self.ranking(hints, wrong) or ["모름"]
        words = r[:1]
        if pieces > 0 and not piece_used and phase >= 2 and len(r) > 1:
            words.append(r[1])
        return words


def play_turn(player, phases):
    """Game rules for one guesser: guess after every phase; revealed wrong answers are
    known afterwards. Returns (phase solved or None, wrong answers, pieces used)."""
    hints, wrong, pieces, piece_used = [], set(), 1, False
    for phase, ph in enumerate(phases, start=1):
        hints += ph
        words = player.answer(hints, wrong, phase, pieces, piece_used)
        if len(words) == 2:
            pieces, piece_used = pieces - 1, True
        hidden_hit = [w for w in words if w == TURN_HIDDEN[0]]
        if hidden_hit:
            return phase, wrong, int(piece_used)
        wrong |= set(words)
    return None, wrong, int(piece_used)


TURN_HIDDEN = [None]       # current hidden word, only for checking answers (never passed to players)


def evaluate(player_factory, words, sim, seeds, with_prefix=True):
    rows = {"prefix": {k: {"top1": [], "top5": [], "top10": []} for k in PREFIXES},
            "solved_by_phase": [], "wrong_scores": [], "wrong_cos": [], "ms": [], "pieces": []}
    for seed in seeds:
        rng = random.Random(seed)
        player = player_factory(random.Random(seed * 7919))
        for hidden in words:
            phases = make_turn(sim, hidden, random.Random(hash((seed, hidden)) & 0xffffffff))
            TURN_HIDDEN[0] = hidden
            flat = [h for ph in phases for h in ph]
            if with_prefix:
                for k in PREFIXES:
                    if len(flat) < k:
                        continue
                    t0 = time.perf_counter()
                    rank = player.ranking(flat[:k])
                    ans = player.answer(flat[:k], (), 1, 0, False)[0]
                    rows["ms"].append(1000 * (time.perf_counter() - t0))
                    p = rows["prefix"][k]
                    p["top1"].append(ans == hidden)
                    p["top5"].append(hidden in rank[:5])
                    p["top10"].append(hidden in rank[:10])
            solved, wrong, used = play_turn(player, phases)
            rows["solved_by_phase"].append(solved)
            rows["pieces"].append(used)
            for w in wrong:
                if sim.has(w) and w != hidden:
                    rows["wrong_scores"].append(sim.score(hidden, w))
                    rows["wrong_cos"].append(sim.cosine(hidden, w))
        del rng
    return rows


def summarize(rows):
    n = len(rows["solved_by_phase"])
    out = {"turns": n,
           "solved_phase1": sum(s == 1 for s in rows["solved_by_phase"]) / n,
           "solved_by_phase2": sum(s is not None and s <= 2 for s in rows["solved_by_phase"]) / n,
           "solved_by_phase3": sum(s is not None for s in rows["solved_by_phase"]) / n,
           "piece_use_rate": statistics.mean(rows["pieces"]),
           "wrong_answer_mean_score": statistics.mean(rows["wrong_scores"]) if rows["wrong_scores"] else None,
           "wrong_answer_mean_cos": statistics.mean(rows["wrong_cos"]) if rows["wrong_cos"] else None,
           "mean_decision_ms": statistics.mean(rows["ms"]) if rows["ms"] else None,
           "by_hints": {}}
    for k, p in rows["prefix"].items():
        if p["top1"]:
            out["by_hints"][k] = {m: statistics.mean(v) for m, v in p.items()} | {"n": len(p["top1"])}
    if out["by_hints"]:
        three_plus = [k for k in out["by_hints"] if k >= 3]
        out["top1_3plus"] = statistics.mean(out["by_hints"][k]["top1"] for k in three_plus)
    return out


# ---------------------------------------------------------------- extra measurements
def diversity(level, sim, profiles, words, seed=99):
    """5 independent bots of the same level answer the same 3 hints."""
    distinct, all_same = [], 0
    bots = [HumanBotPlayer(level, sim, profiles, random.Random(seed + i)) for i in range(5)]
    for hidden in words:
        phases = make_turn(sim, hidden, random.Random(hash(hidden) & 0xffff))
        flat = [h for ph in phases for h in ph][:3]
        answers = [b.answer(flat, (), 1, 0, False)[0] for b in bots]
        distinct.append(len(set(answers)))
        all_same += len(set(answers)) == 1
    return {"mean_distinct_of_5": statistics.mean(distinct), "all_identical_rate": all_same / len(words)}


def gajami_case(sim, profiles, solver):
    hints = [("가자미", sim.score("돌고래", "가자미"))]
    out = {"hidden": "돌고래", "hints": hints}
    for lv in LEVELS:
        g = bot.HumanLikeGuesser(bot.shared_associator(sim, profiles), profiles[lv])
        info = bot.PublicInfo(tuple(hints), 1, 1, 0, False)
        dist = dict(g.distribution(g.rank(info), 1))
        rng = random.Random(5)
        answers = [g.decide(info, rng)[0][0] for _ in range(200)]
        out[lv] = {"p_dolphin": round(dist.get("돌고래", 0.0), 4),
                   "sampled_dolphin_rate": answers.count("돌고래") / 200,
                   "most_common": [w for w, _ in __import__("collections").Counter(answers).most_common(5)]}
    r = solver.rank(hints)
    out["research_rank_of_dolphin"] = r.index("돌고래") + 1 if "돌고래" in r else None
    out["research_top5"] = r[:5]
    return out


def tournament(sim, profiles, games):
    """EASY vs NORMAL vs HARD with the real Game engine (instant bots, simulated clock)."""
    wins = {lv: 0.0 for lv in LEVELS}
    scores = {lv: [] for lv in LEVELS}
    for gi in range(games):
        g = Game(sim, rng=random.Random(500 + gi))
        order = LEVELS[gi % 3:] + LEVELS[:gi % 3]          # rotate seats
        brains = []
        for i, lv in enumerate(order):
            pid = f"{lv}"
            g.add_player(pid, NAMES[lv], is_bot=True)
            brains.append(bot.BotBrain(pid, sim, level=lv, rng=random.Random(1000 * gi + i), instant=True,
                                       profiles=profiles))
        g.update_settings(order[0], {"hint_seconds": 60, "guess_seconds": 30, "reveal_seconds": 3})
        g.start(order[0], 0.0)
        now = 0.0
        while g.stage != Stage.FINISHED:
            changed = False
            for b in brains:
                changed |= b.step(g, now)
            if not changed:
                now += 1.0
                g.tick(now)
        top = max(p.score for p in g.players.values())
        winners = [p.pid for p in g.players.values() if p.score == top]
        for pid in winners:
            wins[pid] += 1 / len(winners)
        for p in g.players.values():
            scores[p.pid].append(p.score)
    return {lv: {"win_rate": wins[lv] / games, "mean_score": statistics.mean(scores[lv]),
                 "scores": scores[lv]} for lv in LEVELS}


# ---------------------------------------------------------------- main
def main():
    t_start = time.time()
    sim = SimilarityEngine(DATA)
    words = sorted(sim.hidden_candidates)
    random.Random(SPLIT_SEED).shuffle(words)
    tune, test = words[:N_TUNE][:TUNE_LIMIT], words[N_TUNE:][:TEST_LIMIT]
    base = bot.load_profiles()

    # 1) tuning: pick each level's temperature on the tuning split only
    tuning = {}
    chosen = {}
    for lv in LEVELS:
        tuning[lv] = []
        for t in TEMPERATURE_GRID[lv]:
            prof = {k: dict(v) for k, v in base.items()}
            prof[lv]["temperature"] = t
            rows = evaluate(lambda r, lv=lv, prof=prof: HumanBotPlayer(lv, sim, prof, r), tune, sim,
                            seeds=[101], with_prefix=False)
            s = summarize(rows)["solved_by_phase3"]
            tuning[lv].append({"temperature": t, "solved_by_phase3": s})
            print(f"tune {lv} T={t}: {s:.3f}", flush=True)
        best = min(tuning[lv], key=lambda r: abs(r["solved_by_phase3"] - TARGET_SUCCESS[lv]))
        chosen[lv] = best["temperature"]
    save_json("human_bot_tuning.json", {"split_seed": SPLIT_SEED, "tuning_words": tune,
                                        "target_success_assumption": TARGET_SUCCESS,
                                        "grid": tuning, "chosen_temperature": chosen})
    profiles = {k: dict(v) for k, v in base.items()}
    for lv in LEVELS:
        profiles[lv]["temperature"] = chosen[lv]
    if not QUICK:          # write tuned values back so the game uses them
        raw = json.loads((DATA / "bot_profiles.json").read_text(encoding="utf-8"))
        for lv in LEVELS:
            raw[lv]["temperature"] = chosen[lv]
        (DATA / "bot_profiles.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
                                                encoding="utf-8")

    # 2) final evaluation on the held-out test split
    summary = {}
    for lv in LEVELS:
        rows = evaluate(lambda r, lv=lv: HumanBotPlayer(lv, sim, profiles, r), test, sim, TEST_SEEDS)
        summary[lv] = summarize(rows)
        print(lv, {k: v for k, v in summary[lv].items() if k != "by_hints"}, flush=True)
    solver = ResearchSolver(sim)
    rows = evaluate(lambda r: ResearchPlayer(solver), test, sim, RESEARCH_SEEDS)
    summary["research"] = summarize(rows)
    print("research", {k: v for k, v in summary["research"].items() if k != "by_hints"}, flush=True)

    # random-noun baseline for "how related are wrong answers"
    pool = bot.shared_associator(sim, profiles).pool
    rng = random.Random(3)
    pairs = [(h, rng.choice(pool)) for h in test for _ in range(3)]
    baseline = statistics.mean(sim.score(h, w) for h, w in pairs)
    baseline_cos = statistics.mean(sim.cosine(h, w) for h, w in pairs)

    div = {lv: diversity(lv, sim, profiles, test[:DIVERSITY_WORDS]) for lv in LEVELS}
    case = gajami_case(sim, profiles, solver)
    tour = tournament(sim, profiles, TOURNAMENT_GAMES)
    print("diversity", div, "\ngajami", case, "\ntournament", {k: (v["win_rate"], v["mean_score"]) for k, v in tour.items()})

    save_json("human_bot_metrics.json", {
        "test_words": len(test), "seeds": TEST_SEEDS, "research_seeds": RESEARCH_SEEDS,
        "temperatures": chosen, "summary": summary, "random_noun_mean_score": baseline,
        "random_noun_mean_cos": baseline_cos,
        "diversity": div, "gajami_case": case,
        "tournament": {k: {kk: vv for kk, vv in v.items() if kk != "scores"} for k, v in tour.items()},
        "human_comparison": "no human play data yet — to be measured in play-tests",
        "seconds": round(time.time() - t_start)})
    save_json("human_bot_tournament.json", tour)
    with open(RESULTS / "human_bot_by_hints.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["bot", "hints", "top1", "top5", "top10", "n"])
        for name, s in summary.items():
            for k, v in s["by_hints"].items():
                w.writerow([NAMES[name], k, f"{v['top1']:.4f}", f"{v['top5']:.4f}", f"{v['top10']:.4f}", v["n"]])

    # figures
    order = LEVELS + ["research"]
    ch = Chart("공개된 힌트 수에 따른 Top-1 정답률 (실제 제출 답안)", "공개된 힌트 수 k [개]", "Top-1 정답률 [%]",
               xlim=(1, PREFIXES[-1]), ylim=(0, 100), legend="tl")
    for name in order:
        bh = summary[name]["by_hints"]
        ks = sorted(bh)
        ch.line(ks, [100 * bh[k]["top1"] for k in ks], NAMES[name], markers=True,
                dash="6 4" if name == "research" else None)
    ch.note(f"테스트 히든 워드 {len(test)}개 × 시드 {len(TEST_SEEDS)}개 (Research Solver {len(RESEARCH_SEEDS)}개)")
    ch.save(RESULTS / "human_bot_top1_by_hints.svg")

    bar_chart(RESULTS / "human_bot_game_success.svg", "게임 규칙대로 진행했을 때 차수별 누적 정답률",
              [NAMES[n] for n in order],
              [("1차 힌트 후", [100 * summary[n]["solved_phase1"] for n in order]),
               ("2차까지", [100 * summary[n]["solved_by_phase2"] for n in order]),
               ("3차까지", [100 * summary[n]["solved_by_phase3"] for n in order])],
              "누적 정답률 [%]", ylim=(0, 100))
    bar_chart(RESULTS / "human_bot_wrong_relatedness.svg", "오답과 히든 워드의 유사도 (게임 점수 기준)",
              [NAMES[n] for n in order] + ["무작위 명사"],
              [("오답의 평균 유사도", [summary[n]["wrong_answer_mean_score"] or 0 for n in order] + [baseline])],
              "평균 유사도 [%]", ylim=(0, 100))
    bar_chart(RESULTS / "human_bot_tournament.svg", f"AI끼리 대국 {TOURNAMENT_GAMES}판 (EASY vs NORMAL vs HARD)",
              [NAMES[lv] for lv in LEVELS],
              [("평균 점수", [tour[lv]["mean_score"] for lv in LEVELS]),
               ("승률 ×10", [10 * tour[lv]["win_rate"] for lv in LEVELS])], "점수 [점] / 승률 [×10]")
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
