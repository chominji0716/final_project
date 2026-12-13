"""Unit tests for the human-like AI player (src/bot.py).

    python -m unittest discover -s tests
"""
import collections
import random
import statistics
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import bot  # noqa: E402
from game import Game, Stage  # noqa: E402
from research_solver import ResearchSolver  # noqa: E402
from similarity import SimilarityEngine  # noqa: E402

SIM = SimilarityEngine(ROOT / "data")
PROFILES = bot.load_profiles()


class GuardedSim:
    """Exposes word knowledge only; touching any game-internal part fails the test."""
    FORBIDDEN = {"score", "to_score", "zscore", "top_similar", "neighbors", "hidden_candidates", "calibration"}

    def __init__(self, sim):
        self._sim = sim

    def __getattr__(self, name):
        if name in self.FORBIDDEN:
            raise AssertionError(f"guesser used game-internal '{name}'")
        return getattr(self._sim, name)


def guarded_guesser(level):
    assoc = bot.Associator(GuardedSim(SIM), 40000, PROFILES[level]["hub_correction"],
                           PROFILES[level]["spelling_penalty"])
    return bot.HumanLikeGuesser(assoc, PROFILES[level])


def info(hints, **kw):
    base = dict(phase=1, round_no=1, my_pieces=1, piece_used=False)
    base.update(kw)
    return bot.PublicInfo(hints=tuple(hints), **base)


GAJAMI = [("가자미", 96.0)]
SEA = [("가자미", 96.0), ("포유류", 97.4), ("바다", 95.6)]


class PublicInformationOnly(unittest.TestCase):
    def test_public_info_has_no_private_fields(self):
        fields = set(bot.PublicInfo.__dataclass_fields__)
        self.assertEqual(fields, {"hints", "phase", "round_no", "my_pieces", "piece_used", "revealed_wrong"})

    def test_guesser_never_touches_scoring_or_candidate_list(self):
        for level in bot.LEVELS:
            g = guarded_guesser(level)
            words, _ = g.decide(info(SEA), random.Random(0))
            self.assertTrue(words)

    def test_public_info_from_game_hides_hidden_word(self):
        g = make_game(["easy", "normal"])
        run_until(g, lambda: g.stage == Stage.GUESS)
        guesser = next(p for p in g.players.values() if p.pid != g.setter.pid)
        pub = bot.public_info(g, guesser.pid)
        self.assertNotIn(g.setter.hidden, repr(pub))


class Association(unittest.TestCase):
    def test_single_hint_gives_related_everyday_words(self):
        g = guarded_guesser("normal")
        top = [c for c, _ in g.rank(info(GAJAMI))[:15]]
        self.assertTrue({"생선", "물고기", "갈치", "고등어", "오징어", "해산물"} & set(top), top)

    def test_one_hint_does_not_jump_to_a_specific_answer(self):
        """'가자미 96%' alone should not make the bot sure it is '돌고래'."""
        for level in bot.LEVELS:
            g = guarded_guesser(level)
            rng = random.Random(1)
            answers = [g.decide(info(GAJAMI), rng)[0][0] for _ in range(60)]
            self.assertLess(answers.count("돌고래") / 60, 0.2, level)

    def test_more_hints_narrow_the_candidates(self):
        g = guarded_guesser("normal")
        one = g.distribution(g.rank(info(GAJAMI)), 1)
        three = g.distribution(g.rank(info(SEA)), 3)
        self.assertGreater(three[0][1], one[0][1])          # higher confidence with more hints
        self.assertIn("돌고래", [c for c, _ in three[:5]])

    def test_far_hints_count_against_related_words(self):
        hard = guarded_guesser("hard")
        near = dict(hard.rank(info([("가자미", 96.0)])))
        mixed = dict(hard.rank(info([("가자미", 96.0), ("생선", 40.0)])))
        self.assertLess(mixed.get("고등어", -9), near["고등어"])

    def test_spelling_only_matches_are_penalised(self):
        self.assertEqual(bot.spelling_overlap("북", "북진"), 1.0)
        self.assertEqual(bot.spelling_overlap("바다", "바람"), 0.5)
        assoc = bot.shared_associator(SIM, PROFILES)
        self.assertLess(assoc.relatedness("북", "북진"), SIM.cosine("북", "북진"))

    def test_wrong_answers_are_still_related(self):
        g = guarded_guesser("easy")
        rng = random.Random(3)
        answers = {g.decide(info(SEA), rng)[0][0] for _ in range(30)}
        rel = statistics.mean(SIM.cosine("바다", a) for a in answers)
        pool = bot.shared_associator(SIM, PROFILES).pool
        baseline = statistics.mean(SIM.cosine("바다", w) for w in random.Random(0).sample(pool, 200))
        self.assertGreater(rel, baseline + 0.1)


class Decisions(unittest.TestCase):
    def test_does_not_repeat_hints_or_revealed_wrong_answers(self):
        g = guarded_guesser("hard")
        first = [c for c, _ in g.rank(info(GAJAMI))[:5]]
        again = [c for c, _ in g.rank(info(GAJAMI, revealed_wrong=frozenset(first)))]
        self.assertFalse(set(first) & set(again))
        self.assertNotIn("가자미", again)

    def test_same_seed_same_answer_different_seeds_vary(self):
        g = guarded_guesser("normal")
        a = [g.decide(info(GAJAMI), random.Random(7))[0][0] for _ in range(3)]
        self.assertEqual(len(set(a)), 1)
        many = {g.decide(info(GAJAMI), random.Random(s))[0][0] for s in range(30)}
        self.assertGreater(len(many), 2)

    def test_piece_rules(self):
        g = guarded_guesser("hard")
        for kw in (dict(my_pieces=0), dict(piece_used=True)):
            for s in range(20):
                words, _ = g.decide(info(GAJAMI, phase=3, **kw), random.Random(s))
                self.assertEqual(len(words), 1)
        two = [g.decide(info(GAJAMI, phase=3, my_pieces=2), random.Random(s))[0] for s in range(20)]
        for words in two:
            self.assertLessEqual(len(words), 2)
            self.assertEqual(len(set(words)), len(words))

    def test_difficulty_profiles_are_ordered(self):
        e, n, h = (PROFILES[lv] for lv in bot.LEVELS)
        self.assertLess(e["assoc_per_hint"], n["assoc_per_hint"])
        self.assertLess(n["assoc_per_hint"], h["assoc_per_hint"])
        self.assertGreater(e["temperature"], h["temperature"])
        self.assertLess(e["hint_memory"], h["hint_memory"])


class Setter(unittest.TestCase):
    def test_setter_hints_are_valid_and_not_spelling_copies(self):
        assoc = bot.shared_associator(SIM, PROFILES)
        for level in bot.LEVELS:
            s = bot.HumanLikeSetter(assoc, PROFILES[level])
            rng = random.Random(0)
            shown = set()
            for i in range(6):
                w = s.pick("수박", shown, 3, i, rng)
                self.assertTrue(SIM.has(w))
                self.assertNotIn(w, shown)
                self.assertEqual(bot.spelling_overlap("수박", w), 0.0)
                shown.add(w)


def make_game(levels, seed=0):
    g = Game(SIM, rng=random.Random(seed))
    brains = []
    for i, lv in enumerate(levels):
        pid = f"b{i}"
        g.add_player(pid, f"봇{i}", is_bot=True)
        brains.append(bot.BotBrain(pid, SIM, level=lv, rng=random.Random(seed * 10 + i), instant=True))
    g.update_settings("b0", {"hint_seconds": 60, "guess_seconds": 30, "reveal_seconds": 3})
    g.start("b0", 0.0)
    g._brains = brains
    return g


def run_until(g, cond, limit=5000):
    now = 0.0
    for _ in range(limit):
        if cond():
            return now
        changed = False
        for b in g._brains:
            changed |= b.step(g, now)
        if not changed:
            now += 1.0
            g.tick(now)
    raise AssertionError(f"stuck at {g.stage}")


class FullGame(unittest.TestCase):
    def test_bots_of_all_levels_finish_a_game_with_normal_rules(self):
        g = make_game(["easy", "normal", "hard"], seed=4)
        run_until(g, lambda: g.stage == Stage.FINISHED)
        self.assertEqual(len(g.history), 6)                  # 2 rounds x 3 setters
        for t in g.history:
            self.assertLessEqual(len([h for h in t["hints"] if h["by"] == "setter"]), 30)
        counts = collections.Counter(len(t["correct"]) for t in g.history)
        self.assertTrue(counts)

    def test_instant_flag_and_thinking_delay(self):
        brain = bot.BotBrain("x", SIM, level="normal", rng=random.Random(0))
        self.assertFalse(brain._ready("k", 0.0, 5.0))
        self.assertTrue(brain._ready("k", 5.0, 5.0))
        fast = bot.BotBrain("y", SIM, level="normal", instant=True)
        self.assertTrue(fast._ready("k", 0.0, 5.0))


class ResearchSolverKept(unittest.TestCase):
    def test_research_solver_still_inverts_scores(self):
        solver = ResearchSolver(SIM)
        hints = [(h, SIM.score("바다", h)) for h in ("파도", "해변", "섬")]
        self.assertIn("바다", solver.rank(hints)[:10])


if __name__ == "__main__":
    unittest.main()
