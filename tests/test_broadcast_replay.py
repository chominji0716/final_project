"""Replays the broadcast games through the rule engine and checks every score.

The broadcast similarity values are fed in through a fake similarity engine, so
this tests only the rules (phases, scoring, round-2 doubling, pieces).
Run:  python -m unittest discover -s tests
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from game import Game, GameError, Stage  # noqa: E402

BROADCAST = json.loads((ROOT / "data" / "broadcast_hidden_word.json").read_text(encoding="utf-8"))
FILLER = ["가", "나", "다", "라", "마"]


class TableSimilarity:
    """Returns the similarity values that were shown on the broadcast."""

    def __init__(self, rounds):
        self.table = {}
        for rnd in rounds:
            for turn in rnd["turns"]:
                for phase in turn["phases"]:
                    for hint, score in phase["hints"]:
                        self.table[(turn["word"], hint)] = score
        self.hidden_candidates = []

    def has(self, word):
        return True

    def score(self, hidden, hint):
        return self.table[(hidden, hint)]

    def top_similar(self, hidden, exclude=()):
        return None, 0.0


def play(rounds, start_pieces):
    """Play `rounds` (1 or 2 rounds of broadcast data) and return the Game."""
    names = BROADCAST["players"]
    words = {n: [] for n in names}
    for rnd in rounds:
        for turn in rnd["turns"]:
            words[turn["setter"]].append(turn["word"])
    envelopes = [(words[n] + FILLER)[:5] for n in names]
    order = {i + 1: [t["setter"] for t in rnd["turns"]] for i, rnd in enumerate(rounds)}

    game = Game(TableSimilarity(rounds), turn_order_fn=lambda r, pids: order[r],
                envelope_words=envelopes)
    now = 0.0
    for n in names:
        game.add_player(n, n, now=now)
    game.start(names[0], now)
    for n in names:
        game.players[n].pieces = start_pieces[n]
    for i, n in enumerate(names):
        game.pick_envelope(n, i, now)

    for r, rnd in enumerate(rounds, start=1):
        assert game.stage == Stage.WORD_SELECT and game.round_no == r
        for turn in rnd["turns"]:            # every setter picks this round's word
            game.choose_word(turn["setter"], turn["word"], now)
        for turn in rnd["turns"]:
            assert game.setter.name == turn["setter"]
            for phase in turn["phases"]:
                assert game.stage == Stage.HINT
                for hint, _ in phase["hints"]:
                    now += 1
                    game.submit_hint(turn["setter"], hint, now)
                assert game.stage == Stage.GUESS
                for p in names:
                    if p == turn["setter"]:
                        continue
                    guess = [turn["word"]] if p in phase["correct"] else ["오답"]
                    if p in phase["pieces"]:
                        guess.append("다른오답")
                    game.submit_guess(p, guess, now)
                assert game.stage == Stage.REVEAL
                assert sorted(game.last_reveal["correct"]) == sorted(phase["correct"])
                game.skip_reveal(now)
    return game


class BroadcastReplayTest(unittest.TestCase):
    def test_practice_round_scores(self):
        game = play(BROADCAST["rounds"][:1], {n: 0 for n in BROADCAST["players"]})
        scores = {p.name: p.score for p in game.players.values()}
        self.assertEqual(scores, BROADCAST["practice_result"])

    def test_main_game_scores_and_pieces(self):
        game = play(BROADCAST["rounds"][1:], BROADCAST["start_pieces"])
        self.assertEqual(game.stage, Stage.FINISHED)
        scores = {p.name: p.score for p in game.players.values()}
        self.assertEqual(scores, BROADCAST["final_result"])
        pieces = {p.name: p.pieces for p in game.players.values()}
        self.assertEqual(pieces, BROADCAST["final_pieces_before_reward"])
        self.assertEqual(game.ranking()[0]["name"], "장동민")

    def test_hint_rules(self):
        rounds = BROADCAST["rounds"][1:]
        sim = TableSimilarity(rounds)
        sim.table[("대기", "공기")] = 50.0
        game = Game(sim, turn_order_fn=lambda r, pids: ["a", "b"],
                    envelope_words=[["대기", "x", "y", "z", "w"], ["손님", "x", "y", "z", "w"]])
        game.add_player("a", "a")
        game.add_player("b", "b")
        game.start("a", 0)
        game.pick_envelope("a", 0, 0)
        game.pick_envelope("b", 1, 0)
        game.choose_word("a", "대기", 0)
        game.choose_word("b", "손님", 0)
        with self.assertRaises(GameError):
            game.submit_hint("b", "공기", 0)          # not the setter
        with self.assertRaises(GameError):
            game.submit_hint("a", "대기", 0)          # the hidden word itself
        with self.assertRaises(GameError):
            game.submit_hint("a", "air", 0)           # not Hangul
        game.submit_hint("a", "공기", 0)
        with self.assertRaises(GameError):
            game.submit_hint("a", "공기", 0)          # already shown
        self.assertEqual(game.stage, Stage.HINT)
        game.tick(10_000)                            # time out -> guess phase
        self.assertEqual(game.stage, Stage.GUESS)
        with self.assertRaises(GameError):
            game.submit_guess("b", ["하나", "둘", "셋"], 10_000)   # at most 2 words
        game.submit_guess("b", ["하나", "둘"], 10_000)          # uses the 1 starting piece
        self.assertEqual(game.players["b"].pieces, 0)
        self.assertEqual(game.stage, Stage.REVEAL)
        self.assertEqual(game.players["a"].score, 1)            # nobody correct: setter +1

    def test_setter_scores_each_phase_and_turn_ends_after_three(self):
        rounds = BROADCAST["rounds"][:1]           # 존박 '도로': nobody in phases 1, 2
        game = play(rounds, {n: 0 for n in BROADCAST["players"]})
        doro = [h for h in game.history if h["word"] == "도로"][0]
        self.assertEqual(doro["phases"], 3)


if __name__ == "__main__":
    unittest.main()
