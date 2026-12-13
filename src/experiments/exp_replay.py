"""Experiment 0 — rule check: replay the broadcast through the game engine.

Uses the same replay as etc/tests/test_broadcast_replay.py and writes the comparison of
final scores (broadcast vs. our engine) to results/.
    python src/experiments/exp_replay.py
"""
import sys

from common import ROOT, RESULTS, load_broadcast, save_json
from svgplot import bar_chart

sys.path.insert(0, str(ROOT / "etc" / "tests"))
from test_broadcast_replay import play  # noqa: E402


def main():
    b = load_broadcast()
    practice = play(b["rounds"][:1], {n: 0 for n in b["players"]})
    main_game = play(b["rounds"][1:], b["start_pieces"])
    ours = {p.name: p.score for p in main_game.players.values()}
    ours_practice = {p.name: p.score for p in practice.players.values()}
    pieces = {p.name: p.pieces for p in main_game.players.values()}
    match = sum(ours[n] == b["final_result"][n] for n in b["players"])
    match_p = sum(ours_practice[n] == b["practice_result"][n] for n in b["players"])
    match_pc = sum(pieces[n] == b["final_pieces_before_reward"][n] for n in b["players"])
    save_json("broadcast_replay.json", {
        "final_scores": {"broadcast": b["final_result"], "ours": ours, "match": f"{match}/6"},
        "practice_scores": {"broadcast": b["practice_result"], "ours": ours_practice, "match": f"{match_p}/6"},
        "pieces_left": {"broadcast": b["final_pieces_before_reward"], "ours": pieces, "match": f"{match_pc}/6"},
        "turns_replayed": len(practice.history) + len(main_game.history),
    })
    names = b["players"]
    bar_chart(RESULTS / "broadcast_replay_scores.svg", "방송 기록 재생: 최종 점수 비교 (1·2라운드)", names,
              [("방송 최종 점수", [b["final_result"][n] for n in names]),
               ("우리 엔진 재생 결과", [ours[n] for n in names])], "승점 [점]", colors=["#888888", "#c9a24f"])
    print(f"final {match}/6, practice {match_p}/6, pieces {match_pc}/6")


if __name__ == "__main__":
    main()
