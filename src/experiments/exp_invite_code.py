"""Experiment 2 — invite-code collisions vs the birthday problem (lecture 5, random).

A code is 6 characters from a 32-letter alphabet, so N = 32^6 ≈ 1.07e9 codes.
If n rooms draw codes independently, P(at least one collision) = 1 - prod_{k<n} (1 - k/N)
≈ 1 - exp(-n(n-1) / 2N). We draw n codes TRIALS times and count trials with a repeat.
(The server re-draws on a collision, so players never actually share a code.)

    python src/experiments/exp_invite_code.py
"""
import math
import random
import time

from common import RESULTS, save_json
from server import CODE_ALPHABET, CODE_LENGTH
from svgplot import Chart

N = len(CODE_ALPHABET) ** CODE_LENGTH
TRIALS = 1000
SIZES = [2000, 5000, 10000, 15000, 20000, 30000]
SEED = 2026


def theory(n):
    """Exact birthday-problem probability, computed in log space."""
    log_none = sum(math.log1p(-k / N) for k in range(n))
    return 1 - math.exp(log_none)


def draw_code(rng):
    # same distribution as server.new_invite_code: CODE_LENGTH independent letters
    return "".join(rng.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def simulate(n, rng, trials=TRIALS):
    hits = 0
    for _ in range(trials):
        seen = set()
        for _ in range(n):
            c = rng.randrange(N)          # one integer in [0, N) == one 6-letter code
            if c in seen:
                hits += 1
                break
            seen.add(c)
    return hits / trials


def main():
    rng = random.Random(SEED)
    sample = [draw_code(rng) for _ in range(20000)]
    letter_counts = {ch: 0 for ch in CODE_ALPHABET}
    for c in sample:
        for ch in c:
            letter_counts[ch] += 1
    expected = len(sample) * CODE_LENGTH / len(CODE_ALPHABET)
    chi2 = sum((v - expected) ** 2 / expected for v in letter_counts.values())

    rows = []
    t0 = time.time()
    for n in SIZES:
        p_sim = simulate(n, rng)
        p_th = theory(n)
        se = math.sqrt(p_th * (1 - p_th) / TRIALS)
        rows.append({"n": n, "simulated": p_sim, "theory": round(p_th, 5),
                     "diff_pp": round(100 * (p_sim - p_th), 2), "std_err_pp": round(100 * se, 2)})
        print(rows[-1])
    main_row = next(r for r in rows if r["n"] == 10000)
    save_json("invite_code_collision.json", {
        "alphabet": CODE_ALPHABET, "code_space": N, "trials_per_point": TRIALS, "rows": rows,
        "n10000": main_row, "letter_chi_square": round(chi2, 2), "chi_square_df": len(CODE_ALPHABET) - 1,
        "seconds": round(time.time() - t0, 1)})

    ch = Chart("초대코드 충돌 확률: 시뮬레이션 vs 생일 문제 이론", "동시에 만든 방(코드) 수 n [개]", "충돌이 1번 이상 날 확률 [%]",
               xlim=(0, 31000), ylim=(0, 40), legend="tl")
    grid = list(range(0, 31001, 500))
    ch.line(grid, [100 * theory(n) for n in grid], "이론: 1 − ∏(1 − k/N),  N = 32⁶")
    ch.scatter([r["n"] for r in rows], [100 * r["simulated"] for r in rows], f"시뮬레이션 ({TRIALS}회 반복)", size=5.5)
    ch.note(f"n = 10,000: 이론 {100 * main_row['theory']:.2f}%, 실측 {100 * main_row['simulated']:.2f}%")
    ch.save(RESULTS / "invite_code_collision.svg")


if __name__ == "__main__":
    main()
