"""Experiment 1 — does our similarity engine agree with the broadcast AI?

* Spearman rank correlation of raw cosine and of the z-scored cosine with the
  similarities shown on the broadcast (rank correlation does not depend on calibration).
* Calibration models fitted by least squares (lecture 4), compared by 5-fold
  cross-validated mean absolute error (MAE, %p):
    A  score = 100 * cos                      (no fitting, baseline)
    B  logistic on cos   (LSM on logit(score))
    C  logistic on z     (LSM on logit(score))  <- used by the game
    D  cubic polynomial on z (LSM)
* 95 % judgement: confusion matrix of "hint >= 95" (ends the hint phase).

Writes data/calibration.json (model C on all pairs) and results/similarity_*.
    python src/experiments/exp_similarity.py
"""
import csv
import json
import random

from common import DATA, RESULTS, broadcast_pairs, save_json, spearman
from lsm import fit_logistic, logistic, polyfit, polyval
from similarity import SimilarityEngine
from svgplot import Chart, bar_chart

FOLDS = 5
SEED = 7
THRESHOLD = 95.0


def clip(v):
    return max(0.0, min(100.0, v))


def make_models():
    """name -> (fit(xs, ys) -> params, predict(params, x)) on the chosen feature."""
    return {
        "A: 100·cos (기준)": ("cos", lambda xs, ys: None, lambda p, x: clip(100 * x)),
        "B: 로지스틱(cos)": ("cos", fit_logistic, lambda p, x: logistic(p[0], p[1], x)),
        "C: 로지스틱(z) ★": ("z", fit_logistic, lambda p, x: logistic(p[0], p[1], x)),
        "D: 3차 다항식(z)": ("z", lambda xs, ys: polyfit(xs, ys, 3), lambda p, x: clip(polyval(p, x))),
    }


def cross_val_mae(rows, feature, fit, predict):
    idx = list(range(len(rows)))
    random.Random(SEED).shuffle(idx)
    errors = []
    for k in range(FOLDS):
        test = set(idx[k::FOLDS])
        train = [rows[i] for i in idx if i not in test]
        params = fit([r[feature] for r in train], [r["score"] for r in train])
        errors += [abs(predict(params, rows[i][feature]) - rows[i]["score"]) for i in test]
    return sum(errors) / len(errors)


def main():
    sim = SimilarityEngine(DATA)
    pairs = broadcast_pairs()
    rows, missing = [], []
    for word, hint, score, rnd in pairs:
        if not (sim.has(word) and sim.has(hint)):
            missing.append(f"{word}-{hint}")
            continue
        cos = sim.cosine(word, hint)
        rows.append({"word": word, "hint": hint, "score": score, "round": rnd,
                     "cos": cos, "z": sim.zscore(word, cos)})
    ys = [r["score"] for r in rows]
    rho_cos = spearman([r["cos"] for r in rows], ys)
    rho_z = spearman([r["z"] for r in rows], ys)

    models = make_models()
    results = {}
    for name, (feat, fit, predict) in models.items():
        params = fit([r[feat] for r in rows], ys)
        preds = [predict(params, r[feat]) for r in rows]
        results[name] = {
            "feature": feat,
            "params": params,
            "train_mae": sum(abs(p - y) for p, y in zip(preds, ys)) / len(ys),
            "cv_mae": cross_val_mae(rows, feat, fit, predict),
        }

    # model C is the one the game uses (monotone, bounded to 0..100)
    a, b = fit_logistic([r["z"] for r in rows], ys)
    (DATA / "calibration.json").write_text(json.dumps({"model": "logistic(z)", "a": a, "b": b}, indent=1), encoding="utf-8")
    for r in rows:
        r["pred"] = logistic(a, b, r["z"])

    tp = sum(r["score"] >= THRESHOLD and r["pred"] >= THRESHOLD for r in rows)
    tn = sum(r["score"] < THRESHOLD and r["pred"] < THRESHOLD for r in rows)
    fp = sum(r["score"] < THRESHOLD <= r["pred"] for r in rows)
    fn = sum(r["pred"] < THRESHOLD <= r["score"] for r in rows)

    # upper bound: the best possible z cut-off for the >=95 decision (in-sample, so optimistic)
    best_acc, best_cut = max((sum((r["z"] >= c) == (r["score"] >= THRESHOLD) for r in rows) / len(rows), c)
                             for c in [-1 + i * 0.0125 for i in range(400)])
    always_no = sum(r["score"] < THRESHOLD for r in rows) / len(rows)

    metrics = {
        "pairs_total": len(pairs), "pairs_used": len(rows), "missing_words": missing,
        "spearman_raw_cos": round(rho_cos, 4), "spearman_z": round(rho_z, 4),
        "models": {k: {"cv_mae": round(v["cv_mae"], 2), "train_mae": round(v["train_mae"], 2)} for k, v in results.items()},
        "calibration": {"a": a, "b": b},
        "threshold95": {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "agreement": round((tp + tn) / len(rows), 4),
                        "best_cutoff_z": round(best_cut, 3), "best_cutoff_agreement": round(best_acc, 4),
                        "always_below_95_baseline": round(always_no, 4)},
    }
    save_json("similarity_metrics.json", metrics)
    with open(RESULTS / "similarity_pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["라운드", "히든워드", "힌트", "방송유사도", "cos", "z", "우리예측"])
        for r in rows:
            w.writerow([r["round"], r["word"], r["hint"], r["score"], f"{r['cos']:.4f}", f"{r['z']:.3f}", f"{r['pred']:.1f}"])

    # figure 1: calibration curves on z
    zs = [r["z"] for r in rows]
    ch = Chart("단어 유사도 보정: 방송 공개값 vs 우리 엔진(z-점수)", "z = (cos − 평균) / 표준편차  [무차원]", "유사도 [%]",
               xlim=(min(zs) - 0.3, max(zs) + 0.3), ylim=(0, 100), legend="br")
    ch.scatter(zs, ys, f"방송 공개 유사도 ({len(rows)}쌍)")
    grid = [min(zs) - 0.3 + i * (max(zs) - min(zs) + 0.6) / 120 for i in range(121)]
    ch.line(grid, [logistic(a, b, z) for z in grid], "C: 로지스틱 LSM 보정 (게임에 사용)")
    cub = polyfit(zs, ys, 3)
    ch.line(grid, [clip(polyval(cub, z)) for z in grid], "D: 3차 다항식 LSM", dash="5 4")
    ch.hline(THRESHOLD, "95% 기준선 (힌트 즉시 종료)")
    ch.note(f"Spearman ρ: cos {rho_cos:.2f} → z {rho_z:.2f}")
    ch.save(RESULTS / "similarity_calibration.svg")

    # figure 2: cross-validated error per model
    names = list(results)
    bar_chart(RESULTS / "similarity_model_mae.svg", "보정 모델별 평균 절대 오차 (5겹 교차검증)",
              [n.split(":")[0] for n in names],
              [("학습 MAE", [results[n]["train_mae"] for n in names]),
               ("교차검증 MAE", [results[n]["cv_mae"] for n in names])], "평균 절대 오차 [%p]")
    print(json.dumps(metrics, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
