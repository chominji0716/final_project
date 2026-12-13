"""Shared helpers for the experiment scripts (paths, broadcast data, statistics)."""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
ROOT = SRC.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
sys.path.insert(0, str(SRC))
RESULTS.mkdir(exist_ok=True)


def load_broadcast():
    return json.loads((DATA / "broadcast_hidden_word.json").read_text(encoding="utf-8"))


def broadcast_pairs():
    """(hidden word, hint, broadcast similarity, round name) for every broadcast hint."""
    b = load_broadcast()
    return [(t["word"], h, s, r["name"]) for r in b["rounds"] for t in r["turns"]
            for ph in t["phases"] for h, s in ph["hints"]]


def ranks(xs):
    """Ranks 1..n, ties get their average rank."""
    order = sorted(range(len(xs)), key=xs.__getitem__)
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / (sxx * syy) ** 0.5


def spearman(xs, ys):
    return pearson(ranks(xs), ranks(ys))


def save_json(name, data):
    (RESULTS / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
