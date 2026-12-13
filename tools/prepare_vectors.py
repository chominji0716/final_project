"""Build the small word-vector files in data/ from the FastText Korean vectors.

Run once on the developer's PC (needs numpy). The game itself only reads the
output files with the Python standard library.

    python tools/prepare_vectors.py <cc.ko.300.vec (first lines)> <nouns.txt>

Outputs (data/):
    vocab.txt      "word<TAB>noun-flag" per line, most frequent first. All Hangul tokens are kept
                   except particle-attached forms (e.g. "서울의") whose stem is also a token,
                   so hints like proper nouns still work; noun-flag=1 if the word is in nouns.txt
    vectors.i8     int8 matrix [len(vocab) x 300], each row = round(127 * unit vector)
    neighbors.json for every hidden-word candidate: its 100 nearest nouns and cosine
    word_stats.json  mean / std of each noun's cosine to all nouns (for z-score similarity)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HANGUL_WORD = re.compile(r"^[가-힣]{1,6}$")
NEIGHBORS_PER_WORD = 100


def load_nouns(path):
    nouns = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if HANGUL_WORD.match(w):
            nouns.add(w)
    return nouns


# endings that make a token an inflected/particle form of another token
SUFFIXES = sorted("""은 는 이 가 을 를 의 에 에서 로 으로 와 과 도 만 까지 부터 에게 한테 께 이나 나 이라 라 이다 였다
이었다 입니다 에는 에서는 으로는 로는 과의 와의 에도 에서도 이며 이고 이란 란 들 들이 들은 들을 들의 들과 들에게
하다 했다 한다 하는 하고 하여 해서 했던 할 하기 하면 된 되는 되어 되었다 된다 적 적인 적으로 처럼 보다 마다 조차
밖에 에게서 이라는 라는 이었던 였던 이던""".split(), key=len, reverse=True)


def load_vectors(path):
    words, rows = [], []
    seen = set()
    with open(path, encoding="utf-8", errors="ignore") as f:
        header = f.readline().split()
        dim = int(header[1])
        for line in f:
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                continue
            w = parts[0]
            if w in seen or not HANGUL_WORD.match(w):
                continue
            seen.add(w)
            words.append(w)
            rows.append(np.asarray(parts[1:], dtype=np.float32))
    return words, np.vstack(rows)


def is_inflected(word, vocab, nouns):
    if word in nouns:
        return False
    for suf in SUFFIXES:
        if len(word) > len(suf) and word.endswith(suf) and word[:-len(suf)] in vocab:
            return True
    return False


def main():
    vec_path, noun_path = sys.argv[1], sys.argv[2]
    nouns = load_nouns(noun_path)
    words, mat = load_vectors(vec_path)
    vocab = set(words)
    keep = [i for i, w in enumerate(words) if not is_inflected(w, vocab, nouns)]
    words = [words[i] for i in keep]
    mat = mat[keep]
    unit = mat / np.linalg.norm(mat, axis=1, keepdims=True)
    q = np.clip(np.round(unit * 127), -127, 127).astype(np.int8)

    lines = [f"{w}\t{1 if w in nouns else 0}" for w in words]
    (DATA / "vocab.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    q.tofile(DATA / "vectors.i8")
    print(f"tokens kept: {len(words)} (of which nouns: {sum(w in nouns for w in words)})")

    index = {w: i for i, w in enumerate(words)}
    candidates = [w.strip() for w in (DATA / "hidden_words.txt").read_text(encoding="utf-8").splitlines()
                  if w.strip() and not w.startswith("#")]
    missing = [w for w in candidates if w not in index]
    if missing:
        print("hidden-word candidates without vectors (dropped):", " ".join(missing))
    qf = q.astype(np.float32) / 127.0
    noun_mask = np.array([w in nouns for w in words])
    neighbors = {}
    for w in candidates:
        if w not in index:
            continue
        sims = qf @ qf[index[w]]
        sims[index[w]] = -2.0
        sims[~noun_mask] = -2.0          # reveal/bot hints should be dictionary nouns
        top = np.argsort(-sims)[:NEIGHBORS_PER_WORD]
        neighbors[w] = [[words[i], round(float(sims[i]), 4)] for i in top]
    (DATA / "neighbors.json").write_text(json.dumps(neighbors, ensure_ascii=False), encoding="utf-8")

    # per-word cosine distribution against all nouns: z = (cos - mean) / std removes
    # "hub" words that are close to everything (e.g. very frequent words)
    noun_vecs = qf[noun_mask]
    noun_words = [w for w, m in zip(words, noun_mask) if m]
    stats = {}
    for start in range(0, len(noun_words), 2000):
        block = noun_vecs[start:start + 2000] @ noun_vecs.T
        for w, row in zip(noun_words[start:start + 2000], block):
            stats[w] = [round(float(row.mean()), 5), round(float(row.std()), 5)]
    (DATA / "word_stats.json").write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")
    print(f"word stats written for {len(stats)} nouns")
    print(f"neighbors written for {len(neighbors)} candidates")


if __name__ == "__main__":
    main()
