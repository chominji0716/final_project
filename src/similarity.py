"""Word similarity engine (FastText vectors + LSM calibration), standard library only.

data/vocab.txt     word<TAB>noun-flag, one per line (row order of the matrix)
data/vectors.i8    int8 matrix, row = round(127 * unit vector), DIM columns
data/neighbors.json  nearest nouns of every hidden-word candidate (precomputed)
data/word_stats.json   mean / std of each noun's cosine to all nouns
data/calibration.json  {"a": .., "b": ..} for  score = 100 / (1 + exp(-(a*z + b)))

The raw cosine is first standardised against the hidden word's own cosine
distribution, z = (cos - mean) / std, then mapped to 0..100 with a logistic curve
whose parameters were fitted by least squares to the broadcast similarities
(src/experiments/exp_similarity.py).
"""
import json
import operator
from array import array
from pathlib import Path

from lsm import logistic

DIM = 300
SCALE = 127 * 127                      # int8 dot product -> cosine
DEFAULT_CALIBRATION = {"a": 0.65, "b": 1.13}


class SimilarityEngine:
    def __init__(self, data_dir):
        data_dir = Path(data_dir)
        self.words = []
        self.is_noun = {}
        for line in (data_dir / "vocab.txt").read_text(encoding="utf-8").splitlines():
            word, flag = line.split("\t")
            self.words.append(word)
            self.is_noun[word] = flag == "1"
        self.index = {w: i for i, w in enumerate(self.words)}
        self.vectors = array("b")
        self.vectors.frombytes((data_dir / "vectors.i8").read_bytes())
        self.neighbors = json.loads((data_dir / "neighbors.json").read_text(encoding="utf-8"))
        self.stats = json.loads((data_dir / "word_stats.json").read_text(encoding="utf-8"))
        cal_path = data_dir / "calibration.json"
        self.calibration = (json.loads(cal_path.read_text(encoding="utf-8"))
                            if cal_path.exists() else dict(DEFAULT_CALIBRATION))
        self.hidden_candidates = [w for w in self.neighbors if w in self.index]

    # --- vectors -------------------------------------------------------
    def has(self, word):
        return word in self.index

    def vector(self, word):
        i = self.index[word] * DIM
        return self.vectors[i:i + DIM]

    def cosine(self, a, b):
        """Cosine similarity of two known words (vectors are stored unit-length)."""
        if a == b:
            return 1.0
        return sum(map(operator.mul, self.vector(a), self.vector(b))) / SCALE

    def zscore(self, ref, cos):
        """Standardise a cosine against the reference word's distribution."""
        mean, std = self.stats.get(ref, (0.1, 0.07))
        return (cos - mean) / std

    def to_score(self, ref, cos):
        """Calibrated 0..100 similarity shown in the game (ref = hidden word)."""
        return logistic(self.calibration["a"], self.calibration["b"], self.zscore(ref, cos))

    def score(self, hidden, hint):
        if hidden == hint:
            return 100.0
        return round(self.to_score(hidden, self.cosine(hidden, hint)), 1)

    def top_similar(self, hidden, exclude=()):
        """Most similar noun to the hidden word that has not been shown yet."""
        for word, cos in self.neighbors.get(hidden, []):
            if word not in exclude:
                return word, round(self.to_score(hidden, cos), 1)
        return None, 0.0
