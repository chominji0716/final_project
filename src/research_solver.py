"""Research Solver — the original least-squares "triangulation" guesser.

NOT used in normal games. It inverts the game's own scoring function: for every
candidate c it predicts the similarity each hint would have shown if c were the
hidden word, f(c, h_i), and returns the candidates minimising

    E(c) = sum_i (f(c, h_i) - s_i)^2            (lecture 4, least squares)

Its candidate list also includes the game's internal hidden-word candidates, so
it knows things a human player cannot. It is kept only for the lecture-linked
experiments (src/experiments/exp_bot.py, exp_human_bot.py) as an upper bound.
"""

CANDIDATE_VOCAB = 30000      # nouns among the 30,000 most frequent tokens


class ResearchSolver:
    def __init__(self, sim):
        self.sim = sim
        cands = [w for w in sim.words[:CANDIDATE_VOCAB] if sim.is_noun.get(w) and w in sim.stats]
        known = set(cands)
        cands += [w for w in sim.hidden_candidates if w not in known]
        self.candidates = list(dict.fromkeys(cands))
        self._cos_cache = {}

    def _cos_column(self, hint):
        if hint not in self._cos_cache:
            self._cos_cache[hint] = [self.sim.cosine(c, hint) for c in self.candidates]
        return self._cos_cache[hint]

    def rank(self, hints, exclude=()):
        """hints: list of (word, shown score). Returns candidates, best first."""
        hints = [(w, s) for w, s in hints if self.sim.has(w)]
        if not hints:
            return []
        skip = set(exclude) | {w for w, _ in hints}
        errors = [0.0] * len(self.candidates)
        for word, shown in hints:
            col = self._cos_column(word)
            for i, c in enumerate(self.candidates):
                d = self.sim.to_score(c, col[i]) - shown
                errors[i] += d * d
        order = sorted(range(len(self.candidates)), key=errors.__getitem__)
        return [self.candidates[i] for i in order if self.candidates[i] not in skip]


# old name, kept so earlier experiment scripts keep working
GuessModel = ResearchSolver
