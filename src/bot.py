"""Human-like AI player for SHADOW WORD.

A human who sees the hint '가자미 96%' thinks of fish and the sea (광어, 생선, 바다 ...),
not of the one word whose computed score would be exactly 96.0. This bot imitates that:

1. Association: each hint calls up a LIMITED number of associated everyday nouns
   (FastText cosine, corrected for "hub" words that are close to everything and for
   words that are only close because they share syllables).
2. Synthesis: candidates related to several strong hints gain; candidates related to
   clearly far hints (shown < 70 %) lose. The shown similarity is only read coarsely
   ("very close / close / somewhat / far") and used as a hint weight, never inverted.
3. Decision: a softmax over the candidate utilities picks the answer, so the bot is
   sometimes wrong — but its wrong answers are still words a person might say.

The guesser only receives PublicInfo (what every player sees on screen). It never
calls the game's scoring function, never reads the hidden-word candidate list and
never sees another player's private data. The old least-squares inversion lives in
research_solver.py and is used only in experiments.

Difficulty settings are in data/bot_profiles.json (provisional, see its _note).
"""
import json
import math
import operator
import random
from dataclasses import dataclass, field
from pathlib import Path

from game import Stage
from similarity import SCALE

LEVELS = ("easy", "normal", "hard")
DEFAULT_LEVEL = "normal"
PROFILE_PATH = Path(__file__).resolve().parent.parent / "data" / "bot_profiles.json"
SHARED_TOP = 250               # associates cached per word (largest pool, best first)


def load_profiles(path=PROFILE_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    common = data["common"]
    return {lv: {**common, **data[lv]} for lv in LEVELS}


# ---------------------------------------------------------------- public information
@dataclass(frozen=True)
class PublicInfo:
    """Everything a human guesser can see on screen — and nothing more."""
    hints: tuple                    # ((word, shown score), ...) of the current hidden word
    phase: int
    round_no: int
    my_pieces: int
    piece_used: bool                # already used a piece on this hidden word
    revealed_wrong: frozenset = field(default_factory=frozenset)   # wrong answers shown at earlier reveals


def public_info(game, pid, revealed_wrong=()):
    me = game.players[pid]
    return PublicInfo(
        hints=tuple((h["word"], h["score"]) for h in game.hints),
        phase=game.phase_no, round_no=game.round_no, my_pieces=me.pieces,
        piece_used=pid in game.piece_used, revealed_wrong=frozenset(revealed_wrong))


# ---------------------------------------------------------------- word knowledge
def spelling_overlap(a, b):
    """1.0 if one word contains the other, 0.5 if they share a syllable, else 0."""
    if a in b or b in a:
        return 1.0
    return 0.5 if set(a) & set(b) else 0.0


class Associator:
    """The bot's 'mental lexicon': everyday nouns and how strongly words call each other up.

    Only general language knowledge is used: word vectors, the vocabulary order and
    each noun's average cosine. Shared by all bots like a dictionary — it holds no
    game information.
    """

    def __init__(self, sim, max_rank, hub_correction, spelling_penalty):
        self.sim = sim
        self.max_rank = max_rank
        self.hub = hub_correction
        self.spell = spelling_penalty
        self.pool = [w for w in sim.words[:max_rank] if sim.is_noun.get(w)]
        self.rank_of = {w: sim.index[w] for w in self.pool}
        self._log_max = math.log(1 + max_rank)
        self._assoc = {}
        self._rel = {}

    def familiarity(self, word):
        """~1 for very common nouns, ~0 for rare ones. APPROXIMATION: FastText vocabulary
        order follows Common Crawl frequency, so the rank stands in for word frequency."""
        r = self.sim.index.get(word, self.max_rank)
        return max(0.0, 1.0 - math.log(1 + r) / self._log_max)

    def _hub_mean(self, word):
        stats = self.sim.stats.get(word)
        return stats[0] if stats else 0.1

    def relatedness(self, a, b):
        key = (a, b)
        if key not in self._rel:
            v = (self.sim.cosine(a, b) - self.hub * self._hub_mean(b)
                 - self.spell * spelling_overlap(a, b))
            self._rel[key] = v
        return self._rel[key]

    def associates(self, word, pool_rank, k):
        """The k nouns (within the pool_rank most common tokens) that `word` calls up first."""
        if word not in self._assoc:
            if len(self._assoc) > 20000:
                self._assoc.clear()
            vec = self.sim.vector(word)
            hub, spell = self.hub, self.spell
            scored = []
            for c in self.pool:
                if c == word:
                    continue
                cos = sum(map(operator.mul, vec, self.sim.vector(c))) / SCALE
                scored.append((cos - hub * self._hub_mean(c) - spell * spelling_overlap(word, c), c))
            scored.sort(reverse=True)
            self._assoc[word] = [(c, r) for r, c in scored[:SHARED_TOP]]
            for c, r in self._assoc[word]:
                self._rel[(word, c)] = r
        return [(c, r) for c, r in self._assoc[word] if self.rank_of[c] < pool_rank][:k]


_associators = {}


def shared_associator(sim, profiles):
    key = id(sim)
    if key not in _associators:
        c = profiles["normal"]
        max_rank = max(p["pool_rank"] for p in profiles.values())
        max_rank = max(max_rank, max(p["setter_pool_rank"] for p in profiles.values()))
        _associators[key] = Associator(sim, max_rank, c["hub_correction"], c["spelling_penalty"])
    return _associators[key]


# ---------------------------------------------------------------- guessing
class HumanLikeGuesser:
    def __init__(self, assoc, profile):
        self.assoc = assoc
        self.p = profile

    def _band(self, score):
        for lo, w in self.p["bands"]:
            if score >= lo:
                return w
        return 0.0

    def rank(self, info):
        """Candidates with utilities, best first: [(word, utility), ...]."""
        p = self.p
        hints = [(w, s) for w, s in info.hints if self.assoc.sim.has(w)]
        if not hints:
            return []
        positive = [(w, self._band(s)) for w, s in hints if s >= p["far_below"]]
        far = [w for w, s in hints if s < p["far_below"]]
        if not positive:                       # only far hints: think around them anyway, weakly
            positive, far = [(w, 0.15) for w in far], []
        # limited working memory: strongest hints first, the most recent breaking ties
        order = sorted(range(len(positive)), key=lambda i: (-positive[i][1], -i))
        positive = [positive[i] for i in order[:p["hint_memory"]]]

        lists = {w: self.assoc.associates(w, p["pool_rank"], p["assoc_per_hint"]) for w, _ in positive}
        far_lists = {w: self.assoc.associates(w, p["pool_rank"], p["assoc_per_hint"]) for w in far}
        excluded = {w for w, _ in info.hints} | set(info.revealed_wrong)
        cands = {c for lst in lists.values() for c, _ in lst} - excluded

        def strength(hint, lst, c):
            """0..1: how strongly `hint` calls up c, relative to its own associate list."""
            if not lst:
                return 0.0
            top, kth = lst[0][1], lst[-1][1]
            span = max(top - kth, 1e-6)
            return max(-0.5, min(1.0, (self.assoc.relatedness(hint, c) - kth) / span))

        total_w = sum(w for _, w in positive)
        scored = []
        for c in cands:
            sem = cov = 0.0
            for hint, w in positive:
                a = strength(hint, lists[hint], c)
                sem += w * a
                cov += w * (a > 0.25)
            sem /= total_w
            cov /= total_w
            neg = max((max(0.0, strength(h, far_lists[h], c)) for h in far), default=0.0)
            u = (sem + p["coverage_weight"] * cov + p["familiarity_weight"] * self.assoc.familiarity(c)
                 - p["negative_weight"] * neg)
            scored.append((u, c))
        scored.sort(reverse=True)
        return [(c, u) for u, c in scored]

    def distribution(self, ranked, n_hints=1):
        """Softmax over the best candidates. With few hints the bot is less sure, so the
        temperature is raised: T_eff = T * (1 + few_hint_uncertainty / n_hints)."""
        top = ranked[:self.p["softmax_pool"]]
        if not top:
            return []
        t = self.p["temperature"] * (1 + self.p["few_hint_uncertainty"] / max(1, n_hints))
        best = top[0][1]
        weights = [math.exp((u - best) / t) for _, u in top]
        z = sum(weights)
        return [(c, w / z) for (c, _), w in zip(top, weights)]

    def decide(self, info, rng):
        """Returns (answer words, confidence of the first answer)."""
        dist = self.distribution(self.rank(info), len(info.hints))
        if not dist:
            return ["모름"], 0.0
        first = _sample(dist, rng)
        words = [first]
        conf = dict(dist)[first]
        if info.my_pieces > 0 and not info.piece_used and len(dist) > 1:
            p1, p2 = dist[0][1], dist[1][1]
            spare = info.my_pieces >= 2 or info.round_no == 2
            if p2 >= self.p["piece_ratio"] * p1 and (info.phase >= self.p["piece_min_phase"] or spare):
                rest = [(c, q) for c, q in dist if c != first]
                words.append(_sample(rest, rng))
        return words, conf


def _sample(dist, rng):
    x = rng.random() * sum(q for _, q in dist)
    for c, q in dist:
        x -= q
        if x <= 0:
            return c
    return dist[-1][0]


# ---------------------------------------------------------------- setting hints
class HumanLikeSetter:
    """Gives a few indirect hints first, then closer ones until one reaches 95 %.

    Uses only the bot's own hidden word and its word associations — it does not
    pre-compute the score a hint will get."""

    def __init__(self, assoc, profile):
        self.assoc = assoc
        self.p = profile

    def pick(self, hidden, shown, indirect_target, hints_in_phase, rng):
        p = self.p
        lst = [c for c, _ in self.assoc.associates(hidden, p["setter_pool_rank"], 120)
               if c not in shown and spelling_overlap(hidden, c) == 0]
        fresh = [c for c in lst
                 if all(self.assoc.sim.cosine(c, s) < p["redundant_hint_cos"] for s in shown if self.assoc.sim.has(s))]
        lst = fresh or lst
        if not lst:
            return None
        lo, hi = p["setter_indirect_band"] if hints_in_phase < indirect_target else p["setter_close_band"]
        band = lst[lo:hi] or lst[:max(1, hi)]
        weights = [1.0 + self.assoc.familiarity(c) for c in band]     # prefer everyday words
        return _sample(list(zip(band, weights)), rng)


# ---------------------------------------------------------------- the player
class BotBrain:
    def __init__(self, pid, sim, level=DEFAULT_LEVEL, rng=None, instant=False, profiles=None):
        if level not in LEVELS:
            raise ValueError(f"unknown level {level}")
        self.pid = pid
        self.level = level
        self.rng = rng or random.Random()           # independent random state per bot
        self.instant = instant                      # tests / experiments: no thinking delay
        profiles = profiles or load_profiles()
        self.profile = profiles[level]
        assoc = shared_associator(sim, profiles)
        self.guesser = HumanLikeGuesser(assoc, self.profile)
        self.setter = HumanLikeSetter(assoc, self.profile)
        self.act_at = None
        self.waiting_for = None
        self.turn_key = None
        self.revealed_wrong = set()
        self.indirect_target = {}

    def _ready(self, key, now, seconds):
        """Wait a natural 'thinking' delay before acting on a new situation."""
        if self.instant:
            return True
        if self.waiting_for != key:
            self.waiting_for = key
            self.act_at = now + seconds
        return now >= self.act_at

    def _guess_delay(self, game):
        lo, hi = self.profile["think_guess_fraction"]
        limit = game.settings["guess_seconds"]
        return min(max(2.0, self.rng.uniform(lo, hi) * limit), 0.6 * limit)

    def _observe(self, game):
        """Remember wrong answers revealed to everyone during the current hidden word."""
        key = (game.round_no, game.turn_idx)
        if key != self.turn_key:
            self.turn_key, self.revealed_wrong = key, set()
        r = game.last_reveal
        if game.stage == Stage.REVEAL and r:
            for pid, g in r["guesses"].items():
                if pid not in r["correct"]:
                    self.revealed_wrong.update(g["words"])

    def step(self, game, now):
        """Do at most one action. Returns True if the game changed."""
        me = game.players.get(self.pid)
        if me is None:
            return False
        self._observe(game)
        key = (game.stage, game.round_no, game.turn_idx, game.phase_no, len(game.hints))
        if game.stage == Stage.ENVELOPE and me.envelope is None:
            if self._ready(key, now, self.rng.uniform(1, 3)):
                free = [i for i in range(len(game.envelopes)) if i not in game.envelope_owner]
                game.pick_envelope(self.pid, self.rng.choice(free), now)
                return True
        elif game.stage == Stage.WORD_SELECT and me.hidden is None:
            if self._ready(key, now, self.rng.uniform(2, 5)):
                options = [w for w in me.envelope if w not in me.used_words]
                game.choose_word(self.pid, self.rng.choice(options), now)
                return True
        elif game.stage == Stage.HINT and game.setter.pid == self.pid:
            if self._ready(key, now, self.rng.uniform(*self.profile["think_hint"])):
                return self._give_hint(game, me, now)
        elif game.stage == Stage.GUESS and game.setter.pid != self.pid and self.pid not in game.guesses:
            if self._ready(key, now, self._guess_delay(game)):
                words, _ = self.guesser.decide(public_info(game, self.pid, self.revealed_wrong), self.rng)
                game.submit_guess(self.pid, words, now)
                return True
        return False

    def _give_hint(self, game, me, now):
        phase_key = (game.round_no, game.turn_idx, game.phase_no)
        if phase_key not in self.indirect_target:
            lo, hi = self.profile["setter_indirect_hints"]
            self.indirect_target[phase_key] = max(0, self.rng.randint(lo, hi) - (game.phase_no - 1))
        shown = {h["word"] for h in game.hints}
        word = self.setter.pick(me.hidden, shown, self.indirect_target[phase_key], game.hints_in_phase, self.rng)
        if word is None:
            return False
        game.submit_hint(self.pid, word, now)
        return True
