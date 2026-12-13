"""SHADOW WORD game rules — an implementation of the 'Hidden Word' rules
(The Devil's Plan: Dead Again, day-5 main match). Pure logic: no networking,
and the current time is always passed in, so tests can replay whole games.

Rule summary (see README for the source):
  * 2 rounds; in each round every player is the setter once, order drawn by lot.
  * Before the game each player takes one envelope of 5 nouns; before each round
    they choose one unused word from it as their hidden word.
  * Hint phase: the setter gives up to 10 noun hints (time limit). Each hint's
    similarity to the hidden word is shown. A hint scoring >= 95 ends the phase at
    once; otherwise (10 hints / time out) the most similar word is revealed.
  * Guess phase: every other player writes one word; a piece buys one extra word
    (max one piece per hidden word). Answers are revealed together.
  * Someone correct: each correct player +1 and the turn ends. Nobody correct:
    the setter gets 1/2/3 points for hint phase 1/2/3 and the next phase starts
    (max 3 phases). All points are doubled in round 2.
"""
import random
import re

ROUNDS = 2
MAX_HINT_PHASES = 3
MAX_HINTS_PER_PHASE = 10
HIT_THRESHOLD = 95.0
ENVELOPE_COUNT = 6
WORDS_PER_ENVELOPE = 5
MIN_PLAYERS = 2
MAX_PLAYERS = 6
MAX_NAME_LEN = 12
HANGUL_ONLY = re.compile(r"^[가-힣]+$")

DEFAULT_SETTINGS = {
    "hint_seconds": 900,     # original rule: 15 minutes
    "guess_seconds": 300,    # original rule: 5 minutes
    "start_pieces": 1,
    "reveal_seconds": 8,     # how long the result of a guess phase stays on screen
}
SETTING_LIMITS = {
    "hint_seconds": (30, 900),
    "guess_seconds": (15, 300),
    "start_pieces": (0, 5),
    "reveal_seconds": (3, 30),
}


class Stage:
    LOBBY = "lobby"
    ENVELOPE = "envelope"
    WORD_SELECT = "word_select"
    HINT = "hint"
    GUESS = "guess"
    REVEAL = "reveal"
    FINISHED = "finished"


class GameError(Exception):
    """A player action that the rules do not allow (message is shown to the player)."""


class Player:
    def __init__(self, pid, name, is_bot=False):
        self.pid = pid
        self.name = name
        self.is_bot = is_bot
        self.bot_level = None       # "easy" / "normal" / "hard" for AI players (display only)
        self.online = True
        self.score = 0
        self.pieces = 0
        self.envelope = None        # list of 5 words
        self.used_words = []        # hidden words of finished/current rounds
        self.hidden = None          # hidden word of the current round

    def public(self):
        return {"pid": self.pid, "name": self.name, "bot": self.is_bot, "level": self.bot_level, "online": self.online,
                "score": self.score, "pieces": self.pieces}


def normalize_word(word):
    return (word or "").strip().replace(" ", "")


class Game:
    def __init__(self, similarity, rng=None, turn_order_fn=None, envelope_words=None):
        self.sim = similarity
        self.rng = rng or random.Random()
        self.turn_order_fn = turn_order_fn          # tests: fixed setter order per round
        self.envelope_words = envelope_words        # tests: fixed envelope contents
        self.settings = dict(DEFAULT_SETTINGS)
        self.players = {}                           # pid -> Player, join order kept
        self.host_pid = None
        self.stage = Stage.LOBBY
        self.round_no = 0
        self.order = []
        self.turn_idx = 0
        self.phase_no = 0
        self.hints = []                             # {"word","score","by","phase"} of this turn
        self.hints_in_phase = 0
        self.guesses = {}                           # pid -> {"words": [...], "piece": bool}
        self.piece_used = set()                     # pids that used a piece on this hidden word
        self.deadline = None
        self.last_reveal = None
        self.turn_over = False
        self.envelopes = []
        self.envelope_owner = {}
        self.history = []                           # finished turns, for the result screen / log
        self.events = []                            # (time, text) log, saved as JSON
        self.version = 0

    # ------------------------------------------------------------------ helpers
    def _changed(self, now, text=None):
        self.version += 1
        if text:
            self.events.append({"t": round(now, 3), "event": text})

    def _player(self, pid):
        if pid not in self.players:
            raise GameError("방에 없는 플레이어예요.")
        return self.players[pid]

    @property
    def setter(self):
        return self.players[self.order[self.turn_idx]] if self.order else None

    def _guessers(self):
        return [p for p in self.players.values() if p.pid != self.setter.pid]

    def _shown_words(self):
        return {h["word"] for h in self.hints}

    # ------------------------------------------------------------------ lobby
    def add_player(self, pid, name, is_bot=False, now=0.0):
        name = (name or "").strip()[:MAX_NAME_LEN]
        if self.stage != Stage.LOBBY:
            raise GameError("이미 게임이 시작된 방이에요.")
        if not name:
            raise GameError("닉네임을 입력해 주세요.")
        if len(self.players) >= MAX_PLAYERS:
            raise GameError(f"방이 가득 찼어요(최대 {MAX_PLAYERS}명).")
        if any(p.name == name for p in self.players.values()):
            raise GameError("같은 닉네임이 이미 있어요.")
        self.players[pid] = Player(pid, name, is_bot)
        if self.host_pid is None:
            self.host_pid = pid
        self._changed(now, f"{name} 입장")
        return self.players[pid]

    def remove_player(self, pid, now=0.0):
        if self.stage != Stage.LOBBY:
            self._player(pid).online = False
            self._changed(now)
            return
        p = self.players.pop(pid, None)
        if p is None:
            return
        if self.host_pid == pid:
            humans = [q.pid for q in self.players.values() if not q.is_bot]
            self.host_pid = humans[0] if humans else None
        self._changed(now, f"{p.name} 퇴장")

    def update_settings(self, pid, values, now=0.0):
        if pid != self.host_pid:
            raise GameError("방장만 설정을 바꿀 수 있어요.")
        if self.stage != Stage.LOBBY:
            raise GameError("게임 중에는 설정을 바꿀 수 없어요.")
        for key, (lo, hi) in SETTING_LIMITS.items():
            if key in values:
                self.settings[key] = max(lo, min(hi, int(values[key])))
        self._changed(now)

    def start(self, pid, now):
        if pid != self.host_pid:
            raise GameError("방장만 게임을 시작할 수 있어요.")
        if self.stage != Stage.LOBBY:
            raise GameError("이미 시작했어요.")
        if len(self.players) < MIN_PLAYERS:
            raise GameError(f"최소 {MIN_PLAYERS}명이 필요해요.")
        if self.envelope_words:
            self.envelopes = [list(e) for e in self.envelope_words]
        else:
            words = self.rng.sample(self.sim.hidden_candidates, ENVELOPE_COUNT * WORDS_PER_ENVELOPE)
            self.envelopes = [words[i:i + WORDS_PER_ENVELOPE]
                              for i in range(0, len(words), WORDS_PER_ENVELOPE)]
        for p in self.players.values():
            p.pieces = self.settings["start_pieces"]
        self.stage = Stage.ENVELOPE
        self._changed(now, "게임 시작 — 봉투 선택")

    # ------------------------------------------------------------------ word choice
    def pick_envelope(self, pid, index, now):
        p = self._player(pid)
        if self.stage != Stage.ENVELOPE:
            raise GameError("지금은 봉투를 고를 때가 아니에요.")
        if p.envelope is not None:
            raise GameError("이미 봉투를 골랐어요.")
        if not 0 <= index < len(self.envelopes) or index in self.envelope_owner:
            raise GameError("고를 수 없는 봉투예요.")
        self.envelope_owner[index] = pid
        p.envelope = self.envelopes[index]
        self._changed(now, f"{p.name} 봉투 {index + 1}번 선택")
        if all(q.envelope is not None for q in self.players.values()):
            self._start_round(1, now)

    def _start_round(self, round_no, now):
        self.round_no = round_no
        for p in self.players.values():
            p.hidden = None
        self.stage = Stage.WORD_SELECT
        self.deadline = None
        self._changed(now, f"{round_no}라운드 — 히든 워드 선택")

    def choose_word(self, pid, word, now):
        p = self._player(pid)
        word = normalize_word(word)
        if self.stage != Stage.WORD_SELECT:
            raise GameError("지금은 히든 워드를 고를 때가 아니에요.")
        if p.hidden is not None:
            raise GameError("이미 히든 워드를 골랐어요.")
        if word not in p.envelope or word in p.used_words:
            raise GameError("봉투 안의, 아직 쓰지 않은 단어만 고를 수 있어요.")
        p.hidden = word
        p.used_words.append(word)
        self._changed(now, f"{p.name} 히든 워드 결정")
        if all(q.hidden is not None for q in self.players.values()):
            pids = list(self.players)
            if self.turn_order_fn:
                self.order = list(self.turn_order_fn(self.round_no, pids))
            else:
                self.order = pids[:]
                self.rng.shuffle(self.order)
            self.turn_idx = 0
            self._begin_turn(now)

    # ------------------------------------------------------------------ hint phase
    def _begin_turn(self, now):
        self.phase_no = 1
        self.hints = []
        self.piece_used = set()
        self.turn_over = False
        self._start_hint_phase(now)

    def _start_hint_phase(self, now):
        self.stage = Stage.HINT
        self.hints_in_phase = 0
        self.deadline = now + self.settings["hint_seconds"]
        self._changed(now, f"{self.setter.name}의 {self.phase_no}차 힌트 제시")

    def submit_hint(self, pid, word, now):
        word = normalize_word(word)
        if self.stage != Stage.HINT or pid != self.setter.pid:
            raise GameError("지금은 힌트를 낼 수 없어요.")
        if not HANGUL_ONLY.match(word):
            raise GameError("힌트는 한글 단어(명사)로만 낼 수 있어요.")
        hidden = self.setter.hidden
        if word == hidden:
            raise GameError("히든 워드 자체는 힌트로 낼 수 없어요.")
        if word in self._shown_words():
            raise GameError("이미 공개된 단어예요.")
        if not self.sim.has(word):
            raise GameError("AI 사전에 없는 단어예요. 다른 단어를 써 주세요.")
        score = self.sim.score(hidden, word)
        self.hints.append({"word": word, "score": score, "by": "setter", "phase": self.phase_no})
        self.hints_in_phase += 1
        self._changed(now, f"힌트 '{word}' {score:.1f}%")
        if score >= HIT_THRESHOLD:
            self._start_guess(now)
        elif self.hints_in_phase >= MAX_HINTS_PER_PHASE:
            self._reveal_top_word(now)
            self._start_guess(now)

    def _reveal_top_word(self, now):
        word, score = self.sim.top_similar(self.setter.hidden, self._shown_words())
        if word:
            self.hints.append({"word": word, "score": score, "by": "reveal", "phase": self.phase_no})
            self._changed(now, f"유사도 최고 단어 공개 '{word}' {score:.1f}%")

    # ------------------------------------------------------------------ guess phase
    def _start_guess(self, now):
        self.stage = Stage.GUESS
        self.guesses = {}
        self.deadline = now + self.settings["guess_seconds"]
        self._changed(now, "정답 유추")

    def submit_guess(self, pid, words, now):
        p = self._player(pid)
        if self.stage != Stage.GUESS or pid == self.setter.pid:
            raise GameError("지금은 답을 낼 수 없어요.")
        if pid in self.guesses:
            raise GameError("이미 답을 냈어요.")
        words = [normalize_word(w) for w in words if normalize_word(w)]
        if not 1 <= len(words) <= 2:
            raise GameError("답은 1개(피스를 쓰면 2개)까지 낼 수 있어요.")
        use_piece = len(words) == 2
        if use_piece:
            if p.pieces <= 0:
                raise GameError("피스가 없어요.")
            if pid in self.piece_used:
                raise GameError("한 워드에는 피스를 1개만 쓸 수 있어요.")
            p.pieces -= 1
            self.piece_used.add(pid)
        self.guesses[pid] = {"words": words, "piece": use_piece}
        self._changed(now, f"{p.name} 답 제출" + (" (피스 사용)" if use_piece else ""))
        if all(g.pid in self.guesses for g in self._guessers()):
            self._resolve_guess(now)

    def _resolve_guess(self, now):
        hidden = self.setter.hidden
        mult = self.round_no
        correct = [pid for pid, g in self.guesses.items() if hidden in g["words"]]
        gains = {}
        if correct:
            for pid in correct:
                gains[pid] = mult
            self.turn_over = True
        else:
            gains[self.setter.pid] = self.phase_no * mult
            self.turn_over = self.phase_no >= MAX_HINT_PHASES
        for pid, pts in gains.items():
            self.players[pid].score += pts
        self.last_reveal = {
            "phase": self.phase_no,
            "guesses": {pid: g for pid, g in self.guesses.items()},
            "correct": correct,
            "gains": gains,
            "turn_over": self.turn_over,
            "hidden": hidden if self.turn_over else None,
        }
        self.stage = Stage.REVEAL
        self.deadline = now + self.settings["reveal_seconds"]
        names = ", ".join(self.players[p].name for p in correct) or "없음"
        self._changed(now, f"정답자: {names}")

    def _advance(self, now):
        if not self.turn_over:
            self.phase_no += 1
            self._start_hint_phase(now)
            return
        self.history.append({
            "round": self.round_no, "setter": self.setter.name, "word": self.setter.hidden,
            "hints": list(self.hints), "phases": self.phase_no,
            "correct": [self.players[p].name for p in self.last_reveal["correct"]],
        })
        self.turn_idx += 1
        if self.turn_idx < len(self.order):
            self._begin_turn(now)
        elif self.round_no < ROUNDS:
            self._start_round(self.round_no + 1, now)
        else:
            self.stage = Stage.FINISHED
            self.deadline = None
            self._changed(now, "게임 종료")

    # ------------------------------------------------------------------ clock
    def tick(self, now):
        """Apply time-outs. Returns True if the state changed."""
        if self.deadline is None or now < self.deadline:
            return False
        if self.stage == Stage.HINT:
            self._reveal_top_word(now)
            self._start_guess(now)
        elif self.stage == Stage.GUESS:
            self._resolve_guess(now)
        elif self.stage == Stage.REVEAL:
            self._advance(now)
        else:
            return False
        return True

    def skip_reveal(self, now):
        """Everyone has seen the result — move on without waiting."""
        if self.stage == Stage.REVEAL:
            self._advance(now)

    # ------------------------------------------------------------------ results
    def ranking(self):
        ordered = sorted(self.players.values(), key=lambda p: -p.score)
        result, rank = [], 0
        for i, p in enumerate(ordered):
            if i == 0 or p.score != ordered[i - 1].score:
                rank = i + 1
            result.append({"rank": rank, "name": p.name, "score": p.score, "pid": p.pid})
        return result

    # ------------------------------------------------------------------ view
    def view(self, pid):
        """Everything player `pid` may see (other players' words stay secret)."""
        me = self.players.get(pid)
        setter = self.setter if self.stage in (Stage.HINT, Stage.GUESS, Stage.REVEAL) else None
        v = {
            "stage": self.stage, "version": self.version, "settings": self.settings,
            "host": self.host_pid, "round": self.round_no, "phase": self.phase_no,
            "players": [p.public() for p in self.players.values()],
            "order": [self.players[p].name for p in self.order],
            "turn": self.turn_idx, "deadline": self.deadline,
            "setter": setter.pid if setter else None,
            "hints": self.hints if setter else [],
            "hints_left": MAX_HINTS_PER_PHASE - self.hints_in_phase,
            "submitted": list(self.guesses) if self.stage == Stage.GUESS else [],
            "reveal": self.last_reveal if self.stage == Stage.REVEAL else None,
            "envelopes": [{"index": i, "taken_by": self.players[self.envelope_owner[i]].name
                           if i in self.envelope_owner else None} for i in range(len(self.envelopes))],
            "chosen": [p.pid for p in self.players.values() if p.hidden is not None],
            "history": self.history,
            "ranking": self.ranking() if self.stage == Stage.FINISHED else None,
            "me": None,
        }
        if me:
            v["me"] = {
                "pid": me.pid, "name": me.name, "envelope": me.envelope, "used": me.used_words,
                "hidden": me.hidden, "pieces": me.pieces,
                "piece_used": me.pid in self.piece_used,
                "my_guess": self.guesses.get(me.pid) if self.stage == Stage.GUESS else None,
            }
        return v
