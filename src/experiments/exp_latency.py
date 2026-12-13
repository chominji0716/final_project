"""Experiment 4 — real-time sync: 6 players play whole games over real HTTP + SSE.

The server runs in this process on a local port. Six scripted clients each keep an
SSE stream open (like six browsers). A driver plays complete games through the
HTTP API (envelopes, words, hints, guesses) and, for every action, measures the
time from sending the request until ALL six clients have received the new state.

    python src/experiments/exp_latency.py
"""
import http.client
import json
import random
import statistics
import threading
import time

from common import RESULTS, save_json
from game import HIT_THRESHOLD
from server import Handler, make_server
from svgplot import Chart

PORT = 8765
PLAYERS = 6
GAMES = 3
SEED = 5
CORRECT_PROB = 0.35
FAST_SETTINGS = {"hint_seconds": 60, "guess_seconds": 30, "reveal_seconds": 30}


def post(path, body):
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    res = conn.getresponse()
    data = json.loads(res.read())
    conn.close()
    return res.status, data


class Client:
    """One player: credentials + an SSE listener thread that stores every view."""

    def __init__(self, creds):
        self.creds = creds
        self.events = []              # (local receive time, version)
        self.view = None
        self.errors = 0
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        q = "&".join(f"{k}={v}" for k, v in self.creds.items())
        self.conn = conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=120)
        conn.request("GET", f"/api/stream?{q}")
        res = conn.getresponse()
        self.sock = conn.sock or res.fp.raw._sock   # getresponse() hands the socket to the response
        buf = b""
        try:
            while True:
                line = res.fp.readline()
                if not line:
                    break
                if line.startswith(b"data: "):
                    buf = line[6:]
                elif line == b"\n" and buf:
                    view = json.loads(buf)
                    self.events.append((time.perf_counter(), view["version"]))
                    self.view = view
                    buf = b""
        except (OSError, ValueError):
            if not self.closed:
                self.errors += 1

    closed = False

    def close(self):
        self.closed = True
        try:
            self.sock.shutdown(2)
        except (OSError, AttributeError):
            pass

    def act(self, kind, **extra):
        status, data = post("/api/action", {**self.creds, "type": kind, **extra})
        return status == 200, data


def wait_for(cond, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def play_game(sim, rng, timings, game_no):
    status, data = post("/api/create", {"name": "방장"})
    host = Client(data)
    clients = [host]
    for i in range(1, PLAYERS):
        _, d = post("/api/join", {"code": data["code"], "name": f"플레이어{i}"})
        clients.append(Client(d))
    by_pid = {c.creds["pid"]: c for c in clients}
    wait_for(lambda: all(c.view and len(c.view["players"]) == PLAYERS for c in clients))
    failures = 0

    def timed(client, kind, **extra):
        nonlocal failures
        before = max(v for _, v in client.events)
        t0 = time.perf_counter()
        ok, resp = client.act(kind, **extra)
        if not ok:
            failures += 1
            print(f"  rejected {kind} {extra}: {resp.get('error')}", flush=True)
            return
        wait_for(lambda: all(c.events[-1][1] > before for c in clients), timeout=5)
        arrivals = [next((t for t, v in c.events if v > before), None) for c in clients]
        if None not in arrivals:
            timings.append({"game": game_no, "action": kind, "ms": 1000 * (max(arrivals) - t0),
                            "first_ms": 1000 * (min(arrivals) - t0)})

    host.act("settings", settings=FAST_SETTINGS)
    timed(host, "start")
    for i, c in enumerate(clients):
        timed(c, "envelope", index=i)
    stalled, last_version = 0, None
    while True:
        wait_for(lambda: host.view["stage"] not in ("envelope",), 5)
        v = host.view
        stalled = stalled + 1 if v["version"] == last_version else 0
        last_version = v["version"]
        if stalled > 5:                       # nothing changes: report instead of looping forever
            raise RuntimeError(f"game {game_no} stalled at stage {v['stage']} (round {v['round']}, turn {v['turn']})")
        if v["stage"] == "finished":
            break
        if v["stage"] == "word_select":
            for c in clients:
                me = c.view["me"]
                if me["hidden"] is None:
                    timed(c, "choose", word=next(w for w in me["envelope"] if w not in me["used"]))
        elif v["stage"] == "hint":
            setter = by_pid[v["setter"]]
            hidden = setter.view["me"]["hidden"]
            shown = {h["word"] for h in v["hints"]}
            options = [w for w, cos in sim.neighbors[hidden] if w not in shown]
            strong = [w for w in options if sim.to_score(hidden, dict(sim.neighbors[hidden])[w]) >= HIT_THRESHOLD]
            timed(setter, "hint", word=(strong or options)[0] if rng.random() < 0.7 else options[-1])
        elif v["stage"] == "guess":
            hidden = by_pid[v["setter"]].view["me"]["hidden"]
            for c in clients:
                if c.creds["pid"] != v["setter"] and c.creds["pid"] not in c.view["submitted"]:
                    timed(c, "guess", words=[hidden if rng.random() < CORRECT_PROB else "오답"])
        elif v["stage"] == "reveal":
            timed(host, "skip_reveal")
        current = host.view["version"]
        wait_for(lambda: host.view["version"] != current or host.view["stage"] == "finished", 2)
    final = host.view
    for c in clients:                        # close this game's streams before the next game
        c.close()
    total = sum(p["score"] for p in final["players"])
    return {"game": game_no, "turns": len(final["history"]), "failures": failures,
            "stream_errors": sum(c.errors for c in clients), "score_total": total,
            "ranking": [(r["name"], r["score"]) for r in final["ranking"]]}


def main():
    server = make_server(PORT)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sim = Handler.lobby.sim
    rng = random.Random(SEED)
    timings, games = [], []
    for g in range(1, GAMES + 1):
        games.append(play_game(sim, rng, timings, g))
        print(games[-1])
    ms = [t["ms"] for t in timings]
    by_action = {}
    for t in timings:
        by_action.setdefault(t["action"], []).append(t["ms"])
    summary = {
        "players": PLAYERS, "games": games, "actions_measured": len(ms),
        "mean_ms": round(statistics.mean(ms), 2), "median_ms": round(statistics.median(ms), 2),
        "p95_ms": round(sorted(ms)[int(0.95 * len(ms)) - 1], 2), "max_ms": round(max(ms), 2),
        "by_action_mean_ms": {k: round(statistics.mean(v), 2) for k, v in by_action.items()},
    }
    save_json("latency_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))

    # histogram as a step line: share of actions per 5 ms bin
    width = 5
    top = int(max(ms) // width + 1) * width
    bins = list(range(0, top + width, width))
    counts = [sum(b <= x < b + width for x in ms) for b in bins]
    ch = Chart(f"동기화 지연: 행동 → 6명 모두 화면 갱신까지 ({len(ms)}회)", "지연 시간 [ms]", "행동 수 [회]",
               xlim=(0, max(top, 50)), ylim=(0, max(counts) * 1.15))
    xs, ys = [], []
    for b, c in zip(bins, counts):
        xs += [b, b + width]
        ys += [c, c]
    ch.line(xs, ys, "5 ms 구간별 행동 수")
    ch.note(f"평균 {summary['mean_ms']:.1f} ms · 중앙값 {summary['median_ms']:.1f} ms · 95% {summary['p95_ms']:.1f} ms")
    ch.save(RESULTS / "sync_latency_hist.svg")
    server.shutdown()


if __name__ == "__main__":
    main()
