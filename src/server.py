"""SHADOW WORD server — Python standard library only.

    python src/server.py            (then open http://localhost:8000)
    python src/server.py --port 8080

Friends on the same Wi-Fi open http://<this PC's IP>:8000 (printed at start-up)
and join with the 6-letter invite code.

HTTP API (JSON):
  POST /api/create  {name}                      -> {code, pid, token}
  POST /api/join    {code, name}                -> {code, pid, token}
  POST /api/action  {code, pid, token, type, ...}  -> {ok} or {error}
  GET  /api/stream?code=&pid=&token=            -> Server-Sent Events, one JSON view per change
"""
import argparse
import json
import os
import secrets
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from bot import DEFAULT_LEVEL, LEVELS, BotBrain  # noqa: E402
from game import Game, GameError, MAX_PLAYERS, Stage  # noqa: E402
from similarity import SimilarityEngine  # noqa: E402
import sounds                         # noqa: E402

WEB_DIR = SRC / "web"
LOG_DIR = ROOT / "logs"
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"   # no 0/O, 1/I: easy to read aloud
CODE_LENGTH = 6
TICK_SECONDS = 0.25
KEEPALIVE_SECONDS = 15
ROOM_IDLE_SECONDS = 3 * 60 * 60
BOT_NAMES = ["그림자", "가면", "까마귀", "올빼미", "여우", "늑대"]
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "application/javascript; charset=utf-8", ".wav": "audio/wav",
                 ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}


def new_invite_code(existing, rng=secrets):
    """6 characters from a 32-letter alphabet (32^6 ~ 1.07e9 codes), retried on collision."""
    while True:
        code = "".join(rng.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
        if code not in existing:
            return code


class Room:
    def __init__(self, code, similarity):
        self.code = code
        self.game = Game(similarity)
        self.tokens = {}                     # pid -> token
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.last_active = time.time()
        self.bots = {}                       # pid -> BotBrain
        self.listeners = {}                  # pid -> number of open streams
        self.logged = False                  # game log written to logs/

    def notify(self):
        self.last_active = time.time()
        self.changed.notify_all()


class Lobby:
    """All rooms, plus the background clock that applies time-outs and runs bots."""

    def __init__(self, similarity, bot_instant=None):
        self.sim = similarity
        # SHADOW_BOT_INSTANT=1 turns off the bots' thinking delay (tests / experiments)
        self.bot_instant = os.environ.get("SHADOW_BOT_INSTANT") == "1" if bot_instant is None else bot_instant
        self.rooms = {}
        self.lock = threading.Lock()
        threading.Thread(target=self._clock, daemon=True).start()

    def create_room(self, name):
        with self.lock:
            code = new_invite_code(self.rooms)
            room = self.rooms[code] = Room(code, self.sim)
        return room, self.join(room, name)

    def join(self, room, name):
        with room.lock:
            pid = secrets.token_hex(4)
            room.game.add_player(pid, name, now=time.time())
            room.tokens[pid] = secrets.token_urlsafe(16)
            room.notify()
            return pid

    def get(self, code):
        room = self.rooms.get((code or "").strip().upper())
        if room is None:
            raise GameError("초대코드에 맞는 방이 없어요.")
        return room

    def _clock(self):
        while True:
            time.sleep(TICK_SECONDS)
            now = time.time()
            for code, room in list(self.rooms.items()):
                with room.lock:
                    changed = room.game.tick(now)
                    for pid, brain in room.bots.items():
                        changed |= brain.step(room.game, now)
                    if changed:
                        room.notify()
                    if room.game.stage == Stage.FINISHED and not room.logged:
                        save_log(room)
                        room.logged = True
                if now - room.last_active > ROOM_IDLE_SECONDS:
                    with self.lock:
                        self.rooms.pop(code, None)


def save_log(room):
    LOG_DIR.mkdir(exist_ok=True)
    g = room.game
    data = {"code": room.code, "settings": g.settings, "ranking": g.ranking(),
            "history": g.history, "events": g.events}
    path = LOG_DIR / f"game_{time.strftime('%Y%m%d_%H%M%S')}_{room.code}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def handle_action(lobby, room, pid, body):
    """Apply one player action to the room's game (caller holds room.lock)."""
    g, now, kind = room.game, time.time(), body.get("type")
    if kind == "settings":
        g.update_settings(pid, body.get("settings", {}), now)
    elif kind == "add_bot":
        if pid != g.host_pid:
            raise GameError("방장만 봇을 넣을 수 있어요.")
        if len(g.players) >= MAX_PLAYERS:
            raise GameError("방이 가득 찼어요.")
        taken = {p.name for p in g.players.values()}
        name = next(f"AI {n}" for n in BOT_NAMES if f"AI {n}" not in taken)
        level = body.get("level", DEFAULT_LEVEL)
        if level not in LEVELS:
            raise GameError("AI 난이도를 확인해 주세요.")
        bot_pid = "bot-" + secrets.token_hex(3)
        brain = BotBrain(bot_pid, lobby.sim, level=level, instant=lobby.bot_instant)
        g.add_player(bot_pid, name, is_bot=True, now=now)
        g.players[bot_pid].bot_level = level
        room.bots[bot_pid] = brain
    elif kind == "kick":
        if pid != g.host_pid:
            raise GameError("방장만 내보낼 수 있어요.")
        target = body.get("target")
        g.remove_player(target, now)
        room.bots.pop(target, None)
        room.tokens.pop(target, None)
    elif kind == "leave":
        g.remove_player(pid, now)
        if g.stage == Stage.LOBBY:
            room.tokens.pop(pid, None)
    elif kind == "start":
        g.start(pid, now)
    elif kind == "envelope":
        g.pick_envelope(pid, int(body.get("index", -1)), now)
    elif kind == "choose":
        g.choose_word(pid, body.get("word"), now)
    elif kind == "hint":
        g.submit_hint(pid, body.get("word"), now)
    elif kind == "guess":
        g.submit_guess(pid, body.get("words", []), now)
    elif kind == "skip_reveal":
        if pid != g.host_pid:
            raise GameError("방장만 넘길 수 있어요.")
        g.skip_reveal(now)
    else:
        raise GameError("알 수 없는 요청이에요.")
    room.notify()


class Handler(BaseHTTPRequestHandler):
    lobby = None
    lan_host = ""                            # "192.168.x.x:8000", shown in the lobby
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):      # keep the console quiet
        pass

    # ---------------------------------------------------------------- helpers
    def _send(self, status, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def _auth(self, code, pid, token):
        room = self.lobby.get(code)
        if not pid or room.tokens.get(pid) != token:
            raise GameError("방 정보가 만료됐어요. 다시 입장해 주세요.")
        return room

    # ---------------------------------------------------------------- routes
    def do_POST(self):
        try:
            body = self._body()
            path = urlparse(self.path).path
            if path == "/api/create":
                room, pid = self.lobby.create_room(body.get("name"))
                self._send(200, {"code": room.code, "pid": pid, "token": room.tokens[pid]})
            elif path == "/api/join":
                room = self.lobby.get(body.get("code"))
                pid = self.lobby.join(room, body.get("name"))
                self._send(200, {"code": room.code, "pid": pid, "token": room.tokens[pid]})
            elif path == "/api/action":
                room = self._auth(body.get("code"), body.get("pid"), body.get("token"))
                with room.lock:
                    handle_action(self.lobby, room, body["pid"], body)
                self._send(200, {"ok": True})
            else:
                self._send(404, {"error": "not found"})
        except GameError as e:
            self._send(400, {"error": str(e)})
        except (ValueError, KeyError) as e:
            self._send(400, {"error": f"잘못된 요청: {e}"})

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/stream":
            return self._stream(parse_qs(url.query))
        if url.path == "/api/ping":
            return self._send(200, {"t": time.time()})
        rel = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
        file = (WEB_DIR / rel).resolve()
        if WEB_DIR not in file.parents or not file.is_file():
            return self._send(404, b"not found", "text/plain")
        self._send(200, file.read_bytes(), CONTENT_TYPES.get(file.suffix, "application/octet-stream"))

    def _stream(self, q):
        one = lambda k: (q.get(k) or [""])[0]
        try:
            room = self._auth(one("code"), one("pid"), one("token"))
        except GameError as e:
            return self._send(403, {"error": str(e)})
        pid = one("pid")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.close_connection = True
        with room.lock:
            room.listeners[pid] = room.listeners.get(pid, 0) + 1
            if pid in room.game.players:
                room.game.players[pid].online = True
                room.notify()
        sent = -1
        try:
            while True:
                with room.lock:
                    if room.game.version == sent:
                        room.changed.wait(KEEPALIVE_SECONDS)
                    if pid not in room.tokens:
                        break
                    if room.game.version == sent:
                        payload = None
                    else:
                        view = room.game.view(pid)
                        view.update(code=room.code, server_time=time.time(), lan_host=Handler.lan_host)
                        payload = json.dumps(view, ensure_ascii=False)
                        sent = room.game.version
                if payload is None:
                    self.wfile.write(b": keepalive\n\n")
                else:
                    self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()
        except (ConnectionError, OSError):
            pass
        finally:
            with room.lock:
                room.listeners[pid] -= 1
                if room.listeners[pid] == 0 and pid in room.game.players:
                    room.game.players[pid].online = False
                    room.notify()


def local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def make_server(port, data_dir=ROOT / "data"):
    sounds.ensure_sounds(WEB_DIR / "sounds")
    Handler.lobby = Lobby(SimilarityEngine(data_dir))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    return server


def main():
    parser = argparse.ArgumentParser(description="SHADOW WORD server")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    server = make_server(args.port)
    Handler.lan_host = f"{local_ip()}:{args.port}"
    print("SHADOW WORD 서버 실행 중")
    print(f"  이 PC에서:        http://localhost:{args.port}")
    print(f"  같은 Wi-Fi 친구:  http://{local_ip()}:{args.port}")
    print("  종료: Ctrl+C")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
