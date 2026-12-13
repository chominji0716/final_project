// SHADOW WORD client — plain JavaScript, no libraries.
// The server pushes the whole game view over Server-Sent Events; every change re-renders the page.
"use strict";

const STORE_KEY = "shadow-word-session";
const HIT = 95;
const LEVEL_NAMES = { easy: "초급", normal: "중급", hard: "고급" };
const botTag = (p) => (p.bot ? `AI·${LEVEL_NAMES[p.level] || ""}` : null);
const app = document.getElementById("app");
const topinfo = document.getElementById("topinfo");

let session = JSON.parse(localStorage.getItem(STORE_KEY) || "null"); // {code, pid, token}
let view = null;          // latest game view from the server
let clockOffset = 0;      // server time - local time (seconds)
let stream = null;
let timerHandle = null;
let lastSoundKey = "";
let draft = {};           // text typed into inputs survives re-renders
let animated = { key: "", count: 0 };   // only newly revealed hints get the entrance animation

// ------------------------------------------------------------------ helpers
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, "");
    else if (v !== false && v != null) el.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

function toast(msg, kind = "error") {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.className = `toast show ${kind === "info" ? "info" : ""}`;
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.className = "toast"), 2600);
}

const sounds = {};
function play(name) {
  try {
    sounds[name] = sounds[name] || new Audio(`sounds/${name}.wav`);
    sounds[name].currentTime = 0;
    sounds[name].play().catch(() => {});
  } catch (e) { /* sound is optional */ }
}

async function post(path, body) {
  const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "요청 실패");
  return data;
}

async function act(type, extra = {}) {
  try {
    await post("/api/action", { ...session, type, ...extra });
    return true;
  } catch (e) {
    toast(e.message);
    return false;
  }
}

const me = () => view && view.me;
const player = (pid) => view.players.find((p) => p.pid === pid);
const isHost = () => view && session && view.host === session.pid;
const secondsLeft = () => (view && view.deadline ? Math.max(0, view.deadline - (Date.now() / 1000 + clockOffset)) : null);

function fmtTime(s) {
  const m = Math.floor(s / 60), r = Math.floor(s % 60);
  return `${m}:${String(r).padStart(2, "0")}`;
}

function inputBound(key, attrs) {
  const el = h("input", { type: "text", ...attrs });
  el.value = draft[key] || "";
  el.addEventListener("input", () => (draft[key] = el.value));
  return el;
}

// ------------------------------------------------------------------ connection
function connect() {
  if (stream) stream.close();
  const q = new URLSearchParams(session).toString();
  stream = new EventSource(`/api/stream?${q}`);
  stream.onmessage = (ev) => {
    const prev = view;
    view = JSON.parse(ev.data);
    clockOffset = view.server_time - Date.now() / 1000;
    if (!view.me) return leaveRoom("방에서 나가졌어요.");
    soundFor(prev, view);
    render();
  };
  stream.onerror = async () => {
    // a 403 means the room or token is gone; anything else is retried by EventSource
    const res = await fetch(`/api/stream?${q}`, { method: "GET" }).catch(() => null);
    if (res && res.status === 403) leaveRoom("방이 사라졌어요. 새로 입장해 주세요.");
    else if (res && res.body) res.body.cancel();
  };
}

function leaveRoom(msg) {
  if (stream) stream.close();
  stream = null; view = null; session = null; draft = {};
  localStorage.removeItem(STORE_KEY);
  if (msg) toast(msg, "info");
  render();
}

function saveSession(data) {
  session = { code: data.code, pid: data.pid, token: data.token };
  localStorage.setItem(STORE_KEY, JSON.stringify(session));
  connect();
}

// sound cues on state changes
function soundFor(prev, cur) {
  const key = `${cur.stage}|${cur.round}|${cur.turn}|${cur.phase}|${cur.hints.length}`;
  if (key === lastSoundKey || !prev) { lastSoundKey = key; return; }
  lastSoundKey = key;
  if (cur.stage === "reveal") play(cur.reveal && cur.reveal.correct.length ? "correct" : "wrong");
  else if (cur.stage === "hint" && (prev.stage !== "hint" || prev.phase !== cur.phase)) play("start");
  else if (cur.hints.length > (prev.hints || []).length) play("hint");
}

// ------------------------------------------------------------------ screens
function render() {
  clearInterval(timerHandle);
  const active = document.activeElement && document.activeElement.dataset.key;
  app.replaceChildren(screen());
  topinfo.replaceChildren(...topInfo());
  if (active) {
    const el = app.querySelector(`[data-key="${active}"]`);
    if (el) { el.focus(); el.setSelectionRange(el.value.length, el.value.length); }
  }
  if (view && view.deadline) timerHandle = setInterval(updateTimer, 250);
}

function topInfo() {
  if (!view) return [];
  return [h("span", {}, "방 코드 ", h("b", {}, view.code)), h("span", {}, me().name),
    h("button", { class: "ghost small", onclick: () => { act("leave"); leaveRoom(); } }, "나가기")];
}

function screen() {
  if (!session || !view) return session ? h("p", { class: "muted" }, "연결 중…") : homeScreen();
  switch (view.stage) {
    case "lobby": return lobbyScreen();
    case "envelope": return envelopeScreen();
    case "word_select": return wordScreen();
    case "hint": case "guess": case "reveal": return tableScreen();
    case "finished": return resultScreen();
  }
  return h("p", {}, "알 수 없는 상태");
}

function homeScreen() {
  const name = inputBound("name", { placeholder: "닉네임 (최대 12자)", maxlength: 12, "data-key": "name" });
  const code = inputBound("code", { placeholder: "초대코드 6자리", maxlength: 6, class: "code", "data-key": "code" });
  const create = async () => {
    try { saveSession(await post("/api/create", { name: name.value })); } catch (e) { toast(e.message); }
  };
  const join = async () => {
    try { saveSession(await post("/api/join", { name: name.value, code: code.value })); } catch (e) { toast(e.message); }
  };
  code.addEventListener("keydown", (e) => e.key === "Enter" && join());
  return h("div", {},
    h("section", { class: "hero" },
      h("img", { src: "emblem.svg", alt: "" }),
      h("div", { class: "eyebrow" }, "a game of hidden words"),
      h("h1", {}, "SHADOW WORD"),
      h("p", {}, "AI가 매기는 단어 유사도로 내 단어는 숨기고, 상대의 단어는 밝혀내라.")),
    h("div", { class: "panel home-card" },
      h("div", { class: "field" }, h("label", { class: "eyebrow" }, "Nickname"), name),
      h("button", { class: "primary", style: "width:100%", onclick: create }, "방 만들기"),
      h("div", { class: "divider" }, "— OR —"),
      h("div", { class: "field" }, h("label", { class: "eyebrow" }, "Invite code"), code),
      h("button", { style: "width:100%", onclick: join }, "초대코드로 입장")),
    rulesPanel());
}

function rulesPanel() {
  return h("section", { class: "rules" },
    h("div", { class: "eyebrow" }, "Rules"),
    h("ol", {},
      h("li", {}, "2~6명, 2라운드. 라운드마다 모두가 한 번씩 출제자가 되고, 출제 순서는 추첨으로 정해요."),
      h("li", {}, "게임 전 명사 5개가 든 봉투를 하나 고르고, 라운드마다 그중 하나를 히든 워드로 정해요(재사용 불가)."),
      h("li", {}, "출제자는 힌트(명사)를 최대 10개 내고, 힌트마다 AI 유사도가 공개돼요. 95% 이상이 나오면 힌트 제시가 바로 끝나요. 10개를 다 쓰거나 시간이 끝나면 히든 워드와 가장 비슷한 단어가 공개돼요."),
      h("li", {}, "나머지 플레이어는 답을 동시에 공개해요. 피스 1개를 쓰면 답을 하나 더 쓸 수 있어요(워드당 1개)."),
      h("li", {}, "맞힌 사람은 +1점, 아무도 못 맞히면 출제자가 1·2·3차 힌트마다 1·2·3점을 얻고 다음 힌트로 넘어가요(최대 3차)."),
      h("li", {}, "2라운드는 모든 점수가 2배예요.")),
    h("p", { class: "muted", style: "font-size:12px" },
      "규칙 출처: 넷플릭스 「데블스 플랜: 데드 어게인」 메인매치 '히든 워드'. 이 프로젝트는 방송과 무관한 학생 과제용 구현이에요."));
}

function lobbyScreen() {
  const players = view.players;
  const seats = [];
  for (let i = 0; i < 6; i++) {
    const p = players[i];
    if (!p) { seats.push(h("div", { class: "seat empty" }, "빈 자리")); continue; }
    seats.push(h("div", { class: "seat" },
      h("div", { class: "tag" }, p.pid === view.host ? "HOST" : p.bot ? botTag(p) : "PLAYER"),
      h("div", { class: "name" }, p.name),
      isHost() && p.pid !== session.pid
        ? h("button", { class: "ghost small kick", onclick: () => act("kick", { target: p.pid }) }, "×") : null));
  }
  const s = view.settings;
  const settingInput = (key, label, unit) => {
    const el = h("input", { type: "number", value: s[key], disabled: !isHost() });
    el.addEventListener("change", () => act("settings", { settings: { [key]: Number(el.value) } }));
    return h("div", { class: "setting" }, h("span", {}, label, h("span", { class: "muted" }, ` (${unit})`)), el);
  };
  return h("div", {},
    h("div", { class: "panel invite" },
      h("div", { class: "eyebrow" }, "Invite code"),
      h("div", { class: "code-big" }, view.code),
      h("div", { class: "muted" }, `같은 Wi-Fi 친구는 http://${view.lan_host || location.host} 접속 → 초대코드 입력`),
      h("div", { class: "row", style: "justify-content:center;margin-top:12px" },
        h("button", { class: "small", onclick: () => navigator.clipboard.writeText(view.code).then(() => toast("복사했어요", "info")) }, "코드 복사"))),
    h("div", { class: "grid2", style: "margin-top:20px" },
      h("div", { class: "panel" }, h("h2", {}, `플레이어 ${players.length} / 6`), h("div", { class: "seats" }, seats),
        isHost() ? h("div", { class: "row", style: "margin-top:16px" },
          levelSelect(),
          h("button", { onclick: () => act("add_bot", { level: draft.level || "normal" }), disabled: players.length >= 6 }, "+ AI 플레이어"),
          h("button", { class: "primary", onclick: () => act("start"), disabled: players.length < 2 }, "게임 시작"))
          : h("p", { class: "muted", style: "margin-top:16px" }, "방장이 게임을 시작하길 기다리는 중…")),
      h("div", { class: "panel" }, h("h2", {}, "방 설정"),
        settingInput("hint_seconds", "힌트 제시 제한시간", "초, 원작 900"),
        settingInput("guess_seconds", "정답 유추 제한시간", "초, 원작 300"),
        settingInput("start_pieces", "시작 피스", "개"),
        settingInput("reveal_seconds", "결과 공개 시간", "초"),
        h("p", { class: "muted", style: "font-size:12px" }, isHost() ? "방장만 바꿀 수 있어요." : "방장이 정한 설정이에요."))),
    rulesPanel());
}

function levelSelect() {
  const sel = h("select", { class: "level", title: "추가할 AI의 난이도" },
    ["easy", "normal", "hard"].map((lv) => h("option", { value: lv }, `AI ${LEVEL_NAMES[lv]}`)));
  sel.value = draft.level || "normal";
  sel.addEventListener("change", () => (draft.level = sel.value));
  return sel;
}

function envelopeScreen() {
  const mine = me().envelope;
  return h("div", { class: "panel" },
    h("div", { class: "eyebrow" }, "Choose an envelope"),
    h("h2", { style: "margin:6px 0 18px" }, mine ? "다른 플레이어가 고르는 중…" : "봉투를 하나 고르세요. 안에 명사 5개가 들어 있어요."),
    h("div", { class: "envelopes" }, view.envelopes.map((e) =>
      h("div", { class: `envelope ${e.taken_by ? "taken" : ""}`, onclick: () => !e.taken_by && !mine && act("envelope", { index: e.index }) },
        h("div", { class: "seal" }), h("div", { class: "who" }, e.taken_by || `No. ${e.index + 1}`)))));
}

function wordScreen() {
  const m = me();
  const waiting = view.players.filter((p) => !view.chosen.includes(p.pid)).map((p) => p.name);
  return h("div", { class: "panel" },
    h("div", { class: "eyebrow" }, `Round ${view.round}`),
    h("h2", { style: "margin:6px 0 6px" }, m.hidden ? "히든 워드를 정했어요" : "이번 라운드에 숨길 단어를 고르세요"),
    h("p", { class: "muted" }, "한 번 쓴 단어는 다시 쓸 수 없어요. 다른 사람에게는 보이지 않아요."),
    h("div", { class: "word-cards", style: "margin:18px 0" }, m.envelope.map((w) => {
      const used = m.used.includes(w) && w !== m.hidden;
      return h("div", { class: `word-card ${used ? "used" : ""} ${w === m.hidden ? "chosen" : ""}`,
        onclick: () => !m.hidden && !used && act("choose", { word: w }) }, w);
    })),
    h("p", { class: "muted" }, waiting.length ? `기다리는 중: ${waiting.join(", ")}` : "모두 골랐어요!"));
}

function scoreBoard() {
  const setter = view.setter;
  return h("div", { class: "panel board" }, h("h2", {}, "Players"),
    view.players.map((p) => {
      const tags = [p.pid === setter ? "출제자" : null, botTag(p), `피스 ${p.pieces}`,
        view.stage === "guess" && view.submitted.includes(p.pid) ? "제출 ✓" : null].filter(Boolean);
      return h("div", { class: `player ${p.pid === setter ? "setter" : ""} ${p.online || p.bot ? "" : "offline"}` },
        h("div", { class: "nm" }, h("span", {}, h("span", { class: "dot" }), p.name), h("span", { class: "meta" }, tags.join(" · "))),
        h("div", { class: "score" }, p.score));
    }),
    view.order.length ? h("p", { class: "muted", style: "font-size:12px;margin:12px 0 0" }, `출제 순서: ${view.order.join(" → ")}`) : null);
}

function hintList() {
  if (!view.hints.length) return h("div", { class: "empty-hints" }, "아직 공개된 힌트가 없어요");
  const key = `${view.round}-${view.turn}`;
  const seen = animated.key === key ? animated.count : 0;
  animated = { key, count: view.hints.length };
  return view.hints.map((x, i) => h("div", { class: `hint ${i >= seen ? "new" : ""} ${x.score >= HIT ? "hit" : ""} ${x.by === "reveal" ? "reveal" : ""}` },
    h("div", { class: "ph" }, x.by === "reveal" ? "AI 공개" : `${x.phase}차`),
    h("div", {}, h("div", { class: "w" }, x.word), h("div", { class: "bar" }, h("i", { style: `width:${x.score}%` }))),
    h("div", { class: "pct" }, `${x.score.toFixed(1)}%`)));
}

function tableScreen() {
  const setter = player(view.setter);
  const iAmSetter = view.setter === session.pid;
  const t = secondsLeft();
  const stageName = { hint: "힌트 제시", guess: "정답 유추", reveal: "결과 공개" }[view.stage];
  return h("div", {},
    h("div", { class: "status" },
      h("div", {},
        h("div", { class: "row" }, h("span", { class: "badge" }, `ROUND ${view.round} / 2`), view.round === 2 ? h("span", { class: "badge x2" }, "점수 ×2") : null,
          h("span", { class: "badge" }, `${view.phase}차 힌트`), h("span", { class: "badge" }, stageName)),
        h("div", { class: "title", style: "margin-top:8px" }, h("em", {}, setter.name), "의 히든 워드")),
      h("div", { class: `timer ${t !== null && t <= 10 && view.stage !== "reveal" ? "warn" : ""}`, id: "timer" }, t !== null ? fmtTime(t) : "")),
    h("div", { class: "table" },
      scoreBoard(),
      h("div", { class: "panel" },
        iAmSetter ? h("div", { class: "my-word" }, h("span", { class: "muted" }, "나의 히든 워드"), h("b", {}, me().hidden)) : null,
        h("div", { class: "hints" }, hintList()),
        h("div", { class: "action" }, actionArea(iAmSetter, setter)))));
}

function actionArea(iAmSetter, setter) {
  const m = me();
  if (view.stage === "hint") {
    if (!iAmSetter) return h("p", { class: "muted" }, `${setter.name}님이 힌트를 고르는 중… (이번 차수 남은 힌트 ${view.hints_left}개)`);
    const inp = inputBound("hint", { placeholder: "힌트 명사 입력 후 Enter", "data-key": "hint", maxlength: 12 });
    const send = async () => {
      const word = inp.value;
      draft.hint = "";                       // clear first: the server's update may re-render before act() returns
      if (!(await act("hint", { word }))) draft.hint = word;
      render();
    };
    inp.addEventListener("keydown", (e) => e.key === "Enter" && send());
    return h("div", {},
      h("div", { class: "row" }, inp, h("button", { class: "primary", onclick: send }, "힌트 공개")),
      h("p", { class: "muted", style: "font-size:13px" }, `남은 힌트 ${view.hints_left}개 · 유사도 ${HIT}% 이상이면 바로 정답 유추로 넘어가요. 10개를 다 쓰거나 시간이 끝나면 AI가 가장 비슷한 단어를 공개해요.`));
  }
  if (view.stage === "guess") {
    if (iAmSetter) return h("p", { class: "muted" }, "다른 플레이어들이 답을 적는 중…");
    if (m.my_guess) return h("p", { class: "muted" }, `제출 완료: ${m.my_guess.words.join(", ")} — 모두 낼 때까지 기다려요.`);
    const a = inputBound("g1", { placeholder: "정답 단어", "data-key": "g1", maxlength: 12 });
    const canPiece = m.pieces > 0 && !m.piece_used;
    const b = inputBound("g2", { placeholder: "피스로 추가 답안", "data-key": "g2", maxlength: 12, disabled: !draft.usePiece });
    const toggle = h("input", { type: "checkbox", disabled: !canPiece });
    toggle.checked = !!draft.usePiece && canPiece;
    toggle.addEventListener("change", () => { draft.usePiece = toggle.checked; render(); });
    const send = async () => {
      const words = [a.value, toggle.checked ? b.value : ""].filter((w) => w.trim());
      if (await act("guess", { words })) { draft.g1 = draft.g2 = ""; draft.usePiece = false; render(); }
    };
    a.addEventListener("keydown", (e) => e.key === "Enter" && send());
    return h("div", {},
      h("div", { class: "row" }, a, toggle.checked ? b : null, h("button", { class: "primary", onclick: send }, "답 제출")),
      h("label", { class: "piece-toggle", style: "margin-top:10px" }, toggle,
        canPiece ? `피스 1개 사용해 답 하나 더 쓰기 (보유 ${m.pieces}개)` : m.piece_used ? "이 워드에는 이미 피스를 썼어요" : "피스가 없어요"));
  }
  // reveal
  const r = view.reveal;
  const gainText = Object.entries(r.gains).map(([pid, pts]) => `${player(pid).name} +${pts}`).join(", ");
  return h("div", {},
    r.hidden ? h("div", { class: "answer" }, h("div", { class: "eyebrow" }, "Hidden word"), h("b", {}, r.hidden)) : null,
    h("p", { style: "text-align:center" }, r.correct.length ? `정답자 ${r.correct.map((p) => player(p).name).join(", ")}` :
      r.turn_over ? "아무도 맞히지 못했어요. 출제자 승리!" : "아무도 맞히지 못했어요. 다음 힌트로 넘어가요."),
    h("div", { class: "reveal-grid" }, view.players.filter((p) => p.pid !== view.setter).map((p) => {
      const g = r.guesses[p.pid];
      return h("div", { class: `guess-card ${r.correct.includes(p.pid) ? "correct" : ""}` },
        h("div", { class: "who" }, p.name, g && g.piece ? " · 피스" : ""),
        h("div", { class: "ws" }, g ? g.words.join(" / ") : "—"));
    })),
    h("p", { class: "muted", style: "text-align:center" }, `점수: ${gainText}`),
    isHost() ? h("div", { class: "row", style: "justify-content:center" }, h("button", { class: "small", onclick: () => act("skip_reveal") }, "바로 다음으로")) : null);
}

function updateTimer() {
  const el = document.getElementById("timer");
  const t = secondsLeft();
  if (!el || t === null) return;
  el.textContent = fmtTime(t);
  const warn = t <= 10 && view.stage !== "reveal";
  el.classList.toggle("warn", warn);
  if (warn && t > 0 && Math.ceil(t) !== updateTimer.last) { updateTimer.last = Math.ceil(t); play("tick"); }
}

function resultScreen() {
  const rk = view.ranking;
  const top3 = [rk[1], rk[0], rk[2]].filter(Boolean);
  const heights = { 1: 150, 2: 110, 3: 80 };
  return h("div", {},
    h("section", { class: "hero", style: "padding-bottom:0" }, h("div", { class: "eyebrow" }, "Final result"), h("h1", { style: "font-size:40px" }, "GAME OVER")),
    h("div", { class: "podium" }, top3.map((p) => h("div", { class: "p" },
      h("div", { class: "nm" }, p.name), h("div", { class: "muted", style: "margin-bottom:6px" }, `${p.score}점`),
      h("div", { class: "block", style: `height:${heights[p.rank] || 60}px` }, p.rank)))),
    h("div", { class: "grid2" },
      h("div", { class: "panel" }, h("h2", {}, "순위"),
        h("table", { class: "hist" }, h("tr", {}, h("th", {}, "순위"), h("th", {}, "플레이어"), h("th", {}, "점수")),
          rk.map((p) => h("tr", {}, h("td", {}, p.rank), h("td", {}, p.name), h("td", {}, p.score))))),
      h("div", { class: "panel" }, h("h2", {}, "히든 워드 기록"),
        h("table", { class: "hist" }, h("tr", {}, h("th", {}, "R"), h("th", {}, "출제자"), h("th", {}, "히든 워드"), h("th", {}, "힌트"), h("th", {}, "정답자")),
          view.history.map((t) => h("tr", {}, h("td", {}, t.round), h("td", {}, t.setter), h("td", {}, t.word),
            h("td", {}, `${t.hints.length}개 / ${t.phases}차`), h("td", {}, t.correct.join(", ") || "—")))))),
    h("div", { class: "row", style: "justify-content:center;margin-top:24px" }, h("button", { class: "primary", onclick: () => leaveRoom() }, "처음으로")));
}

// ------------------------------------------------------------------ start
if (session) connect();
render();
