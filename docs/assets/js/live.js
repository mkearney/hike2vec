// Live win probability and expected points: the play-by-play feed and the in-browser models that read it.

import { isNum, clamp, ord, Phi } from "./util.js";
import { CFB } from "./league.js";
import { get, TEAMS } from "./data.js";

// ================================================================ LIVE
// A game's own page (/nfl/game/<id>/): score, situation, win probability before every play, EPA on every play, the
// biggest swings, team and player numbers, and every drive. Win probability and EPA come from the site's own
// models, run here in the browser from data/live_model.json (hike2vec/winprob.py writes it, as plain trees). While
// a game is on, the page re-reads the play-by-play feed every 20 seconds, only while the tab is visible. The Games
// page reads the scoreboard feed the same way, for live scores and win probability on its cards. College has its own
// models, trained on college plays, and live pages only for its bigger games (liveOK).
const FEED = `https://site.api.espn.com/apis/site/v2/sports/football/${CFB ? "college-football" : "nfl"}`;
const secs = (s) => { const m = /^(\d+):(\d+)/.exec(String(s || "")); return m ? +m[1] * 60 + +m[2] : NaN; };
let LIVE = null;   // the models: {ep, wp}, false when there are none
async function liveModel() { if (LIVE === null) LIVE = (await get("live_model.json", true)) || false; return LIVE; }
function forest(m, x) {
  let s = m.base;
  for (const [f, t, l, r] of m.trees) { let k = 0; while (f[k] >= 0) k = x[f[k]] <= t[k] ? l[k] : r[k]; s += t[k]; }
  return s;
}
const hsecOf = (q, c) => (q === 1 || q === 3 ? 900 + c : q >= 5 ? Math.min(c, 600) : c);
// college overtime has no clock: the models price every overtime play as if 10:00 were left, with one timeout a side
// (hike2vec/winprob.py does the same)
const wclk = (q, c) => (CFB && q >= 5 ? 600 : c);
const qName = (q) => (q >= 5 ? (q === 5 ? "OT" : `${q - 4}OT`) : ord(q));
const toCap = (q) => (q >= 5 ? (CFB ? 1 : 2) : 3);
const gsecOf = (q, c) => (q >= 5 ? c : (4 - clamp(q, 1, 4)) * 900 + c);
function epOf(down, togo, yl, hsec) {
  togo = clamp(togo, 1, 30); yl = clamp(yl, 1, 99); hsec = clamp(hsec, 0, 1800);
  return forest(LIVE.ep, [down, togo, yl, hsec, togo >= yl ? 1 : 0, hsec < 120 ? 1 : 0, Math.log1p(togo)]);
}
// the rest of the game as a random walk: how many standard deviations ahead the offense should finish. c: the fitted
// numbers, g: seconds left (winprob.formula has the same thing, explained)
function formula(c, s, ep, g, ot) {
  const f = clamp(g / 3600, 0, 1), k = 4 - s.down;
  const m = s.diff + ep + c.pre * s.pre * Math.max(f, 1e-9) ** c.fade + c.recv2 * s.recv2
    + f * (c.lead * s.diff * (ot ? 1 : 1 - f) + c.success * (s.sr || 0));
  const burn = s.diff > 0 && g <= 900 && !ot ? Math.max(k - s.toDef, 0) * 42 + 5 * k : 0;   // the time it can kneel away
  const left = ot ? f : clamp(Math.max(g - c.kneel * burn, 1) / 3600, 0, 1);
  return m / (c.sd * Math.sqrt(left + c.floor));
}
// the offense's chance to win: the trees and the formula, averaged in log-odds. s: {diff, pre, q, clock, down, togo, yl,
// toPos, toDef, home, recv2, sr}, all from its view. sr (successGap) can be left out: it counts as even.
function wpOf(s) {
  if (CFB && s.q >= 5 && LIVE.ot) {   // college overtime: its own small logistic model (score, expected points, forecast)
    const c = LIVE.ot.coef, ep = epOf(s.down, s.togo, s.yl, hsecOf(s.q, wclk(s.q, s.clock)));
    return 1 / (1 + Math.exp(-(LIVE.ot.intercept + c[0] * clamp(s.diff, -8, 8) + c[1] * ep + c[2] * s.pre)));
  }
  const ot = s.q >= 5 ? 1 : 0, g = gsecOf(s.q, s.clock), h = hsecOf(s.q, s.clock);
  const played = ot ? 1 : clamp(1 - g / 3600, 0, 1), ep = epOf(s.down, s.togo, s.yl, h);
  const x = [s.diff, s.pre, s.diff * Math.exp(4 * played), ep, g, h, s.down, clamp(s.togo, 1, 30),
    s.yl, s.toPos, s.toDef, s.home, s.recv2, ot];
  let lo = forest(LIVE.wp, x);
  if (LIVE.wp.form) {
    const p = clamp(Phi(formula(LIVE.wp.form, s, ep, g, ot)), 1e-6, 1 - 1e-6);
    lo = LIVE.wp.share * Math.log(p / (1 - p)) + (1 - LIVE.wp.share) * lo;
  }
  return 1 / (1 + Math.exp(-lo));
}
// plays that count toward a team's rates: passes and runs, without kneel-downs, spikes, and plays wiped out by a penalty
const counted = (p) => (p.kind === "pass" || p.kind === "rush") && !/kneels|takes a knee|kneel down|spiked|no play/.test(p.low);
// one team's success rate so far minus the other's, in tenths, each starting from 20 plays at 45 percent (winprob.success_gap)
const successGap = (a, b) => 10 * ((a.k + 9) / (a.n + 20) - (b.k + 9) / (b.n + 20));

// play kinds, as hike2vec/parse.py sorts them
const T_NON = new Set(["2", "21", "65", "66", "74", "75", "70", "79", "0", "41", "43"]);
const T_PASS = new Set(["24", "3", "67", "7", "26", "36", "80", "51"]), T_RUSH = new Set(["5", "68"]), T_FUM = new Set(["9", "29", "39"]);
const T_SPEC = new Set(["52", "53", "12", "32", "34", "59", "60", "17", "18", "37", "38", "30", "57", "61", "62", "40"]);
function playKind(type, low) {
  if (T_NON.has(type)) return "other";
  if (T_PASS.has(type)) return "pass";
  if (T_RUSH.has(type)) return low.includes("scrambles") ? "pass" : "rush";
  if (T_FUM.has(type)) return /punts|kicks|field goal|punt return/.test(low) ? "special" : / pass |sacked|scrambles/.test(low) ? "pass" : "rush";
  if (T_SPEC.has(type)) return "special";
  if (type === "8") return "penalty";
  return / pass |sacked/.test(low) ? "pass" : "other";
}
// "A.St. Brown", "W.Gallman Jr.", "A.Randle El", but not the next word in "M.Wilson INTERCEPTED" or "A.Brown. Coverage by"
const NAME = "[A-Z][A-Za-z]{0,3}\\.\\s?(?:St\\.\\s?)?[A-Z][A-Za-z'\\-]+(?:\\s(?:[A-Z][a-z][A-Za-z'\\-]*\\.?|II|III|IV))*";
const RE_LEAD = /^(?:\s*\([^)]*\)\s*)+/;
const RE_ACTOR = new RegExp(`^(${NAME})\\s+(pass|sacked|scrambles|up the middle|left|right|rush|for|to|kneels|spiked|FUMBLES|Aborted|steps|ran|runs|middle|end)`);
// a first name spelled out, or left off, in gamebook text: "Alex Smith pass incomplete short right", "Ryan sacked at"
const RE_ACTOR_WORDS = /^([A-Z][A-Za-z'\-]+(?: [A-Z][A-Za-z'.\-]+){0,2})\s+(pass(?= (?:incomplete )?(?:short|deep)\b)|sacked(?= at)|scrambles|up the middle|(?:left|right) (?:end|tackle|guard)|kneels|spiked)\b/;
const RE_TARGET = new RegExp(`pass (?:incomplete )?(?:(?:short|deep) )?(?:(?:left|middle|right) )?(?:intended for |to )(${NAME})`);
// notes in front of some plays: "M.Jerrell reported in as eligible.", "Direct snap to D.Henry.", "T.Hill at quarterback."
const RE_NOTE = new RegExp(`(?:[A-Z][\\w.,'\\- ]+? reported in as eligible[^.]*\\.|[Dd]irect [Ss]nap(?: to (?:${NAME}|[^.]+))?\\.|[A-Z][\\w.'\\- ]+? (?:in|at) (?:at )?(?:QB|quarterback)\\.)\\s*`, "g");
const RE_TRY = /^\s*(?:\([^)]*\)\s*)*TWO-POINT/, RE_PICK_SIX = / \d+ (?:Yds?|Yards?|Yrds?) Interception Return\b/;
const RE_TO = /Timeout #\d+ by ([A-Z]{2,4})/;
// college: "Timeout Texas, clock 02:00", matched to a team by name (winprob.caller_side)
const RE_TO_C = /^\s*Timeout\s+(?:#\d+\s+by\s+)?(.+?)\s*(?:,|\bclock\b|$)/i;
const normName = (s) => String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
const dice = (a, b) => {
  const pairs = (x) => { const o = new Set(); for (let i = 0; i < x.length - 1; i++) o.add(x.slice(i, i + 2)); return o; };
  const A = pairs(a), B = pairs(b);
  if (!A.size || !B.size) return 0;
  let n = 0; A.forEach((x) => { if (B.has(x)) n++; });
  return (2 * n) / (A.size + B.size);
};
function callerOf(text, home, away) {    // the id of the team that called a timeout, or null
  if (!CFB) {
    const tm = RE_TO.exec(text); if (!tm) return null;
    const ab = alias(tm[1]);
    return ab === alias(home.abbr) ? home.id : ab === alias(away.abbr) ? away.id : null;
  }
  const m = RE_TO_C.exec(text); if (!m) return null;
  const c = normName(m[1]); if (!c) return null;
  if (home.names.includes(c)) return home.id;
  if (away.names.includes(c)) return away.id;
  const sh = Math.max(0, ...home.names.map((x) => dice(c, x))), sa = Math.max(0, ...away.names.map((x) => dice(c, x)));
  return Math.max(sh, sa) < 0.5 || sh === sa ? null : sh > sa ? home.id : away.id;
}
const ABBR_ALIAS = { HST: "HOU", BLT: "BAL", ARZ: "ARI", CLV: "CLE", SL: "STL", WAS: "WSH", JAC: "JAX", LA: "LAR" };
const alias = (a) => ABBR_ALIAS[a] || a;
const halfOf = (q) => (q <= 2 ? 1 : q <= 4 ? 2 : 3);
const cleanText = (s) => String(s || "").replace(RE_LEAD, "").trim();

// One end of a play: down, distance, yards to the end zone, and the team with the ball. The feed gives field position
// twice, as the distance to the end zone and as a yard line counted from the home team's goal line. The NFL's distance is
// often wrong when the ball doesn't move or gets kicked away (still), so those plays use the yard line. In college the
// yard line only fills in for a blank distance. A kickoff has no down, though college lists it as first and ten, and a
// distance of 0 near the goal line means goal to go. hike2vec/parse.py (spot, situation) does the same for training.
const T_STILL = new Set(["3", "52", "17", "37", "59", "60", "18", "38", "40"]), T_KICKOFF = new Set(["53", "12", "32"]), GOAL_TO_GO = 30;
const RE_STILL = /pass incomplete|punts |punt is blocked|blocked punt|field goal(?! formation)/, RE_KICKOFF = /^(?:#\d+ )?[A-Z][\w'., \-]{1,40}? kick-?off\b/;
const isStill = (type, low) => T_STILL.has(type) || RE_STILL.test(low);
const isKickoff = (type, kind, text) => T_KICKOFF.has(type) || (kind !== "pass" && kind !== "rush" && RE_KICKOFF.test(text));
function situation(x, homeId, still, kickoff) {
  const team = x.team ? String(x.team.id) : null, on = (v) => isNum(v) && v >= 1 && v <= 99;
  const line = team && isNum(x.yardLine) ? (team === homeId ? 100 - x.yardLine : +x.yardLine) : null;
  const yl = on(line) && (!on(x.yardsToEndzone) || (still && !CFB)) ? line : x.yardsToEndzone;
  if (kickoff) return { down: null, togo: null, yl, team };
  return { down: x.down, togo: isNum(x.distance) && x.distance <= 0 && on(yl) && yl <= GOAL_TO_GO ? yl : x.distance, yl, team };
}

// The feed lists the start of the home team's punts from the wrong end of the field: a punt from the punter's own 15
// shows up as starting at the other team's 15. The model then prices the punt as a team giving up a short field goal.
// hike2vec/parse.py (fix_punt_spots) puts them back for training; this does the same here. Each home punt is checked
// against where the play before it ended, when the same team had the ball. If most of a game's home punts sit at the
// mirror image of that spot, all of them are flipped. Games without the problem are left alone.
function fixPuntSpots(plays, homeId) {
  const RE = / punts |punt is blocked|blocked punt/;
  const punts = [];
  let mirrored = 0, straight = 0, prev = null;
  for (const p of plays) {
    if (p.kind === "other" || !(p.s.down >= 1 && p.s.down <= 4 && isNum(p.s.yl) && p.s.team)) continue;
    if (p.s.team === homeId && RE.test(p.low)) {
      punts.push(p);
      const e = prev && prev.e;
      if (e && e.team === p.s.team && isNum(e.yl) && Math.abs(e.yl - 50) > 2) {
        if (Math.abs(p.s.yl - (100 - e.yl)) <= 1) mirrored++;
        else if (Math.abs(p.s.yl - e.yl) <= 1) straight++;
      }
    }
    prev = p;
  }
  if (mirrored > straight) for (const p of punts) p.s.yl = 100 - p.s.yl;
}

// The try after a touchdown on a row of its own (some touchdown rows tell the try too).
const isTry = (p) => (["61", "62", "15", "16"].includes(p.type) || /extra point|two-point|conversion attempt/.test(p.low))
  && !/touchdown| pass from|yrd|\d (?:yds?|yards?) /.test(p.low);

// The running score after each play, as rhs_c and ras_c, cleaned the way hike2vec/epa.py does it (_steady, then
// _to_scoring_rows). The feed's score can jump ahead, drop to zero, or fall behind. A real score never goes down, so each
// side keeps the readings that never do and that carry the most weight together (scoring plays count most, timeouts
// least, and later ones win a tie). Points on a row that isn't a scoring play then move to the nearest one they fit.
// now: {rhs, ras, home}, the score in the game's header, which counts as the last reading, and the home team's id.
function cleanScores(plays, now) {
  const n = plays.length, num = (v) => (isNum(v) ? +v : null), half = (p) => (p.q <= 2 ? 1 : p.q <= 4 ? 2 : 3);
  const weight = (p) => (!p ? 1 : p.scoring ? 3 : p.kind === "other" ? 0.5 : 1);   // no play: the header
  const pts = ["rhs", "ras"].map((k) => {
    const v = [...plays.map((p) => num(p[k])), num(now[k])], best = new Map(), back = [], out = [];
    v.forEach((x, i) => {
      if (x === null) return;
      let got = 0, at = -1;
      for (const [u, b] of best) if (u <= x && (b.w > got || (b.w === got && b.i > at))) { got = b.w; at = b.i; }
      back[i] = at;
      best.set(x, { w: got + weight(plays[i]), i });
    });
    let i = [...best.values()].reduce((m, b) => (b.w > m.w || (b.w === m.w && b.i > m.i) ? b : m), { w: 0, i: -1 }).i;
    for (; i >= 0; i = back[i]) out[i] = v[i];
    let s = 0;
    return plays.map((p, j) => { const was = s; s = out[j] ?? s; return s - was; });
  });
  const scored = plays.map((p) => p.scoring && !isTry(p));
  plays.forEach((p, i) => pts.forEach((d, side) => {
    if (d[i] < 3 || scored[i]) return;
    const fits = (x, j) => Math.max(pts[0][j], pts[1][j]) <= 2 && /field goal/.test(x.low) === d[i] < 6
      && (!["67", "68"].includes(x.type) || (x.s.team === now.home) === (side === 0));
    let to = -1;
    plays.forEach((x, j) => {
      if (scored[j] && half(x) === half(p) && (fits(x, j) || (d[i] === 3 && d[j] === 4)) && (to < 0 || Math.abs(j - i) <= Math.abs(to - i))) to = j;
    });
    if (to >= 0) { d[to] += d[i]; d[i] = 0; }
  }));
  let h = 0, a = 0;
  plays.forEach((p, i) => { p.rhs_c = h += pts[0][i]; p.ras_c = a += pts[1][i]; });
}

// The feed's summary of one game -> everything the page shows. pg: the pregame forecast from games.json, if any.
function readGame(js, pg) {
  const comp = (js.header && js.header.competitions || [])[0] || {};
  const st = comp.status || {}, stype = (js.header && js.header.season && js.header.season.type) || 2;
  const T = {};
  let home = null, away = null;
  for (const c of comp.competitors || []) {
    const t = c.team || {};
    const o = { id: String(t.id), abbr: t.abbreviation, nick: CFB ? t.location || t.shortDisplayName || t.name : t.name || t.shortDisplayName, name: t.displayName || t.name,
      color: t.color, alt_color: t.alternateColor, logo: (t.logos && t.logos[0] && t.logos[0].href) || t.logo, score: Number(c.score) || 0,
      used: isNum(c.timeoutsUsed) ? +c.timeoutsUsed : null, poss: !!c.possession, side: c.homeAway,
      record: ((c.record || []).find((r) => r.type === "total") || {}).summary, lines: (c.linescores || []).map((l) => l.displayValue) };
    o.site = CFB ? Object.values(TEAMS).find((x) => String(x.id) === o.id) || null : TEAMS[o.nick] || null;
    if (CFB && o.site) o.nick = o.site.team;
    o.names = [t.location, t.displayName, t.shortDisplayName, t.abbreviation, t.name].filter(Boolean).map(normName);
    T[o.id] = o;
    if (c.homeAway === "home") home = o; else away = o;
  }
  if (!home || !away) throw new Error("this game isn't in the feed");
  const state = (st.type && st.type.state) || "pre";
  const G = { id: String(comp.id || (js.header || {}).id), T, home, away, state, status: st, stype, date: comp.date,
    neutral: !!comp.neutralSite, venue: ((js.gameInfo || {}).venue || {}).fullName, box: (js.boxscore || {}).players || [], pg, plays: [], drives: [], points: [] };
  G.q = st.period || 0; G.clock = secs(st.displayClock);
  G.otLen = CFB ? 450 : stype === 3 ? 900 : 600;   // college: each overtime period gets a fixed width on the chart
  G.tAt = (q, c) => (q <= 4 ? (q - 1) * 900 + (900 - c) : CFB ? 3600 + (q - 4.5) * G.otLen : 3600 + (q - 5) * G.otLen + (G.otLen - Math.min(c, G.otLen)));
  // drives in order; the drive in progress shows up twice, and its newer copy wins
  const dm = new Map();
  for (const d of [...((js.drives || {}).previous || []), ...((js.drives || {}).current ? [js.drives.current] : [])]) dm.set(String(d.id), d);
  for (const d of dm.values()) {
    const di = G.drives.length;
    G.drives.push({ id: String(d.id), team: String((d.team || {}).id), result: d.displayResult || d.result || "", desc: d.description || "",
      start: (d.start || {}).text || "", q: ((d.start || {}).period || {}).number, clk: ((d.start || {}).clock || {}).displayValue, isScore: !!d.isScore, plays: [] });
    for (const p of d.plays || []) {
      const s = p.start || {}, e = p.end || {}, text = String(p.text || "").trim(), low = text.toLowerCase(), type = String((p.type || {}).id || "");
      const kind = playKind(type, low);
      G.plays.push({ id: String(p.id), drive: di, type, ttext: (p.type || {}).text || "", text, low, kind,
        q: (p.period || {}).number, clock: secs((p.clock || {}).displayValue), clk: (p.clock || {}).displayValue,
        rhs: p.homeScore, ras: p.awayScore, scoring: !!p.scoringPlay, yds: p.statYardage,
        s: { ...situation(s, home.id, isStill(type, low), isKickoff(type, kind, text)), dd: s.downDistanceText || s.shortDownDistanceText || "" },
        e: situation(e, home.id, true) });
    }
  }
  fixPuntSpots(G.plays, home.id);
  cleanScores(G.plays, { rhs: home.score, ras: away.score, home: home.id });
  let hs = 0, as = 0;
  G.plays.forEach((p) => { p.hs0 = hs; p.as0 = as; hs = p.rhs_c; as = p.ras_c; p.hs1 = hs; p.as1 = as; });
  if (state === "post") { G.final = { hs: home.score, as: away.score }; }
  if (LIVE) liveModelPass(G); else G.plays.forEach((p) => G.drives[p.drive].plays.push(p));
  return G;
}

function liveModelPass(G) {
  const { home, away, plays } = G;
  const m = G.pg && isNum(G.pg.margin) ? G.pg.margin : 0;
  const ok = (d) => d.down >= 1 && d.down <= 4 && d.yl >= 1 && d.yl <= 99 && d.togo > 0 && (d.team === home.id || d.team === away.id);
  const first = plays.find((p) => ok(p.s) && p.kind !== "other");
  const opener = first ? first.s.team : null;          // got the opening kickoff, so the other team gets the second half's
  const used = {};                                       // half -> team -> timeouts used so far
  const so = { [home.id]: { n: 0, k: 0 }, [away.id]: { n: 0, k: 0 } };   // team -> plays so far, and how many added expected points
  const state = (team, q, clock, down, togo, yl, hs, as, toH, toA) => {
    const isH = team === home.id;
    if (CFB && q >= 5) { toH = 1; toA = 1; }
    return { diff: isH ? hs - as : as - hs, pre: isH ? m : -m, q, clock: wclk(q, clock), down, togo, yl, toPos: isH ? toH : toA, toDef: isH ? toA : toH,
      home: G.neutral ? 0.5 : isH ? 1 : 0, recv2: halfOf(q) === 1 && team !== opener ? 1 : 0, sr: successGap(so[team], so[isH ? away.id : home.id]) };
  };
  const wpHome = (team, s) => { const w = wpOf(s); return team === home.id ? w : 1 - w; };
  // who has the ball, timeouts left, expected points, and points scored, play by play
  plays.forEach((p) => {
    G.drives[p.drive].plays.push(p);
    const h = halfOf(p.q || 1), u = (used[h] = used[h] || { [home.id]: 0, [away.id]: 0 });
    const cap = h === 3 ? 2 : 3;
    p.tH = clamp(cap - u[home.id], 0, 3); p.tA = clamp(cap - u[away.id], 0, 3);
    const caller = callerOf(p.text, home, away);
    if (caller) u[caller]++;
    p.off = p.s.team === home.id || p.s.team === away.id ? p.s.team : null;
    p.valid = ok(p.s) && p.kind !== "other" && isNum(p.q) && isNum(p.clock);
    if (p.valid) p.ep0 = epOf(p.s.down, p.s.togo, p.s.yl, hsecOf(p.q, wclk(p.q, p.clock)));
    // points the offense scored on the play, as for EPA in hike2vec/epa.py: a touchdown counts 7, the try 0
    let ph = (p.hs1 - p.hs0) - (p.as1 - p.as0);
    if (isTry(p) && Math.abs(ph) <= 2) ph = 0;
    if (Math.abs(ph) >= 6) ph = 7 * Math.sign(ph);
    p.ptsOff = p.off ? (p.off === home.id ? ph : -ph) : 0;
  });
  // EPA: expected points before the next play with a down in the same half (0 when the half ends), or the points
  // scored, minus expected points before this one
  for (let i = 0; i < plays.length; i++) {
    const p = plays[i];
    if (!p.valid) continue;
    let ep1 = null;
    const j = plays.findIndex((x, k) => k > i && x.valid);
    const nx = j >= 0 ? plays[j] : null;
    if (nx && halfOf(nx.q) === halfOf(p.q)) ep1 = nx.off === p.off ? nx.ep0 : -nx.ep0;
    else if (nx || G.state === "post" || plays.slice(i + 1).some((x) => isNum(x.q) && halfOf(x.q) > halfOf(p.q))) ep1 = 0;
    else if (ok(p.e)) { const v = epOf(p.e.down, p.e.togo, p.e.yl, hsecOf(p.q, wclk(p.q, p.clock))); ep1 = p.e.team === p.off ? v : -v; }
    p.epa = p.ptsOff !== 0 ? p.ptsOff - p.ep0 : ep1 === null ? null : ep1 - p.ep0;
  }
  // win probability before every play, and after every score
  const pts = [];
  plays.forEach((p, i) => {
    if (p.valid) {
      const s = state(p.off, p.q, p.clock, p.s.down, p.s.togo, p.s.yl, p.hs0, p.as0, p.tH, p.tA);
      p.st = s;
      pts.push({ i, t: G.tAt(p.q, p.clock), wp: wpHome(p.off, s), h: halfOf(p.q) });
      if (counted(p) && isNum(p.epa)) { so[p.off].n++; so[p.off].k += p.epa > 0 ? 1 : 0; }
    }
    // a score: the next kickoff, as a first down at the receiving team's 25 (after a safety, the team that scored
    // gets the ball; in college overtime, the other team gets it at the 25)
    const dh = p.hs1 - p.hs0, da = p.as1 - p.as0;
    if ((dh || da) && isNum(p.q) && isNum(p.clock)) {
      const scorer = dh > da ? home.id : away.id, other = scorer === home.id ? away.id : home.id;
      const safety = Math.max(dh, da) === 2 && /safety/.test(p.low);
      const recv = safety ? scorer : other;
      // college overtime has no kickoff: the other team starts at the 25, or the next period does when it's tied
      const s = state(recv, p.q, p.clock, 1, 10, CFB && p.q >= 5 ? 25 : 75, p.hs1, p.as1, p.tH, p.tA);
      pts.push({ i: i + 0.5, t: G.tAt(p.q, p.clock), wp: wpHome(recv, s), score: scorer, h: halfOf(p.q) });
    }
  });
  // now: from where the last play left the ball, with the current clock and timeouts
  const last = plays[plays.length - 1];
  if (G.state === "in" && last && ok(last.e) && last.hs1 === last.hs0 && last.as1 === last.as0 && isNum(G.clock) && G.q) {
    const to = (t) => (isNum(t.used) ? clamp(toCap(G.q) - t.used, 0, 3) : 3);
    const s = state(last.e.team, G.q, G.clock, last.e.down, last.e.togo, last.e.yl, home.score, away.score, to(home), to(away));
    G.now = s;
    pts.push({ i: plays.length - 0.25, t: G.tAt(G.q, G.clock), wp: wpHome(last.e.team, s), now: true, h: halfOf(G.q) });
  }
  if (G.final) {
    const lastT = pts.length ? pts[pts.length - 1].t : 3600;
    pts.push({ i: plays.length, t: Math.max(lastT, G.q >= 5 ? G.tAt(G.q, 0) : 3600), wp: G.final.hs > G.final.as ? 1 : G.final.hs < G.final.as ? 0 : 0.5, end: true, h: 9 });
  }
  // college overtime: no clock, so its points are spread evenly across each period's slot on the chart
  if (CFB) {
    const byQ = new Map();
    pts.forEach((x) => { const pl = plays[Math.min(plays.length - 1, Math.floor(x.i))]; const q = x.end ? null : pl && pl.q; if (q >= 5) { if (!byQ.has(q)) byQ.set(q, []); byQ.get(q).push(x); } });
    byQ.forEach((xs, q) => xs.forEach((x, k) => { x.t = 3600 + (q - 5 + (k + 1) / (xs.length + 1)) * G.otLen; }));
    const end = pts.find((x) => x.end), qMax = Math.max(G.q || 0, ...byQ.keys());   // the feed's period can lag at the final
    if (end && qMax >= 5) end.t = 3600 + (qMax - 4) * G.otLen;
  }
  G.points = pts;
  // each play's change in win probability (home team's view): the last point at or before it to the next one after.
  // Not across halftime: the model's guess at the second-half kickoff and where the drive really starts differ, and
  // that gap isn't the last play's doing.
  let k = 0;
  plays.forEach((p, i) => {
    while (k + 1 < pts.length && pts[k + 1].i <= i) k++;
    const before = pts[k] && pts[k].i <= i ? pts[k] : null;
    const after = pts.find((x) => x.i > i);
    p.wpB = before ? before.wp : null; p.wpA = after ? after.wp : null;
    p.dwp = before && after && p.kind !== "other" && (before.h === after.h || after.h === 9 || after.score) ? after.wp - before.wp : null;
  });
  // a point's caption is the play that led to it
  pts.forEach((x) => { let j = Math.ceil(x.i) - 1; if (x.i % 1) j = Math.floor(x.i); while (j >= 0 && plays[j].kind === "other") j--; x.play = j >= 0 ? plays[j] : null; });
  G.wp = pts.length ? pts[pts.length - 1].wp : null;
}

// college play text: full names ("Rocco Becht pass complete to ..."), initials on some plays, and the stats crews'
// "Shotgun #16 A.Manning pass complete short left to #11 M.Terry III" (hike2vec/parse.py college_actors)
const C_PASS = /^(.+?) pass(?:es)?\b/, C_SACK = /^(.+?) sacked\b/, C_RUSH = /^(.+?) (?:run|rush|rushed|runs|scrambles?)\b/;
const C_TARGET = /\bpass(?: complete| incomplete)?(?: short| deep)?(?: left| middle| right)? (?:to|intended for) (.+?)(?= for |,| \(|\.\s*$|\s*$| caught| dropped| thrown)/;
const C_FORMATION = /^(?:No Huddle-Shotgun|No Huddle|Shotgun|Pistol)\s+/i, C_JERSEY = /#\d+\s*/g;
const C_TD_PASS = /^(.+?) \d+ (?:Yd|Yard|Yds) [Pp]ass [Ff]rom (.+?)(?= \(|,|\.?\s*$)/, C_TD_RUSH = /^(.+?) \d+ (?:Yd|Yard|Yds) (?:Run|Rush)\b/;
const C_LASTFIRST = /^([A-Z][\w'\-]+(?: (?:Jr\.|Sr\.|II|III|IV|[A-Z][\w'\-]+))*), ?([A-Z][\w'.\-]+(?: [A-Z][\w'.\-]+)*)$/;
const cName = (x) => {
  if (!x) return null;
  x = x.trim().replace(/[.,]+$/, "");
  const m = C_LASTFIRST.exec(x); if (m) x = `${m[2]} ${m[1]}`;
  return !x || !/^[A-Z]/.test(x) || x.length > 40 || /^(team|penalty)/i.test(x) ? null : x;
};
function collegeActors(body, kind) {
  body = body.replace(C_JERSEY, "").replace(C_FORMATION, "").trim();
  let m = C_TD_PASS.exec(body);
  if (m) return { passer: cName(m[2]), target: cName(m[1]) };
  m = C_TD_RUSH.exec(body);
  if (m) return { rusher: cName(m[1]) };
  if (kind === "pass") {
    m = C_SACK.exec(body) || C_PASS.exec(body) || C_RUSH.exec(body);
    const t = C_TARGET.exec(body);
    return { passer: m ? cName(m[1]) : null, target: t ? cName(t[1]) : null };
  }
  if (kind === "rush") { m = C_RUSH.exec(body); return { rusher: m ? cName(m[1]) : null }; }
  return {};
}

// The same for an NFL play (hike2vec/parse.py parse_game). After a review, the call that stood is the one that counts.
// Some scoring plays spell names out: "Travis Kelce 19 Yd pass from Patrick Mahomes (Harrison Butker Kick)".
function nflActors(text, kind) {
  const i = text.indexOf("REVERSED."), ruled = i < 0 ? "" : text.slice(i + 9);
  const body = cleanText(cleanText(ruled.trim() && !RE_TRY.test(ruled) ? ruled : text).replace(RE_NOTE, ""));
  if (C_TD_PASS.test(body) || C_TD_RUSH.test(body)) return collegeActors(body, kind);
  const a = RE_ACTOR.exec(body) || RE_ACTOR_WORDS.exec(body), t = kind === "pass" ? RE_TARGET.exec(body) : null;
  return { [kind === "pass" ? "passer" : "rusher"]: a && a[1], target: t && t[1] };
}
// "P.Mahomes" -> {ini: "p", last: "mahomes"}, "Patrick Mahomes" -> {first: "patrick", last: "mahomes"}
const nameParts = (x) => {
  const m = /^(?:([A-Z][A-Za-z]{0,3})\.(?![A-Z]\.)|(\S+) )(.+)$/.exec(x) || ["", "", "", x];
  return { ini: normName(m[1]), first: normName(m[2]), last: normName(m[3].replace(/\s+(?:Jr|Sr|II|III|IV|V)\.?$/, "")) };
};

// team numbers and player EPA from the plays, as on the rest of the site: passes (with sacks and scrambles) and
// runs, without kneel-downs, spikes, and plays wiped out by a penalty. A player's are split by what they did: their
// dropbacks, designed runs, and targets, each with how many, the EPA, how many added expected points, and the sacks.
const ROLES = ["db", "ru", "tg"];
function liveStats(G) {
  const tm = {}, pl = new Map(), last = {};      // last: each team's latest passer, who threw the pick on a pick six
  for (const id of [G.home.id, G.away.id]) tm[id] = { n: 0, epa: 0, succ: 0, db: 0, dbE: 0, ru: 0, ruE: 0, yds: 0, to: 0, expl: 0 };
  for (const p of G.plays) {
    if (!p.off || !counted(p)) continue;
    const t = tm[p.off];
    const lost = /intercepted|interception return/.test(p.low) || (/fumble/.test(p.low) && (() => { const r = /recovered by ([A-Z][A-Z&]{1,5})\b/.exec(p.text); return r && alias(r[1]) !== alias(G.T[p.off].abbr); })());
    if (lost) t.to++;
    if (isNum(p.yds)) { t.yds += +p.yds; if (+p.yds >= (p.kind === "pass" ? 20 : 10)) t.expl++; }
    if (!isNum(p.epa)) continue;
    t.n++; t.epa += p.epa; t.succ += p.epa > 0 ? 1 : 0;
    if (p.kind === "pass") { t.db++; t.dbE += p.epa; } else { t.ru++; t.ruE += p.epa; }
    const add = (nm, role) => {
      if (!nm) return;
      nm = nm.replace(/\.$/, "");
      const key = `${p.off}|${nm}`;
      const r = pl.get(key) || { who: nameParts(nm), team: p.off, ...Object.fromEntries(ROLES.map((k) => [k, { n: 0, epa: 0, ok: 0, sacked: 0 }])) }, x = r[role];
      x.n++; x.epa += p.epa; x.ok += p.epa > 0 ? 1 : 0; x.sacked += /sacked/.test(p.low) ? 1 : 0; pl.set(key, r);
    };
    const c = CFB ? collegeActors(cleanText(p.text), p.kind) : nflActors(p.text, p.kind);
    if (!CFB && !c.passer && RE_PICK_SIX.test(p.text)) c.passer = last[p.off];
    if (c.passer) last[p.off] = c.passer;
    add(c.passer, "db"); add(c.rusher, "ru"); add(c.target, "tg");
  }
  // a name spelled out on a scoring play ("Patrick Mahomes") joins the short one on the team's other plays ("P.Mahomes")
  if (!CFB) {
    const short = [...pl.values()].filter((r) => r.who.ini).sort((a, b) => b.who.ini.length - a.who.ini.length);
    for (const [key, r] of pl) {
      const to = r.who.first && short.find((x) => x.team === r.team && x.who.last === r.who.last && r.who.first.startsWith(x.who.ini));
      if (to) { for (const role of ROLES) for (const k of Object.keys(to[role])) to[role][k] += r[role][k]; pl.delete(key); }
    }
  }
  return { tm, players: [...pl.values()] };
}

export { FEED, secs, LIVE, liveModel, wclk, qName, toCap, wpOf, alias, halfOf, cleanText, readGame, liveStats, nameParts };
