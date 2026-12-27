// The live scoreboard: scores on the Games page and the nav's live dot.

import { $, isNum } from "./util.js";
import { CFB } from "./league.js";
import { get, TEAMS, teams, liveOK } from "./data.js";
import { FEED, secs, LIVE, liveModel, wclk, wpOf, alias, halfOf } from "./live.js";

// ---------------------------------------------------------------- the scoreboard (the lists of games, the nav's dot)
// Read only while a game could be on: from kickoff to five hours after, by the schedule in games.json.
const SB = { map: new Map(), at: 0, timer: 0, subs: new Set(), recv: new Map(), wp: new Map() };
const inWindow = (games) => {
  const now = Date.now();
  return (games ? games.upcoming : []).filter((g) => { const k = new Date(g.date).getTime(); return liveOK(g) && k - 10 * 60e3 <= now && now <= k + 5 * 3600e3; });
};
const gameWindow = (games) => inWindow(games).length > 0;
// the scoreboard pages to read: the NFL's is one page; college reads the day (Eastern time) of each big game that
// could be on, from the FBS board, and from the FCS board for games between two FCS teams
const sbUrls = (games) => {
  if (!CFB) return [`${FEED}/scoreboard`];
  const out = new Set();
  for (const g of inWindow(games)) {
    const d = new Date(g.date).toLocaleDateString("en-CA", { timeZone: "America/New_York" }).replace(/-/g, "");
    const fcs = [g.home, g.away].every((t) => TEAMS[t] && TEAMS[t].conf === "FCS");
    out.add(`${FEED}/scoreboard?dates=${d}&groups=${fcs ? 81 : 80}&limit=300`);
  }
  return [...out];
};
function readBoard(js) {
  const m = new Map();
  for (const e of js.events || []) {
    const c = (e.competitions || [])[0] || {}, st = c.status || e.status || {}, sit = c.situation || {};
    // the feed drops the team with the ball for a beat after kickoffs and some timeouts; the last play's end says who has it
    const lp = sit.lastPlay || {}, poss = sit.possession || ((lp.end || {}).team || {}).id || "";
    const t = {};
    for (const x of c.competitors || []) t[x.homeAway] = { id: String(x.team.id), abbr: x.team.abbreviation, score: Number(x.score) || 0 };
    if (!t.home || !t.away) continue;
    m.set(String(e.id), { state: (st.type || {}).state, name: (st.type || {}).name, q: st.period, clock: secs(st.displayClock), disp: st.displayClock,
      detail: (st.type || {}).shortDetail, home: t.home, away: t.away, neutral: !!c.neutralSite,
      // down is -1 on kickoffs and extra points, with no spot: no line of scrimmage to show
      sit: sit.down >= 1 && sit.down <= 4 ? { down: sit.down, togo: sit.distance, poss: String(poss), spot: sit.possessionText || "", yardLine: sit.yardLine,
        toH: sit.homeTimeouts, toA: sit.awayTimeouts, red: !!sit.isRedZone, dd: sit.shortDownDistanceText || "" } : null });
  }
  return m;
}
// the team that ran the first play from scrimmage got the opening kickoff (first half only; one look per game)
async function opener(id) {
  if (SB.recv.has(id)) return SB.recv.get(id);
  SB.recv.set(id, null);
  try {
    const js = await (await fetch(`${FEED}/summary?event=${encodeURIComponent(id)}`)).json();
    for (const d of (js.drives || {}).previous || []) for (const p of d.plays || []) {
      const s = p.start || {};
      if (s.down >= 1 && s.down <= 4 && s.team) { SB.recv.set(id, String(s.team.id)); return SB.recv.get(id); }
    }
  } catch (e) { SB.recv.delete(id); }
  return SB.recv.get(id) ?? null;
}
// between snaps (kickoffs, extra points, a gap in the feed) there's no spot to price, so the card keeps the last number
function boardWP(b, g) {
  if (!LIVE || !b || b.state !== "in") return null;
  const k = String(g ? g.id : ""), w = boardWP0(b, g);
  if (isNum(w)) SB.wp.set(k, w);
  return isNum(w) ? w : SB.wp.get(k) ?? null;
}
function boardWP0(b, g) {
  const s = b.sit, H = b.home, A = b.away;
  if (!s || !(s.poss === H.id || s.poss === A.id) || !isNum(b.clock) || !b.q) return null;
  const isH = s.poss === H.id, me = isH ? H : A;
  const sp = /^(\S+)\s+(\d+)$/.exec(s.spot), n = sp ? +sp[2] : s.spot === "50" || /50$/.test(s.spot) ? 50 : null;
  if (!isNum(n)) return null;
  const yl = sp && alias(sp[1]) === alias(me.abbr) ? 100 - n : n;
  const m = isNum(g && g.margin) ? g.margin : 0, rv = SB.recv.get(String(g ? g.id : ""));
  const st = { diff: isH ? H.score - A.score : A.score - H.score, pre: isH ? m : -m, q: b.q, clock: b.clock, down: s.down, togo: s.togo, yl,
    toPos: isH ? s.toH : s.toA, toDef: isH ? s.toA : s.toH, home: b.neutral ? 0.5 : isH ? 1 : 0, recv2: halfOf(b.q) === 1 && rv && rv !== s.poss ? 1 : 0 };
  if (![st.toPos, st.toDef].every(isNum)) { st.toPos = 3; st.toDef = 3; }
  if (CFB && b.q >= 5) { st.toPos = 1; st.toDef = 1; st.clock = wclk(b.q, b.clock); }
  const w = wpOf(st);
  return isH ? w : 1 - w;
}
async function sbTick() {
  clearTimeout(SB.timer);
  const games = await get("games.json", true).catch(() => null);
  if (CFB) await teams().catch(() => null);      // poll ranks and levels pick the college games
  const on = () => gameWindow(games) || [...SB.map.values()].some((b) => b.state === "in");
  if (!on()) { setNavLive(false); return; }
  if (!document.hidden) {
    const big = new Set((games ? games.upcoming : []).filter(liveOK).map((g) => String(g.id)));
    const urls = sbUrls(games);
    const got = await Promise.all(urls.map(async (u) => {
      try { const r = await fetch(u); return r.ok ? readBoard(await r.json()) : null; } catch (e) { return null; }
    }));
    if (got.some(Boolean)) {   // a page that didn't load keeps its games from the last copy
      const m = new Map(SB.map);
      got.forEach((x) => x && x.forEach((b, k) => m.set(k, b)));
      if (CFB) [...m.keys()].forEach((k) => { if (!big.has(k)) m.delete(k); });
      SB.map = m; SB.at = Date.now();
    }
    const live = [...SB.map.values()].filter((b) => b.state === "in");
    if (live.length) await liveModel();
    await Promise.all([...SB.map.entries()].filter(([, b]) => b.state === "in" && halfOf(b.q) === 1).map(([k]) => opener(k)));
    setNavLive(live.length > 0);
    SB.subs.forEach((f) => f());
  }
  if (on()) SB.timer = setTimeout(sbTick, 30000);
}
function setNavLive(on) {
  const a = $('#nav a[data-route="games"]');
  if (a) { a.classList.toggle("has-live", on); a.setAttribute("aria-label", on ? "Games, live now" : "Games"); }
}
document.addEventListener("visibilitychange", () => { if (!document.hidden && Date.now() - SB.at > 25000) sbTick(); });

export { SB, boardWP, sbTick };
