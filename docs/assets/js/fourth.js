// 4th downs: the chance to win after going for it, kicking a field goal, and punting. NFL only. This is the same math as
// hike2vec/fourth.py, which explains it and fits the rates ("fourth" in live_model.json).

import { LIVE, wpOf } from "./live.js";

const TOSS_UP = 0.02, FG_MAX = 45, PUNT_MIN = 33, SECS = { go: 6, fg: 5, punt: 8 };
const logistic = (c, x) => 1 / (1 + Math.exp(-x.reduce((s, v, i) => s + c[i + 1] * v, c[0])));

// The chance to win for the team facing 4th down in s (wpOf's numbers) when the next snap is its own first down, or the other
// team's: diff is that team's lead, yl its yards to go for a touchdown, secs what came off the clock.
function after(s, own, diff, secs, yl, start) {
  let { q, clock, recv2 } = s;
  clock -= secs; recv2 = q > 2 ? 0 : own ? recv2 : 1 - recv2;
  if (clock <= 0 && q === 4) { const w = diff > 0 ? 1 : diff < 0 ? 0 : 0.5; return own ? w : 1 - w; }
  if (clock <= 0 && q === 2) {   // halftime: the team that's due the ball kicks off the second half with it
    const mine = s.recv2 === 1;
    return after({ ...s, q: 3, clock: 900 }, mine, mine === own ? diff : -diff, 0, start, start);
  }
  if (clock <= 0) { q += 1; clock = 900; }
  const flip = own ? 1 : -1, w = wpOf({ q, clock, recv2, diff, yl, down: 1, togo: Math.min(10, yl), pre: flip * s.pre, sr: flip * s.sr, home: own ? s.home : 1 - s.home, toPos: own ? s.toPos : s.toDef, toDef: own ? s.toDef : s.toPos });
  return own ? w : 1 - w;
}

// { go, fg, punt, boost }: the chance to win with each choice, and going for it minus the better kick. A kick that isn't realistic
// from there is null. Nothing in overtime, or without the rates.
function price(s) {
  const r = LIVE && LIVE.fourth;
  if (!r || s.down !== 4 || s.q > 4) return null;
  const { diff, yl } = s, togo = Math.min(Math.max(s.togo, 1), 30), z = (yl - 22) / 10, u = (yl - 50) / 10;
  const theirs = (d, secs, y) => after(s, false, d, secs, y, r.start);
  const pGo = logistic(r.conv, [Math.log(togo), togo === 1 ? 1 : 0, yl / 100]), pFg = logistic(r.fg, [z, z * z]);
  const won = r.extra[togo === 1 ? 0 : 1].reduce((sum, x) => sum + (yl - togo - x <= 0 ? theirs(-(diff + 7), SECS.go, r.start) : after(s, true, diff, SECS.go, yl - togo - x, r.start)), 0) / 5;
  const go = pGo * won + (1 - pGo) * theirs(-diff, SECS.go, 100 - yl);
  const fg = yl > FG_MAX ? null : pFg * theirs(-(diff + 3), SECS.fg, r.start) + (1 - pFg) * theirs(-diff, SECS.fg, Math.min(93 - yl, 80));
  const punt = yl < PUNT_MIN ? null : theirs(-diff, SECS.punt, Math.min(Math.max(r.punt.reduce((sum, c, k) => sum + c * u ** k, 0), 40), 95));
  return { go, fg, punt, boost: go - Math.max(fg ?? 0, punt ?? 0) };
}

// what the team did, or "" when it didn't get to choose (hike2vec/fourth.py choices)
function choice(p) {
  if (/no play|kneels|spiked/.test(p.low)) return "";
  if (p.kind === "pass" || p.kind === "rush") return "go";
  return p.low.includes("field goal") ? "fg" : /\bpunts\b|punt is blocked|blocked punt/.test(p.low) ? "punt" : "";
}

// Every 4th down of a game that's been read (live.js), newest first: { p, did, ...price }. The one a live game is on now has no p.
function fourths(G) {
  const past = G.plays.filter((p) => p.st && p.st.down === 4).map((p) => ({ p, did: choice(p), ...price(p.st) })).filter((x) => x.did && "go" in x).reverse();
  const now = G.now && price(G.now);
  return now ? [now, ...past] : past;
}

export { TOSS_UP, price, fourths };
