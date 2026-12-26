// EPA per play: every team's offense against its defense on one chart, and the same numbers in a table. They're the ones
// on the Teams page: compared with the league average (the FBS in college), and adjusted for opponents.

import { $, esc, isNum, ord, sgn } from "../js/util.js";
import { app, CFB, href } from "../js/league.js";
import { teams, RATINGS } from "../js/data.js";
import { tabs } from "./parts.js";
import { plot, draw, span } from "./plot.js";
import { keep, wide } from "./shell.js";
import { col, table, settle, sortBy, opened } from "./table.js";
import { confPick, confAsked, inPick, peers, forAddress, teamRow, record, power } from "./teams.js";

const PLAYS = { all: ["EPA per play", "epa", "play"], pass: ["Passing", "pass", "dropback"], run: ["Running", "rush", "designed run"] };

// Dashed lines that each join spots with the same net, with its number where the line leaves the chart, unless a logo's
// there. x and y are the chart's axes. Its best corner is the top right.
const STEPS = [0.05, 0.1, 0.2, 0.25, 0.5, 1];
const nets = (x, y, pts) => (X, Y, W, H) => {
  const ax = (X(x.hi) - X(x.lo)) / (x.hi - x.lo), ay = (Y(y.hi) - Y(y.lo)) / (y.hi - y.lo);   // pixels for each point
  const px = (v) => X(x.lo) + ax * (v - x.lo), py = (v) => Y(y.lo) + ay * (v - y.lo), vx = (p) => x.lo + (p - X(x.lo)) / ax, vy = (p) => y.lo + (p - Y(y.lo)) / ay;
  const least = vx(0) - vy(H), most = vx(W) - vy(0), step = STEPS.find((s) => (most - least) / s <= 9) || 2;
  const out = [], logos = pts.filter((p) => p.show === 2).map((p) => [X(p.x), Y(p.y)]);
  const name = (at, down, text, end) => { if (!logos.some(([a, b]) => Math.abs(a - (end ? at - 14 : at + 14)) < 30 && Math.abs(b - down + 4) < 20)) out.push(`<text x="${at.toFixed(1)}" y="${down.toFixed(1)}"${end ? ` text-anchor="end"` : ""}>${text}</text>`); };
  for (let k = Math.ceil(least / step); k * step < most; k++) {
    const c = k * step, right = py(vx(W) - c), text = c ? sgn(c, step < 0.1 ? 2 : 1) : "0";
    out.push(`<path class="net" d="M0 ${py(vx(0) - c).toFixed(1)}L${W} ${right.toFixed(1)}"/>`);
    // under its end at the right side, or beside its end at the bottom
    if (right > -4 && right < H - 16) name(W - 5, right + 14, text, true);
    else if (right >= H - 16) { const at = px(c + vy(H)); if (at > 30 && at < W - 40) name(at + 4, H - 5, text); }
  }
  return out.join("");
};

async function viewEpa(args, params) {
  await teams();
  const S = { play: PLAYS[params.get("play")] ? params.get("play") : "all", conf: confAsked(params), ...opened(params) };
  const off = (t) => t[`${PLAYS[S.play][1]}_o`], def = (t) => t[`${PLAYS[S.play][1]}_d`], net = (t) => off(t) - def(t);
  const level = () => peers(RATINGS.teams, S.conf).filter((t) => isNum(off(t)) && isNum(def(t))), picked = () => level().filter((t) => inPick(t, S.conf));

  const chart = () => {
    const all = level(), about = picked().sort((a, b) => a.rank - b.rank), few = about.length <= 34;
    const logos = new Set(few ? about : about.slice(0, wide.matches ? 140 : 25));   // a phone has room for the best teams, and dots for the rest
    const place = (f, up) => { const xs = all.map(f); return (t) => ord(1 + xs.filter((v) => up * (v - f(t)) > 0).length); };
    const [po, pd, pn] = [place(off, 1), place(def, -1), place(net, 1)];
    const pts = all.map((t) => ({ id: t.slug, t, href: href("team", t.slug), x: off(t), y: def(t), show: logos.has(t) ? 2 : 0,
      tip: `<b>${esc(t.name)}</b><span>Offense ${sgn(off(t), 3)}: ${po(t)}</span><span>Defense ${sgn(def(t), 3)}: ${pd(t)}</span><span>Net ${sgn(net(t), 3)}: ${pn(t)} of ${all.length}</span>` }));
    // the solid lines are the average: zero, or the FCS's own when every team here is from there
    const own = CFB && all.every((t) => t.conf === "FCS"), mean = (f) => (own ? all.reduce((s, t) => s + f(t), 0) / all.length : 0);
    const x = { ...span(pts, "x"), mid: mean(off) }, y = { ...span(pts, "y"), mid: mean(def), down: true };
    return { pts, x, y, more: nets(x, y, pts), size: few && wide.matches ? 40 : few || wide.matches ? 28 : 26 };
  };
  const cols = () => {
    const unit = PLAYS[S.play][2], one = (k, label, up, val, tip) => col(k, label, 3, up, tip, { sign: true, val });
    return [{ ...record, wide: true }, { ...power, wide: true },
      one("off", "Offense", 1, off, `Expected points added (EPA) per ${unit}, compared with the average and adjusted for opponents.`),
      one("def", "Defense", -1, def, `Expected points added (EPA) allowed per ${unit}, compared with the average and adjusted for opponents. Lower is better.`),
      one("net", "Net", 1, net, "Offense minus defense.")];
  };

  const html = () => `<h1 class="sr">EPA per play</h1>${tabs("play", Object.entries(PLAYS).map(([k, x]) => [k, x[0]]), S.play)}
    <div class="filters">${confPick(S.conf)}</div>
    ${plot({ name: "", low: "Weak offense", high: "Strong offense" }, { name: "", low: "Weak defense", high: "Strong defense" }, `Every team’s offense and defense, by expected points added per ${PLAYS[S.play][2]}. The table after it has the numbers.`)}
    <p class="acc">EPA is expected points added: how much a play changes the points a team can expect to score. Teams on the same dashed line have the same net, offense minus defense. <a class="link" href="${href("method")}?card=ep">How it’s measured</a></p>
    ${table({ id: "epa", all: level(), rows: picked(), cols: cols(), main: "net", state: S, who: teamRow })}`;
  const after = () => { draw($(".plot", app), chart()); settle(); };
  const set = (f, how = "glide") => (v) => { f(v); S.drawn = 0; keep({ play: S.play === "all" ? "" : S.play, conf: forAddress(S.conf), sort: S.sort, flip: S.flip }); return how; };
  return { title: "EPA per play", html, after, set: { play: set((v) => { S.play = v; }, ""), conf: set((v) => { S.conf = v; }, ""), sort: set((k) => sortBy(S, k, "net")) } };
}

export { viewEpa };
