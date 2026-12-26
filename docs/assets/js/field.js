// The field strip: a whole football field seen at a low angle, end zones and goalposts included, with the logo's
// football on it. Matchups uses it for edges (the ball sits nearer the team the edge favors) and team pages for ranks
// (the ball drives from the left goal line toward the right end zone, further for a better rank).

import { esc, art } from "./util.js";

// The field is drawn in a 1000 x 116 box that scales with the row, so it keeps its shape at any width. The playing
// surface narrows toward the far sideline; a darker band below it is the field's front edge; the goalposts rise into
// the space above. Field units are yards: X along the length (0 to 120, end zones included), Y across (0 far to 53.3
// near).
const W = 1000, H = 116, FAR = 38, NEAR = 104, EDGE = 112, INSET = 34;
const U = (X) => (X + 3) / 126, V = (Y) => (Y + 2.5) / 58.3;
const xy = (X, Y) => {
  const v = V(Y), y = FAR + v * (NEAR - FAR), l = INSET * (1 - v), r = W - l;
  return [+(l + U(X) * (r - l)).toFixed(1), +y.toFixed(1)];
};
const quad = (x0, x1, y0 = 0, y1 = 53.3) => `M${xy(x0, y0).join(" ")}L${xy(x1, y0).join(" ")}L${xy(x1, y1).join(" ")}L${xy(x0, y1).join(" ")}Z`;
const seg = (a, b) => `M${xy(...a).join(" ")}L${xy(...b).join(" ")}`;
// where the ball sits for a spot on the field's length (yards), as percents of the box, mid-field across
const ballAt = (X) => { const [x, y] = xy(X, 26.65); return { left: (100 * x) / W, top: (100 * y) / H }; };

let F = null;
function fieldParts() {
  if (F) return F;
  const lines = [], stripes = [], numbers = [];
  for (let X = 15; X <= 105; X += 5) if (X !== 60) lines.push(seg([X, 0], [X, 53.3]));
  for (let X = 10; X < 110; X += 10) stripes.push(quad(X, X + 5));
  // hash marks, one a yard, near both sidelines and in the middle
  const hash = [];
  for (let X = 11; X < 110; X++) if (X % 5) hash.push(seg([X, 0.6], [X, 1.6]), seg([X, 51.7], [X, 52.7]), seg([X, 23.2], [X, 23.9]), seg([X, 29.4], [X, 30.1]));
  // yard numbers along both sidelines; the far ones read upside down, as on a real field
  for (let k = 1; k <= 9; k++) {
    const X = 10 + 10 * k, n = k <= 5 ? 10 * k : 100 - 10 * k;
    const [nx, ny] = xy(X, 46.5), [fx, fy] = xy(X, 6.8);
    numbers.push(`<text x="${nx}" y="${ny}" font-size="13">${n}</text><text x="${fx}" y="${fy}" font-size="10" transform="rotate(180 ${fx} ${fy})">${n}</text>`);
  }
  // a goalpost at the back of each end zone, drawn as if seen a little from the front: a stem, a crossbar, and two
  // uprights, with a short shadow on the turf
  const post = (X) => {
    const [x, y] = xy(X, 26.65), bar = 15, up = 32, half = 9;
    return `<path class="fx-post-shadow" d="M${x} ${y}l${X < 60 ? 10 : -10} 3"/>
      <path class="fx-post" d="M${x} ${y}V${y - bar}M${x - half} ${y - bar}H${x + half}M${x - half} ${y - bar}V${y - bar - up}M${x + half} ${y - bar}V${y - bar - up}"/>`;
  };
  F = { top: quad(-3, 123, -2.5, 55.8), front: `M0 ${NEAR}H${W}V${EDGE}H0Z`, play: quad(0, 120), ezA: quad(0, 10), ezB: quad(110, 120),
    stripes: stripes.join(""), lines: lines.join(""), hash: hash.join(""), goal: seg([10, 0], [10, 53.3]) + seg([110, 0], [110, 53.3]),
    side: seg([0, 0], [120, 0]) + seg([0, 53.3], [120, 53.3]) + seg([0, 0], [0, 53.3]) + seg([120, 0], [120, 53.3]), fifty: seg([60, 0], [60, 53.3]),
    numbers: numbers.join(""), postA: post(0), postB: post(120) };
  return F;
}

// the logo's football, from the page's own template (hike2vec/brand.py)
const BALL = art("ball");

// A field with the ball carried from x0 to x1 (yards along the field, 60 is midfield). cls colors the trail: "a" and
// "b" are the two Matchups teams, "one" the team on a team page.
function field(x0, x1, cls = "") {
  const P = fieldParts(), b = ballAt(x1);
  const trail = cls && Math.abs(x1 - x0) > 1.5 ? (() => {
    const s = x1 > x0 ? 1 : -1, end = x1 - s * 2;
    return `<path class="fx-trail" d="${quad(x0, end, 24.6, 28.7)}" fill="url(#fx-trail-${s > 0 ? "r" : "l"}${cls})"/>`;
  })() : "";
  return `<div class="fx"><svg class="fx-field" viewBox="0 0 ${W} ${H}" aria-hidden="true">
      <defs>${["a", "b", "one"].map((k) => `<linearGradient id="fx-trail-r${k}"><stop offset="0" class="t0 ${k}"/><stop offset="1" class="t1 ${k}"/></linearGradient><linearGradient id="fx-trail-l${k}" x1="1" x2="0"><stop offset="0" class="t0 ${k}"/><stop offset="1" class="t1 ${k}"/></linearGradient>`).join("")}</defs>
      <path class="fx-front" d="${P.front}"/><path class="fx-top" d="${P.top}"/><path class="fx-stripe" d="${P.stripes}"/>
      <path class="fx-ez a" d="${P.ezA}"/><path class="fx-ez b" d="${P.ezB}"/>
      <path class="fx-hash" d="${P.hash}"/><path class="fx-line" d="${P.lines}"/><path class="fx-line goal" d="${P.goal}${P.side}"/><path class="fx-fifty" d="${P.fifty}"/>
      <g class="fx-num">${P.numbers}</g>${trail}${P.postA}${P.postB}</svg>
    <span class="fx-shadow" style="left:${b.left.toFixed(1)}%;top:${b.top.toFixed(1)}%"></span><span class="fx-ball" style="left:${b.left.toFixed(1)}%;top:${b.top.toFixed(1)}%">${BALL}</span></div>`;
}

// One rank as a drive: p is 0 (worst) to 1 (best); right is the text at the end of the row, tip the hover text.
function fieldRow(lab, p, right, tip = "") {
  const x1 = 11 + 98 * Math.max(0, Math.min(1, p));
  return `<div class="fdr"${tip ? ` title="${esc(tip)}"` : ""}><span class="fdr-lab">${esc(lab)}</span>${field(10, x1, "one")}<span class="fdr-r num">${right}</span></div>`;
}

// ---------------------------------------------------------------- the whole field
// The same field from higher up, for the top of a matchup: each team's color and name in its end zone, its logo on its
// half, and the ball at X, in yards from the left end line: where the forecast puts it, or where it is in a live game.
// first: where a first down is.
const BIG = { W: 1000, H: 330, FAR: 34, NEAR: 306, EDGE: 324, INSET: 96 }, LANE = 38;
function gridiron(X, a, b, first = null) {
  const { W, H, FAR, NEAR, EDGE, INSET } = BIG, u = (X) => (X + 2) / 124, v = (Y) => (Y + 2) / 57.3;
  const at = (x, y) => { const t = v(y) ** 1.1, l = INSET * (1 - t), r = W - l; return [+(l + u(x) * (r - l)).toFixed(1), +(FAR + t * (NEAR - FAR)).toFixed(1)]; };
  const path = (pts, z = "") => "M" + pts.map((p) => at(...p).join(" ")).join("L") + z, box = (x0, x1, y0 = 0, y1 = 53.3) => path([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "Z"), seg = (p, q) => path([p, q]);
  const each = (from, to, by, fn) => { let s = ""; for (let X = from; X <= to; X += by) s += fn(X); return s; };
  const stripes = each(10, 100, 20, (X) => box(X, X + 10)), yards = each(15, 105, 5, (X) => seg([X, 0], [X, 53.3])), hash = each(11, 109, 1, (X) => (X % 5 ? seg([X, 0.4], [X, 1.6]) + seg([X, 51.7], [X, 52.9]) + seg([X, 22.9], [X, 24]) + seg([X, 29.3], [X, 30.4]) : ""));
  const numbers = each(1, 9, 1, (k) => { const X = 10 + 10 * k, n = k <= 5 ? 10 * k : 100 - 10 * k, [x, y] = at(X, 45.6), [fx, fy] = at(X, 7.6); return `<text x="${x}" y="${y}" font-size="30">${String(n).split("").join(" ")}</text><text x="${fx}" y="${fy}" font-size="21" transform="rotate(180 ${fx} ${fy})">${String(n).split("").join(" ")}</text>`; });
  const logo = (src, X) => { if (!src) return ""; const [x0] = at(X - 8, 26.65), [x1] = at(X + 8, 26.65), [, t] = at(X, 11), [, d] = at(X, 30.5); return `<image href="${src}" x="${x0}" y="${t}" width="${(x1 - x0).toFixed(1)}" height="${(d - t).toFixed(1)}" preserveAspectRatio="none"/>`; };
  // a name painted across an end zone, read from the field: up the left one, and down the right one
  const paint = (name, right) => {
    const X = right ? 115 : 5, [x, y] = at(X, 27.4), [nx, ny] = at(X, 53.3), [fx, fy] = at(X, 0), s = right ? -1 : 1, len = Math.hypot(nx - fx, ny - fy), size = 58, k = Math.min(0.72, (0.84 * len) / (0.8 * size * name.length));
    const dx = (s * (fx - nx)) / len, dy = (s * (fy - ny)) / len;
    return `<text class="field-name ${right ? "b" : "a"}" font-size="${size}" transform="matrix(${(k * dx).toFixed(3)} ${(k * dy).toFixed(3)} ${s} 0 ${x} ${y})">${name.toUpperCase()}</text>`;
  };
  const post = (X) => { const [x, y] = at(X, 26.65), bar = 34, up = 62, half = 17; return `<path class="field-post-shadow" d="M${x} ${y}l${X < 60 ? 22 : -22} 7"/><path class="field-post" d="M${x} ${y}V${y - bar}M${x - half} ${y - bar + 4}L${x + half} ${y - bar - 4}M${x - half} ${y - bar + 4}v${-up}M${x + half} ${y - bar - 4}v${-up}"/>`; };
  const [bx, by] = at(X, LANE), left = (100 * bx) / W, top = (100 * by) / H;
  return `<div class="floor grid"><svg viewBox="0 0 ${W} ${H}" aria-hidden="true">
    <path class="fx-front" d="M0 ${NEAR}H${W}V${EDGE}H0Z"/><path class="fx-top" d="${box(-2, 122, -2, 55.3)}"/><path class="fx-stripe" d="${stripes}"/>
    <path class="floor-a" d="${box(0, 10)}"/><path class="floor-b" d="${box(110, 120)}"/><path class="field-lines" d="${yards}${box(0, 120)}${seg([10, 0], [10, 53.3])}${seg([110, 0], [110, 53.3])}"/><path class="field-hash" d="${hash}"/>
    <g class="field-num">${numbers}</g>${paint(a.name, false)}${paint(b.name, true)}${logo(a.src, 35)}${logo(b.src, 85)}${first === null ? "" : `<path class="field-first" d="${seg([first, 0], [first, 53.3])}"/>`}${post(0)}${post(120)}</svg>
    <span class="floor-shadow" style="left:${left.toFixed(1)}%;top:${top.toFixed(1)}%"></span><span class="floor-ball" style="left:${left.toFixed(1)}%;top:${top.toFixed(1)}%">${BALL}</span></div>`;
}

export { field, fieldRow, gridiron };
