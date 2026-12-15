// The field strip: a whole football field seen at a low angle, end zones and goalposts included, with the logo's
// football on it. Matchups uses it for edges (the ball sits nearer the team the edge favors) and team pages for ranks
// (the ball drives from the left goal line toward the right end zone, further for a better rank).

import { esc } from "./util.js";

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

// the logo's football (hike2vec/brand.py), without the brackets, with its stripes and laces in white. The fill is
// the logo's gradient (#h2v-ball).
const BALL = `<svg class="fb" viewBox="-56 -48 112 96" aria-hidden="true"><path d="M-54.8 0C-26.8 -46.4 26.8 -46.4 54.8 0C26.8 46.4 -26.8 46.4 -54.8 0Z" fill="url(#h2v-ball)"/>
  <path d="M-37.1 -16.37L-29.5 -22.26L-29.5 22.26L-37.1 16.37ZM37.1 -16.37L29.5 -22.26L29.5 22.26L37.1 16.37Z" fill="#fff"/><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M-19.6 0H19.6" stroke-width="5"/>
  <path d="M-16.85 -7.9V7.9M-5.6 -7.9V7.9M5.6 -7.9V7.9M16.85 -7.9V7.9" stroke-width="4.4"/></g></svg>`;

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

export { field, fieldRow };
