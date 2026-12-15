// The field strip: a strip of turf with an end zone and a goalpost at each end, and the logo's football on it.
// Matchups uses it for edges (the ball sits nearer the team the edge favors) and team pages for ranks (the ball
// drives from the left goal line toward the right end zone, further for a better rank).

import { esc } from "./util.js";

const POST = `<svg class="post" viewBox="0 0 24 44" aria-hidden="true"><path class="up" d="M12 42V22M3 22H21M3 22.8V2M21 22.8V2"/></svg>`;
// the logo's football (hike2vec/brand.py), without the brackets, with its stripes and laces in white. The fill is
// the logo's gradient (#h2v-ball).
const BALL = `<svg class="fb" viewBox="-56 -48 112 96" aria-hidden="true"><path d="M-54.8 0C-26.8 -46.4 26.8 -46.4 54.8 0C26.8 46.4 -26.8 46.4 -54.8 0Z" fill="url(#h2v-ball)"/>
  <path d="M-37.1 -16.37L-29.5 -22.26L-29.5 22.26L-37.1 16.37ZM37.1 -16.37L29.5 -22.26L29.5 22.26L37.1 16.37Z" fill="#fff"/><g fill="none" stroke="#fff" stroke-linecap="round"><path d="M-19.6 0H19.6" stroke-width="5"/>
  <path d="M-16.85 -7.9V7.9M-5.6 -7.9V7.9M5.6 -7.9V7.9M16.85 -7.9V7.9" stroke-width="4.4"/></g></svg>`;

// one strip with the ball at pos (percent of the width) and an optional trail (an <i class="fd-trail ..."> element)
const field = (pos, trail = "") => `<div class="fd-play"><span class="fd-post a">${POST}</span><span class="fd-post b">${POST}</span><div class="fd-field"><i class="yards"></i><i class="ez a"></i><i class="ez b"></i>${trail}
      <span class="fd-shadow" style="left:${pos.toFixed(1)}%"></span><span class="fd-ball" style="left:${pos.toFixed(1)}%">${BALL}</span></div></div>`;

// One rank as a drive: p is 0 (worst) to 1 (best); right is the text at the end of the row, tip the hover text.
function fieldRow(lab, p, right, tip = "") {
  const pos = 9 + 82 * Math.max(0, Math.min(1, p));
  const trail = pos > 12 ? `<i class="fd-trail one" style="left:9%;right:${(100 - pos).toFixed(1)}%"></i>` : "";
  return `<div class="fdr"${tip ? ` title="${esc(tip)}"` : ""}><span class="fdr-lab">${esc(lab)}</span>${field(pos, trail)}<span class="fdr-r num">${right}</span></div>`;
}

export { field, fieldRow };
