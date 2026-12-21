// Top 25 (docs/<league>/top25/, hike2vec/site.py top25_page): today's top 25 on one screen, made for a phone
// screenshot. The page is always light (html[data-theme="light"]), so the logos load their light versions. The rows
// stretch to fill the screen (style.css, "top 25").

import { $, esc, sgn, slugify } from "./util.js";
import { logo } from "./colors.js";

const main = $("#t25");
// "2026-12-13 04:14 UTC" -> "Dec 12, 2026": the date in Eastern time, as everywhere on the site
const day = (s) => {
  const m = /^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})/.exec(s || "");
  return m ? new Date(Date.UTC(+m[1], m[2] - 1, +m[3], +m[4], +m[5]))
    .toLocaleDateString("en-US", { timeZone: "America/Detroit", month: "short", day: "numeric", year: "numeric" }) : "";
};
const rec = (t) => `${t.w}-${t.l}${t.t ? "-" + t.t : ""}`;
// last week's rank for older ratings.json files: each team's next-to-last power in power_history.json (the last is now), ranked like ratings.json
async function lastWeek() {
  const h = await fetch("../data/power_history.json", { cache: "no-cache" }).then((x) => (x.ok ? x.json() : null)).catch(() => null);
  const prev = Object.entries((h && h.teams) || {}).filter(([, w]) => w.length > 1).map(([team, w]) => [team, w[w.length - 2][1]]);
  prev.sort((a, b) => b[1] - a[1]);
  return Object.fromEntries(prev.map(([team], i) => [team, i + 1]));
}
const mv = (t, was) => {
  if (!was || was === t.rank) return "";
  const ch = was - t.rank;
  return `<span class="mv ${ch > 0 ? "up" : "dn"}">${ch > 0 ? "▲" : "▼"}${Math.abs(ch)}</span>`;
};
const row = (t, was) => `<a class="t25-row" href="../team/${esc(t.slug || slugify(t.team))}/"><span class="rk">${t.rank}</span>${logo(t)}`
  + `<span class="nm"><span>${esc(t.team)}</span>${mv(t, was)}</span><span class="rec">${rec(t)}</span><b class="pw">${sgn(t.power)}</b></a>`;

try {
  const r = await fetch("../data/ratings.json", { cache: "no-cache" }).then((x) => (x.ok ? x.json() : Promise.reject(new Error(`HTTP ${x.status}`))));
  // last week's rank comes with the ratings (rank_prev, the same one the Ratings page shows); older files lack it
  const prev = r.teams.some((t) => t.rank_prev != null) ? Object.fromEntries(r.teams.map((t) => [t.team, t.rank_prev])) : await lastWeek();
  const top = r.teams.slice().sort((a, b) => a.rank - b.rank).slice(0, 25);
  $(".stamp span:last-child", main).textContent = day(r.updated);
  main.insertAdjacentHTML("beforeend", `<div class="t25-head"><h1>Top 25</h1><span class="rec">W-L</span><span class="pw">Power</span></div>`
    + `<div class="t25-list">${top.map((t) => row(t, prev[t.team])).join("")}</div>`);
} catch (e) {
  console.error(e);
}
