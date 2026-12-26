// Loading the league's data files, and the team data most pages need.

import { $, esc, isNum, etTime, sgn, pct, slugify } from "./util.js";
import { cache, CFB, BASE, href } from "./league.js";
import { logo } from "./colors.js";

// A file asked for twice while it loads is fetched once. The page head starts the first view's files before the modules
// load (window.EARLY, hike2vec/site.py EARLY_DATA), and the first get() of each takes that response.
const loading = {};
async function load(name) {
  const early = window.EARLY && window.EARLY[name];
  if (early) delete window.EARLY[name];
  const r = (early && (await early)) || (await fetch(`${BASE}data/${name}`, { cache: "no-cache" }));
  if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
  return (cache[name] = await r.json());
}
async function get(name, optional = false) {
  if (name in cache) return cache[name];
  try {
    return await (loading[name] ||= load(name).finally(() => delete loading[name]));
  } catch (e) {
    if (!optional) throw e;
    if (/HTTP 404/.test(e.message)) cache[name] = null;   // there isn't one. After any other failure it's asked for again.
    return null;
  }
}
// kickoff weather from games.json ("wx"): indoors, or temperature, wind, and the chances of rain and snow
const wxText = (x) => {
  if (!x) return "";
  if (x.in) return "Indoors";
  const parts = [`${x.t}°F`];
  if (isNum(x.w)) parts.push(`wind ${x.w} mph`);
  if (x.src === "o") { if (x.s) parts.push("snow"); else if (x.r) parts.push("rain"); }
  else { const pr = Math.max(x.r || 0, x.s || 0); if (pr >= 0.2) parts.push(`${pct(pr)} chance of ${x.s >= x.r ? "snow" : "rain"}`); }
  return parts.join(", ");
};
// weather worth a mention on a game card: strong wind, a likely rain or snow, freezing or very hot
const wxNotable = (x) => !!x && !x.in && ((x.w || 0) >= 15 || x.t <= 32 || x.t >= 90 || Math.max(x.r || 0, x.s || 0) >= 0.5);
const rec = (t) => `${t.w}-${t.l}${t.t ? "-" + t.t : ""}`;
// ---------------------------------------------------------------- shared data
let TEAMS = {}, RATINGS = null, STYLE = null;
async function teams() {
  if (RATINGS) return TEAMS;
  RATINGS = await get("ratings.json");
  RATINGS.teams.forEach((t) => { TEAMS[t.team] = t; });
  const u = $("#updated"); if (u) u.textContent = `${RATINGS.label} · updated ${etTime(RATINGS.updated)}`;
  return TEAMS;
}
async function style() { if (!STYLE) STYLE = await get("style.json", true); return STYLE; }
// college: a team's poll number, from the committee's top 25 once it's out and the AP poll before that
const cfpOn = () => !!RATINGS && RATINGS.teams.some((t) => isNum(t.rank_cfp));
const pollRank = (name) => { const t = CFB && TEAMS[name]; return t ? (cfpOn() ? t.rank_cfp : t.rank_ap) ?? null : null; };
// the games with live pages: every NFL game; in college, games with a ranked team, conference title games, bowls,
// and the playoffs (FBS and FCS)
const liveOK = (g) => !CFB || (!!g && (g.stype === 3 || /championship|playoff/i.test(g.note || "") || !!pollRank(g.home) || !!pollRank(g.away)));
const arch = (blk, i) => (STYLE && isNum(i) ? STYLE.names[blk].archetypes[i] : null);
const teamLink = (name, t = TEAMS[name]) => `<a href="${href("team", slugify(name))}" class="teamcell" title="${esc(t ? t.name : name)}">${logo(t)}<span class="nm">${esc(name)}</span></a>`;
// the Matchups page's symbol, a flask: on every link into Matchups, so a win chance with a flask reads as "open in Matchups"
const LAB_ICON = `<svg class="lab-ico" viewBox="0 0 16 16" aria-hidden="true"><path class="liq" d="M4.4 9.4h7.2l1.5 2.9a1.1 1.1 0 0 1-1 1.6H3.9a1.1 1.1 0 0 1-1-1.6z"/><path d="M5.8 1.9h4.4M6.7 1.9v4.2l-3.9 6.3a1.1 1.1 0 0 0 1 1.6h8.4a1.1 1.1 0 0 0 1-1.6L9.3 6.1V1.9"/></svg>`;
const labHref = (a, b, site, po) => `${href("matchup")}?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}&site=${site}&po=${po ? 1 : 0}`;
const qbChip = (t) => {
  if (!t.qb) return "";
  const pts = t.qb_pts || 0;
  const chip = Math.abs(pts) < 0.3 ? "" : pts < 0 ? `<span class="pill bad" title="Expected starter vs the team's recent starters, points per game">${sgn(pts)} pts</span>`
    : `<span class="pill good" title="Expected starter vs the team's recent starters, points per game">${sgn(pts)} pts</span>`;
  return `<span class="qbline">${esc(t.qb)} ${chip}</span>`;
};

// conference / division filter: AFC, NFC and the divisions; or FBS, FCS and the college conferences
const confSelect = (id, cur, teams, all = "All teams") => {
  const top = CFB ? ["FBS", "FCS"] : ["AFC", "NFC"];
  const sub = (lvl) => [...new Set(teams.filter((t) => !lvl || t.conf === lvl).map((t) => t.div))].filter(Boolean).sort();
  const opt = (v, l = v) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`;
  const groups = CFB ? top.map((lvl) => `<optgroup label="${lvl} conferences">${sub(lvl).map((d) => opt(`${lvl}:${d}`, d)).join("")}</optgroup>`).join("")
    : sub().map((d) => opt(d)).join("");
  return `<select id="${id}" aria-label="${CFB ? "Level or conference" : "Conference or division"}">${opt("", all)}${top.map((c) => opt(c, CFB ? `All ${c}` : c)).join("")}${groups}</select>`;
};
const inConf = (t, c) => !c || t.conf === c || t.div === c || (c.includes(":") && `${t.conf}:${t.div}` === c);

// fresh data from the server: route() starts over when the pipeline has published since the page loaded
const resetData = () => { TEAMS = {}; RATINGS = null; STYLE = null; };

export { get, wxText, wxNotable, rec, TEAMS, RATINGS, STYLE, teams, style, cfpOn, pollRank, liveOK, arch, teamLink,
  LAB_ICON, labHref, qbChip, confSelect, inConf, resetData };
