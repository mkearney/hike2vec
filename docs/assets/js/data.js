// Loading the league's data files, and the team data most pages need.

import { isNum, pct, slugify } from "./util.js";
import { cache, CFB, BASE, href } from "./league.js";

// Fetches a file. The page head asks for the first view's files before the modules load (window.EARLY, hike2vec/site.py
// START_JS), and the first request for each takes that answer.
async function grab(url) {
  const early = window.EARLY && window.EARLY[url];
  if (early) delete window.EARLY[url];
  return (early && (await early)) || fetch(url, { cache: "no-cache" });
}
// A league's file, or the site's own when the name starts with a slash. One asked for twice while it loads is fetched once.
const loading = {};
async function load(name) {
  const r = await grab(name[0] === "/" ? name : `${BASE}data/${name}`);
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
// weather worth a mention with a game: strong wind, a likely rain or snow, freezing or very hot
const wxNotable = (x) => !!x && !x.in && ((x.w || 0) >= 15 || x.t <= 32 || x.t >= 90 || Math.max(x.r || 0, x.s || 0) >= 0.5);
const rec = (t) => `${t.w}-${t.l}${t.t ? "-" + t.t : ""}`;
// ---------------------------------------------------------------- shared data
let TEAMS = {}, RATINGS = null, STYLE = null;
async function teams() {
  if (RATINGS) return TEAMS;
  RATINGS = await get("ratings.json");
  RATINGS.teams.forEach((t) => { TEAMS[t.team] = t; });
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
const labHref = (a, b, site, po) => `${href("matchup")}?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}&site=${site}&po=${po ? 1 : 0}`;
const inConf = (t, c) => !c || t.conf === c || t.div === c || (c.includes(":") && `${t.conf}:${t.div}` === c);

// fresh data from the server: route() starts over when the pipeline has published since the page loaded
const resetData = () => { TEAMS = {}; RATINGS = null; STYLE = null; };

const playerHref = (p) => href("player", slugify(p.team), p.id);

export { grab, get, wxText, wxNotable, rec, TEAMS, RATINGS, STYLE, teams, style, pollRank, liveOK, arch, labHref, inConf, resetData, playerHref };
