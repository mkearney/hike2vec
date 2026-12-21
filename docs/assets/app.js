/* hike2vec front end: one static SPA for ratings (and their EPA chart), players, playoffs, the matchups page, games, styles and method.
   Each league's data lives in docs/<league>/data (body[data-league]): meta, ratings, teams/<slug>, players, players/<slug>,
   games, playoffs, power_history, style, model + vectors (in-browser game model), live_model (in-game win probability
   and expected points, one per league), backtest. Design shared with hoop2vec.
   This file is the entry point: the theme switch and the router. Each page's code is a native ES module in js/, which
   the browser loads through import (no build step). */

import { $, $$, esc, art, leave, takeScrollTarget, go } from "./js/util.js";
import { app, cache, CFB, LG, BASE, href } from "./js/league.js";
import { relogo } from "./js/colors.js";
import { hideTip } from "./js/tooltip.js";
import { teams, resetData } from "./js/data.js";
import { viewRatings } from "./js/ratings.js";
import { viewEpa } from "./js/epa.js";
import { viewTeam } from "./js/team.js";
import { viewPlayers, viewPlayer } from "./js/players.js";
import { viewPlayoffs } from "./js/playoffs.js";
import { viewProspects } from "./js/prospects.js";
import { resetModel } from "./js/model.js";
import { viewMatchup } from "./js/matchup.js";
import { viewGames } from "./js/games.js";
import { viewRecord } from "./js/record.js";
import { viewGame } from "./js/game.js";
import { sbTick } from "./js/scoreboard.js";
import { viewStyles } from "./js/styles.js";
import { viewMethod } from "./js/method.js";

// iPhone Safari zooms in when a reader taps a search box or menu set in type under 16px, and stays zoomed. A maximum
// scale stops that zoom; Safari still lets readers pinch to zoom. Other phones don't zoom on a tap and keep the default.
const vp = $('meta[name="viewport"]');
if (vp && (/iP(hone|od|ad)/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1))
  && !/maximum-scale/.test(vp.content)) vp.content += ", maximum-scale=1";

// ---------------------------------------------------------------- theme & router
const root = document.documentElement;
try { const t = localStorage.getItem("hike2vec-theme"); if (t) root.dataset.theme = t; } catch (e) { /* storage blocked */ }
$("#theme").addEventListener("click", () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("hike2vec-theme", root.dataset.theme); } catch (e) { /* ignore */ }
  relogo();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", relogo);
const routes = { ratings: viewRatings, epa: viewEpa, team: viewTeam, players: viewPlayers, player: viewPlayer, playoffs: viewPlayoffs, prospects: viewProspects,
  matchup: viewMatchup, games: viewGames, game: viewGame, record: viewRecord, styles: viewStyles, method: viewMethod };
const NAV = { team: "ratings", epa: "ratings", player: "players", game: "games" };
// the data on the server changes after every final. An open page keeps what it loaded, so before each view it
// checks the stamp the pipeline writes last (version.json) and starts over with fresh data when it has changed.
// Without this a tab opened before an update shows the new score next to the old record.
let VERSION = null;
async function freshData() {
  let v = null;
  try {
    const r = await fetch(`${BASE}data/version.json?t=${Date.now()}`, { cache: "no-store" });
    if (r.ok) v = (await r.json()).updated;
  } catch (e) { return; }
  if (!v || v === VERSION) return;
  if (VERSION !== null) {
    for (const k of Object.keys(cache)) delete cache[k];
    resetData(); resetModel();
  }
  VERSION = v;
}
document.addEventListener("visibilitychange", async () => {
  if (document.visibilityState !== "visible") return;
  const before = VERSION;
  await freshData();
  if (before !== null && VERSION !== before) { keepY(); route(); }
});
// Back from a player or team page lands where you left the list. A click on a link to another view opens it here
// without reloading the page (go() in util.js): it notes the scroll position in the history entry it leaves, and
// route() returns to it when the back button brings that entry back. A new page opens at the top.
if ("scrollRestoration" in history) history.scrollRestoration = "manual";
const keepY = () => { try { history.replaceState({ ...(history.state || {}), y: window.scrollY }, ""); } catch (e) { /* ignore */ } };
// a path in this league's app ("" is ratings), not a data file or the top 25 page
const inApp = (path) => path.startsWith(BASE) && (path.slice(BASE.length).split("/")[0] in routes || path === BASE);
document.addEventListener("click", (e) => {
  if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const a = e.target.closest && e.target.closest("a[href]");
  if (!a || (a.target && a.target !== "_self") || a.hasAttribute("download")) return;
  const u = new URL(a.href, location.href);
  if (u.origin !== location.origin || !inApp(u.pathname)) return;
  e.preventDefault();
  if (u.pathname + u.search !== location.pathname + location.search) go(u.pathname + u.search);
});
// Links from before the sites had a page per view put it after a # (/nfl/#/team/chiefs). They open the same view
// at its own address.
if (location.hash.startsWith("#/")) {
  const [p, q] = location.hash.slice(2).split("?");
  history.replaceState(null, "", href(...p.split("/").filter(Boolean)) + (q ? `?${q}` : ""));
}

async function route() {
  hideTip();
  leave();   // a live view stops its updates
  const fresh = freshData();
  if (VERSION !== null) await fresh;   // the first view has nothing older to replace, so it doesn't wait for the check
  const [name = "ratings", arg, arg2] = location.pathname.slice(BASE.length).split("/").filter(Boolean);
  const params = new URLSearchParams(location.search);
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === (NAV[name] || name)));
  // on a phone the sections scroll sideways (style.css): center the active one
  const nav = $("#nav"), on = $("#nav a.active");
  if (on && nav.scrollWidth > nav.clientWidth) {
    nav.scrollLeft += on.getBoundingClientRect().left - nav.getBoundingClientRect().left - (nav.clientWidth - on.offsetWidth) / 2;
  }
  const fn = routes[name] || viewRatings;
  const sec = { ratings: "Ratings", epa: "EPA per play", players: "Players", prospects: "Prospects", playoffs: CFB ? "CFP" : "Playoffs", matchup: "Matchups", games: "Games", record: "Track record", styles: "Styles", method: "Method" }[name];
  document.title = [name === "team" && arg ? decodeURIComponent(arg).replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()) : sec, LG, "hike2vec"].filter(Boolean).join(" · ");
  // Go to the top as the placeholder goes in, not after the data arrives: the placeholder is a screen tall (#app in
  // style.css), so from the top the footer stays out of view while it loads and nothing visible jumps when it lands.
  app.innerHTML = `<div class="loading">${art("mark")}<span>Loading…</span></div>`;
  window.scrollTo({ top: 0 });
  try {
    await teams();
    await fn(arg ? decodeURIComponent(arg) : null, params, arg2 ? decodeURIComponent(arg2) : null);
  } catch (e) {
    console.error(e);
    app.innerHTML = `<div class="card">Could not load data (${esc(e.message)}). The daily pipeline may not have run yet.</div>`;
  }
  window.scrollTo({ top: (history.state && history.state.y) || 0, left: 0 });
  const target = takeScrollTarget();
  if (target) { const el = document.getElementById(target); if (el) { const bar = document.querySelector(".topbar"); window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - (bar && getComputedStyle(bar).position === "sticky" ? bar.offsetHeight : 0) - 12); } }   // clear of a sticky header
}
window.addEventListener("popstate", route);
route();
setTimeout(sbTick, 1500);   // live scores: the nav's dot, while games are on
