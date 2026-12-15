/* hike2vec front end: one static SPA for ratings (and their EPA chart), players, playoffs, the matchups page, games, styles and method.
   Each league's data lives in docs/<league>/data (body[data-league]): meta, ratings, teams/<slug>, players, players/<slug>,
   games, playoffs, power_history, style, model + vectors (in-browser game model), live_model (in-game win probability
   and expected points, one per league), backtest. Design shared with hoop2vec.
   This file is the entry point: the theme switch and the router. Each page's code is a native ES module in js/, which
   the browser loads through import (no build step). */

import { $, $$, esc, art, leave, takeScrollTarget } from "./js/util.js";
import { app, cache, CFB, LG } from "./js/league.js";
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
    const r = await fetch(`data/version.json?t=${Date.now()}`, { cache: "no-store" });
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
// Back from a player or team page lands where you left the list. A click on an in-app link notes the scroll position
// in the history entry it leaves, and route() returns to it when the back button brings that entry back. A new
// page opens at the top.
if ("scrollRestoration" in history) history.scrollRestoration = "manual";
const keepY = () => { try { history.replaceState({ ...(history.state || {}), y: window.scrollY }, ""); } catch (e) { /* ignore */ } };
document.addEventListener("click", (e) => {
  const a = e.target.closest && e.target.closest('a[href^="#/"]');
  if (a && e.button === 0 && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) keepY();
}, true);

async function route() {
  hideTip();
  leave();   // a live view stops its updates
  const fresh = freshData();
  if (VERSION !== null) await fresh;   // the first view has nothing older to replace, so it doesn't wait for the check
  const h = location.hash.replace(/^#\/?/, "") || "ratings";
  const [path, query] = h.split("?");
  const [name, arg, arg2] = path.split("/");
  const params = new URLSearchParams(query || "");
  $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === (NAV[name] || name)));
  // on a phone the sections scroll sideways (style.css): center the active one
  const nav = $("#nav"), on = $("#nav a.active");
  if (on && nav.scrollWidth > nav.clientWidth) {
    nav.scrollLeft += on.getBoundingClientRect().left - nav.getBoundingClientRect().left - (nav.clientWidth - on.offsetWidth) / 2;
  }
  const fn = routes[name] || viewRatings;
  const sec = { ratings: "Ratings", epa: "EPA per play", players: "Players", prospects: "Prospects", playoffs: CFB ? "CFP" : "Playoffs", matchup: "Matchups", games: "Games", record: "Track record", styles: "Styles", method: "Method" }[name];
  document.title = [name === "team" && arg ? decodeURIComponent(arg).replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()) : sec, LG, "hike2vec"].filter(Boolean).join(" · ");
  app.innerHTML = `<div class="loading">${art("mark")}<span>Loading…</span></div>`;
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
window.addEventListener("hashchange", route);
route();
setTimeout(sbTick, 1500);   // live scores: the nav's dot, while games are on
