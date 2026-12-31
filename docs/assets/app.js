// hike2vec's front end starts here: which pages there are, what the menus say, and what search looks through. One app
// serves both leagues (html[data-league]), and each league's data lives in docs/<league>/data. The frame and the router
// are in shell.js. Every file is a native ES module, with no build step.

import { ord, slugify } from "./js/util.js";
import { cache, CFB, BASE, href } from "./js/league.js";
import { get, teams, TEAMS, resetData } from "./js/data.js";
import { sbTick } from "./js/scoreboard.js";
import { loadModel, resetModel } from "./js/model.js";
import { start } from "./js/shell.js";

// what search looks through: each list comes when its file does
const search = () => ({
  teams: teams().then(() => Object.values(TEAMS).sort((a, b) => a.rank - b.rank).map((t) => ({ name: t.team, also: `${t.name} ${t.abbr}`, href: href("team", t.slug || slugify(t.team)), team: t, note: ord(t.rank) }))),
  players: Promise.all([get("players.json", true), teams()]).then(([d]) => (d ? d.players : []).filter((p) => p.name.trim() !== "Team").map((p) => ({ name: p.name, href: href("player", slugify(p.team), p.id), team: TEAMS[p.team], note: `${p.pos || ""} ${p.team}`.trim() }))),
});

// The data on the server changes after every final, and an open page keeps what it loaded. So before each page this
// checks the stamp the update writes last (version.json), and starts over with fresh data when it has changed. Without it,
// a tab opened before an update would show the new score next to the old record.
let version = null;
async function fresh() {
  let v = null;
  try {
    const r = await fetch(`${BASE}data/version.json?t=${Date.now()}`, { cache: "no-store" });
    if (r.ok) v = (await r.json()).updated;
  } catch (e) { return false; }
  if (!v || v === version) return false;
  const old = version !== null;
  version = v;
  if (old) { for (const k of Object.keys(cache)) delete cache[k]; resetData(); resetModel(); }
  return old;
}

// A page's code loads the first time someone opens the page. The page as built asks for the first one's early (site.py),
// and shell.js loads the rest once that page is up.
const page = (file, view) => {
  const load = () => import(`./js/${file}.js`);
  return Object.assign(async (...args) => (await load())[view](...args), { load });
};

start({
  site: "hike2vec", round: false, themeKey: "hike2vec-theme", fresh,
  leagues: [["nfl", "NFL"], ["cfb", "College"]],
  more: [...(CFB ? [["prospects", "Prospects"], ["top25", "Top 25"]] : []), ["epa", "EPA per play"], ["record", "Track record"], ["styles", "Styles"], ["method", "Method"]],
  section: { team: "ratings", playoffs: "ratings", player: "players", game: "games" },
  beside: { team: "ratings", player: "players", game: "games" }, follows: { matchup: "games" },   // the lists that stay open on a computer with room for them (flank in shell.js)
  common: ["games", "players", "matchup", "playoffs", "epa", "record", "styles", "method"],   // both leagues have these
  outside: { "/": "home" },
  routes: {
    home: page("home", "viewHome"), games: page("games", "viewGames"), game: page("game", "viewGame"), matchup: page("matchup", "viewMatchup"),
    ratings: page("teams", "viewTeams"), team: page("team", "viewTeam"), playoffs: page("playoffs", "viewPlayoffs"), players: page("players", "viewPlayers"), player: page("player", "viewPlayer"),
    record: page("record", "viewRecord"), styles: page("styles", "viewStyles"), epa: page("epa", "viewEpa"), method: page("method", "viewMethod"),
    ...(CFB ? { prospects: page("prospects", "viewProspects") } : {}),
  },
  titles: { home: "Football Analytics", games: "Games", game: "Game", matchup: "Matchups", ratings: "Teams", team: "Team", playoffs: "Playoffs", players: "Players", player: "Player", prospects: "Prospects", record: "Track record", method: "Method", styles: "Styles", epa: "EPA per play" },
  links: [["Simulated bets", "https://hoop2vec.net/bets/"], ["GitHub", "https://github.com/mkearney/hike2vec"]],
  search,
}).then(() => loadModel().catch(() => {}));   // a tap on a game opens its matchup right away
setTimeout(sbTick, 1500);   // the dot on Games, while games are on
