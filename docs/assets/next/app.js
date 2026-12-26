// hike2vec's front end starts here: which pages there are, what the menus say, and what search looks through. One app
// serves both leagues (body[data-league]), and each league's data lives in docs/<league>/data. The frame and the router
// are in shell.js. Every file is a native ES module, with no build step.

import { ord, slugify } from "../js/util.js";
import { cache, CFB, BASE, href } from "../js/league.js";
import { get, teams, TEAMS, pollRank, resetData } from "../js/data.js";
import { sbTick } from "../js/scoreboard.js";
import { loadModel, resetModel } from "../js/model.js";
import { start } from "./shell.js";
import { viewHome } from "./home.js";
import { viewGames } from "./games.js";
import { viewGame } from "./game.js";
import { viewMatchup } from "./matchup.js";
import { viewTeams } from "./teams.js";
import { viewPlayoffs } from "./playoffs.js";
import { viewPlayers } from "./players.js";
import { viewProspects } from "./prospects.js";
import { viewRecord } from "./record.js";
import { viewMethod } from "./method.js";
import { viewStyles } from "./styles.js";
import { viewEpa } from "./epa.js";
import { viewTeam } from "./team.js";
import { viewPlayer } from "./player.js";

async function search() {
  const [, d] = await Promise.all([teams(), get("players.json", true)]);
  return {
    teams: Object.values(TEAMS).sort((a, b) => a.rank - b.rank).map((t) => ({ name: t.team, also: `${t.name} ${t.abbr}`, href: href("team", t.slug || slugify(t.team)), team: t, note: pollRank(t.team) ? `Ranked ${ord(pollRank(t.team))}` : ord(t.rank) })),
    players: (d ? d.players : []).filter((p) => p.name.trim() !== "Team").map((p) => ({ name: p.name, href: href("player", slugify(p.team), p.id), team: TEAMS[p.team], note: `${p.pos || ""} ${p.team}`.trim() })),
  };
}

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

const withTeams = (view) => async (...args) => { await teams(); return view(...args); };
start({
  site: "hike2vec", round: false, themeKey: "hike2vec-theme", fresh,
  leagues: [["nfl", "NFL"], ["cfb", "College"]],
  main: [["games", "Games"], ["ratings", "Teams"], ["players", "Players"], ["matchup", "Matchups"]],
  more: [...(CFB ? [["prospects", "Prospects"], ["top25", "Top 25"]] : []), ["epa", "EPA per play"], ["record", "Track record"], ["styles", "Styles"], ["method", "Method"]],
  section: { team: "ratings", playoffs: "ratings", player: "players", game: "games" },
  common: ["games", "players", "matchup", "playoffs", "epa", "record", "styles", "method"],   // both leagues have these
  outside: { "/": "home" },
  routes: { home: withTeams(viewHome), games: withTeams(viewGames), game: withTeams(viewGame), matchup: withTeams(viewMatchup), ratings: viewTeams, team: viewTeam, playoffs: viewPlayoffs, players: viewPlayers, player: viewPlayer, record: viewRecord, method: viewMethod, styles: viewStyles, epa: viewEpa, ...(CFB ? { prospects: viewProspects } : {}) },
  titles: { home: "Football ratings and forecasts", games: "Games", game: "Game", matchup: "Matchups", ratings: "Teams", team: "Team", playoffs: "Playoffs", players: "Players", player: "Player", prospects: "Prospects", record: "Track record", method: "Method", styles: "Styles", epa: "EPA per play" },
  links: [["Simulated bets", "https://hoop2vec.net/bets/"], ["GitHub", "https://github.com/mkearney/hike2vec"]],
  search,
}).then(() => loadModel().catch(() => {}));   // a tap on a game opens its matchup right away
setTimeout(sbTick, 1500);   // the dot on Games, while games are on
