// Which league this page is for (body[data-league]), and the words and constants that change with it.

import { $ } from "./util.js";

const app = $("#app");
const cache = {};
const LEAGUE = document.body.dataset.league || "nfl";
const CFB = LEAGUE === "cfb";                       // Division I college football: FBS + FCS, CFP instead of NFL playoffs
const LG = CFB ? "College football" : "NFL";
const AVG = CFB ? "an average FBS team" : "an average NFL team";
const REG_WEEKS = CFB ? 16 : 18;
const TITLE = CFB ? "national title" : "Super Bowl";
// Every view has its own address under the league's folder: /nfl/ (ratings), /nfl/epa/, /nfl/team/chiefs/,
// /nfl/player/chiefs/3139477/. The Pages build writes a real page at each fixed one (hike2vec/site.py), and docs/404.html
// opens the app for the rest, so a refresh or a shared link lands on the same view.
const BASE = `/${LEAGUE}/`;
const href = (...parts) => {
  const p = parts.filter((x) => x !== null && x !== undefined && x !== "").join("/");
  return !p || p === "ratings" ? BASE : `${BASE}${p}/`;
};

export { app, cache, LEAGUE, CFB, LG, AVG, REG_WEEKS, BASE, href };
