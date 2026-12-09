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

export { app, cache, LEAGUE, CFB, LG, AVG, REG_WEEKS };
