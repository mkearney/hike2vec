// Method: which backtests this site shows (see methodpage.js).

import { fmt } from "../js/util.js";
import { CFB } from "../js/league.js";
import * as page from "./methodpage.js";

const show = (bt) => ({
  why: "Each season is predicted by models trained only on earlier ones, from what was known the week before. The closing line is here to compare with, and the models never see it.",
  tables: [["all", "All games"], ["playoffs", CFB ? "Bowl and playoff games" : "Playoff games", "There are few of these, so the differences are mostly noise."],
    ["lines", "Games with a closing line", "From 2014 on, each line is the median of the sportsbooks’ closing lines. Before that, it’s a consensus."]],
  bench: { line: "Closing line" }, apart: true,
  seasons: ["Log loss by season", bt && bt.by_season, ["elo", "points", "kalman", "linear", "net", "blend"], [["Net weight", (s) => fmt(s.w_net, 1), "The network’s share of the blend that season."]]],
});
const viewMethod = (_, params) => page.viewMethod(params, show);

export { viewMethod };
