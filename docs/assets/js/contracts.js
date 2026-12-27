// Contracts, on the Players table and a player's own page: money, and the deal rating (where the player's impact ranks at
// the position against where the pay does, in five steps from Overpaid to Bargain).

import { isNum } from "./util.js";

// millions -> "$53.0M", "$950K"
const money = (m) => (!isNum(m) ? "–" : m >= 1 ? `$${m.toFixed(1)}M` : `$${Math.round(m * 1000)}K`);
// score: contribution percentile minus pay percentile in the position group, -100 to +100. [lowest score, label, step]
const DEALS = [[40, "Bargain", "2"], [15, "Good deal", "1"], [-15, "Fair", "0"], [-40, "Bad deal", "m1"], [-101, "Overpaid", "m2"]];
const deal = (s) => DEALS.find(([lo]) => s >= lo);

export { money, deal };
