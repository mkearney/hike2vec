// Contracts on the Players table: money, and the deal rating (a player's impact rank against his pay rank at his
// position, as one of five steps from Overpaid to Bargain).

import { esc, isNum } from "./util.js";

// millions -> "$53.0M", "$950K"
const money = (m) => (!isNum(m) ? "–" : m >= 1 ? `$${m.toFixed(1)}M` : `$${Math.round(m * 1000)}K`);
// score: contribution percentile minus pay percentile in the position group, -100 to +100. [lowest score, label, step]
const DEALS = [[40, "Bargain", "2"], [15, "Good deal", "1"], [-15, "Fair", "0"], [-40, "Bad deal", "m1"], [-101, "Overpaid", "m2"]];
const deal = (s) => DEALS.find(([lo]) => s >= lo);
const DL = new Set(["DE", "DT", "NT", "DL", "EDGE"]), DB = new Set(["CB", "S", "SS", "FS", "DB", "SAF", "NB"]);
const grpName = (p) => ({ QB: "QBs", RB: "RBs", FB: "RBs", WR: "WRs", TE: "TEs" }[p.pos] || (DL.has(p.pos) ? "D-linemen" : DB.has(p.pos) ? "DBs" : "LBs"));
const ranks = (p) => `Paid #${p.pay_rk} of ${p.grp_n} ${grpName(p)} · plays #${p.imp_rk}`;
function dealCell(p) {
  if (!isNum(p.k_score)) return `<span class="faint">–</span>`;
  const [, label, step] = deal(p.k_score);
  return `<span class="deal d${step}" title="${esc(ranks(p))}">${label}</span>`;
}

export { money, deal, ranks, dealCell };
