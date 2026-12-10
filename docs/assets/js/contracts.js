// Contracts on the Players table: money, and the surplus cell (a bar from a center line, right when a player's play is
// worth more than his pay, left when less).

import { isNum, clamp } from "./util.js";

// millions -> "$53.0M", "$950K"
const money = (m) => (!isNum(m) ? "–" : Math.abs(m) >= 1 ? `$${Math.abs(m).toFixed(1)}M` : `$${Math.round(Math.abs(m) * 1000)}K`);
const signedMoney = (m) => (!isNum(m) ? "–" : `${m > 0.05 ? "+" : m < -0.05 ? "−" : ""}${money(m)}`);
// the bar's full length: the 95th percentile of |surplus| among the rows shown, so one outlier doesn't flatten the rest
function surplusScale(rows) {
  const a = rows.map((r) => Math.abs(r.surplus)).filter(isNum).sort((x, y) => x - y);
  return a.length ? Math.max(a[Math.floor(0.95 * (a.length - 1))], 1) : 1;
}
function surplusCell(v, scale) {
  if (!isNum(v)) return `<span class="faint">–</span>`;
  const w = clamp(Math.abs(v) / scale, 0, 1) * 50;
  return `<span class="surplus ${v >= 0 ? "pos" : "neg"}"><span class="sbar"><i style="${v >= 0 ? "left" : "right"}:50%;width:${w.toFixed(1)}%"></i></span><span class="num">${signedMoney(v)}</span></span>`;
}

export { money, signedMoney, surplusScale, surplusCell };
