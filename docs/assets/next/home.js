// Home: football's games and records for the page both sites share (homepage.js).

import { get } from "../js/data.js";
import { liveModel } from "../js/live.js";
import { homePage } from "./homepage.js";
import { toGame, COLUMNS, line } from "./games.js";

async function viewHome() {
  const [d] = await Promise.all([get("games.json"), liveModel()]), done = new Set(d.results.map((x) => String(x.id)));
  return homePage({ title: "Football ratings and forecasts", columns: COLUMNS, line, games: () => d.upcoming.filter((x) => !done.has(String(x.id))).map(toGame),
    record: (t) => [t.w, t.l, ...(t.t ? [t.t] : [])].join("–"), tip: "How many points this team would beat an average team in its league by, on a neutral field." });
}

export { viewHome };
