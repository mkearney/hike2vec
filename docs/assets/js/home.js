// Home: football's games and records for the page both sites share (homepage.js).

import { get, teams } from "./data.js";
import { homePage } from "./homepage.js";
import { toGame, SPREADS } from "./games.js";

async function viewHome() {
  const [d] = await Promise.all([get("games.json"), teams()]), done = new Set(d.results.map((x) => String(x.id)));
  return homePage({ title: "Football ratings and forecasts", spreads: SPREADS, games: () => d.upcoming.filter((x) => !done.has(String(x.id))).map(toGame),
    record: (t) => [t.w, t.l, ...(t.t ? [t.t] : [])].join("–"), tip: "How many points this team would beat an average team in its league by, on a neutral field." });
}

export { viewHome };
