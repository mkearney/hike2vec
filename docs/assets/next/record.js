// Track record: this site's side of recordpage.js.

import { TEAMS, get, teams } from "../js/data.js";
import * as page from "./recordpage.js";

const teamOf = (id, abbr) => Object.values(TEAMS).find((t) => (id ? String(t.id) === String(id) : t.abbr === abbr));

async function viewRecord(args, params) {
  const [games] = await Promise.all([get("games.json", true), teams()]), x = games && games.summary;
  return page.viewRecord({
    copy: "/data/track.json", start: "kickoff", hours: 48, us: ["#98481a", "#d07a3e"], teamOf,
    season: x && x.n ? { ...x, line: x.lines && x.lines.n ? { n: x.lines.n, ours: x.lines.model, line: x.lines.line } : null, ats: x.lines && x.lines.ats } : null,
  }, params);
}

export { viewRecord };
