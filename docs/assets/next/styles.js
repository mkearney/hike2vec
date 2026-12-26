// Styles: this site's side of stylespage.js.

import { CFB, href } from "../js/league.js";
import { teams, TEAMS, STYLE, style } from "../js/data.js";
import * as page from "./stylespage.js";
import { confList, inPick } from "./teams.js";
import { maybe } from "./shell.js";

const SIDES = [["offense", "Offense", "off", "oa"], ["defense", "Defense", "def", "da"]];
// a word or two for each end of a scale: the low one, then the high one
const ENDS = { "Passing command": ["Leans on the run", "Throws at will"], Tempo: ["Takes its time", "Hurries"], Vertical: ["Short throws", "Deep shots"],
  "Pass defense": ["Gets thrown on", "Shuts down the pass"], "Keeps it in front": ["Gives up big plays", "Nothing deep"], "Run wall": ["Gets run on", "Stops the run"],
  Efficiency: ["Stalls", "Moves the chains"], "Pass lean": ["Run-heavy", "Pass-heavy"], "Ground game": ["Can’t run", "Runs well"],
  Stinginess: ["Gives up drives", "Gets off the field"], "Run defense": ["Gets run on", "Stops the run"], Takeaways: ["Few takeaways", "Lots of takeaways"] };
const model = () => Object.fromEntries(SIDES.map(([side]) => {
  const { dims, archetypes } = STYLE.names[side], { features, loadings } = STYLE.loadings[side], labels = STYLE.labels[side];
  return [side, {
    scales: dims.map((d, i) => ({ name: d.name, low: (ENDS[d.name] || ["Low"])[0], high: (ENDS[d.name] || [0, "High"])[1], what: `High: ${d.hi}. Low: ${d.lo}.`, parts: features.map((f, j) => [labels[f] || f, loadings[i][j]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6) })),
    styles: archetypes.map((a) => ({ name: a.name, what: a.desc })),
  }];
}));

async function viewStyles(_, params) {
  await Promise.all([teams(), maybe("style.json").then(style)]);
  if (!STYLE) return { title: "Styles", html: () => `<h1 class="sr">Styles</h1><p class="none">The style models for this league haven’t run yet.</p>` };
  return page.viewStyles({
    sides: SIDES.map(([side, name]) => [side, name]), model: model(), current: STYLE.current, usual: CFB ? "top" : "",
    seasons: Object.keys(STYLE.seasons).map(Number).sort((a, b) => b - a).map((s) => [s, String(s)]),
    // there are no ranks for old seasons, so those start with today's best teams
    groups: (season) => [...(CFB ? [["top", season === STYLE.current ? "Top 25" : "Today’s top 25"]] : []), ...confList()],
    within: (t, group) => (group === "top" ? t.rank <= 25 : group === "all" || (!!t.t && inPick(t.t, group))),
    load: async (season) => STYLE.seasons[season].map((r) => {
      const t = TEAMS[r.team];   // a team that has since left has no page
      return { id: r.team, t, name: r.team, href: t ? href("team", t.slug) : "", rank: t ? t.rank : null, on: Object.fromEntries(SIDES.map(([side, , at, kind]) => [side, { at: r[at], style: r[kind] }])) };
    }),
    how: `<p>How a team plays, separate from how well. ${CFB
      ? "Each team-season gets seven or eight tendencies per side of the ball from the play-by-play, like how often it throws when it doesn’t have to, its pace, and its third- and fourth-down habits. Each is compared with all of Division I that season. College play-by-play doesn’t record shotgun, huddles, pass depth, or run direction."
      : "Each team-season gets a dozen tendencies per side of the ball from the play-by-play, like how often it throws when it doesn’t have to, how deep, how fast, and what it does on fourth down. Each is compared with the league that season."} A factor analysis of every team-season since 2009 boils those down to three scales per side. A clustering step (k-means) sorts teams into five styles.</p>
      <p>The weights below go from −1 to 1. The further one is from zero, the more that stat counts, and a minus means less of it.</p>`,
  }, params);
}

export { viewStyles };
