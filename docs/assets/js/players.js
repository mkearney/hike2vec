// Players: everyone who plays, with a tab for each position. The menus under the tabs pick the numbers and narrow the list,
// and the address remembers them all.

import { $, esc, isNum } from "./util.js";
import { CFB } from "./league.js";
import { get, teams, TEAMS, RATINGS, inConf, playerHref } from "./data.js";
import { tabs, pick } from "./parts.js";
import { keep, isHere } from "./shell.js";
import { confList, confAsked, inPick, forAddress, USUAL } from "./teams.js";
import { table, settle, sortBy, opened } from "./table.js";
import { TABS, contract, enough, rates, inPost } from "./stats.js";

// ---------------------------------------------------------------- the page
const kindOf = (p) => ({ OT: "T", T: "T", G: "G", OG: "G", C: "C" }[p.pos] || "");
const WHO = ["id", "name", "team", "pos"];
// aside: the list that stays open beside a player (shell.js). It leaves the address alone.
async function viewPlayers(args, params, aside = false) {
  const [d] = await Promise.all([get("players.json"), teams()]), P = rates(d.players.filter((p) => p.name.trim() !== "Team"));
  // the regular season, or the playoffs once anyone has been in them, with the same numbers
  const parts = { "": P.filter((p) => p.g > 0 || !p.post), post: P.filter((p) => p.post).map((p) => ({ ...Object.fromEntries(WHO.map((k) => [k, p[k]])), ...p.post })) };
  // The list starts with players who have enough plays for a steady number. A team's list is its whole roster.
  const usual = () => ({ min: S.team ? "0" : "1", games: "0" }), read = (k, ok) => { const v = params.get(k) || ""; return ok(v) ? v : ""; };
  const S = { pos: read("pos", (v) => TABS[v]) || "QB", view: read("view", (v) => v === "contracts" && !CFB), conf: confAsked(params), team: read("team", (v) => TEAMS[v]), kind: read("kind", (v) => /^[TGC]$/.test(v)), phase: read("phase", (v) => parts[v] && parts[v].length), ...opened(params) };
  if (S.team && !params.has("conf")) S.conf = CFB ? TEAMS[S.team].conf : "";
  Object.assign(S, usual(), Object.fromEntries(["min", "games"].filter((k) => /^\d+$/.test(params.get(k) || "")).map((k) => [k, params.get(k)])));
  const here = aside && P.find((p) => isHere(playerHref(p))), tab = here && Object.keys(TABS).find((k) => TABS[k].pos.includes(here.pos));
  if (tab && !TABS[S.pos].pos.includes(here.pos)) S.pos = tab;   // the list has to have the player it's beside
  const own = () => { const u = usual(); return { pos: S.pos === "QB" ? "" : S.pos, view: S.view, conf: S.team ? "" : forAddress(S.conf), team: S.team, kind: S.kind, min: S.min === u.min ? "" : S.min, games: S.games === u.games ? "" : S.games, phase: S.phase }; };

  const now = () => { const T = TABS[S.pos]; return S.view ? contract(T) : T; };
  const html = () => {
    const T = TABS[S.pos], V = now(), post = S.phase && !S.view, pool = parts[post ? "post" : ""], most = Math.max(0, ...pool.map((p) => p.g || 0)), least = T.cut ? T.cut[post ? 2 : 1] : 0;
    const all = pool.filter((p) => T.pos.includes(p.pos) && (S.min === "0" ? !T.some || T.some(p) : enough(T, p, post)) && (p.g || 0) >= S.games && (!T.kinds || !S.kind || kindOf(p) === S.kind)
      && (!S.view || isNum(p.apy)) && (!CFB || S.conf === "all" || (TEAMS[p.team] || {}).conf === S.conf.slice(0, 3)));
    const rows = all.filter((p) => (S.team ? p.team === S.team : inPick(TEAMS[p.team] || {}, S.conf)));
    const cols = post ? V.cols.map((c) => ({ ...c, tip: inPost(c.tip) })) : V.cols;
    const names = RATINGS.teams.filter((t) => (S.conf === "all" ? true : S.team && !CFB ? true : inConf(t, S.team ? S.conf.slice(0, 3) : S.conf))).map((t) => t.team).sort();
    const who = [...confList().map((o) => (Array.isArray(o) ? [`c:${o[0]}`, o[1]] : { label: o.label, opts: o.opts.map(([v, l]) => [`c:${v}`, l]) })), { label: "Teams", opts: names.map((x) => [`t:${x}`, x]) }];
    const count = [0, 2, 4, 6, 8, 10, 12, 14, 16].filter((g) => g <= Math.max(most, S.games)).map((g) => [String(g), g ? `${g}+ games` : "Any games"]);
    const u = usual(), off = S.team || S.conf !== USUAL || S.kind || S.min !== u.min || S.games !== u.games;
    return `${aside ? "" : `<h1 class="sr">${esc(S.team)} Players</h1>`}${tabs("pos", Object.keys(TABS).map((k) => [k, k]), S.pos)}
      <div class="filters" data-keep="filters">${pick("who", who, S.team ? `t:${S.team}` : `c:${S.conf}`, "Team, conference, or division")}${CFB ? "" : pick("view", [["", "Stats"], ["contracts", "Contracts"]], S.view, "Numbers to show")}${T.kinds ? pick("kind", T.kinds, S.kind, "Position") : ""}${
        least > 1 ? pick("min", [["1", `${least}+ ${T.cut[3]}`], ["0", `Any ${T.cut[3]}`]], S.min, "Least plays") : ""}${pick("games", count, S.games, "Games played")}${parts.post.length && !S.view ? pick("phase", [["", "Regular season"], ["post", "Playoffs"]], S.phase, "Part of the season") : ""}${off ? `<button class="link" data-set="reset" data-v="">Reset</button>` : ""}</div>
      ${table({ id: `${S.pos}${S.view}`, aside: aside && $("#side"), all, rows, cols, main: V.main, state: S, least: 136, first: `<b>${rows.length.toLocaleString()} ${rows.length === 1 ? "player" : "players"}</b>`,
        who: (p) => ({ id: p.id, href: playerHref(p), team: TEAMS[p.team], name: p.name }), empty: `<p class="none">No players match.</p>` })}`;
  };
  // every choice goes in the address, and all but the sort start the list over
  const set = (f, how = "glide") => (v) => { f(v); S.drawn = 0; if (!aside) keep({ ...own(), sort: S.sort, flip: S.flip }); return how; };
  const unsort = () => { S.sort = ""; S.flip = false; };
  return {
    title: S.team ? `${S.team} players` : "Players", html, after: () => settle(aside ? $("#side") : undefined),
    set: {
      pos: set((v) => { S.pos = v; S.kind = ""; unsort(); }, "fade"), view: set((v) => { S.view = v; unsort(); }, "fade"), kind: set((v) => { S.kind = v; }), min: set((v) => { S.min = v; }), games: set((v) => { S.games = v; }),
      phase: set((v) => { S.phase = v; S.games = "0"; }, "fade"), sort: set((k) => sortBy(S, k, now().main)),
      who: set((v) => { if (v.startsWith("t:")) { S.team = v.slice(2); if (CFB) S.conf = TEAMS[S.team].conf; else S.conf = ""; } else { S.team = ""; S.conf = v.slice(2); } Object.assign(S, usual()); }),
      reset: set(() => { Object.assign(S, { conf: USUAL, team: "", kind: "" }); Object.assign(S, usual()); }),
    },
  };
}

export { viewPlayers };
