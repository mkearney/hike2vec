// Games: the week-by-week board of forecasts and results.

import { $, $$, esc, isNum, fmt, sgn, pct, ord, slugify, art, inTZ, dateFmt, timeFmt, dayKey,
  boardDay, onLeave } from "./util.js";
import { app, CFB } from "./league.js";
import { logo, tcPair } from "./colors.js";
import { seg, onSeg } from "./controls.js";
import { get, wxText, wxNotable, TEAMS, RATINGS, cfpOn, pollRank, liveOK, teamLink, LAB_ICON,
  labHref, confSelect, inConf } from "./data.js";
import { qName, FOOTBALL } from "./game.js";
import { SB, boardWP, sbTick } from "./scoreboard.js";

// ================================================================ GAMES
// the Games page's filters. College keeps its level or conference and the ranked switch between visits.
const GKEY = "hike2vec-games-cfb";
const GF = { conf: CFB ? "FBS" : "", ranked: CFB, wk: "", rwk: "", q: "" };
if (CFB) try { const v = JSON.parse(localStorage.getItem(GKEY) || "{}"); if (typeof v.conf === "string") GF.conf = v.conf; if (typeof v.ranked === "boolean") GF.ranked = v.ranked; } catch (e) { /* storage blocked */ }
const saveGF = () => { try { localStorage.setItem(GKEY, JSON.stringify({ conf: GF.conf, ranked: GF.ranked })); } catch (e) { /* ignore */ } };
async function viewGames(_, params) {
  const d0 = await get("games.json");
  const s = d0.summary || {};
  // college: the committee's top 25 once it's out, the AP poll before that. One source at a time, so a team the AP
  // ranks but the committee doesn't never shows up with a number.
  const cfpNow = CFB && cfpOn();
  const poll = pollRank;
  const pollName = cfpNow ? "CFP ranking" : "AP poll";
  const nRanked = (g) => (poll(g.home) ? 1 : 0) + (poll(g.away) ? 1 : 0);
  // college: show the games of one level or conference (either team in it), or only games with a ranked team. A team
  // search looks past both, at every week.
  const keep = (g) => !CFB || ((!GF.conf || inConf(TEAMS[g.home] || {}, GF.conf) || inConf(TEAMS[g.away] || {}, GF.conf)) && (!GF.ranked || nRanked(g) > 0));
  const tname = (t) => (TEAMS[t] ? TEAMS[t].name : t).toLowerCase();
  const hit = (g, q) => tname(g.home).includes(q) || tname(g.away).includes(q) || g.home.toLowerCase().includes(q) || g.away.toLowerCase().includes(q);
  // finals from today stay on the board (with the score) until the day rolls over; they also go to the results list
  const today = boardDay();
  const finals = d0.results.filter((g) => !isNaN(new Date(g.date)) && dayKey(new Date(g.date)) === today).map((g) => ({ ...g, final: true }));
  const done = new Set(finals.map((g) => g.id));
  const board = [...finals, ...d0.upcoming.filter((g) => !done.has(g.id))].sort((a, b) => String(a.date).localeCompare(String(b.date)));
  const liveCard = (g, b) => {
    const w = boardWP(b, g);
    const tr = (side, name) => {
      const t = b[side], o = b[side === "home" ? "away" : "home"], poss = b.sit && b.sit.poss === t.id;
      const p = isNum(w) ? (side === "home" ? w : 1 - w) : null;
      const rk = poll(name);
      return `<div class="g-team${t.score > o.score ? " fav" : ""}">${logo(TEAMS[name])}<a href="#/team/${slugify(name)}">${rk ? `<span class="g-rk" title="${pollName}">${rk}</span>` : ""}${esc(TEAMS[name] ? TEAMS[name].name : name)}${poss ? `<span class="sr"> has the ball</span>${FOOTBALL}` : ""}</a><span class="small faint">${isNum(p) ? `${pct(p)} to win` : ""}</span><b>${t.score}</b></div>`;
    };
    const clk = /HALFTIME/.test(b.name || "") ? "Halftime" : /END_PERIOD/.test(b.name || "") ? `End of ${b.q >= 5 ? "OT" : ord(b.q)}` : `${b.q >= 5 ? qName(b.q) : ord(b.q)} ${b.disp || ""}`;
    const sit = b.sit && b.sit.dd && b.sit.spot && !/HALFTIME|END_PERIOD/.test(b.name || "") ? `${b.sit.dd} at ${b.sit.spot}` : "";
    const pw = isNum(w) ? w : g.p_home;
    return `<div class="game live" data-gid="${esc(g.id)}"><div class="g-meta"><span class="small faint ellip">${g.note ? `${esc(g.note.replace(/ Presented by.*| presented by.*/, ""))} · ` : ""}${dateFmt(g.date)}</span><span class="live-pill"><i></i>${esc(clk)}</span></div>
        ${tr("away", g.away)}${tr("home", g.home)}
        <div class="prob${isNum(w) ? "" : " stale"}" data-tc="${esc(tcPair(TEAMS[g.away], TEAMS[g.home], g.neutral ? "" : "2"))}"><i style="width:${(1 - pw) * 100}%"></i><i style="width:${pw * 100}%"></i></div>
        <div class="g-foot"><span class="small muted ellip${b.sit && b.sit.red ? " red" : ""}">${esc(sit || "Win probability after every play")}</span><a class="small lab-a stretch" href="#/game/${esc(g.id)}">Follow live →</a></div></div>`;
  };
  const gameCard = (g0) => {
    const b = liveOK(g0) && SB.map.get(String(g0.id));
    if (b && b.state === "in") return liveCard(g0, b);
    const g = b && b.state === "post" && !g0.final ? { ...g0, final: true, home_pts: b.home.score, away_pts: b.away.score } : g0;
    const fav = g.p_home >= 0.5 ? g.home : g.away;
    const fin = !!g.final, won = fin ? (g.home_pts > g.away_pts ? g.home : g.away_pts > g.home_pts ? g.away : null) : null;
    const tr = (t, p, pts, qb, qp, alt, seed) => {
      const cls = fin ? (won === t ? "won" : won ? "lost" : "") : (t === fav ? "fav" : "");
      const rk = poll(t);
      const odds = !fin && isNum(qp) ? ` <span title="The call hangs on a Questionable listing. ${esc(alt || "The next quarterback")} otherwise.">· ${pct(qp)} to start</span>` : "";
      const rest = !fin && isNum(seed) ? ` <span title="Locked into the ${ord(seed)} seed, so it may rest starters. The forecast takes ${Math.abs(d0.rest_shift || 7)} points off its margin.">· seed locked</span>` : "";
      return `<div class="g-team ${cls}">${logo(TEAMS[t])}<a href="#/team/${slugify(t)}">${rk ? `<span class="g-rk" title="${pollName}">${rk}</span>` : ""}${esc(TEAMS[t] ? TEAMS[t].name : t)}</a><span class="small faint">${won === t ? `<span class="win-check" title="Winner">✓</span> ` : ""}${esc(qb || "")}${odds}${rest}</span><b>${isNum(pts) ? pts : pct(p)}</b></div>`;
    };
    const line = isNum(g.line) ? `<span class="pill" title="Closing line">line ${g.line === 0 ? "PK" : (g.line < 0 ? `${esc(g.home)} ` : `${esc(g.away)} `) + "−" + Math.abs(g.line)}</span>` : "";
    const pw = won === g.home ? g.p_home : 1 - g.p_home, hit = won && pw > 0.5;
    const foot = fin
      ? `<span class="small muted">Pre-game: ${esc(fav)} ${pct(Math.max(g.p_home, 1 - g.p_home))} · ${won ? `<span class="${hit ? "pos" : "neg"}">${hit ? "✓ called it" : "✗ missed"}</span>` : "tie"}</span>`
      : `<span class="small muted">Model: ${esc(fav)} ${sgn(Math.abs(g.margin))} · ${Math.round(g.pts_away)}–${Math.round(g.pts_home)}</span>`;
    const pw2 = CFB && TEAMS[g.away] && TEAMS[g.home] ? ` · <span class="faint nowrap" title="Power rank among ${RATINGS.teams.length} Division I teams">Power #${TEAMS[g.away].rank} v #${TEAMS[g.home].rank}</span>` : "";
    const big = nRanked(g) === 2;
    return `<div class="game${fin ? " final" : ""}${big ? " featured" : ""}" data-gid="${esc(g.id)}"><div class="g-meta"><span class="small faint ellip" title="${esc(g.note || "")}">${g.note ? `${esc(g.note.replace(/ Presented by.*| presented by.*/, ""))} · ` : ""}${dateFmt(g.date)} · <span class="g-time">${timeFmt(g.date)}</span>${g.neutral ? ` · ${esc(g.city || "neutral")}` : ""}${!fin && wxNotable(g.wx) ? ` · <span title="Forecast at kickoff">${esc(wxText(g.wx))}</span>` : ""}</span>${fin ? `<span class="pill final-pill">Final${g.ot ? "/OT" : ""}</span>` : line}</div>
        ${tr(g.away, 1 - g.p_home, g.away_pts, g.qb_away, g.qb_away_p, g.qb_away_alt, g.settled_away)}${tr(g.home, g.p_home, g.home_pts, g.qb_home, g.qb_home_p, g.qb_home_alt, g.settled_home)}
        <div class="prob" data-tc="${esc(tcPair(TEAMS[g.away], TEAMS[g.home], g.neutral ? "" : "2"))}"><i style="width:${(1 - g.p_home) * 100}%"></i><i style="width:${g.p_home * 100}%"></i></div>
        <div class="g-foot">${foot.replace(/<\/span>$/, `${pw2}</span>`)}${fin && liveOK(g) ? `<a class="small lab-a stretch" href="#/game/${esc(g.id)}">Recap →</a>` : `<a class="small lab-a" href="${labHref(g.home, g.away, g.neutral ? "n" : "a", g.stype === 3)}">${LAB_ICON}Lab →</a>`}</div></div>`;
  };
  const byWk = (list) => { const m = new Map(); list.forEach((g) => { if (!m.has(g.label)) m.set(g.label, []); m.get(g.label).push(g); }); return [...m.entries()]; };
  // finished games go to the bottom of the week, in kickoff order like the rest
  const over = (g) => { if (g.final) return 1; const b = liveOK(g) && SB.map.get(String(g.id)); return b && b.state === "post" ? 1 : 0; };
  const wkBlock = ([l, gs]) => { const nd = gs.filter((g) => g.final).length; return `<div class="wk-head"><h2>${esc(l)}</h2><span class="small faint">${gs.length} games${nd ? ` · ${nd} final` : ""}</span></div><div class="games">${gs.slice().sort((a, b) => over(a) - over(b)).map(gameCard).join("")}</div>`; };
  // one week at a time, picked from a strip
  const upWks = byWk(board);
  // start on the first week with a game still to play
  if (!upWks.some(([l]) => l === GF.wk)) GF.wk = (upWks.find(([, gs]) => gs.some((g) => !g.final)) || upWks[0] || [""])[0];
  const resRow = (g) => {
    const won = g.home_pts > g.away_pts ? g.home : g.away_pts > g.home_pts ? g.away : null;
    const pw = won === g.home ? g.p_home : 1 - g.p_home, hit = won && pw > 0.5;
    return `<div class="res-row"><span class="faint small">${dateFmt(g.date).split(",")[0]}</span><span class="ellip">${teamLink(g.away)}</span>${!liveOK(g) ? `<span class="sc">${g.away_pts}–${g.home_pts}</span>` : `<a class="sc" href="#/game/${esc(g.id)}" title="Open the game: win probability and every play">${g.away_pts}–${g.home_pts}</a>`}<span class="ellip">${teamLink(g.home)}</span>
        <span class="r small pre ${hit ? "pos" : won ? "neg" : ""}" title="Forecast before kickoff (${esc(g.src)})">${won ? `${hit ? "✓" : "✗"} ${pct(pw)}` : "tie"}</span></div>`;
  };
  const resWks = byWk(d0.results.slice().reverse());
  if (!resWks.some(([l]) => l === GF.rwk)) GF.rwk = resWks.length ? resWks[0][0] : "";
  const resBlock = ([l, gs]) => `<div class="wk-head"><h2>${esc(l)}</h2></div><div class="card flush">${gs.map(resRow).join("")}</div>`;
  const tzName = (inTZ(new Date(), { timeZoneName: "short" }).split(" ").pop() || "").replace(/[^A-Za-z0-9+\-:]/g, "");
  const ln = s.lines;
  app.innerHTML = `
      <div class="page-head"><div><h1>Games</h1><p class="sub">Win probabilities and predicted scores for the coming week, with the expected starting quarterbacks. This season's results sit next to the forecast made before kickoff.</p></div>${art("arc")}</div>
      ${s.n ? `<div class="tiles"><div class="tile"><span class="k">Games graded</span><span class="v num">${s.n}</span><span class="r">${d0.season} season</span></div>
        <div class="tile"><span class="k">Picked the winner</span><span class="v num">${pct(s.accuracy)}</span><span class="r">ties excluded</span></div>
        <div class="tile"><span class="k">Log loss</span><span class="v num">${fmt(s.log_loss, 3)}</span><span class="r">lower is better; coin flip 0.693</span></div>
        <div class="tile"><span class="k">Avg. miss</span><span class="v num">${fmt(s.mae)}</span><span class="r">points on the margin</span></div>
        ${ln ? `<div class="tile"><span class="k">vs closing line</span><span class="v num">${fmt(ln.model, 3)} / ${fmt(ln.line, 3)}</span><span class="r">model / line log loss, ${ln.n} games · ATS ${pct(ln.ats)}</span></div>` : ""}</div>` : ""}
      ${CFB ? `<div class="controls">${confSelect("gconf", GF.conf, RATINGS.teams)}${seg("granked", [["1", "Ranked teams"], ["0", "All games"]], GF.ranked ? "1" : "0")}<input type="search" id="gq" placeholder="Find a team…" aria-label="Find a team" value="${esc(GF.q)}"></div>
` : ""}
      <div id="gwks" class="days" role="group" aria-label="Week"${CFB ? "" : ` style="margin-top:20px"`}></div>
      <p class="note">Kickoff times are in your time zone${tzName ? ` (${esc(tzName)})` : ""}. Today's finals stay on the schedule until the day is over.${CFB ? " Games with a ranked team, conference title games, bowls, and playoff games update on their own while they're on, with live scores and win probability. Open one to follow every play." : " Games in progress update on their own, with live scores and win probability. Open one to follow every play."}${CFB ? ` Numbers before team names are the ${cfpNow ? "College Football Playoff committee's latest top 25" : "latest AP top 25"}. Ranked teams shows games with at least one of them, and games between two are highlighted. Power # is the model's own rank. The tiles above grade every Division I game.` : ""}</p>
      <div id="up"></div>
      <div class="section"><div class="section-head"><h2 style="margin:0">Results</h2>${CFB ? `<select id="rwk" aria-label="Week">${resWks.map(([l]) => `<option ${l === GF.rwk ? "selected" : ""}>${esc(l)}</option>`).join("")}</select>` : ""}</div>
        <p class="note" style="margin-top:-4px">✓/✗ = the model's pick before kickoff, with its probability for the winner. Games the site forecast live show that forecast. Earlier games use the season-ahead model, trained only on past seasons.</p><div id="res"></div></div>`;
  const draw = () => {
    const q = (GF.q || "").trim().toLowerCase();
    const f = (gs) => gs.filter((g) => (q ? hit(g, q) : keep(g)));
    $("#gwks").innerHTML = q || upWks.length < 2 ? "" : upWks.map(([l, gs]) => `<button data-v="${esc(l)}" class="${l === GF.wk ? "on" : ""}${f(gs).length ? "" : " none"}" aria-pressed="${l === GF.wk}">${esc(l)}<span class="n num">${f(gs).length}</span></button>`).join("");
    if (CFB) $("#rwk").disabled = !!q;
    const shown = (!q ? upWks.filter(([l]) => l === GF.wk) : upWks).map(([l, gs]) => [l, f(gs)]).filter(([, gs]) => gs.length);
    const hidden = CFB && !q && !shown.length && upWks.some(([l]) => l === GF.wk);
    $("#up").innerHTML = shown.map(wkBlock).join("") || `<div class="section card">${q ? "No games coming up for that team." : hidden ? "No games for these filters this week." : "No games scheduled."}</div>`;
    const rs = (CFB && !q ? resWks.filter(([l]) => l === GF.rwk) : resWks).map(([l, gs]) => [l, f(gs)]).filter(([, gs]) => gs.length);
    $("#res").innerHTML = rs.map(resBlock).join("") || `<p class="faint">${q ? "No results for that team." : "No results for these filters."}</p>`;
  };
  draw();
  if (CFB) {
    $("#gconf").addEventListener("change", (e) => {
      GF.conf = e.target.value;
      // a conference means all its games; a whole level (FBS, FCS) keeps the ranked switch
      if (GF.conf.includes(":") && GF.ranked) { GF.ranked = false; $$("#granked button").forEach((x) => x.classList.toggle("on", x.dataset.v === "0")); }
      saveGF(); draw();
    });
    onSeg("granked", (v) => { GF.ranked = v === "1"; saveGF(); draw(); });
    $("#gq").addEventListener("input", (e) => { GF.q = e.target.value; draw(); });
    $("#rwk").addEventListener("change", (e) => { GF.rwk = e.target.value; draw(); });
  }
  $("#gwks").addEventListener("click", (e) => { const x = e.target.closest("button[data-v]"); if (x) { GF.wk = x.dataset.v; draw(); } });
  // live scores: redraw a card when the scoreboard has news for it
  const byId = new Map(board.map((g) => [String(g.id), g]));
  const upd = () => $$("#up .game[data-gid]").forEach((el) => { const g = byId.get(el.dataset.gid); if (g && liveOK(g) && SB.map.has(el.dataset.gid)) el.outerHTML = gameCard(g); });
  SB.subs.add(upd);
  onLeave(() => SB.subs.delete(upd));
  if (Date.now() - SB.at > 25000) sbTick(); else upd();
}

export { viewGames };
