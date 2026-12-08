/* hike2vec front end: one static SPA for ratings, players, playoffs, the matchup lab, games, styles and method.
   Each league's data lives in docs/<league>/data (body[data-league]): meta, ratings, teams/<slug>, players, players/<slug>,
   games, playoffs, power_history, style, model + vectors (in-browser game model), live_model (in-game win probability
   and expected points, one per league), backtest. Design shared with hoop2vec. */
(() => {
  "use strict";
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => [...el.querySelectorAll(s)];
  const app = $("#app");
  const tip = $("#tooltip");
  const cache = {};
  const LEAGUE = document.body.dataset.league || "nfl";
  const CFB = LEAGUE === "cfb";                       // Division I college football: FBS + FCS, CFP instead of NFL playoffs
  const LG = CFB ? "College football" : "NFL";
  const AVG = CFB ? "an average FBS team" : "an average NFL team";
  const REG_WEEKS = CFB ? 16 : 18;
  const TITLE = CFB ? "national title" : "Super Bowl";

  // ---------------------------------------------------------------- utils
  async function get(name, optional = false) {
    if (name in cache) return cache[name];
    try {
      const r = await fetch(`data/${name}`, { cache: "no-cache" });
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return (cache[name] = await r.json());
    } catch (e) {
      if (optional) return (cache[name] = null);
      throw e;
    }
  }
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const isNum = (v) => v !== null && v !== undefined && !Number.isNaN(v);
  const fmt = (v, d = 1) => (isNum(v) ? Number(v).toFixed(d) : "–");
  // update times are stored in UTC ("2026-12-02 01:10 UTC"); readers see Eastern time (Detroit): "Dec 1, 8:10 PM ET"
  const etTime = (s) => {
    const m = /^(\d{4})-(\d{2})-(\d{2}) (\d{2}):(\d{2})/.exec(s || "");
    if (!m) return s || "";
    const t = new Date(Date.UTC(+m[1], m[2] - 1, +m[3], +m[4], +m[5]));
    return t.toLocaleString("en-US", { timeZone: "America/Detroit", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) + " ET";
  };
  const sgn = (v, d = 1) => (isNum(v) ? (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(d) : "–");
  const pct = (p, d = 0) => {
    if (!isNum(p)) return "–";
    const lim = d === 0 ? 0.99 : 0.999;
    if (p > lim) return ">" + (100 * lim).toFixed(d) + "%";
    if (p < 1 - lim && p > 0) return "<" + (100 * (1 - lim)).toFixed(d) + "%";
    return (100 * p).toFixed(d) + "%";
  };
  // kickoff weather from games.json ("wx"): indoors, or temperature, wind, and the chances of rain and snow
  const wxText = (x) => {
    if (!x) return "";
    if (x.in) return "Indoors";
    const parts = [`${x.t}°F`];
    if (isNum(x.w)) parts.push(`wind ${x.w} mph`);
    if (x.src === "o") { if (x.s) parts.push("snow"); else if (x.r) parts.push("rain"); }
    else { const pr = Math.max(x.r || 0, x.s || 0); if (pr >= 0.2) parts.push(`${pct(pr)} chance of ${x.s >= x.r ? "snow" : "rain"}`); }
    return parts.join(", ");
  };
  // weather worth a mention on a game card: strong wind, a likely rain or snow, freezing or very hot
  const wxNotable = (x) => !!x && !x.in && ((x.w || 0) >= 15 || x.t <= 32 || x.t >= 90 || Math.max(x.r || 0, x.s || 0) >= 0.5);
  const ord = (n) => { n = Math.round(n); const s = ["th", "st", "nd", "rd"], v = n % 100; return n + (s[(v - 20) % 10] || s[v] || s[0]); };
  const slugify = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  // team logos: ESPN's dark-background version when the page is dark (navy and black logos vanish otherwise), and the
  // usual one if a dark version won't load. relogo() swaps every logo on the page when the theme changes, and redoes
  // the team colors (below).
  const isDark = () => { const t = document.documentElement.dataset.theme; return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; };
  const logoSrc = (u) => (isDark() ? u.replace(/(espncdn\.com\/i\/teamlogos\/[a-z]+)\/500\//, "$1/500-dark/") : u);
  const LOGO_ERR = `onerror="if(this.src!==this.dataset.logo){this.src=this.dataset.logo}else{this.style.visibility='hidden'}"`;
  const logo = (t, cls = "") => (t && t.logo ? `<img class="logo ${cls}" src="${esc(logoSrc(t.logo))}" data-logo="${esc(t.logo)}" alt="" loading="lazy" ${LOGO_ERR}>` : `<span class="logo ${cls}"></span>`);
  const relogo = () => { document.querySelectorAll("img[data-logo]").forEach((i) => { i.style.visibility = ""; i.src = logoSrc(i.dataset.logo); }); tintAll(); };
  // ---------------------------------------------------------------- team colors
  // Each team has a main color and an alternate. Pages draw with versions of them that read on the current background:
  // the hue stays, and the lightness moves until the color stands out from the page (2.4:1 contrast for bars and
  // lines, 4.5:1 for text). In a game, the two teams also need colors that look different. When their main colors
  // clash, one team switches to its alternate, the visitor first. If no pair works, a team gets a lighter or darker
  // shade of its color, or gray. The light theme decides who switches, and the dark theme keeps that when it can.
  // Markup carries the colors in data-tc: "main alt" for one team, "main alt|main alt|home" for two (home: 1, 2 or
  // empty). A watcher sets the CSS variables when the markup lands, and again when the theme changes: --tc, --tc-ink
  // and --tc-on for one team; --ta, --ta-ink, --ta-on and --tb, --tb-ink, --tb-on for two. -ink is for text on the
  // page, -on for text on a fill of that color.
  const TC = (() => {
    const lin = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
    const gam = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
    const ok = (h) => (h && /^#?[0-9a-f]{6}$/i.test(h) ? h.replace("#", "").toLowerCase() : null);
    const rgbOf = (h) => [0, 2, 4].map((i) => lin(parseInt(h.slice(i, i + 2), 16) / 255));
    const toLab = ([r, g, b]) => {   // linear sRGB -> OKLab
      const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
      const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
      const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
      return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
    };
    const toRgb = ([L, a, b]) => {   // OKLab -> linear sRGB
      const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3, m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3, s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
      return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
    };
    const Y = ([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
    const ratio = (y1, y2) => (Math.max(y1, y2) + 0.05) / (Math.min(y1, y2) + 0.05);
    const hex = (rgb) => "#" + rgb.map((v) => Math.round(gam(Math.min(1, Math.max(0, v))) * 255).toString(16).padStart(2, "0")).join("");
    // the color at lightness L with lab's hue, its chroma cut until it fits in sRGB
    const at = (lab, L) => {
      for (let k = 1; ; k *= 0.92) {
        const rgb = toRgb([L, lab[1] * k, lab[2] * k]);
        if (k < 0.01 || rgb.every((v) => v > -1e-4 && v < 1.0001)) return rgb;
      }
    };
    const dist = (x, y) => Math.hypot(x[0] - y[0], x[1] - y[1], x[2] - y[2]);
    const FILL = 2.4;   // contrast a bar or line needs against the page (text gets 4.5)
    const BG = { light: rgbOf("fcfcfb"), dark: rgbOf("1a1a19") };
    // the closest color to rgb (same hue) with at least min contrast against the page: darker on a light page, lighter
    // on a dark one. dL: how far the lightness had to move.
    const fit = (rgb, dark, min) => {
      const bg = Y(dark ? BG.dark : BG.light), lab = toLab(rgb);
      if (ratio(Y(rgb), bg) >= min) return { rgb, lab, dL: 0 };
      let lo = lab[0], hi = dark ? 1 : 0;   // lo fails, hi passes
      for (let i = 0; i < 24; i++) { const mid = (lo + hi) / 2; if (ratio(Y(at(lab, mid)), bg) >= min) hi = mid; else lo = mid; }
      const out = at(lab, hi);
      return { rgb: out, lab: toLab(out), dL: Math.abs(hi - lab[0]) };
    };
    // white, silver and gray say little about a team: they lose to a real color unless that color needs a big change
    const bland = (lab) => (Math.hypot(lab[1], lab[2]) < 0.04 ? (lab[0] > 0.85 ? 2 : 0.35) : 0);
    // one team's choices: its main color, its alternate, each fit to the page, with a cost (lower is better)
    const options = (spec, dark, altCost) => {
      const [m, a] = String(spec || "").split(/\s+/).map(ok);
      const out = [];
      [m, a].forEach((h, i) => { if (h && !out.some((o) => o.src === h)) { const f = fit(rgbOf(h), dark, FILL); out.push({ ...f, src: h, cost: 2 * f.dL + (i && m ? altCost : 0) + bland(toLab(rgbOf(h))) }); } });
      return out;
    };
    // lighter and darker shades of a team's first choice, then gray: what a team falls back on when both of its colors
    // clash with the other team's
    const shades = (c, dark, extra) => [
      ...[-0.2, 0.2, -0.3, 0.3].map((d) => ({ ...fit(at(c.lab, Math.min(0.97, Math.max(0.03, c.lab[0] + d))), dark, FILL), src: `${c.src}${d}`, cost: 1.8 + 2 * Math.abs(d) + extra })),
      { ...fit(rgbOf(dark ? "9a9a94" : "6b6a65"), dark, FILL), src: "gray", cost: 3 + extra },
    ];
    const GAP = 0.2;    // OKLab distance below which two colors read as the same
    // The light theme decides which team switches; the dark theme keeps those picks unless they clash there.
    const pair = (sa, sb, home, dark) => {
      const side = (s, isHome) => {
        const xs = options(s, dark, isHome ? 1 : 0.5);
        return xs.length ? [...xs, ...shades(xs[0], dark, isHome ? 0.4 : 0)] : shades({ lab: toLab(rgbOf("6b6a65")), src: "none" }, dark, 0).slice(-1);
      };
      const lit = dark ? pair(sa, sb, home, false) : null, keep = (x, i) => (lit && x.src === lit[i].src ? 0.8 : 0);
      let top = null;
      for (const x of side(sa, home !== "2")) for (const y of side(sb, home === "2")) {
        const d = dist(x.lab, y.lab), cost = x.cost + y.cost - keep(x, 0) - keep(y, 1) + (d < GAP ? 10 + 40 * (GAP - d) : 0);
        if (!top || cost < top.cost) top = { a: x, b: y, cost };
      }
      return [top.a, top.b];
    };
    const one = (s, dark) => { const xs = options(s, dark, 0.6); return xs.length ? xs.reduce((m, x) => (x.cost < m.cost ? x : m)) : null; };
    const vars = (pre, c, dark) => {
      if (!c) return {};
      const ink = fit(c.rgb, dark, 4.5), y = Y(c.rgb);
      return { [`--${pre}`]: hex(c.rgb), [`--${pre}-ink`]: hex(ink.rgb), [`--${pre}-on`]: ratio(y, 1) >= ratio(y, Y(rgbOf("111111"))) ? "#fff" : "#111" };
    };
    const memo = new Map();
    const css = (spec, dark) => {
      const k = (dark ? "d" : "l") + spec;
      if (!memo.has(k)) {
        const p = spec.split("|");
        memo.set(k, p.length > 1 ? (([a, b]) => ({ ...vars("ta", a, dark), ...vars("tb", b, dark) }))(pair(p[0], p[1], p[2] || "", dark)) : vars("tc", one(p[0], dark), dark));
      }
      return memo.get(k);
    };
    return { css };
  })();
  const TC_VARS = ["ta", "tb", "tc"].flatMap((k) => [`--${k}`, `--${k}-ink`, `--${k}-on`]);
  const tint = (el) => { const v = TC.css(el.dataset.tc || "", isDark()); TC_VARS.forEach((k) => (v[k] ? el.style.setProperty(k, v[k]) : el.style.removeProperty(k))); };
  const tintAll = (el = document) => el.querySelectorAll("[data-tc]").forEach(tint);
  new MutationObserver((ms) => ms.forEach((m) => {
    if (m.type === "attributes") tint(m.target);
    else m.addedNodes.forEach((n) => { if (n.nodeType === 1) { if (n.dataset.tc !== undefined) tint(n); tintAll(n); } });
  })).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-tc"] });
  // a team's colors as data-tc wants them, and a game's: the first team, the second, and which is at home ("1", "2", "")
  const tcOf = (t) => (t ? `${t.color || ""} ${t.alt_color || ""}`.trim() : "");
  const tcPair = (a, b, home = "") => `${tcOf(a)}|${tcOf(b)}|${home}`;
  const art = (k) => { const t = document.getElementById("art-" + k); return t ? t.innerHTML : ""; };
  const erf = (x) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; };
  const Phi = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
  const rec = (t) => `${t.w}-${t.l}${t.t ? "-" + t.t : ""}`;
  // dates and kickoff times in the visitor's own time zone (Eastern, Detroit, when the browser doesn't say)
  const TZ = (() => { try { return Intl.DateTimeFormat().resolvedOptions().timeZone || "America/Detroit"; } catch (e) { return "America/Detroit"; } })();
  const inTZ = (d, opts, f = "toLocaleTimeString") => { try { return d[f](undefined, { ...opts, timeZone: TZ }); } catch (e) { return d[f](undefined, { ...opts, timeZone: "America/Detroit" }); } };
  const dateFmt = (d) => { const x = new Date(d); return isNaN(x) ? "" : inTZ(x, { weekday: "short", month: "short", day: "numeric" }, "toLocaleDateString"); };
  const timeFmt = (d) => { const x = new Date(d); return isNaN(x) ? "" : inTZ(x, { hour: "numeric", minute: "2-digit", timeZoneName: "short" }); };
  const dayKey = (d) => { const p = {}; new Intl.DateTimeFormat("en-US", { year: "numeric", month: "2-digit", day: "2-digit", timeZone: TZ }).formatToParts(d).forEach((x) => (p[x.type] = x.value)); return `${p.year}-${p.month}-${p.day}`; };
  const boardDay = () => dayKey(new Date(Date.now() - 4 * 3600e3));  // "today" on the Games page rolls over at 4 a.m., so late finals stay up overnight
  function pctRank(values, v) {
    if (!isNum(v)) return null;
    let below = 0;
    for (const x of values) if (x < v) below++;
    return below / Math.max(values.length - 1, 1);
  }
  function heat(p, invert = false) {
    if (p === null || p === undefined) return "";
    if (invert) p = 1 - p;
    const a = Math.abs(p - 0.5) * 2;
    const col = p >= 0.5 ? "var(--heat-pos)" : "var(--heat-neg)";
    return `background: color-mix(in srgb, ${col} ${Math.round(a * 24)}%, transparent)`;
  }
  function showTip(html, ev) {
    tip.innerHTML = html; tip.classList.add("show");
    tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
    tip.style.top = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
  }
  const hideTip = () => tip.classList.remove("show");

  // ---------------------------------------------------------------- column headers
  // Definitions: a header's title shows in a popover, on hover with a mouse and on tap with a finger (the tap still
  // sorts). The title moves to data-tip the first time, so the browser's own slower tooltip doesn't show as well.
  const colTip = document.createElement("div");
  colTip.className = "tooltip coltip";
  colTip.setAttribute("role", "tooltip");
  document.body.append(colTip);
  let colTipTimer = 0, lastPointer = "mouse";
  const headCell = (e) => (e.target.closest ? e.target.closest("thead th") : null);
  function thDef(th) {
    if (th.title) {
      th.dataset.tip = th.title;
      th.setAttribute("aria-description", th.title);
      th.removeAttribute("title");
    }
    return th.dataset.tip || "";
  }
  function showColTip(th, ms) {
    clearTimeout(colTipTimer);
    const text = thDef(th);
    if (!text) { hideColTip(); return; }
    colTip.textContent = text;
    colTip.style.left = "0px";   // measure at full width, then place
    const r = th.getBoundingClientRect(), w = colTip.offsetWidth, h = colTip.offsetHeight;
    colTip.style.left = `${Math.max(8, Math.min(innerWidth - w - 8, r.left + r.width / 2 - w / 2))}px`;
    colTip.style.top = `${r.bottom + h + 12 > innerHeight ? Math.max(8, r.top - h - 6) : r.bottom + 6}px`;
    colTip.classList.add("show");
    if (ms) colTipTimer = setTimeout(hideColTip, ms);
  }
  function hideColTip() { clearTimeout(colTipTimer); colTip.classList.remove("show"); }
  document.addEventListener("pointerdown", (e) => { lastPointer = e.pointerType || "mouse"; if (!headCell(e)) hideColTip(); }, true);
  document.addEventListener("pointerover", (e) => { const th = e.pointerType === "mouse" && headCell(e); if (th) showColTip(th); });
  document.addEventListener("pointerout", (e) => {
    const th = e.pointerType === "mouse" && headCell(e);
    if (th && !th.contains(e.relatedTarget)) hideColTip();
  });
  // Capture phase: this runs before the header's own click handler redraws the table and takes the header away.
  document.addEventListener("click", (e) => {
    const th = e.isTrusted && lastPointer !== "mouse" && headCell(e);
    if (th) showColTip(th, 5000);
  }, true);

  // Floating header: once a table's header row scrolls off the top, a copy stays pinned there until the table ends.
  // CSS sticky can't do this: .tbl-wrap scrolls sideways for wide tables, and that traps a sticky header inside it.
  const fhead = document.createElement("div");
  fhead.className = "fhead";
  fhead.hidden = true;
  fhead.setAttribute("aria-hidden", "true");
  document.body.append(fhead);
  let fhSrc = null, fhKey = "", fhFrame = 0;
  function floatHead() {
    fhFrame = 0;
    const bar = $(".topbar");
    const top = bar && getComputedStyle(bar).position !== "static" ? Math.max(0, bar.getBoundingClientRect().bottom) : 0;
    const tbl = $$(".tbl-wrap > table").find((t) => {
      if (!t.tHead || !t.tHead.rows.length) return false;
      const r = t.getBoundingClientRect();
      return r.top < top && r.bottom > top + 2.5 * t.tHead.offsetHeight;   // its header is gone and rows still show
    });
    if (!tbl) { fhead.hidden = true; fhSrc = null; return; }
    const wrap = tbl.parentElement, wr = wrap.getBoundingClientRect();
    const tw = tbl.getBoundingClientRect().width;
    const ws = [...tbl.tHead.rows[0].cells].map((c) => c.getBoundingClientRect().width);
    const key = `${tw}|${ws}`;
    if (fhSrc !== tbl.tHead || fhKey !== key) {
      fhead.innerHTML = `<table class="${tbl.className}" style="width:${tw}px"><colgroup>${ws.map((w) => `<col style="width:${w}px">`).join("")}</colgroup>${tbl.tHead.outerHTML}</table>`;
      fhSrc = tbl.tHead; fhKey = key;
    }
    fhead.style.top = `${top}px`;
    fhead.style.left = `${wr.left + wrap.clientLeft}px`;
    fhead.style.width = `${wrap.clientWidth}px`;
    fhead.hidden = false;
    fhead.scrollLeft = wrap.scrollLeft;
  }
  const queueHead = () => { if (!fhFrame) fhFrame = requestAnimationFrame(floatHead); };
  document.addEventListener("scroll", (e) => { if (e.target !== fhead) { hideColTip(); queueHead(); } }, { capture: true, passive: true });
  addEventListener("resize", queueHead);
  new MutationObserver(queueHead).observe(app, { childList: true, subtree: true });
  fhead.addEventListener("click", (e) => {   // a click on the copy sorts the real table
    const th = e.target.closest("th"), src = fhSrc && th && fhSrc.rows[0].cells[th.cellIndex];
    if (src) { src.click(); floatHead(); }
  });

  const seg = (id, opts, cur) => `<div class="seg" id="${id}" role="group">${opts.map(([v, l]) => `<button data-v="${v}" class="${v === cur ? "on" : ""}">${esc(l)}</button>`).join("")}</div>`;
  function onSeg(id, fn) {
    $("#" + id).addEventListener("click", (e) => {
      const b = e.target.closest("button"); if (!b) return;
      $$(`#${id} button`).forEach((x) => x.classList.toggle("on", x === b)); fn(b.dataset.v);
    });
  }
  // sortable table: cols = [{k, label, cls, title, fmt(row) -> html, val(row) -> sortable, asc}]
  function sortTable(el, rows, cols, state, onChange) {
    const key = state.sort, d = state.dir;
    const col = cols.find((c) => c.k === key) || cols[0];
    const val = col.val || ((r) => r[col.k]);
    const sorted = rows.slice().sort((a, b) => {
      const x = val(a), y = val(b);
      if (typeof x === "string" || typeof y === "string") return d * String(x ?? "~").localeCompare(String(y ?? "~"));
      return d * ((x ?? -1e9) - (y ?? -1e9));
    });
    const th = (c) => `<th data-k="${c.k}" class="${c.cls || ""} ${c.nosort ? "nosort" : ""} ${key === c.k ? "sorted" : ""}" title="${esc(c.title || "")}" scope="col">${c.label}${key === c.k ? (d > 0 ? " ↑" : " ↓") : ""}</th>`;
    el.innerHTML = `<thead><tr>${cols.map(th).join("")}</tr></thead><tbody>${sorted.slice(0, state.limit || 9999).map((r, i) =>
      `<tr>${cols.map((c) => `<td class="${c.cls || ""}">${c.fmt ? c.fmt(r, i) : esc(r[c.k] ?? "")}</td>`).join("")}</tr>`).join("")}</tbody>`;
    $$("th", el).forEach((h) => h.addEventListener("click", () => {
      const c = cols.find((x) => x.k === h.dataset.k);
      if (!c || c.nosort) return;
      if (state.sort === c.k) state.dir *= -1; else { state.sort = c.k; state.dir = c.asc ? 1 : -1; }
      onChange();
    }));
  }
  const heatCell = (rows, k, d, inv = false, signed = false) => {
    const dist = rows.map((r) => r[k]).filter(isNum);
    return (r) => `<span class="heat" style="${heat(pctRank(dist, r[k]), inv)}">${signed ? sgn(r[k], d) : fmt(r[k], d)}</span>`;
  };

  // ---------------------------------------------------------------- shared data
  let TEAMS = {}, RATINGS = null, STYLE = null;
  async function teams() {
    if (RATINGS) return TEAMS;
    RATINGS = await get("ratings.json");
    RATINGS.teams.forEach((t) => { TEAMS[t.team] = t; });
    const u = $("#updated"); if (u) u.textContent = `${RATINGS.label} · updated ${etTime(RATINGS.updated)}`;
    return TEAMS;
  }
  async function style() { if (!STYLE) STYLE = await get("style.json", true); return STYLE; }
  // college: a team's poll number, from the committee's top 25 once it's out and the AP poll before that
  const cfpOn = () => !!RATINGS && RATINGS.teams.some((t) => isNum(t.rank_cfp));
  const pollRank = (name) => { const t = CFB && TEAMS[name]; return t ? (cfpOn() ? t.rank_cfp : t.rank_ap) ?? null : null; };
  // the games with live pages: every NFL game; in college, games with a ranked team, conference title games, bowls,
  // and the playoffs (FBS and FCS)
  const liveOK = (g) => !CFB || (!!g && (g.stype === 3 || /championship|playoff/i.test(g.note || "") || !!pollRank(g.home) || !!pollRank(g.away)));
  const arch = (blk, i) => (STYLE && isNum(i) ? STYLE.names[blk].archetypes[i] : null);
  const teamLink = (name, t = TEAMS[name]) => `<a href="#/team/${slugify(name)}" class="teamcell" title="${esc(t ? t.name : name)}">${logo(t)}<span class="nm">${esc(name)}</span></a>`;
  // the Matchup Lab's symbol, a flask: on every link into the Lab, so a win chance with a flask reads as "open in the Lab"
  const LAB_ICON = `<svg class="lab-ico" viewBox="0 0 16 16" aria-hidden="true"><path class="liq" d="M4.4 9.4h7.2l1.5 2.9a1.1 1.1 0 0 1-1 1.6H3.9a1.1 1.1 0 0 1-1-1.6z"/><path d="M5.8 1.9h4.4M6.7 1.9v4.2l-3.9 6.3a1.1 1.1 0 0 0 1 1.6h8.4a1.1 1.1 0 0 0 1-1.6L9.3 6.1V1.9"/></svg>`;
  const labHref = (a, b, site, po) => `#/matchup?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}&site=${site}&po=${po ? 1 : 0}`;
  const qbChip = (t) => {
    if (!t.qb) return "";
    const pts = t.qb_pts || 0;
    const chip = Math.abs(pts) < 0.3 ? "" : pts < 0 ? `<span class="pill bad" title="Expected starter vs the team's recent starters, points per game">${sgn(pts)} pts</span>`
      : `<span class="pill good" title="Expected starter vs the team's recent starters, points per game">${sgn(pts)} pts</span>`;
    return `<span class="qbline">${esc(t.qb)} ${chip}</span>`;
  };

  // conference / division filter: AFC, NFC and the divisions; or FBS, FCS and the college conferences
  const confSelect = (id, cur, teams, all = "All teams") => {
    const top = CFB ? ["FBS", "FCS"] : ["AFC", "NFC"];
    const sub = (lvl) => [...new Set(teams.filter((t) => !lvl || t.conf === lvl).map((t) => t.div))].filter(Boolean).sort();
    const opt = (v, l = v) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(l)}</option>`;
    const groups = CFB ? top.map((lvl) => `<optgroup label="${lvl} conferences">${sub(lvl).map((d) => opt(`${lvl}:${d}`, d)).join("")}</optgroup>`).join("")
      : sub().map((d) => opt(d)).join("");
    return `<select id="${id}" aria-label="${CFB ? "Level or conference" : "Conference or division"}">${opt("", all)}${top.map((c) => opt(c, CFB ? `All ${c}` : c)).join("")}${groups}</select>`;
  };
  const inConf = (t, c) => !c || t.conf === c || t.div === c || (c.includes(":") && `${t.conf}:${t.div}` === c);

  // ---------------------------------------------------------------- theme & router
  const root = document.documentElement;
  try { const t = localStorage.getItem("hike2vec-theme"); if (t) root.dataset.theme = t; } catch (e) { /* storage blocked */ }
  $("#theme").addEventListener("click", () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    root.dataset.theme = dark ? "light" : "dark";
    try { localStorage.setItem("hike2vec-theme", root.dataset.theme); } catch (e) { /* ignore */ }
    relogo();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", relogo);
  const routes = { ratings: viewRatings, team: viewTeam, players: viewPlayers, player: viewPlayer, playoffs: viewPlayoffs, prospects: viewProspects,
    matchup: viewMatchup, games: viewGames, game: viewGame, record: viewRecord, styles: viewStyles, method: viewMethod };
  const NAV = { team: "ratings", player: "players", game: "games" };
  // the data on the server changes after every final. An open page keeps what it loaded, so before each view it
  // checks the stamp the pipeline writes last (version.json) and starts over with fresh data when it has changed.
  // Without this a tab opened before an update shows the new score next to the old record.
  let VERSION = null;
  async function freshData() {
    let v = null;
    try {
      const r = await fetch(`data/version.json?t=${Date.now()}`, { cache: "no-store" });
      if (r.ok) v = (await r.json()).updated;
    } catch (e) { return; }
    if (!v || v === VERSION) return;
    if (VERSION !== null) {
      for (const k of Object.keys(cache)) delete cache[k];
      TEAMS = {}; RATINGS = null; STYLE = null; MODEL = null; VEC = null;
    }
    VERSION = v;
  }
  document.addEventListener("visibilitychange", async () => {
    if (document.visibilityState !== "visible") return;
    const before = VERSION;
    await freshData();
    if (before !== null && VERSION !== before) { keepY(); route(); }
  });
  // Back from a player or team page lands where you left the list. A click on an in-app link notes the scroll position
  // in the history entry it leaves, and route() returns to it when the back button brings that entry back. A new
  // page opens at the top.
  if ("scrollRestoration" in history) history.scrollRestoration = "manual";
  const keepY = () => { try { history.replaceState({ ...(history.state || {}), y: window.scrollY }, ""); } catch (e) { /* ignore */ } };
  document.addEventListener("click", (e) => {
    const a = e.target.closest && e.target.closest('a[href^="#/"]');
    if (a && e.button === 0 && !e.metaKey && !e.ctrlKey && !e.shiftKey && !e.altKey) keepY();
  }, true);

  let scrollTarget = null;     // an element id a view asks route() to bring into view once it's drawn
  async function route() {
    hideTip();
    if (teardown) { teardown(); teardown = null; }   // a live view stops its updates
    await freshData();
    const h = location.hash.replace(/^#\/?/, "") || "ratings";
    const [path, query] = h.split("?");
    const [name, arg, arg2] = path.split("/");
    const params = new URLSearchParams(query || "");
    $$("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.route === (NAV[name] || name)));
    const fn = routes[name] || viewRatings;
    const sec = { ratings: "Ratings", players: "Players", prospects: "Prospects", playoffs: CFB ? "CFP" : "Playoffs", matchup: "Matchup Lab", games: "Games", record: "Track record", styles: "Styles", method: "Method" }[name];
    document.title = [name === "team" && arg ? decodeURIComponent(arg).replace(/-/g, " ").replace(/\b\w/g, (c) => c.toUpperCase()) : sec, LG, "hike2vec"].filter(Boolean).join(" · ");
    app.innerHTML = `<div class="loading">${art("mark")}<span>Loading…</span></div>`;
    try {
      await teams();
      await fn(arg ? decodeURIComponent(arg) : null, params, arg2 ? decodeURIComponent(arg2) : null);
    } catch (e) {
      console.error(e);
      app.innerHTML = `<div class="card">Could not load data (${esc(e.message)}). The daily pipeline may not have run yet.</div>`;
    }
    window.scrollTo({ top: (history.state && history.state.y) || 0, left: 0 });
    if (scrollTarget) { const el = document.getElementById(scrollTarget); scrollTarget = null; if (el) { const bar = document.querySelector(".topbar"); window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - (bar && getComputedStyle(bar).position === "sticky" ? bar.offsetHeight : 0) - 12); } }   // clear of a sticky header
  }
  window.addEventListener("hashchange", route);

  // ================================================================ RATINGS
  const R = { sort: "rank", dir: 1, view: "core", conf: CFB ? "FBS" : "", q: "" };
  const SR = "Success rate compared with the league average. A play is a success when it adds expected points, and +0.020 means 2 percentage points above average.";
  const RVIEWS = {
    core: [["power", "Power", 1, false, `How many points this team would beat ${AVG} by on a neutral field. 0 is average.`, true],
      ["off", "Off", 1, false, "Adjusted points scored per game: what this team would score against an average defense."],
      ["def", "Def", 1, true, "Adjusted points allowed per game: what this team would allow against an average offense. Lower is better."],
      ["epa_o", "EPA/play O", 3, false, "Expected points added per play on offense, compared with the league average and adjusted for opponents.", true],
      ["epa_d", "EPA/play D", 3, true, "Expected points added per play allowed on defense, compared with the league average and adjusted for opponents. Lower is better.", true],
      ["sos", "SOS", 1, false, "Strength of schedule: the average Power of the opponents faced.", true]],
    offense: [["off", "Pts/g", 1, false, "Adjusted points scored per game: what this team would score against an average defense."],
      ["epa_o", "EPA/play", 3, false, "Expected points added per play, compared with the league average and adjusted for opponents.", true],
      ["pass_o", "Pass EPA", 3, false, "Expected points added per dropback, compared with the league average.", true],
      ["rush_o", "Run EPA", 3, false, "Expected points added per designed run, compared with the league average.", true],
      ["sr_o", "Success", 3, false, SR, true]],
    defense: [["def", "Pts/g", 1, true, "Adjusted points allowed per game: what this team would allow against an average offense. Lower is better."],
      ["epa_d", "EPA/play", 3, true, "Expected points added per play allowed, compared with the league average and adjusted for opponents. Lower is better.", true],
      ["pass_d", "Pass EPA", 3, true, "Expected points added per dropback allowed, compared with the league average. Lower is better.", true],
      ["rush_d", "Run EPA", 3, true, "Expected points added per designed run allowed, compared with the league average. Lower is better.", true],
      ["sr_d", "Success", 3, true, `Opponents' ${SR[0].toLowerCase()}${SR.slice(1)} Lower is better.`, true]],
    outlook: CFB
      ? [["rank_cfp", "CFP rank", "r", true, "The committee's latest ranking."], ["proj_w", "Proj. W", 1, false, "Projected wins before bowls, conference title game included."],
        ["p_div", "Conf. title", "p", false, "Chance to win the conference."], ["p_playoffs", "CFP", "p", false, "Chance to make the 12-team College Football Playoff."],
        ["p_bye", "Bye", "p", false, "Chance of a top-four seed and a first-round bye."], ["p_sb", "Title game", "p", false, "Chance to reach the national championship game."],
        ["p_champ", "Win it", "p", false, "Chance to win the national title."]]
      : [["proj_w", "Proj. W", 1, false, "Projected regular-season wins."], ["p_playoffs", "Playoffs", "p", false, "Chance to make the playoffs."],
        ["p_div", "Division", "p", false, "Chance to win the division."], ["p_bye", "1 seed", "p", false, "Chance of the top seed, the only bye."],
        ["p_sb", "Super Bowl", "p", false, "Chance to reach the Super Bowl."], ["p_champ", "Win it", "p", false, "Chance to win the Super Bowl."]],
  };
  async function viewRatings() {
    await style();
    const r = RATINGS;
    const views = [["core", "Ratings"], ["offense", "Offense"], ["defense", "Defense"], ["outlook", "Outlook"]];
    if (STYLE) views.push(["identity", "Identity"]);
    app.innerHTML = `
      <div class="page-head"><div>
        <h1>${CFB ? "College Football" : "NFL"} Power Ratings</h1>
        <p class="sub">${r.season} season · ${esc(r.label)} · updated ${esc(etTime(r.updated))}. Power is how many points a team would beat ${AVG} by on a neutral field (0 = average). It comes from the game model, a linear model blended with a small neural network.${CFB ? " FBS and FCS teams are rated on one scale." : ""}</p>
      </div>${art("vector")}</div>
      <div class="controls">
        <input type="search" id="q" placeholder="Search teams…" value="${esc(R.q)}" style="width:200px" aria-label="Search teams">
        ${confSelect("conf", R.conf, r.teams)}
        ${seg("view", views, R.view)}
      </div>
      <div class="card flush tbl-wrap"><table id="tbl" class="ratings-table"></table></div>
      <p class="note">Red is the bottom, clear is the median, and blue is the top. ▲▼ = change in Power since the start of the week. QB = expected starter for the next game; the pill shows the starter's value against the team's recent starters, in points per game. EPA is per play, relative to the league average.</p>`;
    $("#q").addEventListener("input", (e) => { R.q = e.target.value; drawRatings(); });
    $("#conf").addEventListener("change", (e) => { R.conf = e.target.value; drawRatings(); });
    onSeg("view", (v) => { R.view = v; R.sort = "rank"; R.dir = 1; drawRatings(); });
    drawRatings();
  }
  function drawRatings() {
    const all = RATINGS.teams;
    const q = R.q.toLowerCase();
    const rows = all.filter((t) => inConf(t, R.conf) && (!q || (t.name + " " + t.abbr).toLowerCase().includes(q)));
    const cols = [
      { k: "rank", label: "#", cls: "rankcol", asc: true, title: "Rank by Power.", fmt: (t) => `${t.rank}${isNum(t.trend) && Math.abs(t.trend) >= 0.5 ? `<span class="mv ${t.trend > 0 ? "up" : "dn"}" title="Power change this week">${t.trend > 0 ? "▲" : "▼"}${Math.abs(t.trend).toFixed(1)}</span>` : ""}` },
      { k: "team", label: "Team", cls: "l", asc: true, fmt: (t) => teamLink(t.team, t) },
      { k: "div", label: CFB ? "Conf" : "Div", cls: "l hide-sm faint", asc: true, title: CFB ? "Conference." : "Division." },
      { k: "w", label: "W-L", title: "Wins and losses.", fmt: (t) => `<span class="faint">${rec(t)}</span>`, val: (t) => t.w - t.l },
    ];
    if (R.view === "identity") {
      const tag = (b, i, c) => { const x = arch(b, i); return x ? `<span class="tag ${c}">${esc(x.name)}</span>` : `<span class="faint">–</span>`; };
      cols.push({ k: "power", label: "Power", title: RVIEWS.core[0][4], fmt: (t) => `<b>${sgn(t.power)}</b>` },
        { k: "off_arch", label: "Offense identity", cls: "l", title: "The offense style this team plays most like, from its play-by-play. The Styles tab describes each one.", fmt: (t) => tag("offense", t.off_arch, "o"), val: (t) => (arch("offense", t.off_arch) || {}).name },
        { k: "def_arch", label: "Defense identity", cls: "l", title: "The defense style this team plays most like, from its play-by-play.", fmt: (t) => tag("defense", t.def_arch, "d"), val: (t) => (arch("defense", t.def_arch) || {}).name });
    } else {
      RVIEWS[R.view].forEach(([k, label, d, inv, title, signed]) => {
        const dist = all.map((t) => t[k]).filter(isNum);
        cols.push({ k, label, title, asc: inv, val: d === "r" ? (t) => t[k] ?? 99 : undefined, fmt: (t) => k === "power" ? `<b>${sgn(t[k])}</b>` : d === "r" ? (isNum(t[k]) ? `<b>${t[k]}</b>` : `<span class="faint">–</span>`) : d === "p" ? `<span class="heat" style="${heat(pctRank(dist, t[k]))}">${pct(t[k])}</span>`
          : `<span class="heat" style="${heat(pctRank(dist, t[k]), inv)}">${signed ? sgn(t[k], d) : fmt(t[k], d)}</span>` });
      });
      if (R.view === "core") cols.push({ k: "qb", label: "QB", cls: "l hide-sm", asc: true, fmt: qbChip, title: "Expected starter for the next game. The pill shows how many points per game better or worse the starter is than the team's recent starters." });
    }
    sortTable($("#tbl"), rows, cols, R, drawRatings);
  }

  // ================================================================ TEAM
  function lineChart(el, pts, color, label) {
    if (pts.length < 2) { el.innerHTML = `<p class="faint small">Not enough games yet.</p>`; return; }
    const W = 560, H = 210, P = { l: 34, r: 14, t: 14, b: 24 };
    const ys = pts.map((p) => p.y);
    let lo = Math.min(...ys, 0), hi = Math.max(...ys, 0);
    const pad = Math.max(1.5, (hi - lo) * 0.15); lo -= pad; hi += pad;
    const x = (i) => P.l + (i / (pts.length - 1)) * (W - P.l - P.r);
    const y = (v) => P.t + (1 - (v - lo) / (hi - lo)) * (H - P.t - P.b);
    const path = pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p.y).toFixed(1)}`).join("");
    let grid = "";
    for (let i = 0; i <= 4; i++) {
      const v = lo + ((hi - lo) * i) / 4;
      grid += `<line class="grid-line" x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${P.l - 6}" y="${y(v) + 3}" text-anchor="end">${v.toFixed(0)}</text>`;
    }
    grid += `<line class="grid-line" x1="${P.l}" x2="${W - P.r}" y1="${y(0)}" y2="${y(0)}" style="stroke:var(--text-3);stroke-dasharray:3 3"/>`;
    const labels = [0, Math.floor(pts.length / 2), pts.length - 1].map((i) => `<text x="${x(i)}" y="${H - 6}" text-anchor="middle">${esc(pts[i].x)}</text>`).join("");
    const last = pts[pts.length - 1];
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(label)}">
      ${grid}<path d="${path}" fill="none" stroke="${color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
      <line class="hover-line" id="hl" x1="0" x2="0" y1="${P.t}" y2="${H - P.b}" style="display:none"/>
      <circle id="hd" r="4" fill="${color}" stroke="var(--surface)" stroke-width="2" style="display:none"/>
      <circle cx="${x(pts.length - 1)}" cy="${y(last.y)}" r="4" fill="${color}" stroke="var(--surface)" stroke-width="2"/>${labels}
      <text x="${x(pts.length - 1) - 8}" y="${y(last.y) - 9}" text-anchor="end" style="fill:var(--text);font-weight:600">${sgn(last.y)}</text>
      <rect x="${P.l}" y="0" width="${W - P.l - P.r}" height="${H}" fill="transparent" id="hz"/></svg>`;
    const svg = $("svg", el), hz = $("#hz", el), hl = $("#hl", el), hd = $("#hd", el);
    hz.addEventListener("mousemove", (e) => {
      const b = svg.getBoundingClientRect();
      const fx = ((e.clientX - b.left) / b.width) * W;
      const i = Math.max(0, Math.min(pts.length - 1, Math.round(((fx - P.l) / (W - P.l - P.r)) * (pts.length - 1))));
      hl.setAttribute("x1", x(i)); hl.setAttribute("x2", x(i)); hl.style.display = "";
      hd.setAttribute("cx", x(i)); hd.setAttribute("cy", y(pts[i].y)); hd.style.display = "";
      showTip(`<b>${esc(pts[i].x)}</b><br>${esc(label)}: ${sgn(pts[i].y)}`, e);
    });
    hz.addEventListener("mouseleave", () => { hl.style.display = hd.style.display = "none"; hideTip(); });
  }
  function slider(name, score, lo, hi, p) {
    const pos = Phi(score) * 100;
    return `<div class="slider"><div class="lab"><b>${esc(name)}</b><span class="pct num">${ord(p * 100)} pct</span></div>
      <div class="track"><span class="mid"></span><span class="pt" style="left:${pos.toFixed(1)}%"></span></div>
      <div class="poles"><span>${esc(lo)}</span><span>${esc(hi)}</span></div></div>`;
  }
  function idCards(ident, season) {
    if (!STYLE || !ident) return "";
    const all = STYLE.seasons[season] || [];
    const card = (blk, lab, key, ai, c) => {
      const a = arch(blk, ai), N = STYLE.names[blk];
      const sl = N.dims.map((d, k) => {
        const vals = all.map((x) => x[key][k]);
        return slider(d.name, ident[key][k], d.lo, d.hi, pctRank(vals, ident[key][k]) ?? 0.5);
      }).join("");
      return `<div class="card"><div class="id-card" style="--c:${c};margin-bottom:14px"><div class="kind">${lab} identity</div><div class="arch">${esc(a.name)}</div><p class="desc">${esc(a.desc)}</p></div>
        <div class="sliders">${sl}</div></div>`;
    };
    return `<div class="section grid g2">${card("offense", "Offense", "off", ident.oa, "var(--hot)")}${card("defense", "Defense", "def", ident.da, "var(--accent)")}</div>`;
  }
  const gameLine = (g, me) => {
    const home = g.home === me, opp = home ? g.away : g.home;
    const where = g.neutral ? "N" : home ? "vs" : "@";
    const p = home ? g.p_home : 1 - g.p_home, m = home ? g.margin : -g.margin;
    // a game to come: the win chance opens it in the Matchup Lab, this team as Team A
    let res = TEAMS[opp] ? `<a class="lab-link" href="${labHref(me, opp, g.neutral ? "n" : home ? "a" : "b", g.stype === 3)}" title="Open this game in the Matchup Lab" aria-label="${esc(`${pct(p)} to win. Open this game in the Matchup Lab.`)}">${pct(p)}${LAB_ICON}</a>`
      : `<span class="muted">${pct(p)}</span>`;
    if (isNum(g.home_pts)) {
      const a = home ? g.home_pts : g.away_pts, b = home ? g.away_pts : g.home_pts;
      res = `<span class="${a > b ? "pos" : a < b ? "neg" : ""}"><b>${a > b ? "W" : a < b ? "L" : "T"}</b> ${a}-${b}${g.ot ? " OT" : ""}</span>`;
      if (g.id && liveOK(g)) res = `<a class="game-a" href="#/game/${esc(g.id)}" title="Open the game: win probability and every play">${res}</a>`;
    }
    return `<tr><td class="l faint">${esc(g.label.replace("Week ", "Wk "))}</td><td class="l faint">${where}</td><td class="l">${TEAMS[opp] ? teamLink(opp) : esc(opp)}</td>
      <td>${res}</td><td class="hide-sm faint small">${isNum(g.home_pts) ? `pre-game ${pct(p)}` : sgn(m)}</td></tr>`;
  };
  async function viewTeam(slug) {
    await style();
    const name = Object.keys(TEAMS).find((n) => slugify(n) === slug);
    if (!name) { app.innerHTML = `<div class="card">Team not found. <a href="#/ratings">All teams</a></div>`; return; }
    const t = TEAMS[name];
    const d = await get(`teams/${slug}.json`);
    const all = RATINGS.teams;
    const rk = (k, inv = false) => { const v = all.map((x) => x[k]).filter(isNum).sort((a, b) => (inv ? a - b : b - a)); return v.indexOf(t[k]) + 1; };
    const stat = (k, v, r) => `<div class="tile"><span class="k">${k}</span><span class="v num">${v}</span><span class="r">${r}</span></div>`;
    const tiles = [
      stat("Power", sgn(t.power), `#${t.rank} · pts vs avg team`), stat("Adj. offense", fmt(t.off), `#${rk("off")} · pts/game`),
      stat("Adj. defense", fmt(t.def), `#${rk("def", true)} · pts/game allowed`), stat("EPA/play, offense", sgn(t.epa_o, 3), `#${rk("epa_o")}`),
      stat("EPA/play, defense", sgn(t.epa_d, 3), `#${rk("epa_d", true)} · lower is better`), stat("Schedule", sgn(t.sos), `#${rk("sos")} hardest`),
      stat("Projected wins", isNum(t.proj_w) ? fmt(t.proj_w) : "–", `${rec(t)} now`),
      CFB ? stat("CFP", t.conf === "FBS" ? pct(t.p_playoffs) : "–", t.conf === "FBS" ? `title game ${pct(t.p_sb)} · win ${pct(t.p_champ, 1)}` : "FCS teams aren't eligible")
        : stat("Playoffs", pct(t.p_playoffs), `Super Bowl ${pct(t.p_sb)} · win ${pct(t.p_champ, 1)}`),
    ].join("");
    const qbNote = t.qb ? `<div class="notice"><b>Quarterback:</b> ${esc(t.qb)} is the expected starter${t.qb_changed && t.qb_usual ? ` (${esc(t.qb_usual)} ${/^no longer/.test(t.qb_usual_status || "") ? "is no longer on the roster" : t.qb_usual_status && t.qb_usual_status !== "Active" ? `is listed ${esc(t.qb_usual_status)}` : "started the last game"})` : ""}.${isNum(t.qb_p) && t.qb_alt ? ` ${t.qb_status === "Questionable" ? `${esc(t.qb)} is listed Questionable, and starters listed Questionable have started ${pct(t.qb_p)} of the time since 2016` : `${esc(t.qb_alt)} is listed Questionable, and regulars coming back with that listing have started ${pct(1 - t.qb_p)} of the time since 2016`}, so the next game is priced with ${esc(t.qb)} at ${pct(t.qb_p)} and ${esc(t.qb_alt)} at ${pct(1 - t.qb_p)}.` : ""} The expected starter's value is ${sgn(t.qb_val, 3)} EPA per dropback vs an average starter${Math.abs(t.qb_pts || 0) >= 0.3 ? `, ${sgn(t.qb_pts)} points per game vs the team's recent starters` : ""}.${t.qb_reg ? ` ${esc(t.qb_reg)} (listed ${esc(t.qb_reg_status || "injured")}) has a ${pct(t.qb_reg_next)} chance to be back for the next game and ${pct(t.qb_reg_po)} by the playoffs, going by how fast injured starters have come back since 2008. The playoff odds play out both.` : ""}</div>` : "";
    const sched = d.schedule.map((g) => gameLine(g, name)).join("");
    const pl = d.players.filter((p) => (p.db_n || 0) + (p.rush_n || 0) + (p.tgt_n || 0) >= 10).slice(0, 14).map((p) => {
      const best = ["db", "rush", "tgt"].filter((k) => p[k + "_n"]).sort((a, b) => (p[b + "_imp"] ?? -9) - (p[a + "_imp"] ?? -9))[0];
      const role = { db: "dropbacks", rush: "runs", tgt: "targets" }[best];
      return `<tr><td class="l">${playerLink(p, slug)}</td><td class="faint">${esc(p.pos || "")}</td><td class="num">${p[best + "_n"]} ${role}</td>
        <td class="num">${sgn(p[best + "_val"], 3)}</td><td class="num"><b>${sgn(p[best + "_imp"], 2)}</b></td></tr>`;
    }).join("");
    const hist = d.history.slice().reverse().map((h) => `<tr><td class="l">${h.season}</td><td>${rec(h)}</td><td class="num">${sgn(h.net)}</td><td class="num hide-sm">${sgn(h.epa_net, 3)}</td><td class="l faint">${esc(h.post || "")}</td></tr>`).join("");
    const inj = d.injuries.filter((i) => i.status && i.status !== "Active").map((i) => `<li><b>${esc(i.player)}</b> <span class="faint">${esc(i.pos || "")}</span> <span class="pill bad">${esc(i.status)}</span>${i.detail ? ` <span class="small muted">${esc(i.detail)}</span>` : ""}</li>`).join("");
    app.innerHTML = `
      <div class="card team-card" data-tc="${esc(tcOf(t))}">
        <div class="team-hero">${logo(t, "lg")}<div class="meta"><h1>${esc(t.name)}</h1>
          <div class="badges"><span class="pill acc">#${t.rank} Power</span>${isNum(t.rank_cfp) ? `<span class="pill acc">CFP #${t.rank_cfp}</span>` : ""}<span class="pill">${esc(CFB ? `${t.div} · ${t.conf}` : t.div)}</span><span class="pill">${rec(t)}</span>
          ${isNum(t.off_arch) && STYLE ? `<span class="tag o">${esc(arch("offense", t.off_arch).name)}</span><span class="tag d">${esc(arch("defense", t.def_arch).name)}</span>` : ""}</div></div>
          <a class="lab-a" href="#/matchup?a=${encodeURIComponent(name)}">${LAB_ICON}Open in Matchup Lab →</a></div>
      </div>
      <div class="section">${qbNote}<div class="tiles">${tiles}</div></div>
      <div class="section grid g2 top">
        <div class="card"><h2>Power through the season</h2><p class="note" style="margin-top:-4px">Power before each week's games, from what was known then.</p><div class="chart" id="hist" data-tc="${esc(tcOf(t))}"></div></div>
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Schedule</h2><p class="note" style="margin-top:-4px">Win probability for games to come; the forecast made before kickoff for games played.${d.schedule.some((g) => !isNum(g.home_pts)) ? " Each win probability opens that game in the Matchup Lab." : ""}</p></div>
          <div class="tbl-wrap"><table><tbody>${sched}</tbody></table></div></div>
      </div>
      ${idCards(d.identity, RATINGS.season)}
      <div class="section grid g2 top">
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Skill players <a class="small" style="font-weight:500" href="#/players?team=${encodeURIComponent(name)}">all players →</a></h2>
          <p class="note" style="margin-top:-4px">Value = EPA per play above the league average in the player's main role, shrunk toward a typical backup. Impact = points per game above that backup.</p></div>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Player</th><th class="nosort" title="Position.">Pos</th><th class="nosort" title="Plays in the player's main role: dropbacks, designed runs, or targets.">Plays</th><th class="nosort" title="Expected points added per play in the player's main role, compared with the league average.">Value</th><th class="nosort" title="Points per game the player adds over a typical backup in that role.">Impact</th></tr></thead><tbody>${pl}</tbody></table></div></div>
        <div class="card flush"><div style="padding:16px 20px 6px"><h2>Seasons</h2><p class="note" style="margin-top:-4px">Net = adjusted points per game (offense minus defense) at the end of each season.</p></div>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Season</th><th class="nosort" title="Wins and losses.">W-L</th><th class="nosort" title="Adjusted points per game, offense minus defense, at the end of the season.">Net</th><th class="nosort hide-sm" title="Expected points added per play on offense minus per play allowed on defense.">EPA net</th><th class="l nosort">Postseason</th></tr></thead><tbody>${hist}</tbody></table></div></div>
      </div>
      ${inj ? `<div class="section card"><h2>${CFB ? "Availability report" : "Injury report"}</h2><ul class="clean arrow">${inj}</ul><p class="note">Only the quarterback's status changes the forecast.</p></div>` : ""}`;
    lineChart($("#hist"), d.power.map(([w, p]) => ({ x: w <= REG_WEEKS ? `Wk ${w}` : "Now", y: p })), "var(--tc, var(--accent))", "Power");
  }

  // ================================================================ PLAYERS
  const playerHref = (p, teamSlug) => `#/player/${teamSlug || slugify(p.team)}/${p.id}`;
  // cls "stretch": the link covers its whole .linkrow, so a tap anywhere on a leaderboard row opens the player
  const playerLink = (p, teamSlug, cls = "") => `<a class="plink ${cls}" href="${playerHref(p, teamSlug)}"><b>${esc(p.name)}</b></a>`;
  // Column definitions (header popovers), in plain language. Value and Impact are worked through in the page intro.
  const VAL = (per, n) => `Expected points added (EPA) per ${per}, compared with the league average, so 0 is average. Until the player has enough ${n}, it's pulled toward what a typical backup does.`;
  const RAW = (per) => `Expected points added per ${per}, as is: the league average isn't subtracted, and small samples aren't pulled toward a backup.`;
  const IMP = (n) => `Points per game the player adds over a typical backup: how far the player's Value is above a backup's, times ${n} per game.`;
  const PV = {
    qb: { label: "Quarterbacks", min: (p) => (p.db_n || 0) >= 40, vol: ["40+ dropbacks", "Any dropbacks"], sort: "db_imp", cols: [
      ["db_n", "Dropbacks", 0, false, "Pass plays: throws, sacks, and scrambles."], ["db_val", "Value", 3, true, VAL("dropback", "dropbacks")], ["db_pp", "EPA/db", 2, true, RAW("dropback")],
      ["db_imp", "Impact", 2, true, IMP("dropbacks")], ["db_epa", "EPA", 1, true, "Total expected points added on the player's dropbacks."],
      ["pass_cmp", "Cmp", 0, false, "Completions."], ["pass_att", "Att", 0, false, "Pass attempts."], ["pass_yds", "Yds", 0, false, "Passing yards."],
      ["pass_td", "TD", 0, false, "Touchdown passes."], ["pass_int", "Int", 0, false, "Interceptions thrown."], ["sacked", "Sk", 0, false, "Times sacked."],
      ["rush_yds", "Rush yds", 0, false, "Rushing yards."]] },
    rb: { label: "Running backs", min: (p) => (p.rush_n || 0) >= 25, vol: ["25+ runs", "Any runs"], sort: "rush_imp", pos: ["RB", "FB"],
      grp: [["RB", "Running backs", ["RB"]], ["FB", "Fullbacks", ["FB"]]], cols: [
      ["rush_n", "Runs", 0, false, "Designed runs the player carried. Quarterback scrambles count as dropbacks instead."], ["rush_val", "Value", 3, true, VAL("run", "runs")], ["rush_pp", "EPA/run", 2, true, RAW("run")],
      ["rush_imp", "Impact", 2, true, IMP("runs")], ["rush_yds", "Yds", 0, false, "Rushing yards."], ["rush_td", "TD", 0, false, "Rushing touchdowns."],
      ["tgt_n", "Targets", 0, false, "Passes thrown to the player."], ["tgt_val", "Rec value", 3, true, "Expected points added per target, compared with the league average."],
      ["rec_yds", "Rec yds", 0, false, "Receiving yards."], ["fum_lost", "Fum", 0, false, "Fumbles lost."]] },
    rec: { label: "Receivers", min: (p) => (p.tgt_n || 0) >= 15, vol: ["15+ targets", "Any targets"], sort: "tgt_imp", pos: ["WR", "TE"],
      grp: [["WR", "Wide receivers", ["WR"]], ["TE", "Tight ends", ["TE"]]], cols: [
      ["tgt_n", "Targets", 0, false, "Passes thrown to the player."], ["tgt_val", "Value", 3, true, VAL("target", "targets")], ["tgt_pp", "EPA/tgt", 2, true, RAW("target")], ["tgt_imp", "Impact", 2, true, IMP("targets")],
      ["rec", "Rec", 0, false, "Catches."], ["rec_yds", "Yds", 0, false, "Receiving yards."], ["rec_td", "TD", 0, false, "Receiving touchdowns."],
      ["tgt_epa", "EPA", 1, true, "Total expected points added on passes thrown to the player."]] },
    def: { label: "Defense", min: (p) => (p.def_g || 0) >= 3, vol: ["3+ games on D", "Any games on D"], sort: "def_imp", def: true,
      grp: [["DL", "Defensive line", ["DE", "DT", "NT", "DL", "EDGE"]], ["LB", "Linebackers", ["LB", "OLB", "ILB", "MLB"]], ["DB", "Defensive backs", ["CB", "S", "SS", "FS", "DB", "SAF", "NB"]]], cols: [
      ["def_val", "Value", 2, true, "Points per game from the plays the player is credited with: sacks, interceptions, forced fumbles, pass breakups, QB hits, and a quarter credit for tackles that stop a play. Until the player has enough games, it's pulled toward a below-average regular."],
      ["def_imp", "Impact", 2, true, "The player's Value minus what a below-average regular at the same position makes (defensive line, linebacker, or defensive back), in points per game."],
      ["def_epa", "EPA", 1, true, "Total points credited for the plays the player made."], ["tackles", "Tkl", 0, false, "Tackles."], ["sacks", "Sacks", 1, false, "Sacks."],
      ["tfl", "TFL", 0, false, "Tackles for loss: stops behind the line of scrimmage."], ["qb_hits", "QB hits", 0, false, "Hits on the quarterback while throwing."],
      ["ints", "Int", 0, false, "Interceptions."], ["pd", "PD", 0, false, "Passes defended: breakups and interceptions."], ["def_td", "TD", 0, false, "Defensive touchdowns."]] },
    k: { label: "Kickers", min: (p) => (p.fga || 0) + (p.xpa || 0) > 0, sort: "fgm", cols: [["fgm", "FGM", 0, false, "Field goals made."], ["fga", "FGA", 0, false, "Field goals attempted."],
      ["xpm", "XPM", 0, false, "Extra points made."], ["xpa", "XPA", 0, false, "Extra points attempted."]] },
  };
  // definitions by field, for the player page's season tables
  const PDEF = Object.assign(Object.fromEntries(Object.values(PV).flatMap((v) => v.cols.map((c) => [c[0], c[4]]))), {
    rush_att: "Rushing attempts.", targets: "Passes thrown to the player.",
    rush_rel: "Expected points added per run, compared with that season's league average. It isn't pulled toward a backup.",
    tgt_rel: "Expected points added per target, compared with that season's league average. It isn't pulled toward a backup." });
  // Filters. By default each tab shows players with enough plays for a steady number (40+ dropbacks, say). A team link
  // shows the whole roster instead. The position menu is per tab, so it resets when the tab changes.
  const PF_DEF = { team: "", conf: "", q: "", everyone: false, gmin: 0, grp: "" };
  const PF = { view: "qb", sort: "db_imp", dir: -1, limit: 100, ...PF_DEF };
  async function viewPlayers(_, params) {
    const [d] = await Promise.all([get("players.json"), teams()]);
    // raw EPA per play in each role, next to Value (which is vs average and shrunk)
    for (const p of d.players) for (const r of ["db", "rush", "tgt"]) if (p[`${r}_n`] > 0 && isNum(p[`${r}_epa`])) p[`${r}_pp`] = p[`${r}_epa`] / p[`${r}_n`];
    if (params.has("team")) { PF.team = params.get("team"); if (PF.team) { PF.everyone = true; PF.gmin = 0; PF.conf = ""; } }  // "?team=" clears it
    const gmax = Math.max(0, ...d.players.map((p) => p.g || 0));
    // A team link (#/players?team=X) opens that team's list: its own heading and no long intro, so the table is the
    // first thing on a phone screen.
    const tv = params.get("team");
    app.innerHTML = `
      <div class="page-head"><div>${tv ? `<h1>${esc(tv)} players</h1>
        <p class="sub">${d.season} season. <a href="#/team/${slugify(tv)}">Team page</a> · <a href="#/players?team=">All players</a></p></div></div>` : `<h1>Players</h1>
        <p class="sub">${d.season} season.</p></div>${art("neural")}</div>
      <div class="card defs"><dl>
        <div class="def"><dt>EPA</dt><dd>Expected points added: how much a play changes the points a team can expect to score.</dd></div>
        <div class="def"><dt>Value</dt><dd id="kval"></dd></div>
        <div class="def"><dt>Impact</dt><dd id="kimp"></dd></div></dl>
        <details><summary>How Value and Impact work</summary>
          <p>EPA goes to the passer on dropbacks, the ball carrier on designed runs, and the receiver on targets. Until a player has enough plays, Value is pulled toward what a typical backup does.</p>
          <p>A backup quarterback sits around −0.08 per dropback. A starter at +0.10 gains 0.18 points on each one, so 40 dropbacks a game is an Impact of about 7 points.</p>
          <p>A player who's great on a few plays a game has a high Value and a small Impact. A quarterback a bit below average can still have a positive Impact, because the backup would be worse.</p>
          <p>Defenders get credit for sacks, interceptions, forced fumbles, pass breakups, and QB hits, plus a quarter credit for tackles that stop a play. Play-by-play can't see coverage or blocking, so rarely targeted cornerbacks and linemen who draw double teams rate low.${CFB ? " College play text names tacklers only from 2025." : ""}</p>
          <p>Offensive linemen get box-score lines only.</p>
        </details></div>`}
      <div class="controls">${seg("pview", Object.entries(PV).map(([k, v]) => [k, v.label]), PF.view)}</div>
      <div class="controls filters">
        <input type="search" id="pq" placeholder="Search players…" value="${esc(PF.q)}" aria-label="Search players">
        ${confSelect("pconf", PF.conf, RATINGS.teams, CFB ? "All conferences" : "All divisions")}
        <select id="pteam" aria-label="Team"></select>
        <select id="pgrp" aria-label="Position"></select>
        <select id="pvol" aria-label="Minimum plays"></select>
        <select id="pgmin" aria-label="Minimum games played">${[0, 2, 4, 6, 8, 10, 12, 14, 16].filter((g) => g <= Math.max(gmax, PF.gmin)).map((g) => `<option value="${g}" ${g === PF.gmin ? "selected" : ""}>${g ? `${g}+ games` : "Any games"}</option>`).join("")}</select>
        <span class="fsum"><button type="button" class="chip" id="preset" hidden>Reset filters</button><span id="pcount" class="small muted"></span></span>
      </div>
      <div class="card flush tbl-wrap"><table id="ptbl" class="players-table"></table></div>
      <div id="pmore" style="margin-top:10px"></div>`;
    // The key's Value and Impact rows follow the tab: defenders are measured per game, everyone else per play.
    const setKey = () => {
      const def = PF.view === "def", kv = $("#kval"), ki = $("#kimp");
      if (!kv) return;
      kv.textContent = def ? "Points per game from the plays a defender is credited with." : "A player's EPA per play above the league average. 0 is average.";
      ki.textContent = def ? "Value above a below-average regular at the same position, in points per game." : "Points per game a player adds over a typical backup: Value above a backup's, times plays per game.";
    };
    // The position and minimum-plays menus follow the tab; a tab without either hides it.
    const tabMenus = () => {
      const V = PV[PF.view];
      $("#pgrp").hidden = !V.grp;
      $("#pgrp").innerHTML = V.grp ? `<option value="">All positions</option>${V.grp.map(([k, l]) => `<option value="${k}" ${k === PF.grp ? "selected" : ""}>${l}</option>`).join("")}` : "";
      $("#pvol").hidden = !V.vol;
      $("#pvol").innerHTML = V.vol ? `<option value="0" ${PF.everyone ? "" : "selected"}>${V.vol[0]}</option><option value="1" ${PF.everyone ? "selected" : ""}>${V.vol[1]}</option>` : "";
    };
    // The team menu lists only the chosen conference's teams.
    const teamOpts = () => {
      const ts = RATINGS.teams.filter((t) => inConf(t, PF.conf)).map((t) => t.team).sort();
      if (PF.team && !ts.includes(PF.team)) PF.team = "";
      $("#pteam").innerHTML = `<option value="">All teams</option>${ts.map((t) => `<option ${t === PF.team ? "selected" : ""}>${esc(t)}</option>`).join("")}`;
    };
    setKey(); tabMenus(); teamOpts();
    const redraw = () => { PF.limit = 100; drawPlayers(d); };
    onSeg("pview", (v) => { PF.view = v; PF.sort = PV[v].sort; PF.dir = -1; PF.grp = ""; setKey(); tabMenus(); redraw(); });
    $("#pgrp").addEventListener("change", (e) => { PF.grp = e.target.value; redraw(); });
    $("#pconf").addEventListener("change", (e) => { PF.conf = e.target.value; teamOpts(); redraw(); });
    // Picking a team shows its whole roster: the plays and games cutoffs drop to none.
    $("#pteam").addEventListener("change", (e) => {
      PF.team = e.target.value;
      if (PF.team) { PF.everyone = true; PF.gmin = 0; $("#pvol").value = "1"; $("#pgmin").value = "0"; }
      redraw();
    });
    $("#pvol").addEventListener("change", (e) => { PF.everyone = e.target.value === "1"; redraw(); });
    $("#pgmin").addEventListener("change", (e) => { PF.gmin = Number(e.target.value); redraw(); });
    $("#pq").addEventListener("input", (e) => { PF.q = e.target.value; redraw(); });
    $("#preset").addEventListener("click", () => {
      Object.assign(PF, PF_DEF);
      // a team's own list goes back to the league-wide page
      if (location.hash.includes("team=")) { location.hash = "#/players?team="; return; }
      $("#pq").value = ""; $("#pconf").value = ""; $("#pgmin").value = "0";
      tabMenus(); teamOpts(); redraw();
    });
    drawPlayers(d);
  }
  function drawPlayers(d) {
    const V = PV[PF.view], q = PF.q.toLowerCase();
    const isDef = (p) => !["QB", "RB", "FB", "WR", "TE", "K", "PK", "P", "OT", "G", "C", "OL", "T"].includes(p.pos);
    const grp = V.grp && PF.grp ? (V.grp.find((g) => g[0] === PF.grp) || [])[2] : null;
    let rows = d.players.filter((p) => (!PF.team || p.team === PF.team) && (!PF.conf || inConf(TEAMS[p.team] || {}, PF.conf))
      && (!q || p.name.toLowerCase().includes(q)) && (PF.everyone || !V.vol || V.min(p)) && (p.g || 0) >= PF.gmin
      && (!V.pos || V.pos.includes(p.pos)) && (!V.def || isDef(p)) && (PF.view !== "k" || ["K", "PK"].includes(p.pos))
      && (!grp || grp.includes(p.pos)));
    if (PF.view === "k") rows = rows.filter(V.min);  // kickers with an attempt
    // A menu set away from its default is tinted, and Reset shows, so a filter that hides players is never invisible.
    const off = Object.keys(PF_DEF).filter((k) => PF[k] !== PF_DEF[k]);
    [["#pconf", "conf"], ["#pteam", "team"], ["#pgrp", "grp"], ["#pvol", "everyone"], ["#pgmin", "gmin"]].forEach(([id, k]) => $(id).classList.toggle("set", off.includes(k)));
    $("#preset").hidden = !off.length;
    const cols = [{ k: "_n", label: "#", cls: "rownum", nosort: true, title: "Row number in the current sort.", fmt: (p, i) => i + 1 },
      { k: "name", label: "Player", cls: "l", asc: true, fmt: (p) => playerLink(p) },
      { k: "team", label: "Team", cls: "l", asc: true, fmt: (p) => teamLink(p.team) }, { k: "pos", label: "Pos", cls: "faint", asc: true, title: "Position." },
      { k: "g", label: "G", title: "Games played." }];
    V.cols.forEach(([k, label, dg, signed, title]) => {
      const dist = rows.map((r) => r[k]).filter(isNum);
      cols.push({ k, label, title, fmt: (p) => !isNum(p[k]) ? `<span class="faint">–</span>` : signed ? `<span class="heat" style="${heat(pctRank(dist, p[k]))}">${sgn(p[k], dg)}</span>` : fmt(p[k], dg) });
    });
    const n = rows.length;
    sortTable($("#ptbl"), rows, cols, { ...PF, set sort(v) { PF.sort = v; }, get sort() { return PF.sort; }, set dir(v) { PF.dir = v; }, get dir() { return PF.dir; } }, () => drawPlayers(d));
    if (!n) $("#ptbl tbody").innerHTML = `<tr><td colspan="${cols.length}" class="l faint">No players match.</td></tr>`;
    $("#pcount").textContent = `${n.toLocaleString()} ${n === 1 ? "player" : "players"}`;
    const shown = Math.min(n, PF.limit);
    $("#pmore").innerHTML = n > shown ? `<span class="small muted">Showing ${shown} of ${n.toLocaleString()} players.</span> <button class="chip" id="pm1">Show 200 more</button> <button class="chip" id="pm2">Show all</button>` : "";
    if (n > shown) {
      $("#pm1").addEventListener("click", () => { PF.limit += 200; drawPlayers(d); });
      $("#pm2").addEventListener("click", () => { PF.limit = n; drawPlayers(d); });
    }
  }

  async function viewPlayer(teamSlug, _, pid) {
    const d = await get(`players/${teamSlug}.json`);
    const p = d.players[pid];
    if (!p) { app.innerHTML = `<div class="card">Player not found on this roster. <a href="#/players">All players</a></div>`; return; }
    const cur = (await get("players.json")).players.find((x) => x.id === pid);
    const team = TEAMS[d.team];
    const bio = [p.pos, p.jersey ? `#${p.jersey}` : null, p.height, p.weight, isNum(p.age) ? `age ${p.age}` : null, isNum(p.exp) ? `${p.exp ? p.exp + " yrs" : "rookie"}` : null, p.college].filter(Boolean).map(esc).join(" · ");
    const C = p.career;
    const has = (k) => C.some((r) => isNum(r[k]));
    const block = (title, keys) => {
      const ks = keys.filter(([k]) => has(k));
      if (!ks.length) return "";
      const rows = C.filter((r) => ks.some(([k]) => isNum(r[k])));
      return `<div class="section card flush"><div style="padding:16px 20px 6px"><h2>${title}</h2></div><div class="tbl-wrap"><table class="career"><thead><tr><th class="l nosort">Season</th><th class="l nosort">Team</th><th class="nosort">G</th>${ks.map(([k, l, , t]) => `<th class="nosort" title="${esc(t || PDEF[k] || "")}">${l}</th>`).join("")}</tr></thead>
        <tbody>${rows.map((r) => `<tr><td class="l">${r.season}</td><td class="l">${TEAMS[r.team] ? teamLink(r.team) : esc(r.team || "")}</td><td>${r.g}</td>${ks.map(([k, , dg]) => `<td class="num">${dg === "s" ? sgn(r[k], 3) : fmt(r[k], dg)}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div>`;
    };
    const tiles = cur ? ["db", "rush", "tgt"].filter((k) => cur[k + "_n"]).map((k) => `<div class="tile"><span class="k">${{ db: "Per dropback", rush: "Per run", tgt: "Per target" }[k]}</span><span class="v num">${sgn(cur[k + "_val"], 3)}</span><span class="r">${cur[k + "_n"]} plays · ${sgn(cur[k + "_imp"], 2)} pts/g</span></div>`).join("") : "";
    const dtile = cur && isNum(cur.def_val) ? `<div class="tile"><span class="k">Defense, per game</span><span class="v num">${fmt(cur.def_val, 2)}</span><span class="r">${cur.def_g} games · ${sgn(cur.def_imp, 2)} pts/g vs replacement</span></div>` : "";
    app.innerHTML = `
      <div class="card"><div class="team-hero">${p.headshot ? `<img class="logo lg" style="border-radius:50%;object-fit:cover;background:var(--surface-2)" src="${esc(p.headshot)}" alt="" onerror="this.style.visibility='hidden'">` : logo(team, "lg")}
        <div class="meta"><h1>${esc(p.name)}</h1><div class="badges">${teamLink(d.team, team)}<span class="muted small">${bio}</span>${p.status && p.status !== "Active" ? `<span class="pill bad">${esc(p.status)}</span>` : ""}</div></div></div></div>
      ${tiles ? `<div class="section tiles">${tiles}</div><p class="note">${RATINGS.season} value: EPA per play above the league average, shrunk toward a typical backup.</p>` : ""}
      ${dtile ? `<div class="section tiles">${dtile}</div><p class="note">${RATINGS.season} value: EPA credited per game for the plays the player made (sacks, interceptions, forced fumbles, breakups, QB hits, a quarter credit for stops), shrunk toward a below-average regular. It can't see coverage or blocking.</p>` : ""}
      ${block("Passing", [["pass_cmp", "Cmp", 0], ["pass_att", "Att", 0], ["pass_yds", "Yds", 0], ["pass_td", "TD", 0], ["pass_int", "Int", 0], ["sacked", "Sk", 0], ["db_n", "Dropbacks", 0], ["db_rel", "EPA/db vs avg", "s", "Expected points added per dropback, compared with that season's league average. It isn't pulled toward a backup."]])}
      ${block("Rushing", [["rush_att", "Att", 0], ["rush_yds", "Yds", 0], ["rush_td", "TD", 0], ["rush_rel", "EPA/run vs avg", "s"]])}
      ${block("Receiving", [["targets", "Tgt", 0], ["rec", "Rec", 0], ["rec_yds", "Yds", 0], ["rec_td", "TD", 0], ["tgt_rel", "EPA/tgt vs avg", "s"]])}
      ${block("Defense", [["tackles", "Tkl", 0], ["sacks", "Sacks", 1], ["tfl", "TFL", 0], ["ints", "Int", 0], ["pd", "PD", 0], ["def_epa", "EPA", 1, "Total points credited for the plays the player made."], ["def_pg", "EPA/g", 2, "Points credited per game, counting only games whose play-by-play names the tacklers."]])}
      ${block("Kicking", [["fgm", "FGM", 0], ["fga", "FGA", 0]])}
      <p class="note">Box scores since 2008; EPA from play-by-play (player names in play text from 2009).</p>`;
  }

  // ================================================================ PLAYOFFS
  const SEEDC = ["#1c5cab", "#2a78d6", "#5598e6", "#86b6ef", "#e79a70", "#eb6834", "#c4521f"];
  const SEEDC12 = ["#163f78", "#1c5cab", "#2a78d6", "#5598e6", "#86b6ef", "#a9cbf4", "#c3dbf7", "#dbe9fa", "#f3c7ae", "#e79a70", "#eb6834", "#c4521f"];
  async function viewCFP(d, params) {
    const by = params.get("by") || "top";
    const T = Object.fromEntries(d.teams.map((t) => [t.team, t]));
    const header = `<tr><th class="l nosort">Team</th><th class="nosort l hide-sm" title="Conference.">Conf</th><th class="nosort" title="Wins and losses.">W-L</th><th class="nosort" title="The committee's latest ranking.">CFP</th>
      <th class="nosort" title="Projected wins before bowls, conference title game included. The small numbers are the 10th to 90th percentile.">Proj. W</th><th class="nosort l hide-sm" title="Chance of each seed, in order from the 1 seed (dark blue) to the 12 seed (orange).">Seed odds</th>
      <th class="nosort" title="Chance to win the conference.">Conf.</th><th class="nosort" title="Chance to make the 12-team playoff.">Playoff</th><th class="nosort hide-sm" title="Chance of a top-four seed and a first-round bye.">Bye</th><th class="nosort hide-sm" title="Chance to reach the quarterfinals.">QF</th>
      <th class="nosort hide-sm" title="Chance to reach the semifinals.">SF</th><th class="nosort" title="Chance to reach the title game.">Final</th><th class="nosort" title="Chance to win the national title.">Win</th></tr>`;
    const row = (t) => `<tr><td class="l">${teamLink(t.team)}</td><td class="l hide-sm faint small">${esc(t.conf || "")}</td><td class="faint">${rec(t)}</td><td>${isNum(t.rank_cfp) ? t.rank_cfp : `<span class="faint">–</span>`}</td>
      <td class="num">${fmt(t.proj_w)} <span class="faint small">${t.w_lo}–${t.w_hi}</span></td>
      <td class="l hide-sm"><div class="seedbar" title="${t.seeds.map((p, i) => `${i + 1}: ${pct(p)}`).join(" · ")}">${t.seeds.map((p, i) => `<i style="width:${p * 100}%;background:${SEEDC12[i]}"></i>`).join("")}</div></td>
      ${["p_conf", "p_cfp", "p_bye", "p_qf", "p_sf", "p_final", "p_champ"].map((k, i) => `<td class="num ${[2, 3, 4].includes(i) ? "hide-sm" : ""}"><span class="heat" style="${heat(t[k] > 0 ? 0.5 + t[k] / 2 : null)}">${pct(t[k], k === "p_champ" ? 1 : 0)}</span></td>`).join("")}</tr>`;
    const sortT = (a, b) => b.p_cfp - a.p_cfp || b.p_conf - a.p_conf || b.power - a.power;
    let tables;
    if (by === "conf") {
      const confs = [...new Set(d.teams.map((t) => t.conf))].sort((a, b) => (a === "Independent") - (b === "Independent") || a.localeCompare(b));
      tables = confs.map((c) => `<div class="section card flush"><div style="padding:14px 20px 4px"><h2>${esc(c)}</h2></div><div class="tbl-wrap"><table><thead>${header}</thead><tbody>${d.teams.filter((t) => t.conf === c).sort(sortT).map(row).join("")}</tbody></table></div></div>`).join("");
    } else {
      const top = d.teams.slice().sort(sortT).filter((t, i) => i < 25 || t.p_cfp >= 0.005);
      tables = `<div class="section card flush"><div style="padding:14px 20px 4px"><h2>Contenders</h2></div><div class="tbl-wrap"><table><thead>${header}</thead><tbody>${top.map(row).join("")}</tbody></table></div></div>`;
    }
    const seedRow = (n, i) => `<div class="seedrow"><span class="seed">${i + 1}</span><span>${teamLink(n)}</span><span class="faint small">${T[n] ? rec(T[n]) : ""}${T[n] && isNum(T[n].rank_cfp) ? ` · CFP #${T[n].rank_cfp}` : ""}${i < 4 ? " · bye" : i < 8 ? " · hosts" : ""}</span></div>`;
    const today = `<div class="grid g2"><div class="card"><h2>Seeds 1–6</h2><div class="seedlist">${d.today.slice(0, 6).map(seedRow).join("")}</div></div>
      <div class="card"><h2>Seeds 7–12</h2><div class="seedlist">${d.today.slice(6).map((n, i) => seedRow(n, i + 6)).join("")}</div></div></div>`;
    const post = d.post.length ? `<div class="section card"><h2>Playoff games</h2><div class="tbl-wrap"><table><tbody>${d.post.map((g) => `<tr><td class="l faint">${esc(g.round.replace("CFP ", ""))}</td><td class="l">${TEAMS[g.away] ? teamLink(g.away) : esc(g.away || "TBD")}</td><td>${isNum(g.away_pts) ? `${g.away_pts}-${g.home_pts}` : "vs"}</td><td class="l">${TEAMS[g.home] ? teamLink(g.home) : esc(g.home || "TBD")}</td><td class="faint small hide-sm">${esc((g.note || "").replace(/^College Football Playoff /, ""))}</td><td class="faint">${dateFmt(g.date)}</td></tr>`).join("")}</tbody></table></div></div>` : "";
    app.innerHTML = `
      <div class="page-head"><div><h1>College Football Playoff odds</h1>
        <p class="sub">${d.season} season, ${d.n_sims.toLocaleString()} simulations. The rest of the FBS season is played out with the game model, conference title games included. Each simulated season also nudges every team's strength by a random amount, sized by how unsure the ratings are. A resume score stands in for the committee: Power minus ${fmt(d.loss_pts, 2)} points per loss, the penalty that best matches ${d.ranking ? `the committee's latest ranking (${esc(d.ranking)})` : "how committees have ranked teams"}. The five best conference champions get in, and the next seven best teams fill the field. Teams are seeded in order, and the top four get byes. ${d.official ? "The bracket below is the real one." : ""}</p></div>${art("arc")}</div>
      <div class="controls">${seg("by", [["top", "Contenders"], ["conf", "By conference"]], by)}</div>
      ${post}
      <div class="section"><h3>${d.official ? "The field" : "If the season ended today"}</h3>${today}</div>
      ${tables}
      <p class="note">Seed odds: darkest blue = the top four seeds (byes), lighter blue = first-round hosts (5–8), and orange = 9–12. Conf. = wins the conference. The FCS playoff isn't simulated.</p>`;
    onSeg("by", (v) => { location.hash = `#/playoffs?by=${v}`; });
  }
  async function viewPlayoffs(_, params) {
    const d = await get("playoffs.json");
    if (d.format === "cfp") return viewCFP(d, params);
    const by = params.get("by") || "conf";
    const T = Object.fromEntries(d.teams.map((t) => [t.team, t]));
    const header = `<tr><th class="l nosort">Team</th><th class="nosort" title="Wins and losses.">W-L</th><th class="nosort" title="Projected regular-season wins. The small numbers are the 10th to 90th percentile.">Proj. W</th><th class="nosort l hide-sm" title="Chance of each seed, in order from the 1 seed (dark blue) to the 7 seed (orange).">Seed odds</th>
      <th class="nosort" title="Chance to make the playoffs.">Playoffs</th><th class="nosort" title="Chance to win the division.">Division</th><th class="nosort hide-sm" title="Chance of the 1 seed, the only bye.">1 seed</th><th class="nosort hide-sm" title="Chance to reach the divisional round.">Div. round</th><th class="nosort hide-sm" title="Chance to reach the conference title game.">Conf. game</th><th class="nosort" title="Chance to reach the Super Bowl.">Super Bowl</th><th class="nosort" title="Chance to win the Super Bowl.">Win</th></tr>`;
    const row = (t) => `<tr><td class="l">${teamLink(t.team)}</td><td class="faint">${rec(t)}</td><td class="num">${fmt(t.proj_w)} <span class="faint small">${t.w_lo}–${t.w_hi}</span></td>
      <td class="l hide-sm"><div class="seedbar" title="${t.seeds.map((p, i) => `${i + 1}: ${pct(p)}`).join(" · ")}">${t.seeds.map((p, i) => `<i style="width:${p * 100}%;background:${SEEDC[i]}"></i>`).join("")}</div></td>
      ${["p_playoffs", "p_div", "p_bye", "p_r_div", "p_r_conf", "p_r_sb", "p_champ"].map((k, i) => `<td class="num ${[2, 3, 4].includes(i) ? "hide-sm" : ""}"><span class="heat" style="${heat(t[k] > 0 ? 0.5 + t[k] / 2 : null)}">${pct(t[k], k === "p_champ" ? 1 : 0)}</span></td>`).join("")}</tr>`;
    const groups = by === "div" ? Object.entries(d.divisions) : [["AFC", d.teams.filter((t) => t.conf === "AFC").map((t) => t.team)], ["NFC", d.teams.filter((t) => t.conf === "NFC").map((t) => t.team)]];
    const tables = groups.map(([g, names]) => {
      const rows = names.map((n) => T[n]).sort((a, b) => b.p_playoffs - a.p_playoffs || b.proj_w - a.proj_w);
      return `<div class="section card flush"><div style="padding:14px 20px 4px"><h2>${esc(g)}</h2></div><div class="tbl-wrap"><table><thead>${header}</thead><tbody>${rows.map(row).join("")}</tbody></table></div></div>`;
    }).join("");
    const today = Object.entries(d.today).map(([c, lst]) => `<div class="card"><h2>${c}</h2><div class="seedlist">${lst.map((n, i) => `<div class="seedrow"><span class="seed">${i + 1}</span><span>${teamLink(n)}</span><span class="faint small">${rec(T[n])}${i === 0 ? " · bye" : ""}</span></div>`).join("")}</div></div>`).join("");
    const post = d.post.length ? `<div class="section card"><h2>Postseason</h2><div class="tbl-wrap"><table><tbody>${d.post.map((g) => `<tr><td class="l faint">${esc(g.round)}</td><td class="l">${teamLink(g.away)}</td><td>${isNum(g.away_pts) ? `${g.away_pts}-${g.home_pts}` : "@"}</td><td class="l">${teamLink(g.home)}</td><td class="faint">${dateFmt(g.date)}</td></tr>`).join("")}</tbody></table></div></div>` : "";
    app.innerHTML = `
      <div class="page-head"><div><h1>Playoff odds</h1>
        <p class="sub">${d.season} season, ${d.n_sims.toLocaleString()} simulations. The rest of the regular season is played out with the game model. Each simulated season also nudges every team's strength by a random amount, sized by how unsure the ratings are. Division winners get the top four seeds in each conference, then come ${d.n_seeds - 4} wild cards. The higher seed hosts until the Super Bowl. ${d.official ? "Seeds are the official ones." : "Ties go to head-to-head, then division or conference record, then a coin flip."}</p></div>${art("arc")}</div>
      <div class="controls">${seg("by", [["conf", "By conference"], ["div", "By division"]], by)}</div>
      ${post}
      <div class="section"><h3>If the season ended today</h3><div class="grid g2">${today}</div></div>
      ${tables}
      <p class="note">Seed odds: darker blue = division winners (1–4) and orange = wild cards (5–${d.n_seeds}). Div. round = reached the divisional round (the 1 seed gets there with its bye).</p>`;
    onSeg("by", (v) => { location.hash = `#/playoffs?by=${v}`; });
  }

  // ================================================================ PROSPECTS (college: the NFL draft)
  const XF = { q: "", pos: "", cls: "", view: "draft", sort: "board", dir: 1, limit: 60 };
  const XOPEN = new Set();
  const XPOS = { QB: "Quarterbacks", RB: "Running backs", WR: "Receivers", TE: "Tight ends", DL: "Defensive line", LB: "Linebackers", DB: "Defensive backs", ST: "Specialists" };
  const statLine = (p) => {
    const s = p.stats || {}, n = (k, l, d = 0) => (isNum(s[k]) ? `${fmt(s[k], d)} ${l}` : null);
    const parts = { QB: [n("pass_yds", "pass yds"), n("pass_td", "TD"), n("pass_int", "INT"), n("rush_yds", "rush yds")],
      RB: [n("rush_yds", "rush yds"), n("rush_td", "TD"), n("rec", "rec"), n("rec_yds", "rec yds")],
      WR: [n("rec", "rec"), n("rec_yds", "yds"), n("rec_td", "TD")], TE: [n("rec", "rec"), n("rec_yds", "yds"), n("rec_td", "TD")],
      DL: [n("tackles", "tkl"), n("tfl", "TFL", 1), n("sacks", "sacks", 1), n("pd", "PD")], LB: [n("tackles", "tkl"), n("tfl", "TFL", 1), n("sacks", "sacks", 1), n("ints", "INT")],
      DB: [n("tackles", "tkl"), n("pd", "PD"), n("ints", "INT")], ST: [n("tackles", "tkl")] }[p.pos] || [];
    return parts.filter(Boolean).join(" · ");
  };
  const XV = {
    draft: [["p10", "Top 10", "pct", "Chance of going in the top 10"], ["p32", "1st round", "pct", "Chance of going in the first round"],
      ["p100", "Top 100", "pct", "Chance of going in the top 100 (about three rounds)"], ["p300", "Drafted", "pct", "Chance of being drafted at all this spring"],
      ["espn", "Expert", "rank", "An expert big board's overall rank, where it has one (a benchmark, not a model input)"], ["comps", "Drafted comps", "comps", "Past drafted players at the same position with the closest college profile"]],
    nfl: [["p_success", "NFL regular", "pct", "Chance of a box-score line in half the team's games over the first four NFL seasons"], ["exp_g", "Exp. games", 1, "Expected NFL games with a box-score line in the first four seasons"],
      ["p300", "Drafted", "pct"], ["comps", "Drafted comps", "comps"]],
    stats: [["g", "G", 0], ["line", "Season", "line"], ["sh_main", "Main share", "share", "The player's share of the team's main job at that position: passing yards, carries, targets, sacks, tackles, or passes defensed"],
      ["best_imp", "EPA impact", 2, "Points per game above a typical backup in the player's main role (offense)"], ["team_net", "Team", 1, "Team strength: adjusted points per game, offense minus defense"]],
  };
  async function viewProspects() {
    if (!CFB) { app.innerHTML = `<div class="card">Prospects are on the <a href="../cfb/#/prospects">college side</a>.</div>`; return; }
    const d = await get("prospects.json", true);
    if (!d) { app.innerHTML = `<div class="card">No prospect board yet. The daily pipeline may not have run.</div>`; return; }
    const P = d.players;
    // the two top-10 boards: title, note, column labels, ten rows (13 rows each, which the CSS lines up side by side)
    const top = (key, title, note, head, show, keep = () => true, cls = "lb-row") => `<div class="card"><h2>${title}</h2><p class="note" style="margin-top:-4px">${note}</p>
        ${head}${P.filter(keep).sort((a, b) => key === "board" ? a.board - b.board : b[key] - a[key]).slice(0, 10).map((p, i) => `
        <div class="odds-row ${cls} linkrow"><span class="faint num">${i + 1}</span>
          <span class="teamcell" style="font-weight:500">${logo(TEAMS[p.team])}<span class="nm lb-nm">${playerLink(p, null, "stretch")}<span class="faint small">${esc(p.bio_pos || p.pos)} · ${esc(p.cls || "")} · ${esc(p.team || "")}</span></span></span>
          ${show(p)}</div>`).join("")}</div>`;
    const tierCells = (p) => [p.p10, p.p32, p.p100].map((v, i) => `<span class="num db-p${i === 2 ? " lead" : ""}">${pct(v)}</span>`).join("");
    const tierHead = `<div class="odds-row db-row db-head pros-head"><span></span><span></span><span>Top 10</span><span>1st rd</span><span>Top 100</span></div>`;
    const nflHead = `<div class="odds-row lb-row pros-head"><span class="span">Chance of becoming an NFL regular</span></div>`;
    app.innerHTML = `
      <div class="page-head"><div><h1>${d.draft_year} NFL Draft Prospects</h1>
        <p class="sub">Two models, built on every Division I player-season since 2008. The draft model predicts where college players get picked next spring. The NFL model predicts who becomes an NFL regular, meaning the player shows up in the box score in at least half the team's games over the first ${d.window} seasons. Both are tested on drafts they never saw. The board uses stats only, so it's ready early in the season. An expert big board set after the combine orders the top picks better (see below). Offensive linemen have no individual stats, so they aren't on the board.</p></div>${art("neural")}</div>
      <div class="grid g2 pros-pair">${top("board", "Projected draft order", "Ranked by the chance a player is drafted and how high the player would go. Columns: chance of going in each range.", tierHead, tierCells, undefined, "db-row")}
        ${top("p_success", "Best NFL bets", `Among players eligible for the ${d.draft_year} draft. A regular has a box-score line in half the team's games over the first ${d.window} NFL seasons.`, nflHead,
              (p) => `<span class="lb-bar"></span><span class="num" style="text-align:right;font-weight:600">${pct(p.p_success)}</span>`, (p) => p.eligible !== false)}</div>
      <div class="section controls">
        <input type="search" id="xq" placeholder="Search prospects or schools…" style="width:230px" value="${esc(XF.q)}" aria-label="Search prospects">
        <select id="xpos" aria-label="Position"><option value="">All positions</option>${Object.entries(XPOS).map(([k, v]) => `<option value="${k}" ${k === XF.pos ? "selected" : ""}>${v}</option>`).join("")}</select>
        <select id="xcls" aria-label="Class"><option value="">All classes</option>${["Fr", "So", "Jr", "Sr", "Gr"].map((c) => `<option ${c === XF.cls ? "selected" : ""}>${c}</option>`).join("")}</select>
        ${seg("xview", [["draft", "Draft"], ["nfl", "NFL"], ["stats", "Stats"]], XF.view)}
      </div>
      <div class="card flush tbl-wrap"><table id="xtbl" class="ratings-table"></table></div>
      <div id="xmore" style="margin-top:10px"></div>
      ${prospectMethod(d)}`;
    const redraw = () => { XF.limit = 60; drawProspects(P); };
    $("#xq").addEventListener("input", (e) => { XF.q = e.target.value; redraw(); });
    $("#xpos").addEventListener("change", (e) => { XF.pos = e.target.value; redraw(); });
    $("#xcls").addEventListener("change", (e) => { XF.cls = e.target.value; redraw(); });
    onSeg("xview", (v) => { XF.view = v; XF.sort = v === "nfl" ? "p_success" : "board"; XF.dir = v === "nfl" ? -1 : 1; redraw(); });
    drawProspects(P);
  }
  function drawProspects(P) {
    const cols = XV[XF.view], q = XF.q.toLowerCase();
    let rows = P.filter((p) => (!XF.pos || p.pos === XF.pos) && (!XF.cls || p.cls === XF.cls) && (!q || p.name.toLowerCase().includes(q) || String(p.team || "").toLowerCase().includes(q)));
    const k = XF.sort, dr = XF.dir;
    const v = (p) => (k === "espn" ? p.espn ?? 9999 : p[k]);
    rows.sort((a, b) => { const x = v(a), y = v(b); return typeof x === "string" || typeof y === "string" ? dr * String(x ?? "~").localeCompare(String(y ?? "~")) : dr * ((x ?? -1e9) - (y ?? -1e9)); });
    const n = rows.length, shown = rows.slice(0, XF.limit);
    const dist = {};
    cols.forEach(([c]) => (dist[c] = rows.map((p) => p[c]).filter(isNum)));
    const th = (key, label, title = "", cls = "") => `<th data-k="${key}" class="${cls} ${k === key ? "sorted" : ""}" title="${esc(title)}" scope="col">${label}${k === key ? (dr > 0 ? " ↑" : " ↓") : ""}</th>`;
    const head = `<thead><tr>${th("board", "Board", "Projected order among college players (draft model)", "rankcol")}${th("name", "Player", "", "l")}${th("team", "School", "", "l")}${cols.map(([c, l, f, t]) => ["comps", "line"].includes(f) ? `<th class="l nosort" title="${esc(t || "")}">${l}</th>` : th(c, l, t || "")).join("")}</tr></thead>`;
    const ncol = cols.length + 3;
    const body = shown.map((p) => {
      const cells = cols.map(([c, , f]) => {
        const x = p[c];
        if (f === "comps") return `<td class="l small wrap" style="min-width:200px">${(x || []).map((y) => `${esc(y.name)} <span class="faint">#${y.pick}</span>`).join(", ")}</td>`;
        if (f === "line") return `<td class="l small">${esc(statLine(p))}</td>`;
        if (f === "rank") return `<td class="num ${isNum(x) ? "" : "faint"}">${isNum(x) ? x : "–"}</td>`;
        if (f === "pct") return `<td><span class="heat num" style="background:color-mix(in srgb, var(--accent) ${Math.round(Math.min(1, x || 0) * 40)}%, transparent)">${x < 0.005 ? "<1%" : pct(x)}</span></td>`;
        if (f === "share") return `<td class="num">${isNum(x) ? pct(x) : "–"}</td>`;
        return `<td><span class="heat num" style="${heat(pctRank(dist[c], x))}">${c === "best_imp" || c === "team_net" ? sgn(x, f) : fmt(x, f)}</span></td>`;
      }).join("");
      // the name opens the player page; the rest of the row, or the arrow, opens the details below it
      const open = XOPEN.has(p.id);
      return `<tr class="xrow" data-id="${esc(p.id)}" title="Click for details. The name opens the player's stats page."><td class="rankcol">${p.board}</td>
        <td class="l">${playerLink(p)}<button type="button" class="xtog" aria-expanded="${open}" aria-label="${open ? "Hide" : "Show"} details for ${esc(p.name)}">${open ? "▾" : "▸"}</button>${p.eligible === false ? ` <span class="pill" title="Players can't be drafted until three years after high school">eligible ${p.elig_draft || "later"}</span>` : ""}<div class="small faint">${esc([p.bio_pos || p.pos, p.cls, p.ht, p.wt ? p.wt + " lbs" : null].filter(Boolean).join(" · "))}</div></td>
        <td class="l">${TEAMS[p.team] ? teamLink(p.team) : esc(p.team || "")}</td>${cells}</tr>`
        + (XOPEN.has(p.id) ? `<tr class="xdetail"><td colspan="${ncol}"><div class="xd">${prospectDetail(p)}</div></td></tr>` : "");
    }).join("");
    const tbl = $("#xtbl");
    tbl.innerHTML = head + `<tbody>${body || `<tr><td class="l faint" colspan="${ncol}">No prospects match.</td></tr>`}</tbody>`;
    sizeDetail();
    $$("tr.xrow", tbl).forEach((tr) => tr.addEventListener("click", (e) => {
      if (e.target.closest("a")) return;
      const id = tr.dataset.id, kb = !!e.target.closest(".xtog");
      if (XOPEN.has(id)) XOPEN.delete(id); else XOPEN.add(id);
      drawProspects(P);
      // the table is redrawn, so put keyboard focus back on the same arrow
      if (kb) { const b = $$("tr.xrow", tbl).find((r) => r.dataset.id === id); if (b) $(".xtog", b).focus(); }
    }));
    $$("th[data-k]", tbl).forEach((h) => h.addEventListener("click", () => {
      const key = h.dataset.k;
      if (XF.sort === key) XF.dir *= -1; else { XF.sort = key; XF.dir = ["board", "name", "team", "espn"].includes(key) ? 1 : -1; }
      drawProspects(P);
    }));
    $("#xmore").innerHTML = n > shown.length ? `<span class="small muted">Showing ${shown.length} of ${n} prospects.</span> <button class="chip" id="xm1">Show 100 more</button> <button class="chip" id="xm2">Show all</button>` : `<span class="small muted">${n} prospects.</span>`;
    if (n > shown.length) {
      $("#xm1").addEventListener("click", () => { XF.limit += 100; drawProspects(P); });
      $("#xm2").addEventListener("click", () => { XF.limit = n; drawProspects(P); });
    }
  }
  // the detail row spans the whole (wide) table; pin it to the visible width of the scroll box
  function sizeDetail() { const t = $("#xtbl"); if (t && t.parentElement) t.style.setProperty("--xw", t.parentElement.clientWidth + "px"); }
  window.addEventListener("resize", sizeDetail);
  function prospectDetail(p) {
    const tiers = [["Top 10", p.p10], ["1st round", p.p32], ["Top 100", p.p100], ["Drafted", p.p300]];
    const comps = (p.comps || []).map((c) => `<tr><td class="l">${esc(c.name)} <span class="faint small">${esc(c.team)} · ${c.season}</span></td><td class="num">#${c.pick}</td><td class="num">${isNum(c.nfl_g) ? c.nfl_g : `<span class="faint">–</span>`}</td></tr>`).join("");
    return `<p class="xd-link"><a href="${playerHref(p)}">${esc(p.name)}: season-by-season stats →</a></p><div class="grid g3" style="gap:18px">
      <div><h3>Draft range</h3>${tiers.map(([l, x]) => `<div class="odds-row"><span class="small">${l}</span><div class="pbar"><span style="width:${(100 * (x || 0)).toFixed(1)}%"></span></div><span class="num">${pct(x)}</span></div>`).join("")}
        <p class="note">${isNum(p.espn) ? `The expert big board ranks this player #${p.espn} overall.` : "Not on the expert big board yet."}</p></div>
      <div><h3>This season</h3><p class="small">${esc(statLine(p)) || "–"}</p><p class="note">${p.g} games · ${isNum(p.sh_main) ? `${pct(p.sh_main)} of the team's main job at that position` : ""}${isNum(p.best_imp) ? ` · EPA impact ${sgn(p.best_imp, 2)} pts/game` : ""}</p>
        <p class="note">NFL regular: <b>${pct(p.p_success)}</b> · expected NFL games in four seasons: ${fmt(p.exp_g, 0)}</p></div>
      <div><h3>Drafted comps</h3><p class="note" style="margin:-2px 0 8px">Past drafted players at the same position with the closest final college season (size, age, team, share of the job, efficiency).</p>
        <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Player</th><th class="nosort">Pick</th><th class="nosort" title="NFL games with a box-score line in the first four seasons">NFL g</th></tr></thead><tbody>${comps || `<tr><td class="l faint" colspan="3">No comps.</td></tr>`}</tbody></table></div></div></div>`;
  }
  function prospectMethod(d) {
    const bt = d.backtest;
    if (!bt) return "";
    const D = bt.draft, S = bt.success;
    const best = (vals, low = false) => { const v = vals.map((x) => (isNum(x) ? x : low ? 1e9 : -1e9)); return v.indexOf(low ? Math.min(...v) : Math.max(...v)); };
    const row = (lab, vals, d2, low = false) => { const b = best(vals, low); return `<tr><td class="l">${lab}</td>${vals.map((x, i) => `<td class="num ${i === b ? "best" : ""}">${isNum(x) ? fmt(x, d2) : "–"}</td>`).join("")}</tr>`; };
    const pos = Object.entries(D.by_pos || {}).map(([k, v]) => `<tr><td class="l">${esc(XPOS[k] || k)}</td><td class="num">${v.n}</td><td class="num">${fmt(v.spearman, 2)}</td><td class="num">${fmt(v.auc_drafted, 3)}</td></tr>`).join("");
    const per = (D.per_year || []).map((r) => `<tr><td class="l">${r.draft}</td><td class="num picks">${r.n_drafted}</td><td class="num">${fmt(r.auc, 3)}</td><td class="num">${fmt(r.spearman, 2)}</td><td class="num">${fmt(r.spearman_base, 2)}</td><td class="num">${isNum(r.spearman_espn) ? fmt(r.spearman_espn, 2) : "–"}</td><td class="num">${fmt(r.first_round_hits, 0)}</td></tr>`).join("");
    const ve = D.vs_espn;
    // does the model add anything to the expert final board? (prospects.blend_vs_espn: the share is chosen on earlier drafts only)
    const blendNote = (b) => b.blend > b.espn
      ? ` A blend of the two boards (about ${pct(b.share)} model, with the mix chosen on earlier drafts) orders the picks at ${fmt(b.blend, 2)}, against ${fmt(b.espn, 2)} for the expert board alone. It wins in ${b.wins} of ${b.drafts} drafts (${b.years[0]}–${b.years[1]}).`
      : ` Blending the two boards doesn't help. With the mix chosen on earlier drafts, the blend orders the ${b.years[0]}–${b.years[1]} drafts at ${fmt(b.blend, 2)}, no better than the expert board alone. By draft day, that board already reflects what the box scores show.`;
    const slots = Object.entries(d.by_slot || {}).map(([k, v]) => `<tr><td class="l">Picks ${k}</td><td class="num">${v.n}</td><td class="num">${pct(v.success)}</td><td class="num">${fmt(v.median_g, 0)}</td></tr>`).join("");
    return `<div class="section prose" style="max-width:none">
      <h2>How the prospect models work</h2>
      <div class="grid g2">
        <div class="card"><h2>Draft model</h2>
          <p class="small muted">Two gradient-boosted stages. Gradient boosting builds one model out of hundreds of small decision trees. The first stage gives each player-season the chance of being drafted that spring. The second, trained only on drafted players, predicts where the player goes. Together they give the chance of going in the top 10, the first round, or the top 100. The inputs are position, size, years since high school, class, per-game production, shares of the team's production, EPA per play, last season, career totals, team and conference strength, and the school's recent draft history. Players fewer than three years out of high school can't be drafted. Labels are real draft picks. College box scores have almost no defensive stats before 2023, so defenders' totals come from season stat tables. The board orders players by the chance of being drafted times (262 ÷ projected pick)², with long shots pulled toward an average pick. Backtest: drafts ${D.years[0]}–${D.years[1]}, each predicted from the season before by a model trained only on earlier drafts.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Test (pooled)</th><th class="nosort">Model</th><th class="nosort">Baseline</th></tr></thead><tbody>
            ${row("Who gets drafted (AUC)", [D.model.auc_drafted, D.baseline.auc_drafted], 3)}
            ${row("Who goes in the first round (AUC)", [D.model.auc_first, D.baseline.auc_first], 3)}
            ${row("Draft order of picked players (Spearman)", [D.model.spearman_pick, D.baseline.spearman_pick], 2)}
            ${row("Board's top 32 who went in round 1 (avg)", [D.model.first_round_hits, D.baseline.first_round_hits], 1)}
            ${row("Board's top 32 who were drafted (avg)", [D.model.top32_drafted, D.baseline.top32_drafted], 1)}
          </tbody></table></div><p class="note">Baseline: the same two stages as plain logistic and linear models on position, weight, class, power-conference team, and team strength.${ve ? ` Against an expert pre-draft big board, on the ${ve.n.toLocaleString()} drafted players it ranked (${ve.years[0]}–${ve.years[1]}), draft-order Spearman is ${fmt(ve.model, 2)} for the model and ${fmt(ve.espn, 2)} for the board. Spearman measures how closely two orderings match (1 = the same order). The board is built after the combine, pro days, and interviews; the model sees only box scores, months earlier.${isNum(D.agree_espn) ? ` The two boards agree at ${fmt(D.agree_espn, 2)}.` : ""}${ve.blend ? blendNote(ve.blend) : ""}` : ""}</p></div>
        <div class="card"><h2>By position</h2><p class="note" style="margin-top:-4px">How well the board orders each position's drafted players (Spearman with the actual pick), and who gets drafted (AUC).</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Position</th><th class="nosort">Drafted</th><th class="nosort">Order</th><th class="nosort">AUC</th></tr></thead><tbody>${pos}</tbody></table></div>
          <p class="note">Production says the most about skill players. Linemen and edge rushers are drafted on size and traits as much as stats, so the model is less sure about them.</p></div>
      </div>
      <div class="section grid g2">
        <div class="card"><h2>Out of sample: the ${D.last_draft.year} draft</h2><p class="note" style="margin-top:-4px">The model's board after the ${D.last_draft.year - 1} season (trained only on earlier drafts) against where players went and their final expert pre-draft rank.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="nosort">Board</th><th class="l nosort">Player</th><th class="nosort">Pos</th><th class="nosort">P(1st rd)</th><th class="nosort">Pick</th><th class="nosort">Expert final</th></tr></thead><tbody>
          ${D.last_draft.board.map((r) => `<tr><td class="num">${r.rank}</td><td class="l">${esc(r.name)} <span class="faint small">${esc(r.team || "")}</span></td><td class="faint">${esc(r.pos)}</td><td class="num">${pct(r.p32)}</td><td class="num ${r.pick == null ? "faint" : r.pick <= 32 ? "pos" : ""}">${r.pick == null ? "–" : "#" + r.pick}</td><td class="num faint">${r.espn == null ? "–" : r.espn}</td></tr>`).join("")}</tbody></table></div></div>
        <div class="card dbd-card"><h2>Draft by draft</h2><p class="note" style="margin-top:-4px">Spearman = how closely a board's order matches the actual picks among drafted players (1 = the same order). Model: box scores at the end of the college season. Expert final: an expert big board as of the draft, among the drafted players it ranked. R1 hits = the model's top 32 who went in the first round.</p>
          <div class="tbl-wrap"><table class="dbd"><thead><tr><th class="l nosort">Draft</th><th class="nosort picks">Picks</th><th class="nosort">AUC</th><th class="nosort">Model</th><th class="nosort">Baseline</th><th class="nosort">Expert final</th><th class="nosort">R1 hits</th></tr></thead><tbody>${per}</tbody></table></div></div>
      </div>
      ${S ? `<div class="section grid g2">
        <div class="card"><h2>NFL model</h2><p class="small muted">Regularized logistic and Poisson models on the same features, from a player's final college season. Regularized means the weights are pulled toward zero, so the model doesn't chase noise. An NFL regular shows up in the box score in ${S.success_g}+ regular-season games over the first ${S.window} seasons. Classes ${S.years[0]}–${S.years[1]}, each predicted by a model trained on earlier classes.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Test</th><th class="nosort">Model</th><th class="nosort">Baseline</th><th class="nosort">Draft slot</th></tr></thead><tbody>
            ${row("All players: log loss ↓", [S.model.ll_all, S.baseline.ll_all, null], 4, true)}
            ${row("All players: NFL regular (AUC)", [S.model.auc_all, S.baseline.auc_all, null], 3)}
            ${row("Drafted players: NFL regular (AUC)", [S.model.auc_drafted, S.baseline.auc_drafted, S.draft_slot.auc_drafted], 3)}
            ${row("Drafted players: NFL games (Spearman)", [S.model.spearman_g_drafted, null, S.draft_slot.spearman_g_drafted], 2)}
          </tbody></table></div><p class="note">${S.draft_slot.auc_drafted > S.model.auc_drafted ? "Draft position still predicts NFL careers better than college numbers do. Teams see workouts, medicals, and tape." : "The model ranks drafted players' NFL careers about as well as draft position does."} The live numbers get a small calibration fix from these out-of-sample predictions.</p></div>
        <div class="card"><h2>Calibration</h2><p class="note" style="margin-top:-4px">Out-of-sample P(NFL regular) against what happened.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Bin</th><th class="nosort">Players</th><th class="nosort">Pred.</th><th class="nosort">Obs.</th></tr></thead><tbody>
          ${(S.calibration || []).map((c) => `<tr><td class="l">${Math.round(100 * c.lo)}–${Math.round(100 * c.hi)}%</td><td class="num">${c.n.toLocaleString()}</td><td class="num">${pct(c.pred, 1)}</td><td class="num">${pct(c.obs, 1)}</td></tr>`).join("")}</tbody></table></div></div>
      </div>
      <div class="section grid g2">
        <div class="card"><h2>History by draft slot</h2><p class="note" style="margin-top:-4px">Drafted college players with four NFL seasons behind them.</p>
          <div class="tbl-wrap"><table><thead><tr><th class="l nosort">Slot</th><th class="nosort">n</th><th class="nosort">Regular</th><th class="nosort">Med. games</th></tr></thead><tbody>${slots}</tbody></table></div></div>
        <div class="card"><h2>What the NFL model likes</h2><p class="note" style="margin-top:-4px">Standardized weights in the NFL model (log-odds per SD).</p><ul class="clean plus">${d.drivers.up.slice(0, 6).map((x) => `<li>${esc(x.f)} <span class="faint num">${sgn(x.w, 2)}</span></li>`).join("")}</ul>
          <ul class="clean minus" style="margin-top:8px">${d.drivers.down.slice(0, 4).map((x) => `<li>${esc(x.f)} <span class="faint num">${sgn(x.w, 2)}</span></li>`).join("")}</ul></div>
      </div>` : ""}</div>`;
  }

  // ================================================================ MATCHUP LAB (the game model in the browser)
  let MODEL = null, VEC = null;
  const relu = (v) => v.map((x) => (x > 0 ? x : 0));
  function mlp(net, x) {
    let h = x;
    for (let l = 0; l < net.W.length; l++) {
      const W = net.W[l], b = net.b[l], out = new Array(b.length);
      for (let j = 0; j < b.length; j++) { let s = b[j]; for (let i = 0; i < h.length; i++) s += h[i] * W[i][j]; out[j] = s; }
      h = l < net.W.length - 1 ? relu(out) : out;
    }
    return h[0];
  }
  const miles = (a, b) => {
    if (!a || !b) return 0;
    const r = Math.PI / 180, la1 = a[0] * r, la2 = b[0] * r, dl = (b[1] - a[1]) * r, dp = la2 - la1;
    const h = Math.sin(dp / 2) ** 2 + Math.cos(la1) * Math.cos(la2) * Math.sin(dl / 2) ** 2;
    return 3958.8 * 2 * Math.asin(Math.sqrt(h));
  };
  // one input per name in MODEL.lin.names (Linear.names in model.py); made-up games get zero weather and no seed lock
  function linX(A, B, home, playoff, wk) {
    const g = Math.min(Math.max((A.gp + B.gp) / 2 / MODEL.g_div, 0), 1), d = (k) => (A[k] || 0) - (B[k] || 0), x = [];
    for (const p of ["", "p_"]) for (const s of ["pts", "epa"]) { const v = d(p + s + "_o") - d(p + s + "_d"); x.push(v, g * v); }
    x.push(d("elo") / 25, d("kal"), d("qb_val"), d("qb_delta"), d("rest"), d("travel"), home, home * playoff);
    const extra = { d_talent: d("talent") / 100, "d_talent/wk": d("talent") / 100 / Math.max(wk, 1), d_roster: d("roster") };
    for (const n of MODEL.lin.names.slice(x.length)) x.push(extra[n] ?? 0);
    return x;
  }
  function predict(a, b, site, playoff) {
    const A = { ...VEC.teams[a] }, B = { ...VEC.teams[b] };
    const home = site === "a" ? 1 : site === "b" ? -1 : 0;
    const dist = miles(VEC.loc[a], VEC.loc[b]) / 1000;
    A.travel = site === "b" ? dist : 0; B.travel = site === "a" ? dist : 0;
    const wk = playoff ? (site === "n" ? MODEL.sb_wk : MODEL.post_wk) : MODEL.wk_now;
    const lx = linX(A, B, home, playoff, wk);
    const lin = lx.reduce((s, v, i) => s + v * MODEL.lin.coef[i], 0);
    const nx = (P, Q, h) => [...MODEL.net_feats.map((k) => P[k]), ...MODEL.net_feats.map((k) => Q[k]), h, playoff, wk / 22];
    const f = (x) => { const z = x.map((v, i) => (v - MODEL.net.mu[i]) / MODEL.net.sd[i]); return MODEL.net.nets.reduce((s, n) => s + mlp(n, z), 0) / MODEL.net.nets.length; };
    const net = (f(nx(A, B, home)) - f(nx(B, A, -home))) / 2;
    const margin = MODEL.w_net * net + (1 - MODEL.w_net) * lin;
    const g = Math.min(Math.max((A.gp + B.gp) / 2 / MODEL.g_div, 0), 1);
    const cur = A.pts_o + B.pts_d + B.pts_o + A.pts_d, pri = A.p_pts_o + B.p_pts_d + B.p_pts_o + A.p_pts_d, ep = A.epa_o + B.epa_d + B.epa_o + A.epa_d;
    const tx = [cur, pri, g * cur, g * pri, ep, MODEL.lg_total];
    const total = tx.reduce((s, v, i) => s + v * MODEL.total.coef[i], MODEL.total.b);
    const contrib = lx.map((v, i) => v * MODEL.lin.coef[i]);
    const at = (n) => MODEL.lin.names.indexOf(n);
    // this season's and last season's ratings, Elo, and the dynamic rating overlap, so the model's weights on them only
    // make sense together: one of them can pull against the team it rates higher. One bar for all four.
    const grp = [["Team strength", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]], ["Quarterbacks", [10, 11]], ["Rest and travel", [12, 13]], ["Home field", [14, 15]],
      ["Recruiting talent", [at("d_talent"), at("d_talent/wk")]], ["Roster value", [at("d_roster")]]]
      .map(([l, ix]) => [l, ix.filter((i) => i >= 0)]).filter(([, ix]) => ix.length)
      .map(([l, ix]) => [l, (1 - MODEL.w_net) * ix.reduce((s, i) => s + contrib[i], 0)]);
    grp.push(["Matchup network", MODEL.w_net * net]);
    return { margin, p: Phi(margin / MODEL.sigma), total, grp, A, B };
  }
  function combo(el, names, value, onPick) {
    el.innerHTML = `<input type="text" value="${esc(value)}" aria-label="Team" autocomplete="off"><div class="list"></div>`;
    const inp = $("input", el), list = $(".list", el);
    const draw = () => {
      const q = inp.value.toLowerCase();
      list.innerHTML = names.filter((n) => !q || n.toLowerCase().includes(q) || (TEAMS[n].name || "").toLowerCase().includes(q)).map((n) => `<div class="opt" data-n="${esc(n)}">${logo(TEAMS[n])}${esc(TEAMS[n].name)}</div>`).join("");
      list.classList.add("open");
    };
    inp.addEventListener("focus", () => { inp.select(); draw(); });
    inp.addEventListener("input", draw);
    inp.addEventListener("blur", () => setTimeout(() => { list.classList.remove("open"); if (!TEAMS[inp.value]) inp.value = value; }, 150));
    list.addEventListener("mousedown", (e) => { const o = e.target.closest(".opt"); if (o) { value = o.dataset.n; inp.value = value; list.classList.remove("open"); onPick(value); } });
  }
  async function viewMatchup(_, params) {
    [MODEL, VEC] = await Promise.all([get("model.json"), get("vectors.json")]);
    const names = Object.keys(TEAMS).sort();
    const top = RATINGS.teams;
    const st = { a: TEAMS[params.get("a")] ? params.get("a") : top[0].team, b: TEAMS[params.get("b")] ? params.get("b") : top[1].team, site: params.get("site") || "a", po: params.get("po") === "1" ? 1 : 0 };
    if (st.a === st.b) st.b = top.find((t) => t.team !== st.a).team;
    app.innerHTML = `
      <div class="page-head"><div><h1>Matchup Lab</h1><p class="sub">Any two teams${CFB ? " in Division I" : ""}, at either stadium or a neutral site. The live game model runs in your browser with each team's current ratings, expected starting quarterback, rest, and travel.</p></div>${art("neural")}</div>
      <div class="card"><div class="lab-pick"><div><label>Team A</label><div class="combo" id="ca"></div></div><div class="vs-mid">vs</div><div><label>Team B</label><div class="combo" id="cb"></div></div></div>
        <div class="controls" style="margin:14px 0 0">${seg("site", [["a", "A at home"], ["n", "Neutral"], ["b", "B at home"]], st.site)}${seg("po", [["0", "Regular season"], ["1", CFB ? "Postseason" : "Playoffs"]], String(st.po))}</div></div>
      <div id="mres"></div>`;
    const go = () => { history.replaceState(null, "", `#/matchup?a=${encodeURIComponent(st.a)}&b=${encodeURIComponent(st.b)}&site=${st.site}&po=${st.po}`); renderMatchup(st); };
    combo($("#ca"), names, st.a, (v) => { st.a = v; go(); });
    combo($("#cb"), names, st.b, (v) => { st.b = v; go(); });
    onSeg("site", (v) => { st.site = v; go(); });
    onSeg("po", (v) => { st.po = Number(v); go(); });
    renderMatchup(st);
  }
  function renderMatchup(st) {
    const r = predict(st.a, st.b, st.site, st.po);
    const last = (v) => v.p_pts_o - v.p_pts_d;
    const A = { ...TEAMS[st.a], last: last(r.A) }, B = { ...TEAMS[st.b], last: last(r.B) };
    const sa = (r.total + r.margin) / 2, sb = (r.total - r.margin) / 2;
    const maxAbs = Math.max(3, ...r.grp.map(([, v]) => Math.abs(v)));
    const bd = r.grp.map(([l, v]) => `<div class="bd-row"><span>${esc(l)}</span><div class="bd-bar"><span class="zero"></span><i style="${v >= 0 ? `left:50%;width:${(v / maxAbs) * 50}%;background:var(--ta, var(--accent))` : `right:50%;width:${(-v / maxAbs) * 50}%;background:var(--tb, var(--hot))`}"></i></div><span class="num">${sgn(v)}</span></div>`).join("");
    const duel = [["Power", "power", 1, false], ["Adj. points scored", "off", 1, false], ["Adj. points allowed", "def", 1, true], ["EPA/play, offense", "epa_o", 3, false], ["EPA/play, defense", "epa_d", 3, true],
      ["Pass EPA, offense", "pass_o", 3, false], ["Run EPA, offense", "rush_o", 3, false], ["QB value (EPA/db)", "qb_val", 3, false], ["Elo", "elo", 0, false], ["Dynamic rating", "kal", 1, false],
      ["Last season, adj. margin", "last", 1, false]].map(([l, k, d, inv]) => {
      const a = A[k], b = B[k], better = inv ? a < b : a > b;
      return `<div class="duel"><span class="${better ? "best" : ""}">${fmt(a, d)}</span><span class="small muted" style="text-align:center">${l}</span><span class="r ${!better && a !== b ? "best" : ""}">${fmt(b, d)}</span></div>`;
    }).join("");
    $("#mres").dataset.tc = tcPair(A, B, st.site === "a" ? "1" : st.site === "b" ? "2" : "");
    $("#mres").innerHTML = `
      <div class="section card"><div class="versus"><div class="side">${logo(A, "md")}<div><h2>${esc(A.name)}</h2><div class="small muted">${rec(A)} · QB ${esc(A.qb || "?")}</div></div></div>
        <div class="score"><b>${Math.round(sa)}</b><span class="faint">–</span><b>${Math.round(sb)}</b></div>
        <div class="side right"><div><h2>${esc(B.name)}</h2><div class="small muted">${rec(B)} · QB ${esc(B.qb || "?")}</div></div>${logo(B, "md")}</div></div>
        <div class="split" style="margin-top:16px"><div style="width:${Math.max(r.p * 100, 8)}%">${pct(r.p)}</div><div style="width:${Math.max((1 - r.p) * 100, 8)}%">${pct(1 - r.p)}</div></div>
        <p class="note" style="text-align:center">Predicted margin ${esc(A.team)} ${sgn(r.margin)} · total ${fmt(r.total)} · P(win) = Φ(margin / ${fmt(MODEL.sigma)})</p></div>
      <div class="section grid g2 top">
        <div class="card"><h2>Where the margin comes from</h2><p class="note" style="margin-top:-4px">The linear model's terms (scaled by its share of the blend) plus the network's share. Each bar takes the color of the team it helps. Team strength combines this season's and last season's ratings, Elo, and the dynamic rating. They overlap, so the model weighs them together.</p><div class="breakdown">${bd}</div></div>
        <div class="card"><h2>Side by side</h2>${duel}</div></div>`;
  }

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
    teardown = () => SB.subs.delete(upd);
    if (Date.now() - SB.at > 25000) sbTick(); else upd();
  }

  // ================================================================ TRACK RECORD
  // Our forecasts against the betting line, as they were locked before each game. The record is kept in hoop2vec's
  // `bets` branch (hoop2vec/bets.py saves one pick per game 48 hours before kickoff and never edits it), and track.json
  // there summarizes it for both sites. The page reads the freshest copy and falls back to the one deployed with the
  // site (pages.yml). Nothing here is recomputed from today's models.
  const TRACK = ["https://raw.githubusercontent.com/mkearney/hoop2vec/bets/track.json", "../data/track.json"];
  const LEDGER_URL = "https://github.com/mkearney/hoop2vec/commits/bets/";
  const REC = { all: false };
  async function track() {
    if ("track" in cache) return cache.track;
    for (const u of TRACK) {
      try { const r = await fetch(u, { cache: "no-cache" }); if (r.ok) return (cache.track = await r.json()); } catch (e) { /* try the next copy */ }
    }
    return (cache.track = null);
  }
  // record helpers. Spreads are the home team's (−3 means the home team is favored by 3); "model" is our home margin.
  const num1 = (v) => (Number.isInteger(v) ? String(v) : Number(v).toFixed(1));
  const wl = (x) => (x && x.w + x.l + (x.push || 0) ? `${x.w}-${x.l}${x.push ? "-" + x.push : ""}` : "0-0");
  function recTeam(r, side) {
    const id = r[side + "_id"], ab = r[side];
    const t = Object.values(TEAMS).find((x) => (id && String(x.id) === String(id)) || (!id && x.abbr === ab));
    return { t, name: t ? t.team : ab, short: t ? t.abbr || ab : ab };
  }
  const recSpread = (name, v) => `${esc(name)} ${v === 0 ? "pick" : (v < 0 ? "−" : "+") + num1(Math.abs(v))}`;
  function recLine(r, h, a) {   // the favorite and its number
    if (!isNum(r.line)) return "–";
    return r.line <= 0 ? recSpread(h.short, r.line) : recSpread(a.short, -r.line);
  }
  const recOurs = (r, h, a) => (!isNum(r.model) ? "–" : Math.abs(r.model) < 0.05 ? "Even" : `${esc(r.model > 0 ? h.short : a.short)} by ${fmt(Math.abs(r.model))}`);
  const recSide = (r, h, a) => (r.side === "home" ? recSpread(h.short, r.line) : recSpread(a.short, -r.line));
  const recGame = (h, a) => `<span class="rec-game">${logo(a.t)}<span>${esc(a.short)}</span><span class="faint">at</span>${logo(h.t)}<span>${esc(h.short)}</span></span>`;
  const recPill = (res) => `<span class="pill ${res === "win" ? "good" : res === "loss" ? "bad" : ""}">${res === "win" ? "Won" : res === "loss" ? "Lost" : res === "push" ? "Push" : "–"}</span>`;

  function recChart(el, series) {
    const pts = (series || []).filter((p) => isNum(p[1]) && isNum(p[2]));
    if (pts.length < 2) { el.innerHTML = `<p class="faint small">The chart starts after two game days.</p>`; return; }
    const W = Math.max(300, Math.min(1000, el.clientWidth || 640)), H = W < 500 ? 190 : 230, P = { l: 30, r: 46, t: 14, b: 24 };   // drawn at the card's width, so labels keep their size
    const ys = pts.flatMap((p) => [p[1], p[2]]);
    let lo = Math.min(...ys), hi = Math.max(...ys);
    const pad = Math.max(0.5, (hi - lo) * 0.15); lo = Math.max(0, lo - pad); hi += pad;
    const n = pts.length - 1;
    const x = (i) => P.l + (i / n) * (W - P.l - P.r);
    const y = (v) => P.t + (1 - (v - lo) / (hi - lo)) * (H - P.t - P.b);
    const step = [0.5, 1, 2, 5, 10].find((s) => (hi - lo) / s <= 5) || 20;
    let grid = "";
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) grid += `<line class="grid-line" x1="${P.l}" x2="${W - P.r}" y1="${y(v)}" y2="${y(v)}"/><text x="${P.l - 6}" y="${y(v) + 3}" text-anchor="end">${num1(v)}</text>`;
    const day = (s) => new Date(s + "T12:00:00Z").toLocaleDateString("en-US", { month: "short", day: "numeric" });
    const path = (k) => pts.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p[k]).toFixed(1)}`).join("");
    const ticks = [0, Math.floor(n / 2), n].filter((v, i, a) => a.indexOf(v) === i)
      .map((i) => `<text x="${x(i)}" y="${H - 6}" text-anchor="${i === 0 ? "start" : i === n ? "end" : "middle"}">${day(pts[i][0])}</text>`).join("");
    const last = pts[n], gap = Math.abs(y(last[1]) - y(last[2])) < 13 ? 7 : 0, up = y(last[1]) <= y(last[2]);
    const end = (k, label, cls, dy) => `<circle cx="${x(n)}" cy="${y(last[k])}" r="3.5" class="${cls}"/><text class="rec-end" x="${x(n) + 8}" y="${y(last[k]) + 4 + dy}">${label}</text>`;
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Average miss on the final margin, in points, for our forecast (${fmt(last[1])}) and the line (${fmt(last[2])}).">
      ${grid}<path d="${path(2)}" class="rec-line-mkt"/><path d="${path(1)}" class="rec-line-us"/>
      <line class="hover-line" id="hl" y1="${P.t}" y2="${H - P.b}" style="display:none"/>
      ${end(2, "Line", "rec-dot-mkt", up ? gap : -gap)}${end(1, "Us", "rec-dot-us", up ? -gap : gap)}${ticks}
      <rect x="${P.l}" y="0" width="${W - P.l - P.r}" height="${H}" fill="transparent" id="hz"/></svg>`;
    const svg = $("svg", el), hz = $("#hz", el), hl = $("#hl", el);
    const move = (e) => {
      const b = svg.getBoundingClientRect();
      const i = Math.max(0, Math.min(n, Math.round(((((e.clientX - b.left) / b.width) * W - P.l) / (W - P.l - P.r)) * n)));
      hl.setAttribute("x1", x(i)); hl.setAttribute("x2", x(i)); hl.style.display = "";
      showTip(`<b>${day(pts[i][0])}</b><br>Us: ${fmt(pts[i][1])} points<br>Line: ${fmt(pts[i][2])} points<br>${pts[i][3]} games so far`, e);
    };
    hz.addEventListener("pointermove", move);
    hz.addEventListener("pointerdown", move);
    hz.addEventListener("pointerleave", () => { hl.style.display = "none"; hideTip(); });
  }

  async function viewRecord() {
    REC.all = false;
    const d = await track();
    const L = d && d.leagues ? d.leagues[LEAGUE] : null;
    const head = `<div class="page-head"><div><h1>Track record</h1><p class="sub">Our forecast for every game is locked two days before kickoff, then graded against the betting line. Later model changes never touch it.</p></div>${art("arc")}</div>`;
    if (!L) {
      app.innerHTML = head + `<div class="card">${d ? "The first locked forecasts show up here two days before the next kickoff." : "The record couldn't be loaded. Try again in a minute."}</div>`;
      return;
    }
    const s = L.summary || {}, open = L.open || [], done = L.graded || [];
    const tile = (k, v, r) => `<div class="tile"><span class="k">${k}</span><span class="v num">${v}</span><span class="r">${r}</span></div>`;
    const tiles = s.n ? [
      tile("Closer to the final margin", pct(s.closer), `us ${s.closer_n}, line ${s.line_closer_n}${s.tie_n ? `, ${s.tie_n} even` : ""}`),
      tile("Average miss", `${fmt(s.miss_model)} <span class="rec-vs">vs</span> ${fmt(s.miss_line)}`, "points, us vs the line"),
      tile("Against the spread", wl(s.ats), s.ats && isNum(s.ats.win) ? `${pct(s.ats.win, 1)}; 52.4% breaks even` : "our side of the line"),
      s.total ? tile("Over/under", wl(s.total), isNum(s.total.win) ? `${pct(s.total.win, 1)} on totals` : "our side of the total") : "",
      s.clv_n ? tile("Line moved our way", pct(s.clv_beat), `${sgn(s.clv)} points on average, ${s.clv_n} games`) : "",
    ].join("") : "";
    const rowOpen = (r) => {
      const h = recTeam(r, "home"), a = recTeam(r, "away");
      return `<tr><td class="l faint">${dateFmt(r.start)}, ${timeFmt(r.start)}</td><td class="l">${recGame(h, a)}</td><td>${recOurs(r, h, a)}</td><td>${recLine(r, h, a)}</td><td><b>${recSide(r, h, a)}</b></td></tr>`;
    };
    const rowDone = (r) => {
      const h = recTeam(r, "home"), a = recTeam(r, "away");
      const won = r.home_score > r.away_score ? h.short : r.away_score > r.home_score ? a.short : null;
      const fin = isNum(r.home_score) ? `${esc(won || a.short)} ${Math.max(r.home_score, r.away_score)}-${Math.min(r.home_score, r.away_score)}` : "";
      const closer = r.closer === "model" ? `<span class="pos">Us</span>` : r.closer === "line" ? "Line" : r.closer === "tie" ? "Even" : "";
      return `<tr><td class="l faint">${dateFmt(r.start)}</td><td class="l">${recGame(h, a)}</td><td>${recOurs(r, h, a)}</td><td>${recLine(r, h, a)}</td><td>${fin}</td><td>${closer}</td><td>${recSide(r, h, a)} ${recPill(r.result)}</td></tr>`;
    };
    const SHOW = 25;
    const draw = () => {
      const list = REC.all ? done : done.slice(0, SHOW);
      app.innerHTML = head + `
      ${tiles ? `<div class="tiles">${tiles}</div>` : ""}
      ${s.n ? `<div class="card section"><div class="section-head"><h2 style="margin:0">Average miss</h2><span class="small faint">Points off the final margin, all games so far</span></div><div class="chart" id="rec-chart"></div></div>` : ""}
      <div class="section"><div class="section-head"><h2 style="margin:0">Locked, not played yet</h2></div>
        ${open.length ? `<div class="card flush"><div class="tbl-wrap"><table class="rec"><thead><tr><th class="l nosort">Kickoff</th><th class="l nosort">Game</th>
          <th class="nosort" title="Our forecast of the final margin when it was locked">Our forecast</th><th class="nosort" title="The point spread when our forecast was locked">Line</th><th class="nosort" title="The side of the line our forecast favors">Our side</th></tr></thead>
          <tbody>${open.map(rowOpen).join("")}</tbody></table></div></div>` : `<div class="card faint">Nothing locked right now. Forecasts lock two days before kickoff.</div>`}</div>
      <div class="section"><div class="section-head"><h2 style="margin:0">Graded</h2>${done.length ? `<span class="small faint">Newest first</span>` : ""}</div>
        ${done.length ? `<div class="card flush"><div class="tbl-wrap"><table class="rec"><thead><tr><th class="l nosort">Date</th><th class="l nosort">Game</th>
          <th class="nosort" title="Our forecast of the final margin when it was locked">Our forecast</th><th class="nosort" title="The point spread when our forecast was locked">Line</th><th class="nosort">Final</th>
          <th class="nosort" title="Whose number was closer to the final margin: our forecast or the line">Closer</th><th class="nosort" title="Our side of the line, and how it did">Our side</th></tr></thead>
          <tbody>${list.map(rowDone).join("")}</tbody></table></div>${!REC.all && done.length > SHOW ? `<button class="rec-more" id="rec-more">Show all ${done.length}</button>` : ""}</div>`
          : `<div class="card faint">No games graded yet.</div>`}</div>
      <p class="note">${L.since ? `Started ${dateFmt(L.since)}. ` : ""}${d.updated ? `Updated ${etTime(String(d.updated).replace("T", " ").slice(0, 16))}. ` : ""}Every change to the record has a public time stamp in <a href="${LEDGER_URL}">its history</a>.</p>`;
      if (s.n) recChart($("#rec-chart"), L.series);
      const more = $("#rec-more"); if (more) more.addEventListener("click", () => { const y = window.scrollY; REC.all = true; draw(); window.scrollTo(0, y); });
    };
    draw();
  }

  // ================================================================ LIVE
  // A game's own page (#/game/<id>): score, situation, win probability before every play, EPA on every play, the
  // biggest swings, team and player numbers, and every drive. Win probability and EPA come from the site's own
  // models, run here in the browser from data/live_model.json (hike2vec/winprob.py writes it, as plain trees). While
  // a game is on, the page re-reads the play-by-play feed every 20 seconds, only while the tab is visible. The Games
  // page reads the scoreboard feed the same way, for live scores and win probability on its cards. College has its own
  // models, trained on college plays, and live pages only for its bigger games (liveOK).
  const FEED = `https://site.api.espn.com/apis/site/v2/sports/football/${CFB ? "college-football" : "nfl"}`;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const secs = (s) => { const m = /^(\d+):(\d+)/.exec(String(s || "")); return m ? +m[1] * 60 + +m[2] : NaN; };
  let LIVE = null;   // the models: {ep, wp}, false when there are none
  async function liveModel() { if (LIVE === null) LIVE = (await get("live_model.json", true)) || false; return LIVE; }
  function forest(m, x) {
    let s = m.base;
    for (const [f, t, l, r] of m.trees) { let k = 0; while (f[k] >= 0) k = x[f[k]] <= t[k] ? l[k] : r[k]; s += t[k]; }
    return s;
  }
  const hsecOf = (q, c) => (q === 1 || q === 3 ? 900 + c : q >= 5 ? Math.min(c, 600) : c);
  // college overtime has no clock: the models price every overtime play as if 10:00 were left, with one timeout a side
  // (hike2vec/winprob.py does the same)
  const wclk = (q, c) => (CFB && q >= 5 ? 600 : c);
  const toCap = (q) => (q >= 5 ? (CFB ? 1 : 2) : 3);
  const gsecOf = (q, c) => (q >= 5 ? c : (4 - clamp(q, 1, 4)) * 900 + c);
  function epOf(down, togo, yl, hsec) {
    togo = clamp(togo, 1, 30); yl = clamp(yl, 1, 99); hsec = clamp(hsec, 0, 1800);
    return forest(LIVE.ep, [down, togo, yl, hsec, togo >= yl ? 1 : 0, hsec < 120 ? 1 : 0, Math.log1p(togo)]);
  }
  // the offense's chance to win. s: {diff, pre, q, clock, down, togo, yl, toPos, toDef, home, recv2}, all from its view
  function wpOf(s) {
    if (CFB && s.q >= 5 && LIVE.ot) {   // college overtime: its own small logistic model (score, expected points, forecast)
      const c = LIVE.ot.coef, ep = epOf(s.down, s.togo, s.yl, hsecOf(s.q, wclk(s.q, s.clock)));
      return 1 / (1 + Math.exp(-(LIVE.ot.intercept + c[0] * clamp(s.diff, -8, 8) + c[1] * ep + c[2] * s.pre)));
    }
    const ot = s.q >= 5 ? 1 : 0, g = gsecOf(s.q, s.clock), h = hsecOf(s.q, s.clock);
    const played = ot ? 1 : clamp(1 - g / 3600, 0, 1);
    const x = [s.diff, s.pre, s.diff * Math.exp(4 * played), epOf(s.down, s.togo, s.yl, h), g, h, s.down, clamp(s.togo, 1, 30),
      s.yl, s.toPos, s.toDef, s.home, s.recv2, ot];
    return 1 / (1 + Math.exp(-forest(LIVE.wp, x)));
  }

  // play kinds, as hike2vec/parse.py sorts them
  const T_NON = new Set(["2", "21", "65", "66", "74", "75", "70", "79", "0", "41", "43"]);
  const T_PASS = new Set(["24", "3", "67", "7", "26", "36", "80", "51"]), T_RUSH = new Set(["5", "68"]), T_FUM = new Set(["9", "29", "39"]);
  const T_SPEC = new Set(["52", "53", "12", "32", "34", "59", "60", "17", "18", "37", "38", "30", "57", "61", "62", "40"]);
  function playKind(type, low) {
    if (T_NON.has(type)) return "other";
    if (T_PASS.has(type)) return "pass";
    if (T_RUSH.has(type)) return low.includes("scrambles") ? "pass" : "rush";
    if (T_FUM.has(type)) return /punts|kicks|field goal|punt return/.test(low) ? "special" : / pass |sacked|scrambles/.test(low) ? "pass" : "rush";
    if (T_SPEC.has(type)) return "special";
    if (type === "8") return "penalty";
    return / pass |sacked/.test(low) ? "pass" : "other";
  }
  const NAME = "[A-Z][A-Za-z]{0,3}\\.\\s?[A-Z][A-Za-z'\\-]+(?:\\.?\\s?(?:[A-Z][A-Za-z'\\-]+|II|III|IV))*";
  const RE_LEAD = /^(?:\s*\([^)]*\)\s*)+/;
  const RE_ACTOR = new RegExp(`^(${NAME})\\s+(pass|sacked|scrambles|up the middle|left|right|rush|for|to|kneels|spiked|FUMBLES|Aborted|steps|ran|runs|middle|end)`);
  const RE_TARGET = new RegExp(`pass (?:incomplete )?(?:(?:short|deep) )?(?:(?:left|middle|right) )?(?:intended for |to )(${NAME})`);
  const RE_TO = /Timeout #\d+ by ([A-Z]{2,4})/;
  // college: "Timeout Texas, clock 02:00", matched to a team by name (winprob.caller_side)
  const RE_TO_C = /^\s*Timeout\s+(?:#\d+\s+by\s+)?(.+?)\s*(?:,|\bclock\b|$)/i;
  const normName = (s) => String(s || "").toLowerCase().replace(/[^a-z0-9]/g, "");
  const dice = (a, b) => {
    const pairs = (x) => { const o = new Set(); for (let i = 0; i < x.length - 1; i++) o.add(x.slice(i, i + 2)); return o; };
    const A = pairs(a), B = pairs(b);
    if (!A.size || !B.size) return 0;
    let n = 0; A.forEach((x) => { if (B.has(x)) n++; });
    return (2 * n) / (A.size + B.size);
  };
  function callerOf(text, home, away) {    // the id of the team that called a timeout, or null
    if (!CFB) {
      const tm = RE_TO.exec(text); if (!tm) return null;
      const ab = alias(tm[1]);
      return ab === alias(home.abbr) ? home.id : ab === alias(away.abbr) ? away.id : null;
    }
    const m = RE_TO_C.exec(text); if (!m) return null;
    const c = normName(m[1]); if (!c) return null;
    if (home.names.includes(c)) return home.id;
    if (away.names.includes(c)) return away.id;
    const sh = Math.max(0, ...home.names.map((x) => dice(c, x))), sa = Math.max(0, ...away.names.map((x) => dice(c, x)));
    return Math.max(sh, sa) < 0.5 || sh === sa ? null : sh > sa ? home.id : away.id;
  }
  const ABBR_ALIAS = { HST: "HOU", BLT: "BAL", ARZ: "ARI", CLV: "CLE", SL: "STL", WAS: "WSH", JAC: "JAX", LA: "LAR" };
  const alias = (a) => ABBR_ALIAS[a] || a;
  const halfOf = (q) => (q <= 2 ? 1 : q <= 4 ? 2 : 3);
  const cleanText = (s) => String(s || "").replace(RE_LEAD, "").trim();
  const shortName = (s) => String(s || "").replace(/^([A-Z][A-Za-z]{0,3}\.)(?=[A-Z])/, "$1 ");

  // The feed's summary of one game -> everything the page shows. pg: the pregame forecast from games.json, if any.
  function readGame(js, pg) {
    const comp = (js.header && js.header.competitions || [])[0] || {};
    const st = comp.status || {}, stype = (js.header && js.header.season && js.header.season.type) || 2;
    const T = {};
    let home = null, away = null;
    for (const c of comp.competitors || []) {
      const t = c.team || {};
      const o = { id: String(t.id), abbr: t.abbreviation, nick: CFB ? t.location || t.shortDisplayName || t.name : t.name || t.shortDisplayName, name: t.displayName || t.name,
        color: t.color, alt_color: t.alternateColor, logo: (t.logos && t.logos[0] && t.logos[0].href) || t.logo, score: Number(c.score) || 0,
        used: isNum(c.timeoutsUsed) ? +c.timeoutsUsed : null, poss: !!c.possession, side: c.homeAway,
        record: ((c.record || []).find((r) => r.type === "total") || {}).summary, lines: (c.linescores || []).map((l) => l.displayValue) };
      o.site = CFB ? Object.values(TEAMS).find((x) => String(x.id) === o.id) || null : TEAMS[o.nick] || null;
      if (CFB && o.site) o.nick = o.site.team;
      o.names = [t.location, t.displayName, t.shortDisplayName, t.abbreviation, t.name].filter(Boolean).map(normName);
      T[o.id] = o;
      if (c.homeAway === "home") home = o; else away = o;
    }
    if (!home || !away) throw new Error("this game isn't in the feed");
    const state = (st.type && st.type.state) || "pre";
    const G = { id: String(comp.id || (js.header || {}).id), T, home, away, state, status: st, stype, date: comp.date,
      neutral: !!comp.neutralSite, venue: ((js.gameInfo || {}).venue || {}).fullName, pg, plays: [], drives: [], points: [] };
    G.q = st.period || 0; G.clock = secs(st.displayClock);
    G.otLen = CFB ? 450 : stype === 3 ? 900 : 600;   // college: each overtime period gets a fixed width on the chart
    G.tAt = (q, c) => (q <= 4 ? (q - 1) * 900 + (900 - c) : CFB ? 3600 + (q - 4.5) * G.otLen : 3600 + (q - 5) * G.otLen + (G.otLen - Math.min(c, G.otLen)));
    // drives in order; the drive in progress shows up twice, and its newer copy wins
    const dm = new Map();
    for (const d of [...((js.drives || {}).previous || []), ...((js.drives || {}).current ? [js.drives.current] : [])]) dm.set(String(d.id), d);
    for (const d of dm.values()) {
      const di = G.drives.length;
      G.drives.push({ id: String(d.id), team: String((d.team || {}).id), result: d.displayResult || d.result || "", desc: d.description || "",
        start: (d.start || {}).text || "", q: ((d.start || {}).period || {}).number, clk: ((d.start || {}).clock || {}).displayValue, isScore: !!d.isScore, plays: [] });
      for (const p of d.plays || []) {
        const s = p.start || {}, e = p.end || {}, text = String(p.text || "").trim(), low = text.toLowerCase(), type = String((p.type || {}).id || "");
        G.plays.push({ id: String(p.id), drive: di, type, ttext: (p.type || {}).text || "", text, low, kind: playKind(type, low),
          q: (p.period || {}).number, clock: secs((p.clock || {}).displayValue), clk: (p.clock || {}).displayValue,
          rhs: p.homeScore, ras: p.awayScore, scoring: !!p.scoringPlay, yds: p.statYardage,
          s: { down: s.down, togo: s.distance, yl: s.yardsToEndzone, team: s.team ? String(s.team.id) : null, dd: s.downDistanceText || s.shortDownDistanceText || "" },
          e: { down: e.down, togo: e.distance, yl: e.yardsToEndzone, team: e.team ? String(e.team.id) : null } });
      }
    }
    // running score after each play: each side's suffix minimum (a score shown and then taken back didn't count),
    // then its running maximum
    const n = G.plays.length;
    for (const k of ["rhs", "ras"]) {
      let lo = Infinity;
      for (let i = n - 1; i >= 0; i--) { const v = G.plays[i][k]; if (isNum(v)) lo = Math.min(lo, +v); G.plays[i][k + "_c"] = lo === Infinity ? null : lo; }
      let hi = 0;
      for (const p of G.plays) { hi = Math.max(hi, p[k + "_c"] ?? 0); p[k + "_c"] = hi; }
    }
    let hs = 0, as = 0;
    G.plays.forEach((p) => { p.hs0 = hs; p.as0 = as; hs = p.rhs_c; as = p.ras_c; p.hs1 = hs; p.as1 = as; });
    if (state === "post") { G.final = { hs: home.score, as: away.score }; }
    if (LIVE) liveModelPass(G); else G.plays.forEach((p) => G.drives[p.drive].plays.push(p));
    return G;
  }

  function liveModelPass(G) {
    const { home, away, plays } = G;
    const m = G.pg && isNum(G.pg.margin) ? G.pg.margin : 0;
    const ok = (d) => d.down >= 1 && d.down <= 4 && d.yl >= 1 && d.yl <= 99 && d.togo > 0 && (d.team === home.id || d.team === away.id);
    const first = plays.find((p) => ok(p.s) && p.kind !== "other");
    const opener = first ? first.s.team : null;          // got the opening kickoff, so the other team gets the second half's
    const used = {};                                       // half -> team -> timeouts used so far
    const state = (team, q, clock, down, togo, yl, hs, as, toH, toA) => {
      const isH = team === home.id;
      if (CFB && q >= 5) { toH = 1; toA = 1; }
      return { diff: isH ? hs - as : as - hs, pre: isH ? m : -m, q, clock: wclk(q, clock), down, togo, yl, toPos: isH ? toH : toA, toDef: isH ? toA : toH,
        home: G.neutral ? 0.5 : isH ? 1 : 0, recv2: halfOf(q) === 1 && team !== opener ? 1 : 0 };
    };
    const wpHome = (team, s) => { const w = wpOf(s); return team === home.id ? w : 1 - w; };
    const pts = [];
    plays.forEach((p, i) => {
      G.drives[p.drive].plays.push(p);
      const h = halfOf(p.q || 1), u = (used[h] = used[h] || { [home.id]: 0, [away.id]: 0 });
      const cap = h === 3 ? 2 : 3;
      const tH = clamp(cap - u[home.id], 0, 3), tA = clamp(cap - u[away.id], 0, 3);
      const caller = callerOf(p.text, home, away);
      if (caller) u[caller]++;
      p.off = p.s.team === home.id || p.s.team === away.id ? p.s.team : null;
      p.valid = ok(p.s) && p.kind !== "other" && isNum(p.q) && isNum(p.clock);
      if (p.valid) {
        const s = state(p.off, p.q, p.clock, p.s.down, p.s.togo, p.s.yl, p.hs0, p.as0, tH, tA);
        p.ep0 = epOf(p.s.down, p.s.togo, p.s.yl, hsecOf(p.q, wclk(p.q, p.clock)));
        pts.push({ i, t: G.tAt(p.q, p.clock), wp: wpHome(p.off, s), h: halfOf(p.q) });
      }
      // a score: the next kickoff, as a first down at the receiving team's 25 (after a safety, the team that scored
      // gets the ball; in college overtime, the other team gets it at the 25)
      const dh = p.hs1 - p.hs0, da = p.as1 - p.as0;
      if ((dh || da) && isNum(p.q) && isNum(p.clock)) {
        const scorer = dh > da ? home.id : away.id, other = scorer === home.id ? away.id : home.id;
        const safety = Math.max(dh, da) === 2 && /safety/.test(p.low);
        const recv = safety ? scorer : other;
        // college overtime has no kickoff: the other team starts at the 25, or the next period does when it's tied
        const s = state(recv, p.q, p.clock, 1, 10, CFB && p.q >= 5 ? 25 : 75, p.hs1, p.as1, tH, tA);
        pts.push({ i: i + 0.5, t: G.tAt(p.q, p.clock), wp: wpHome(recv, s), score: scorer, h: halfOf(p.q) });
      }
      // points the offense scored on the play, as for EPA in hike2vec/epa.py: a touchdown counts 7, the try 0
      let ph = dh - da;
      const isTry = (["61", "62", "15", "16"].includes(p.type) || /extra point|two-point|conversion attempt/.test(p.low)) && !/touchdown|yd rush|yard rush| pass from|yrd/.test(p.low);
      if (isTry && Math.abs(ph) <= 2) ph = 0;
      if (Math.abs(ph) >= 6) ph = 7 * Math.sign(ph);
      p.ptsOff = p.off ? (p.off === home.id ? ph : -ph) : 0;
    });
    // EPA: expected points before the next play with a down in the same half (0 when the half ends), or the points
    // scored, minus expected points before this one
    for (let i = 0; i < plays.length; i++) {
      const p = plays[i];
      if (!p.valid) continue;
      let ep1 = null;
      const j = plays.findIndex((x, k) => k > i && x.valid);
      const nx = j >= 0 ? plays[j] : null;
      if (nx && halfOf(nx.q) === halfOf(p.q)) ep1 = nx.off === p.off ? nx.ep0 : -nx.ep0;
      else if (nx || G.state === "post" || plays.slice(i + 1).some((x) => isNum(x.q) && halfOf(x.q) > halfOf(p.q))) ep1 = 0;
      else if (ok(p.e)) { const v = epOf(p.e.down, p.e.togo, p.e.yl, hsecOf(p.q, wclk(p.q, p.clock))); ep1 = p.e.team === p.off ? v : -v; }
      p.epa = p.ptsOff !== 0 ? p.ptsOff - p.ep0 : ep1 === null ? null : ep1 - p.ep0;
    }
    // now: from where the last play left the ball, with the current clock and timeouts
    const last = plays[plays.length - 1];
    if (G.state === "in" && last && ok(last.e) && last.hs1 === last.hs0 && last.as1 === last.as0 && isNum(G.clock) && G.q) {
      const to = (t) => (isNum(t.used) ? clamp(toCap(G.q) - t.used, 0, 3) : 3);
      const s = state(last.e.team, G.q, G.clock, last.e.down, last.e.togo, last.e.yl, home.score, away.score, to(home), to(away));
      pts.push({ i: plays.length - 0.25, t: G.tAt(G.q, G.clock), wp: wpHome(last.e.team, s), now: true, h: halfOf(G.q) });
    }
    if (G.final) {
      const lastT = pts.length ? pts[pts.length - 1].t : 3600;
      pts.push({ i: plays.length, t: Math.max(lastT, G.q >= 5 ? G.tAt(G.q, 0) : 3600), wp: G.final.hs > G.final.as ? 1 : G.final.hs < G.final.as ? 0 : 0.5, end: true, h: 9 });
    }
    // college overtime: no clock, so its points are spread evenly across each period's slot on the chart
    if (CFB) {
      const byQ = new Map();
      pts.forEach((x) => { const pl = plays[Math.min(plays.length - 1, Math.floor(x.i))]; const q = x.end ? null : pl && pl.q; if (q >= 5) { if (!byQ.has(q)) byQ.set(q, []); byQ.get(q).push(x); } });
      byQ.forEach((xs, q) => xs.forEach((x, k) => { x.t = 3600 + (q - 5 + (k + 1) / (xs.length + 1)) * G.otLen; }));
      const end = pts.find((x) => x.end), qMax = Math.max(G.q || 0, ...byQ.keys());   // the feed's period can lag at the final
      if (end && qMax >= 5) end.t = 3600 + (qMax - 4) * G.otLen;
    }
    G.points = pts;
    // each play's change in win probability (home team's view): the last point at or before it to the next one after.
    // Not across halftime: the model's guess at the second-half kickoff and where the drive really starts differ, and
    // that gap isn't the last play's doing.
    let k = 0;
    plays.forEach((p, i) => {
      while (k + 1 < pts.length && pts[k + 1].i <= i) k++;
      const before = pts[k] && pts[k].i <= i ? pts[k] : null;
      const after = pts.find((x) => x.i > i);
      p.wpB = before ? before.wp : null; p.wpA = after ? after.wp : null;
      p.dwp = before && after && p.kind !== "other" && (before.h === after.h || after.h === 9 || after.score) ? after.wp - before.wp : null;
    });
    // a point's caption is the play that led to it
    pts.forEach((x) => { let j = Math.ceil(x.i) - 1; if (x.i % 1) j = Math.floor(x.i); while (j >= 0 && plays[j].kind === "other") j--; x.play = j >= 0 ? plays[j] : null; });
    G.wp = pts.length ? pts[pts.length - 1].wp : null;
  }

  // college play text: full names ("Rocco Becht pass complete to ..."), initials on some plays, and the stats crews'
  // "Shotgun #16 A.Manning pass complete short left to #11 M.Terry III" (hike2vec/parse.py college_actors)
  const C_PASS = /^(.+?) pass(?:es)?\b/, C_SACK = /^(.+?) sacked\b/, C_RUSH = /^(.+?) (?:run|rush|rushed|runs|scrambles?)\b/;
  const C_TARGET = /\bpass(?: complete| incomplete)?(?: short| deep)?(?: left| middle| right)? (?:to|intended for) (.+?)(?= for |,| \(|\.\s*$|\s*$| caught| dropped| thrown)/;
  const C_FORMATION = /^(?:No Huddle-Shotgun|No Huddle|Shotgun|Pistol)\s+/i, C_JERSEY = /#\d+\s*/g;
  const C_TD_PASS = /^(.+?) \d+ (?:Yd|Yard|Yds) [Pp]ass [Ff]rom (.+?)(?= \(|,|\.?\s*$)/, C_TD_RUSH = /^(.+?) \d+ (?:Yd|Yard|Yds) (?:Run|Rush)\b/;
  const C_LASTFIRST = /^([A-Z][\w'\-]+(?: (?:Jr\.|Sr\.|II|III|IV|[A-Z][\w'\-]+))*), ([A-Z][\w'.\-]+(?: [A-Z][\w'.\-]+)*)$/;
  const cName = (x) => {
    if (!x) return null;
    x = x.trim().replace(/[.,]+$/, "");
    const m = C_LASTFIRST.exec(x); if (m) x = `${m[2]} ${m[1]}`;
    return !x || !/^[A-Z]/.test(x) || x.length > 40 || /^(team|penalty)/i.test(x) ? null : x;
  };
  function collegeActors(body, kind) {
    body = body.replace(C_JERSEY, "").replace(C_FORMATION, "").trim();
    let m = C_TD_PASS.exec(body);
    if (m) return { passer: cName(m[2]), target: cName(m[1]) };
    m = C_TD_RUSH.exec(body);
    if (m) return { rusher: cName(m[1]) };
    if (kind === "pass") {
      m = C_SACK.exec(body) || C_PASS.exec(body) || C_RUSH.exec(body);
      const t = C_TARGET.exec(body);
      return { passer: m ? cName(m[1]) : null, target: t ? cName(t[1]) : null };
    }
    if (kind === "rush") { m = C_RUSH.exec(body); return { rusher: m ? cName(m[1]) : null }; }
    return {};
  }

  // team numbers and player EPA from the plays, as on the rest of the site: passes (with sacks and scrambles) and
  // runs, without kneel-downs, spikes, and plays wiped out by a penalty
  function liveStats(G) {
    const tm = {}, pl = new Map();
    for (const id of [G.home.id, G.away.id]) tm[id] = { n: 0, epa: 0, succ: 0, db: 0, dbE: 0, ru: 0, ruE: 0, yds: 0, to: 0, expl: 0 };
    for (const p of G.plays) {
      if (!p.off || !(p.kind === "pass" || p.kind === "rush")) continue;
      if (/kneels|takes a knee|kneel down|spiked|no play/.test(p.low)) continue;
      const t = tm[p.off];
      const lost = /intercepted/.test(p.low) || (/fumble/.test(p.low) && (() => { const r = /recovered by ([A-Z][A-Z&]{1,5})\b/.exec(p.text); return r && alias(r[1]) !== alias(G.T[p.off].abbr); })());
      if (lost) t.to++;
      if (isNum(p.yds)) { t.yds += +p.yds; if (+p.yds >= (p.kind === "pass" ? 20 : 10)) t.expl++; }
      if (!isNum(p.epa)) continue;
      t.n++; t.epa += p.epa; t.succ += p.epa > 0 ? 1 : 0;
      if (p.kind === "pass") { t.db++; t.dbE += p.epa; } else { t.ru++; t.ruE += p.epa; }
      const body = cleanText(p.text);
      const add = (nm, role) => {
        if (!nm) return;
        const key = `${p.off}|${nm}`;
        const r = pl.get(key) || { name: shortName(nm), team: p.off, epa: 0, db: 0, ru: 0, tg: 0 };
        r.epa += p.epa; r[role]++; pl.set(key, r);
      };
      if (CFB) {
        const c = collegeActors(body, p.kind);
        add(c.passer, "db"); add(c.rusher, "ru"); add(c.target, "tg");
      } else {
        const a = RE_ACTOR.exec(body), g = p.kind === "pass" ? RE_TARGET.exec(body) : null;
        if (a) add(a[1], p.kind === "pass" ? "db" : "ru");
        if (g) add(g[1], "tg");
      }
    }
    return { tm, players: [...pl.values()] };
  }

  // ---------------------------------------------------------------- page pieces
  const dpct = (d) => (!isNum(d) ? "" : Math.abs(d) < 0.005 ? "0%" : `${d > 0 ? "+" : "−"}${Math.round(Math.abs(d) * 100)}%`);
  const qName = (q) => (q >= 5 ? (q === 5 ? "OT" : `${q - 4}OT`) : ord(q));
  const playDD = (p) => (p.valid ? `${ord(p.s.down)} & ${p.s.togo >= p.s.yl ? "Goal" : p.s.togo}` : "");
  const sideCls = (G, id) => (id === G.home.id ? "h" : "a");
  function statusLine(G) {
    const st = G.status, t = st.type || {};
    if (G.state === "pre") return `Kickoff ${dateFmt(G.date)}, ${timeFmt(G.date)}`;
    if (G.state === "post") return t.detail && /OT/.test(t.detail) ? "Final, overtime" : "Final";
    if (/HALFTIME/.test(t.name || "")) return "Halftime";
    if (/END_PERIOD/.test(t.name || "")) return `End of the ${ord(G.q)}`;
    return `${G.q >= 5 ? qName(G.q) : `${ord(G.q)} quarter`} · ${esc(st.displayClock || "")}`;
  }
  const FOOTBALL = `<svg class="poss" viewBox="0 0 20 12" aria-hidden="true"><ellipse cx="10" cy="6" rx="9" ry="5.2"/><path d="M6.5 6h7M8.2 4.6v2.8M10 4.6v2.8M11.8 4.6v2.8"/></svg>`;
  function heroSide(G, t) {
    const to = G.state === "in" && isNum(t.used) && !(CFB && G.q >= 5) ? clamp(toCap(G.q) - t.used, 0, 3) : null;
    const name = t.site ? `<a href="#/team/${slugify(t.site.team)}">${esc(t.nick)}</a>` : esc(t.nick);
    const ball = G.state === "in" && t.poss ? `<span class="sr">has the ball</span>${FOOTBALL}` : "";
    const won = G.final && ((t.side === "home" && G.final.hs > G.final.as) || (t.side === "away" && G.final.as > G.final.hs));
    return `<div class="lg-side ${t.side}${G.final && !won ? " lost" : ""}">
      ${logo(t, "lg")}<div class="lg-name"><span class="nm">${name}${ball}</span>
        <span class="small faint">${esc(t.record || "")}${to !== null ? ` <span class="tos" title="${to} timeout${to === 1 ? "" : "s"} left" aria-label="${to} timeouts left">${[0, 1, 2].map((k) => `<i class="${k < to ? "on" : ""}"></i>`).join("")}</span>` : ""}</span></div>
      <b class="lg-score num" data-side="${t.side}">${G.state === "pre" ? "" : t.score}</b></div>`;
  }
  // after the game: who won, what the forecast said, and the winner's lowest point along the way
  function finalLine(G, pre) {
    const { hs, as } = G.final;
    if (hs === as) return `<div class="lg-wp"><p class="small muted lg-wp-note">Tie game.${isNum(pre) ? ` Before kickoff: ${esc(pre >= 0.5 ? G.home.nick : G.away.nick)} ${pct(Math.max(pre, 1 - pre))}.` : ""}</p></div>`;
    const w = hs > as ? G.home : G.away, of = (p) => (w === G.home ? p : 1 - p);
    const low = G.points.filter((p) => !p.end).reduce((m, p) => (!m || of(p.wp) < of(m.wp) ? p : m), null);
    const bits = [`${esc(w.nick)} win.`];
    if (isNum(pre)) bits.push(`Before kickoff, the model gave them ${pct(of(pre))}.`);
    if (low && of(low.wp) < 0.5) bits.push(`Their lowest point was ${pct(of(low.wp))}${low.play ? `, ${qName(low.play.q)} ${esc(low.play.clk || "")}` : ""}.`);
    return `<div class="lg-wp"><p class="small muted lg-wp-note">${bits.join(" ")}</p></div>`;
  }
  function heroHTML(G) {
    const last = G.plays[G.plays.length - 1];
    const dd = G.state === "in" && last && last.e && last.e.down >= 1 && last.e.down <= 4 && last.e.yl >= 1
      ? `${ord(last.e.down)} & ${last.e.togo >= last.e.yl ? "Goal" : last.e.togo} at ${spotText(G, last.e)}` : "";
    const red = dd && last.e.yl <= 20;
    const pre = G.pg ? G.pg.p_home : null;
    const wpH = isNum(G.wp) ? G.wp : G.state === "pre" ? pre : null;
    const since = isNum(pre) && isNum(G.wp) && G.state !== "pre" && !G.final ? G.wp - pre : null;
    const wpLine = G.final ? finalLine(G, pre) : isNum(wpH) ? `<div class="lg-wp">
        <div class="lg-wp-nums"><span class="a"><b class="num">${pct(1 - wpH)}</b> ${esc(G.away.abbr)}</span><span class="lg-wp-k">${G.final ? "Final" : G.state === "pre" ? "Pregame win probability" : "Win probability"}</span><span class="h">${esc(G.home.abbr)} <b class="num">${pct(wpH)}</b></span></div>
        <div class="prob lg-bar" role="img" aria-label="${esc(`${G.away.nick} ${pct(1 - wpH)}, ${G.home.nick} ${pct(wpH)}`)}"><i style="width:${(1 - wpH) * 100}%"></i><i style="width:${wpH * 100}%"></i></div>
        ${G.state === "pre" || G.final ? "" : `<p class="small faint lg-wp-note">${isNum(pre) ? `Before kickoff: ${esc(pre >= 0.5 ? G.home.nick : G.away.nick)} ${pct(Math.max(pre, 1 - pre))}.` : ""}${isNum(since) && Math.abs(since) >= 0.005 ? ` Since then, ${esc(since > 0 ? G.home.nick : G.away.nick)} ${dpct(Math.abs(since))}.` : ""}</p>`}
      </div>` : "";
    return `
      ${heroSide(G, G.away)}
      <div class="lg-mid">
        <span class="lg-clock">${statusLine(G)}</span>
        ${dd ? `<span class="lg-dd${red ? " red" : ""}">${esc(dd)}</span>` : G.state === "pre" && G.venue ? `<span class="small faint">${esc(G.venue)}</span>` : ""}
        ${G.state !== "pre" && G.home.lines.length ? lineScore(G) : ""}
      </div>
      ${heroSide(G, G.home)}
      ${wpLine}`;
  }
  function spotText(G, e) {
    if (e.yl === 50) return "midfield";
    const own = e.team, opp = own === G.home.id ? G.away : G.home;
    return e.yl > 50 ? `${G.T[own].abbr} ${100 - e.yl}` : `${opp.abbr} ${e.yl}`;
  }
  function lineScore(G) {
    const n = Math.max(G.home.lines.length, G.away.lines.length, 4);
    const hd = Array.from({ length: n }, (_, k) => `<th>${k < 4 ? k + 1 : k === 4 ? "OT" : `${k - 3}OT`}</th>`).join("");
    const row = (t) => `<tr><th scope="row">${esc(t.abbr)}</th>${Array.from({ length: n }, (_, k) => `<td>${esc(t.lines[k] ?? "")}</td>`).join("")}<td class="tot">${t.score}</td></tr>`;
    return `<table class="lg-lines" aria-label="Score by quarter"><thead><tr><th></th>${hd}<th class="tot">T</th></tr></thead><tbody>${row(G.away)}${row(G.home)}</tbody></table>`;
  }

  // the win probability chart: the visitors' chance on top and the home team's below, the same order as the score,
  // the whole game across
  function wpChart(el, G) {
    const pts = G.points;
    if (pts.length < 2) { el.innerHTML = `<p class="faint small lg-empty">${G.state === "pre" ? "The chart starts at kickoff." : "Waiting for the first plays."}</p>`; return; }
    const nOT = Math.max(0, G.q - 4, ...pts.map((p) => (p.t > 3600 ? Math.ceil((p.t - 3600) / G.otLen) : 0)));
    const T = 3600 + nOT * G.otLen;
    const W = Math.round(clamp(el.clientWidth || 720, 280, 1100)), H = W < 520 ? 210 : 260, P = { l: 40, r: 10, t: 14, b: 26 };
    const x = (t) => P.l + (clamp(t, 0, T) / T) * (W - P.l - P.r);
    const y = (w) => P.t + w * (H - P.t - P.b);   // w is the home team's chance, so the home side is the lower half
    const y50 = y(0.5);
    const line = pts.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.wp).toFixed(1)}`).join("");
    const area = `${line}L${x(pts[pts.length - 1].t).toFixed(1)},${y50}L${x(pts[0].t).toFixed(1)},${y50}Z`;
    const qs = [];
    for (let k = 1; k * 900 < 3600 || (k - 4) * G.otLen + 3600 < T; k++) { const t = k <= 4 ? k * 900 : 3600 + (k - 4) * G.otLen; if (t < T) qs.push(t); }
    const qLab = [...Array(4).keys()].map((k) => `<text x="${x(k * 900 + 450)}" y="${H - 7}" text-anchor="middle">${ord(k + 1)}</text>`).join("")
      + [...Array(nOT).keys()].map((k) => `<text x="${x(3600 + (k + 0.5) * G.otLen)}" y="${H - 7}" text-anchor="middle">${k ? `${k + 1}OT` : "OT"}</text>`).join("");
    const grid = [0.25, 0.75].map((w) => `<line class="grid-line" x1="${P.l}" x2="${W - P.r}" y1="${y(w)}" y2="${y(w)}"/><text x="${P.l - 7}" y="${y(w) + 4}" text-anchor="end" class="${w > 0.5 ? "th" : "ta"}">75%</text>`).join("")
      + `<line class="mid-line" x1="${P.l}" x2="${W - P.r}" y1="${y50}" y2="${y50}"/><text x="${P.l - 7}" y="${y50 + 4}" text-anchor="end">50%</text>`
      + qs.map((t) => `<line class="q-line" x1="${x(t)}" x2="${x(t)}" y1="${P.t}" y2="${H - P.b}"/>`).join("");
    const marks = pts.filter((p) => p.score).map((p) => `<circle class="score-pt ${sideCls(G, p.score)}" cx="${x(p.t).toFixed(1)}" cy="${y(p.wp).toFixed(1)}" r="3.6"/>`).join("");
    const lastP = pts[pts.length - 1];
    const now = G.state === "in" ? `<circle class="now-ring" cx="${x(lastP.t)}" cy="${y(lastP.wp)}" r="9"/><circle class="now-pt" cx="${x(lastP.t)}" cy="${y(lastP.wp)}" r="4.2"/>` : "";
    const lab = (t, top) => `<g class="wp-team ${t === G.home ? "h" : "a"}"><text x="${P.l + 8}" y="${top ? P.t + 15 : H - P.b - 8}">${esc(t.nick)}</text></g>`;
    const end = pts[pts.length - 1];
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="wp-svg" role="img" aria-label="${esc(`Win probability through the game. ${G.home.nick} ${pct(end.wp)}, ${G.away.nick} ${pct(1 - end.wp)}${G.final ? " at the end" : " now"}.`)}">
      <defs><clipPath id="wp-top"><rect x="0" y="0" width="${W}" height="${y50}"/></clipPath><clipPath id="wp-bot"><rect x="0" y="${y50}" width="${W}" height="${H - y50}"/></clipPath></defs>
      ${grid}${qLab}
      <path d="${area}" class="wp-area a" clip-path="url(#wp-top)"/><path d="${area}" class="wp-area h" clip-path="url(#wp-bot)"/>
      <path d="${line}" class="wp-line a" clip-path="url(#wp-top)"/><path d="${line}" class="wp-line h" clip-path="url(#wp-bot)"/>
      ${lab(G.away, true)}${lab(G.home, false)}${marks}${now}
      <line class="hover-line" x1="0" x2="0" y1="${P.t}" y2="${H - P.b}" style="display:none"/>
      <circle class="hover-pt" r="4.5" style="display:none"/>
      <rect class="wp-hit" x="${P.l}" y="0" width="${W - P.l - P.r}" height="${H}" fill="transparent"/></svg>`;
    const svg = $("svg", el), hit = $(".wp-hit", el), hl = $(".hover-line", el), hp = $(".hover-pt", el);
    const move = (e) => {
      const b = svg.getBoundingClientRect(), t = ((((e.clientX - b.left) / b.width) * W - P.l) / (W - P.l - P.r)) * T;
      let best = pts[0];
      for (const p of pts) if (p.t <= t) best = p;     // the latest state at that point in the game
      hl.setAttribute("x1", x(best.t)); hl.setAttribute("x2", x(best.t)); hl.style.display = "";
      hp.setAttribute("cx", x(best.t)); hp.setAttribute("cy", y(best.wp)); hp.setAttribute("class", `hover-pt ${best.wp >= 0.5 ? "h" : "a"}`); hp.style.display = "";
      const pl = best.play, hsc = pl ? pl.hs1 : 0, asc = pl ? pl.as1 : 0;
      const when = best.end ? "Final" : pl ? `${qName(pl.q)} ${esc(pl.clk || "")}` : "Kickoff";
      showTip(`<div class="wp-tip"><div class="wp-tip-h"><b>${when}</b><span class="faint">${esc(G.away.abbr)} ${asc}, ${esc(G.home.abbr)} ${hsc}</span></div>
        <div class="wp-tip-p"><span class="${best.wp >= 0.5 ? "h" : "a"}">${esc(best.wp >= 0.5 ? G.home.nick : G.away.nick)} ${pct(Math.max(best.wp, 1 - best.wp))}</span></div>
        ${pl && !best.end ? `<div class="wp-tip-t">${esc(cleanText(pl.text).slice(0, 180))}</div>` : ""}</div>`, e);
    };
    const out = () => { hl.style.display = hp.style.display = "none"; hideTip(); };
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerdown", (e) => { move(e); });
    hit.addEventListener("pointerleave", out);
    hit.addEventListener("pointercancel", out);
  }

  function swingsHTML(G) {
    const top = G.plays.filter((p) => isNum(p.dwp)).sort((a, b) => Math.abs(b.dwp) - Math.abs(a.dwp)).slice(0, 5);
    if (!top.length) return `<p class="faint small">Nothing yet.</p>`;
    return `<ol class="swings">${top.map((p) => {
      const t = p.dwp > 0 ? G.home : G.away;
      return `<li><span class="sw-amt ${sideCls(G, t.id)}">${dpct(Math.abs(p.dwp)).replace("+", "")}<span class="sw-who">${esc(t.abbr)}</span></span>
        <span class="sw-body"><span class="small faint">${qName(p.q)} ${esc(p.clk || "")}${p.valid ? ` · ${playDD(p)}` : ""}</span><span class="sw-text">${esc(cleanText(p.text))}</span></span></li>`;
    }).join("")}</ol>`;
  }

  function numbersHTML(G, S) {
    const a = S.tm[G.away.id], h = S.tm[G.home.id];
    if (!a.n && !h.n) return `<p class="faint small">Nothing yet.</p>`;
    const per = (t, k, n) => (t[n] ? t[k] / t[n] : null);
    const rows = [
      ["EPA per play", per(a, "epa", "n"), per(h, "epa", "n"), (v) => sgn(v, 2), "Expected points added per pass or run. Higher is better for the offense."],
      ["Success rate", per(a, "succ", "n"), per(h, "succ", "n"), (v) => pct(v), "Share of plays that added expected points."],
      ["EPA per dropback", per(a, "dbE", "db"), per(h, "dbE", "db"), (v) => sgn(v, 2), "Passes, sacks, and scrambles."],
      ["EPA per run", per(a, "ruE", "ru"), per(h, "ruE", "ru"), (v) => sgn(v, 2), "Designed runs."],
      ["Yards per play", per(a, "yds", "n"), per(h, "yds", "n"), (v) => fmt(v, 1), "Passes and runs."],
      ["Explosive plays", a.expl, h.expl, (v) => String(v), "Passes of 20 yards or more and runs of 10 or more."],
      ["Turnovers", a.to, h.to, (v) => String(v), "Interceptions and lost fumbles."],
    ];
    const better = (k, va, vh) => (!isNum(va) || !isNum(vh) || va === vh ? "" : (k === "Turnovers" ? va < vh : va > vh) ? "a" : "h");
    return `<table class="lg-num"><thead><tr><th class="l" scope="col"><span class="sr">Stat</span></th><th scope="col">${logo(G.away)}<span class="sr">${esc(G.away.nick)}</span></th><th scope="col">${logo(G.home)}<span class="sr">${esc(G.home.nick)}</span></th></tr></thead><tbody>
      ${rows.map(([k, va, vh, f, tipT]) => { const b = better(k, va, vh); return `<tr><th class="l" scope="row" title="${esc(tipT)}">${k}</th><td class="${b === "a" ? "lead a" : ""}">${isNum(va) ? f(va) : "–"}</td><td class="${b === "h" ? "lead h" : ""}">${isNum(vh) ? f(vh) : "–"}</td></tr>`; }).join("")}
      </tbody></table><p class="note">Plays: ${a.n} for ${esc(G.away.abbr)}, ${h.n} for ${esc(G.home.abbr)}. Passes and runs only, without kneel-downs and spikes.</p>`;
  }

  function playersHTML(G, S) {
    const ps = S.players.filter((p) => p.db + p.ru + p.tg >= 3).sort((a, b) => b.epa - a.epa);
    if (!ps.length) return `<p class="faint small">Nothing yet.</p>`;
    const role = (p) => { const r = [["db", "dropback"], ["ru", "run"], ["tg", "target"]].filter(([k]) => p[k]).sort((a, b) => p[b[0]] - p[a[0]]); return r.map(([k, l]) => `${p[k]} ${l}${p[k] === 1 ? "" : "s"}`).join(", "); };
    const row = (p) => `<tr><td class="l"><span class="teamcell">${logo(G.T[p.team])}<span class="nm"><b>${esc(p.name)}</b></span></span></td><td class="l faint small hide-xs">${role(p)}</td><td class="num"><b class="${p.epa >= 0 ? "pos" : "neg"}">${sgn(p.epa, 1)}</b></td></tr>`;
    const best = ps.slice(0, 6), worst = ps.length > 8 ? ps.slice(-2) : [];
    return `<table class="lg-pl"><thead><tr><th class="l" scope="col">Player</th><th class="l hide-xs" scope="col">Plays</th><th scope="col" title="Total expected points added on the player's dropbacks, runs, and targets.">EPA</th></tr></thead>
      <tbody>${best.map(row).join("")}${worst.length ? `<tr class="gap"><td colspan="3"></td></tr>${worst.map(row).join("")}` : ""}</tbody></table>
      <p class="note">Total EPA on each player's dropbacks, runs, and targets. A completion counts for both the passer and the receiver.</p>`;
  }

  function drivesHTML(G, open) {
    const curId = G.state === "in" && G.drives.length ? G.drives[G.drives.length - 1].id : null;
    const out = [];
    for (let di = G.drives.length - 1; di >= 0; di--) {
      const d = G.drives[di], t = G.T[d.team];
      const real = d.plays.filter((p) => p.kind !== "other");
      const v = real.filter((p) => isNum(p.dwp));
      let dw = v.length ? v.reduce((a, p) => a + p.dwp, 0) : null;
      if (isNum(dw) && t && t.side === "away") dw = -dw;
      const isCur = d.id === curId && !d.result;   // ESPN names the result as soon as the drive ends
      const res = isCur ? "In progress" : d.result;
      const pts = d.plays.reduce((s, p) => s + (p.hs1 - p.hs0) + (p.as1 - p.as0), 0);
      const tag = d.isScore || pts > 0 ? "dr-score" : /interception|fumble|downs|safety/i.test(res) ? "dr-lost" : "";
      const rows = d.plays.map((p) => {
        if (p.kind === "other") return `<li class="pl other"><span class="pl-when mono">${esc(p.clk || "")}</span><span class="pl-text">${esc(cleanText(p.text) || p.ttext)}</span></li>`;
        const dwOff = isNum(p.dwp) && t ? (t.side === "home" ? p.dwp : -p.dwp) : null;   // the drive team's view, so the rows add up to the drive
        const big = isNum(p.dwp) && Math.abs(p.dwp) >= 0.08;   // tinted with the color of the team it helped
        return `<li class="pl${p.hs1 !== p.hs0 || p.as1 !== p.as0 ? " scoring" : ""}${big ? ` big ${p.dwp > 0 ? "h" : "a"}` : ""}">
          <span class="pl-when mono">${esc(p.clk || "")}${p.valid ? `<span>${playDD(p)}</span>` : ""}</span>
          <span class="pl-text">${esc(cleanText(p.text) || p.ttext)}</span>
          <span class="pl-epa num ${isNum(p.epa) ? (p.epa >= 0 ? "pos" : "neg") : ""}" title="Expected points added">${isNum(p.epa) ? sgn(p.epa, 1) : ""}</span>
          <span class="pl-wp num ${isNum(dwOff) ? (dwOff > 0.004 ? "up" : dwOff < -0.004 ? "dn" : "") : ""}" title="Change in ${esc(t ? t.nick : "the offense")}'s win probability">${isNum(dwOff) ? dpct(dwOff) : ""}</span></li>`;
      }).join("");
      const isOpen = open.has(d.id) || (isCur && !open.has("x" + d.id));
      out.push(`<details class="drive ${tag}${t ? ` s-${t.side === "home" ? "h" : "a"}` : ""}${isCur ? " cur" : ""}" data-id="${esc(d.id)}"${isOpen ? " open" : ""}>
        <summary>${t ? logo(t) : `<span class="logo"></span>`}<span class="dr-main"><b>${esc(res || "Drive")}</b><span class="small faint">${esc([d.desc.replace(/, /g, " · "), d.q ? `${qName(d.q)} ${d.clk || ""}` : ""].filter(Boolean).join(" · "))}</span></span>
          ${isNum(dw) ? `<span class="dr-wp num ${dw > 0.004 ? "up" : dw < -0.004 ? "dn" : ""}" title="Change in ${esc(t ? t.nick : "the offense")}'s win probability over the drive">${dpct(dw)}</span>` : "<span></span>"}<span class="chev" aria-hidden="true"></span></summary>
        <ol class="pls">${rows}</ol></details>`);
    }
    return out.join("") || `<p class="faint small" style="padding:14px 18px">No plays yet.</p>`;
  }

  function pregameHTML(G) {
    const g = G.pg;
    if (!g) return "";
    const h = G.home, a = G.away, fav = g.p_home >= 0.5 ? h : a;
    const sc = isNum(g.pts_home) ? `${esc(a.abbr)} ${Math.round(g.pts_away)}, ${esc(h.abbr)} ${Math.round(g.pts_home)}` : "";
    const lab = h.site && a.site ? `<a class="lab-a small" href="${labHref(h.site.team, a.site.team, G.neutral ? "n" : "a", G.stype === 3)}">${LAB_ICON}Matchup Lab →</a>` : "";
    const qbs = g.qb_away && g.qb_home ? `<p class="small muted" style="margin:6px 0 0">Expected quarterbacks: ${esc(g.qb_away)} and ${esc(g.qb_home)}.</p>` : "";
    const wx = g.wx ? `<p class="small muted" style="margin:6px 0 0">${g.wx.in ? "Indoors." : `${g.wx.src === "o" ? "Weather" : "Forecast"} at kickoff: ${esc(wxText(g.wx))}.`}</p>` : "";
    return `<div class="card lg-pre"><h2>Before kickoff</h2>
      <p style="margin:0">${esc(fav.nick)} by ${fmt(Math.abs(g.margin), 1)}${sc ? `, ${sc}` : ""}. ${esc(fav.nick)} ${pct(Math.max(g.p_home, 1 - g.p_home))} to win.</p>${qbs}${wx}
      <div class="g-foot" style="margin-top:10px"><span class="small faint">The game model's forecast, made before kickoff.</span>${lab}</div></div>`;
  }

  // ---------------------------------------------------------------- the page
  let teardown = null;
  const POLL = { in: 20000, pre: 60000 };
  async function viewGame(id) {
    const [games] = await Promise.all([get("games.json", true), liveModel()]);
    const pg = games ? [...games.upcoming, ...games.results].find((g) => String(g.id) === String(id)) || null : null;
    let G = null, timer = 0, ticker = 0, fails = 0, lastOk = 0, alive = true, ro = null;
    const open = new Set();   // drives the reader opened ("x"+id: the drive in progress, closed by the reader)
    const fetchGame = async () => {
      const r = await fetch(`${FEED}/summary?event=${encodeURIComponent(id)}`);
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    };
    app.innerHTML = `<div class="loading">${art("mark")}<span>Loading the game…</span></div>`;
    const draw = (js) => {
      const prev = G;
      G = readGame(js, pg);
      const S = liveStats(G);
      const title = `${G.away.abbr} ${G.state === "pre" ? "at" : `${G.away.score}, ${G.home.abbr} ${G.home.score}`}${G.state === "pre" ? ` ${G.home.abbr}` : ""}`;
      document.title = `${G.state === "in" ? "● " : ""}${title} · ${G.state === "post" ? "Final" : G.state === "in" ? `${qName(G.q)} ${G.status.displayClock || ""}` : LG} · hike2vec`;
      if (!prev) {
        app.innerHTML = `<div class="lg-page" data-tc="${esc(tcPair(G.away, G.home, G.neutral ? "" : "2"))}">
          <div class="lg-top"><a class="back" href="#/games">← Games</a><span class="lg-state" id="lg-state"></span></div>
          <section class="card lg-hero" id="lg-hero" aria-label="Score"></section>
          <div class="sr" aria-live="polite" id="lg-say"></div>
          <div class="lg-grid">
            <div class="lg-main">
              <div class="card lg-chart-card" ${LIVE ? "" : "hidden"}><div class="section-head"><h2>Win probability</h2><span class="small faint">Before every play · <a href="#/method?card=wp">how it works</a></span></div><div class="chart" id="lg-chart"></div></div>
              <div class="card flush lg-drives lg-ingame"><div class="section-head lg-pad"><h2>Drives</h2><span class="small faint lg-legend"><span>EPA: expected points added</span><span>%: change in the driving team's win chance</span></span></div><div id="lg-drives"></div></div>
            </div>
            <aside class="lg-side-col">
              <div class="card lg-ingame" data-live="1"><h2>Biggest swings</h2><div id="lg-swings"></div></div>
              <div class="card lg-ingame"><h2>By the numbers</h2><div id="lg-nums"></div></div>
              <div class="card lg-ingame"><h2>Players</h2><div id="lg-players"></div></div>
              <div id="lg-pre"></div>
            </aside>
          </div></div>`;
        $("#lg-drives").addEventListener("toggle", (e) => {
          const d = e.target.closest && e.target.closest("details.drive"); if (!d) return;
          const cur = d.classList.contains("cur");
          if (cur) { if (d.open) open.delete("x" + d.dataset.id); else open.add("x" + d.dataset.id); }
          else if (d.open) open.add(d.dataset.id); else open.delete(d.dataset.id);
        }, true);
      }
      $$(".lg-ingame").forEach((el) => { el.hidden = G.state === "pre" || (el.dataset.live && !LIVE); });
      const was = $$("#lg-hero .lg-bar i").map((i) => i.style.width);
      $("#lg-hero").innerHTML = heroHTML(G);
      const bar = $$("#lg-hero .lg-bar i");     // the bar moves from where it was
      if (was.length === 2 && bar.length === 2) {
        const now = bar.map((i) => i.style.width);
        bar.forEach((i, k) => { i.style.width = was[k]; });
        requestAnimationFrame(() => requestAnimationFrame(() => bar.forEach((i, k) => { i.style.width = now[k]; })));
      }
      $("#lg-hero").classList.toggle("is-live", G.state === "in");
      if (prev) for (const t of ["home", "away"]) if (prev[t].score !== G[t].score) { const el = $(`.lg-score[data-side="${t}"]`); if (el) { el.classList.add("bump"); } }
      if (LIVE) { wpChart($("#lg-chart"), G); $("#lg-swings").innerHTML = swingsHTML(G); }
      if (LIVE && !prev && window.ResizeObserver) {   // redraw the chart when its width changes (rotation, window resize)
        let w0 = $("#lg-chart").clientWidth, rt = 0;
        ro = new ResizeObserver(() => { const w = $("#lg-chart") && $("#lg-chart").clientWidth; if (w && Math.abs(w - w0) > 8) { w0 = w; clearTimeout(rt); rt = setTimeout(() => G && wpChart($("#lg-chart"), G), 120); } });
        ro.observe($("#lg-chart"));
      }
      $("#lg-nums").innerHTML = numbersHTML(G, S);
      $("#lg-players").innerHTML = playersHTML(G, S);
      $("#lg-drives").innerHTML = drivesHTML(G, open);
      $("#lg-pre").innerHTML = pregameHTML(G);
      if (prev && (prev.home.score !== G.home.score || prev.away.score !== G.away.score || prev.state !== G.state)) {
        $("#lg-say").textContent = `${G.away.nick} ${G.away.score}, ${G.home.nick} ${G.home.score}. ${statusLine(G).replace(/<[^>]+>/g, "")}.`;
      }
      lastOk = Date.now(); fails = 0; stamp();
    };
    const stamp = () => {
      const el = $("#lg-state"); if (!el || !G) return;
      if (G.state === "post") { el.innerHTML = `<span class="pill final-pill">Final</span>`; return; }
      const ago = Math.round((Date.now() - lastOk) / 1000);
      const live = G.state === "in";
      el.innerHTML = `${live ? `<span class="live-pill"><i></i>Live</span>` : `<span class="pill">Not started</span>`}<span class="small faint">${fails ? "Reconnecting…" : `Updated ${ago < 5 ? "just now" : ago < 60 ? `${ago}s ago` : `${Math.round(ago / 60)} min ago`}`}</span>`;
    };
    const schedule = () => {
      clearTimeout(timer);
      if (!alive || !G || G.state === "post" || document.hidden) return;
      timer = setTimeout(tick, (POLL[G.state] || 60000) * (fails ? Math.min(2 ** fails, 6) : 1));
    };
    const tick = async () => {
      try { draw(await fetchGame()); } catch (e) { fails++; stamp(); }
      schedule();
    };
    const onVis = () => { if (!document.hidden && G && G.state !== "post" && Date.now() - lastOk > 10000) tick(); else schedule(); };
    try {
      draw(await fetchGame());
    } catch (e) {
      app.innerHTML = `<div class="lg-top"><a class="back" href="#/games">← Games</a></div><div class="card">Couldn't load this game (${esc(e.message)}). <a href="#/games">Back to Games</a></div>`;
      return;
    }
    document.addEventListener("visibilitychange", onVis);
    ticker = setInterval(stamp, 5000);
    schedule();
    teardown = () => { alive = false; if (ro) ro.disconnect(); clearTimeout(timer); clearInterval(ticker); document.removeEventListener("visibilitychange", onVis); };
  }

  // ---------------------------------------------------------------- the scoreboard (Games page cards, nav dot)
  // Read only while a game could be on: from kickoff to five hours after, by the schedule in games.json.
  const SB = { map: new Map(), at: 0, timer: 0, subs: new Set(), recv: new Map(), wp: new Map() };
  const inWindow = (games) => {
    const now = Date.now();
    return (games ? games.upcoming : []).filter((g) => { const k = new Date(g.date).getTime(); return liveOK(g) && k - 10 * 60e3 <= now && now <= k + 5 * 3600e3; });
  };
  const gameWindow = (games) => inWindow(games).length > 0;
  // the scoreboard pages to read: the NFL's is one page; college reads the day (Eastern time) of each big game that
  // could be on, from the FBS board, and from the FCS board for games between two FCS teams
  const sbUrls = (games) => {
    if (!CFB) return [`${FEED}/scoreboard`];
    const out = new Set();
    for (const g of inWindow(games)) {
      const d = new Date(g.date).toLocaleDateString("en-CA", { timeZone: "America/New_York" }).replace(/-/g, "");
      const fcs = [g.home, g.away].every((t) => TEAMS[t] && TEAMS[t].conf === "FCS");
      out.add(`${FEED}/scoreboard?dates=${d}&groups=${fcs ? 81 : 80}&limit=300`);
    }
    return [...out];
  };
  function readBoard(js) {
    const m = new Map();
    for (const e of js.events || []) {
      const c = (e.competitions || [])[0] || {}, st = c.status || e.status || {}, sit = c.situation || {};
      // the feed drops the team with the ball for a beat after kickoffs and some timeouts; the last play's end says who has it
      const lp = sit.lastPlay || {}, poss = sit.possession || ((lp.end || {}).team || {}).id || "";
      const t = {};
      for (const x of c.competitors || []) t[x.homeAway] = { id: String(x.team.id), abbr: x.team.abbreviation, score: Number(x.score) || 0 };
      if (!t.home || !t.away) continue;
      m.set(String(e.id), { state: (st.type || {}).state, name: (st.type || {}).name, q: st.period, clock: secs(st.displayClock), disp: st.displayClock,
        detail: (st.type || {}).shortDetail, home: t.home, away: t.away, neutral: !!c.neutralSite,
        // down is -1 on kickoffs and extra points, with no spot: no line of scrimmage to show
        sit: sit.down >= 1 && sit.down <= 4 ? { down: sit.down, togo: sit.distance, poss: String(poss), spot: sit.possessionText || "", yardLine: sit.yardLine,
          toH: sit.homeTimeouts, toA: sit.awayTimeouts, red: !!sit.isRedZone, dd: sit.shortDownDistanceText || "" } : null });
    }
    return m;
  }
  // the team that ran the first play from scrimmage got the opening kickoff (first half only; one look per game)
  async function opener(id) {
    if (SB.recv.has(id)) return SB.recv.get(id);
    SB.recv.set(id, null);
    try {
      const js = await (await fetch(`${FEED}/summary?event=${encodeURIComponent(id)}`)).json();
      for (const d of (js.drives || {}).previous || []) for (const p of d.plays || []) {
        const s = p.start || {};
        if (s.down >= 1 && s.down <= 4 && s.team) { SB.recv.set(id, String(s.team.id)); return SB.recv.get(id); }
      }
    } catch (e) { SB.recv.delete(id); }
    return SB.recv.get(id) ?? null;
  }
  // between snaps (kickoffs, extra points, a gap in the feed) there's no spot to price, so the card keeps the last number
  function boardWP(b, g) {
    if (!LIVE || !b || b.state !== "in") return null;
    const k = String(g ? g.id : ""), w = boardWP0(b, g);
    if (isNum(w)) SB.wp.set(k, w);
    return isNum(w) ? w : SB.wp.get(k) ?? null;
  }
  function boardWP0(b, g) {
    const s = b.sit, H = b.home, A = b.away;
    if (!s || !(s.poss === H.id || s.poss === A.id) || !isNum(b.clock) || !b.q) return null;
    const isH = s.poss === H.id, me = isH ? H : A;
    const sp = /^(\S+)\s+(\d+)$/.exec(s.spot), n = sp ? +sp[2] : s.spot === "50" || /50$/.test(s.spot) ? 50 : null;
    if (!isNum(n)) return null;
    const yl = sp && alias(sp[1]) === alias(me.abbr) ? 100 - n : n;
    const m = isNum(g && g.margin) ? g.margin : 0, rv = SB.recv.get(String(g ? g.id : ""));
    const st = { diff: isH ? H.score - A.score : A.score - H.score, pre: isH ? m : -m, q: b.q, clock: b.clock, down: s.down, togo: s.togo, yl,
      toPos: isH ? s.toH : s.toA, toDef: isH ? s.toA : s.toH, home: b.neutral ? 0.5 : isH ? 1 : 0, recv2: halfOf(b.q) === 1 && rv && rv !== s.poss ? 1 : 0 };
    if (![st.toPos, st.toDef].every(isNum)) { st.toPos = 3; st.toDef = 3; }
    if (CFB && b.q >= 5) { st.toPos = 1; st.toDef = 1; st.clock = wclk(b.q, b.clock); }
    const w = wpOf(st);
    return isH ? w : 1 - w;
  }
  async function sbTick() {
    clearTimeout(SB.timer);
    const games = await get("games.json", true).catch(() => null);
    if (CFB) await teams().catch(() => null);      // poll ranks and levels pick the college games
    const on = () => gameWindow(games) || [...SB.map.values()].some((b) => b.state === "in");
    if (!on()) { setNavLive(false); return; }
    if (!document.hidden) {
      const big = new Set((games ? games.upcoming : []).filter(liveOK).map((g) => String(g.id)));
      const urls = sbUrls(games);
      const got = await Promise.all(urls.map(async (u) => {
        try { const r = await fetch(u); return r.ok ? readBoard(await r.json()) : null; } catch (e) { return null; }
      }));
      if (got.some(Boolean)) {   // a page that didn't load keeps its games from the last copy
        const m = new Map(SB.map);
        got.forEach((x) => x && x.forEach((b, k) => m.set(k, b)));
        if (CFB) [...m.keys()].forEach((k) => { if (!big.has(k)) m.delete(k); });
        SB.map = m; SB.at = Date.now();
      }
      const live = [...SB.map.values()].filter((b) => b.state === "in");
      if (live.length) await liveModel();
      await Promise.all([...SB.map.entries()].filter(([, b]) => b.state === "in" && halfOf(b.q) === 1).map(([k]) => opener(k)));
      setNavLive(live.length > 0);
      SB.subs.forEach((f) => f());
    }
    if (on()) SB.timer = setTimeout(sbTick, 30000);
  }
  function setNavLive(on) {
    const a = $('#nav a[data-route="games"]');
    if (a) { a.classList.toggle("has-live", on); a.setAttribute("aria-label", on ? "Games, live now" : "Games"); }
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden && Date.now() - SB.at > 25000) sbTick(); });

  // ================================================================ STYLES
  const SS = { blk: "offense", x: 0, y: 1, season: null, conf: CFB ? "FBS" : "" };
  async function viewStyles() {
    await style();
    if (!STYLE) { app.innerHTML = `<div class="card">No style model yet.</div>`; return; }
    SS.season = SS.season || STYLE.current;
    const seasons = Object.keys(STYLE.seasons).map(Number).sort((a, b) => b - a);
    app.innerHTML = `
      <div class="page-head"><div><h1>Team styles</h1><p class="sub">How a team plays, separate from how well. ${CFB ? "Each team-season gets seven or eight tendencies per side of the ball from the play-by-play, like how often it throws when it doesn't have to, its pace, and its third- and fourth-down habits. Each is compared with all of Division I that season. College play-by-play doesn't record shotgun, huddles, pass depth, or run direction." : "Each team-season gets a dozen tendencies per side of the ball from the play-by-play, like how often it throws when it doesn't have to, how deep, how fast, and what it does on fourth down. Each is compared with the league that season."} A factor analysis of every team-season since 2009 boils those down to three named dimensions per side. A clustering step (k-means) sorts teams into five archetypes.</p></div>${art("latent")}</div>
      <div class="controls">${seg("blk", [["offense", "Offense"], ["defense", "Defense"]], SS.blk)}
        <select id="ss" aria-label="Season">${seasons.map((s) => `<option ${s === SS.season ? "selected" : ""}>${s}</option>`).join("")}</select>
        <select id="sx" aria-label="X axis"></select><select id="sy" aria-label="Y axis"></select>${CFB ? confSelect("sconf", SS.conf, RATINGS.teams) : ""}</div>
      <div class="grid g2 top"><div class="card"><div class="map-wrap" id="map"></div><p class="note">Each dot is a team. Hover for its numbers, or click to open it; dots in a crowd go unlabeled.</p></div><div id="archs"></div></div>
      <div class="section grid g3" id="dims"></div>`;
    onSeg("blk", (v) => { SS.blk = v; drawStyles(); });
    $("#ss").addEventListener("change", (e) => { SS.season = Number(e.target.value); drawStyles(); });
    $("#sx").addEventListener("change", (e) => { SS.x = Number(e.target.value); drawStyles(); });
    $("#sy").addEventListener("change", (e) => { SS.y = Number(e.target.value); drawStyles(); });
    if (CFB) $("#sconf").addEventListener("change", (e) => { SS.conf = e.target.value; drawStyles(); });
    drawStyles();
  }
  // scatter labels go where they have room, outliers first; a crowded dot keeps its hover tooltip and click instead.
  // Each label tries right, left, above and below its dot and is dropped if every spot hits a dot, a label or an axis title.
  function placeLabels(svg, W, H, cx, cy) {
    const box = (e) => { const b = e.getBBox(); return [b.x, b.y, b.x + b.width, b.y + b.height]; };
    const taken = [...svg.querySelectorAll(":scope > text")].map(box);          // the axis titles
    const pts = [...svg.querySelectorAll(".pt")].map((g) => { const c = g.querySelector("circle"); return { t: g.querySelector("text"), x: +c.getAttribute("cx"), y: +c.getAttribute("cy") }; });
    const clash = (b) => b[0] < 2 || b[2] > W - 2 || b[1] < 2 || b[3] > H - 2
      || taken.some((o) => b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3])
      || pts.some((q) => q.x + 7 > b[0] && q.x - 7 < b[2] && q.y + 7 > b[1] && q.y - 7 < b[3]);     // dot radius 6, plus its outline
    pts.sort((a, b) => Math.hypot(b.x - cx, b.y - cy) - Math.hypot(a.x - cx, a.y - cy)).forEach((p) => {
      // the label's real outline, measured at the origin: width, and how far it reaches above and below its baseline
      const bb = p.t.getBBox(), w = bb.width, up = -bb.y, down = bb.y + bb.height, mid = p.y + (up - down) / 2;
      const spot = [[p.x + 8, mid, "start", [p.x + 8, mid - up, p.x + 8 + w, mid + down]], [p.x - 8, mid, "end", [p.x - 8 - w, mid - up, p.x - 8, mid + down]],
        [p.x, p.y - 8 - down, "middle", [p.x - w / 2, p.y - 8 - down - up, p.x + w / 2, p.y - 8]],
        [p.x, p.y + 8 + up, "middle", [p.x - w / 2, p.y + 8, p.x + w / 2, p.y + 8 + up + down]]].find((s) => !clash(s[3]));
      if (!spot) { p.t.remove(); return; }
      p.t.setAttribute("x", spot[0]); p.t.setAttribute("y", spot[1]); p.t.setAttribute("text-anchor", spot[2]); p.t.removeAttribute("visibility");
      taken.push(spot[3]);
    });
  }
  function drawStyles() {
    const N = STYLE.names[SS.blk], key = SS.blk === "offense" ? "off" : "def", ak = SS.blk === "offense" ? "oa" : "da";
    const opts = (cur) => N.dims.map((d, i) => `<option value="${i}" ${i === cur ? "selected" : ""}>${esc(d.name)}</option>`).join("");
    $("#sx").innerHTML = opts(SS.x); $("#sy").innerHTML = opts(SS.y);
    const rows = (STYLE.seasons[SS.season] || []).filter((r) => !SS.conf || (TEAMS[r.team] && inConf(TEAMS[r.team], SS.conf)));
    const W = 520, H = 420, P = 36, sc = (v) => Math.max(-3, Math.min(3, v));
    const X = (v) => P + ((sc(v) + 3) / 6) * (W - 2 * P), Y = (v) => H - P - ((sc(v) + 3) / 6) * (H - 2 * P);
    const cols = ["#2a78d6", "#eb6834", "#0c7a0c", "#8a3ffc", "#c98500"];
    const dots = rows.map((r) => `<g class="pt" data-t="${esc(r.team)}"><circle class="dotm" cx="${X(r[key][SS.x])}" cy="${Y(r[key][SS.y])}" r="6" style="fill:${cols[r[ak]]}"/>
      <text font-size="10.5" visibility="hidden">${esc(TEAMS[r.team] ? TEAMS[r.team].abbr : r.team)}</text></g>`).join("");
    $("#map").innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto"><g class="axis"><line x1="${P}" x2="${W - P}" y1="${Y(0)}" y2="${Y(0)}"/><line x1="${X(0)}" x2="${X(0)}" y1="${P}" y2="${H - P}"/></g>
      <text x="${W - P}" y="${Y(0) - 6}" text-anchor="end" font-size="11">${esc(N.dims[SS.x].name)} →</text><text x="${X(0) + 6}" y="${P - 8}" font-size="11">↑ ${esc(N.dims[SS.y].name)}</text>${dots}</svg>`;
    // measure once the web font is in, or the labels are sized in the fallback font and collide when it swaps
    const svg = $("#map svg");
    document.fonts.ready.then(() => { if (svg.isConnected) placeLabels(svg, W, H, X(0), Y(0)); });
    $$("#map .pt").forEach((g) => {
      const r = rows.find((x) => x.team === g.dataset.t);
      g.addEventListener("mousemove", (e) => showTip(`<b>${esc(r.team)}</b> · ${esc(N.archetypes[r[ak]].name)}<br>${N.dims.map((d, i) => `${esc(d.name)}: ${sgn(r[key][i], 2)}`).join("<br>")}`, e));
      g.addEventListener("mouseleave", hideTip);
      g.addEventListener("click", () => { location.hash = `#/team/${slugify(r.team)}`; });
    });
    $("#archs").innerHTML = N.archetypes.map((a, i) => {
      const ts = rows.filter((r) => r[ak] === i);
      return `<div class="card" style="margin-bottom:12px"><div class="id-card" style="--c:${cols[i]};border:0;padding:0 0 0 14px;box-shadow:none"><div class="arch" style="font-size:16px">${esc(a.name)}</div><p class="desc" style="margin:2px 0 8px">${esc(a.desc)}</p></div>
        <div class="chips">${ts.map((r) => `<a class="chip" href="#/team/${slugify(r.team)}">${esc(r.team)}</a>`).join("") || `<span class="faint small">No teams this season.</span>`}</div></div>`;
    }).join("");
    const L = STYLE.loadings[SS.blk], labels = STYLE.labels[SS.blk];
    $("#dims").innerHTML = N.dims.map((d, k) => {
      const ld = L.features.map((f, j) => [f, L.loadings[k][j]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6);
      return `<div class="card factor-card"><h2>${esc(d.name)}</h2><p class="small muted" style="margin:0">High: ${esc(d.hi)}.<br>Low: ${esc(d.lo)}.</p><div class="loads">${ld.map(([f, v]) => `<div class="load"><span title="${esc(labels[f] || f)}">${esc(labels[f] || f)}</span><div class="bar"><i style="${v >= 0 ? `left:50%;width:${Math.min(Math.abs(v), 1) * 50}%;background:var(--accent)` : `right:50%;width:${Math.min(Math.abs(v), 1) * 50}%;background:var(--hot)`}"></i></div></div>`).join("")}</div></div>`;
    }).join("");
  }

  // ================================================================ METHOD
  // One compact card per model (docs/<league>/data/models.json, built by hike2vec/model_cards.py at every deploy).
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const day = (iso) => { if (!iso) return ""; const [y, m, d] = String(iso).slice(0, 10).split("-").map(Number); return `${MONTHS[m - 1]} ${d}, ${y}`; };
  let VERSIONING = "", TESTING = "";   // hover text, from models.json
  const PERF_KIND = { oos: "Out-of-sample results", partial: "Partial test", insample: "In-sample only", none: "No out-of-sample test" };

  function modelCard(m) {
    const p = m.perf || {}, ev = m.eval, tr = m.trained || {};
    const row = (k, v) => (v ? `<dt>${k}</dt><dd>${v}</dd>` : "");
    const tested = ev ? `<b>${esc([ev.period, ev.n].filter(Boolean).join(" · "))}</b><br>${esc(ev.method)}${ev.run ? `, run ${day(ev.run)}` : ""}`
      : `<span class="faint">Not separately evaluated.</span>`;
    const st = m.stale ? `<p class="mc-stale">Run before ${m.stale.name ? `${esc(m.stale.name)} ` : ""}v${esc(m.stale.v)} (${day(m.stale.date)}).</p>` : "";
    return `<article class="card mc" id="model-${esc(m.id)}">
      <header class="mc-head"><h3>${esc(m.name)}</h3><span class="mc-ver" title="${esc(`Released ${day(m.released)}. ${VERSIONING}`)}">v${esc(m.version)}</span></header>
      <p class="mc-purpose">${esc(m.purpose)}</p>
      <div class="mc-perf ${esc(p.kind || "none")}">
        <div class="mc-kind" title="${esc(TESTING)}">${PERF_KIND[p.kind] || PERF_KIND.none}</div>
        ${(p.tiles || []).length ? `<div class="mc-tiles">${p.tiles.map((t) => `<div title="${esc(t.h || "")}"><b>${esc(t.v)}</b><span>${esc(t.k)}</span></div>`).join("")}</div>` : ""}
        ${p.text ? `<p class="mc-note">${esc(p.text)}</p>` : ""}${(p.notes || []).map((n) => `<p class="mc-note">${esc(n)}</p>`).join("")}${st}
      </div>
      <dl class="mc-dl">${row("Tested", tested)}${row("Approach", esc(m.approach))}${row("Data", esc(m.data))}${row("Features", esc(m.features))}${row("Limits", esc(m.limits))}</dl>
      <footer class="mc-foot">
        <span>${tr.date ? `${esc(tr.label || "Last trained")}: <b>${day(tr.date)}</b>${tr.cadence ? ` · ${esc(tr.cadence)}` : ""}` : esc((tr.cadence || "").replace(/^./, (x) => x.toUpperCase()))}</span>
        <details class="mc-log"><summary>Version history (${(m.changelog || []).length})</summary>
          <ol>${(m.changelog || []).map((c) => `<li><b>v${esc(c.v)}</b> <span class="faint">${day(c.date)}</span> ${esc(c.note)}</li>`).join("")}</ol></details>
      </footer>
    </article>`;
  }

  function backtestTables(bt) {
    if (!bt || !bt.subsets) return "";
    const lab = Object.fromEntries((bt.models || []).map((m) => [m.key, m.label]));
    const table = (sub, title, note) => {
      const S = bt.subsets[sub];
      if (!S) return "";
      const keys = (bt.models || []).map((m) => m.key).filter((k) => S[k]);
      const best = Math.min(...keys.filter((k) => k !== "line").map((k) => S[k].log_loss));
      return `<h3 class="mc-bt-h">${title}</h3><div class="tbl-wrap"><table><thead><tr><th class="l nosort">Model</th><th class="nosort">Games</th><th class="nosort">Log loss ↓</th><th class="nosort">Brier ↓</th><th class="nosort">Picked ↑</th><th class="nosort">RMSE ↓</th><th class="nosort hide-sm" title="Log loss minus the linear model's, with a 95% bootstrap interval">vs linear</th></tr></thead><tbody>
        ${keys.map((k) => { const m = S[k], v = m.vs_ref; return `<tr><td class="l">${k === "line" ? `<i>${esc(lab[k])}</i>` : esc(lab[k])}${k === bt.final ? ` <span class="pill acc">live</span>` : ""}</td><td>${m.n.toLocaleString()}</td><td class="${m.log_loss === best ? "best" : ""}">${fmt(m.log_loss, 4)}</td><td>${fmt(m.brier, 4)}</td><td>${pct(m.accuracy, 1)}</td><td>${fmt(m.rmse, 2)}</td><td class="hide-sm faint small">${v ? `${sgn(v.delta, 4)} (${sgn(v.lo, 4)} to ${sgn(v.hi, 4)})` : ""}</td></tr>`; }).join("")}</tbody></table></div>${note ? `<p class="note">${note}</p>` : ""}`;
    };
    const cols = ["elo", "points", "kalman", "linear", "net", "blend"];
    const seasons = (bt.by_season || []).map((r) => `<tr><td class="l">${r.season}</td><td>${r.n}</td>${cols.map((k) => `<td>${fmt(r[k], 4)}</td>`).join("")}<td class="faint">${fmt(r.w_net, 1)}</td></tr>`).join("");
    return `<details class="card mc-bt"><summary>Full backtest tables: every rating and model, seasons ${bt.seasons[0]}–${bt.seasons[1]}</summary>
      <p class="note">Season-ahead: each season predicted by models trained only on earlier seasons, from features as of the week before. The closing line is a benchmark, never an input.</p>
      ${table("all", "All games")}${table("playoffs", CFB ? "Bowl and playoff games" : "Playoff games", "Few games, so the differences here are mostly noise.")}
      ${table("lines", "Games with a closing line", "Older lines are a consensus; newer ones come from a single sportsbook.")}
      ${seasons ? `<h3 class="mc-bt-h">By season (log loss)</h3><div class="tbl-wrap"><table><thead><tr><th class="l nosort">Season</th><th class="nosort">Games</th><th class="nosort">Elo</th><th class="nosort">Adj. pts</th><th class="nosort">Kalman</th><th class="nosort">Linear</th><th class="nosort">Net</th><th class="nosort">Blend</th><th class="nosort">Net weight</th></tr></thead><tbody>${seasons}</tbody></table></div>` : ""}
    </details>`;
  }

  async function viewMethod(_, params) {
    if (params && params.get("card")) scrollTarget = `model-${params.get("card")}`;
    const [mc, bt] = await Promise.all([get("models.json", true), get("backtest.json", true)]);
    VERSIONING = (mc && mc.versioning) || ""; TESTING = (mc && mc.testing) || "";
    const groups = mc && mc.models ? mc.groups.map((g, i) => `<section class="mc-group"><h2>${esc(g)}</h2>
        <div class="mc-grid">${mc.models.filter((m) => m.group === g).map(modelCard).join("")}</div>${i === 0 ? backtestTables(bt) : ""}</section>`).join("")
      : `<div class="card"><p class="muted">The model cards for this league haven't been published yet.</p></div>`;
    app.innerHTML = `<div class="page-head"><div><h1>Method</h1></div>${art("vector")}</div>
      ${groups}`;
  }

  route();
  setTimeout(sbTick, 1500);   // live scores: the nav's dot, while games are on
})();
