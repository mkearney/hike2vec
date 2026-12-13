// Tables: column definitions on hover or tap, a floating copy of the header row while a long table scrolls, pinned lead
// columns on narrow screens, edge hints on anything that scrolls sideways, sorting, and heat-shaded cells.

import { $, $$, esc, isNum, fmt, sgn, pctRank, heat } from "./util.js";
import { app } from "./league.js";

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
    fhead.innerHTML = `<table class="${tbl.className}" style="width:${tw}px;${tbl.style.cssText}"><colgroup>${ws.map((w) => `<col style="width:${w}px">`).join("")}</colgroup>${tbl.tHead.outerHTML}</table>`;
    fhSrc = tbl.tHead; fhKey = key;
  }
  fhead.style.top = `${top}px`;
  fhead.style.left = `${wr.left + wrap.clientLeft}px`;
  fhead.style.width = `${wrap.clientWidth}px`;
  fhead.hidden = false;
  fhead.scrollLeft = wrap.scrollLeft;
  fhead.classList.toggle("more-l", wrap.classList.contains("more-l"));
}
// Pinned columns: a table marked .stick2 keeps its first two columns (rank and team, or row number and player) in view
// while the rest scroll sideways under them (style.css, narrow screens). The second column sits one first-column width
// from the left edge, and only the browser knows that width, so it's measured after every draw.
function stickCols() {
  $$(".tbl-wrap > table.stick2").forEach((t) => {
    const c = t.rows[0] && t.rows[0].cells[0];
    if (c) t.style.setProperty("--stick-l", `${c.getBoundingClientRect().width}px`);
  });
}
// Edge hints: a sideways scroller notes whether it has more to show on the right (.more-r) or has moved off its start
// (.more-l). Tabs and menus fade at those edges; a table's pinned columns cast a thin shadow (style.css).
const HSCROLL = ".tbl-wrap, .seg, .days, .fsel";
function hint(el) {
  const max = el.scrollWidth - el.clientWidth;
  el.classList.toggle("more-r", max > 1 && el.scrollLeft < max - 1);
  el.classList.toggle("more-l", max > 1 && el.scrollLeft > 1);
}
let layFrame = 0;
const queueLayout = () => {
  if (layFrame) return;
  layFrame = requestAnimationFrame(() => { layFrame = 0; stickCols(); $$(HSCROLL).forEach(hint); floatHead(); });
};
const queueHead = () => { if (!fhFrame) fhFrame = requestAnimationFrame(floatHead); };
document.addEventListener("scroll", (e) => {
  if (e.target === fhead) return;
  hideColTip(); queueHead();
  if (e.target.matches && e.target.matches(HSCROLL)) hint(e.target);
}, { capture: true, passive: true });
addEventListener("resize", queueLayout);
new MutationObserver(queueLayout).observe(app, { childList: true, subtree: true });
queueLayout();
fhead.addEventListener("click", (e) => {   // a click on the copy sorts the real table
  const th = e.target.closest("th"), src = fhSrc && th && fhSrc.rows[0].cells[th.cellIndex];
  if (src) { src.click(); floatHead(); }
});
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

export { sortTable };
