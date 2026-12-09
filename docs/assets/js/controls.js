// Form controls: segmented buttons and the type-to-search team picker.

import { $, $$, esc } from "./util.js";
import { logo } from "./colors.js";
import { TEAMS } from "./data.js";

// opts: [value, label, hover text (optional)]
const seg = (id, opts, cur) => `<div class="seg" id="${id}" role="group">${opts.map(([v, l, t]) => `<button data-v="${v}" class="${v === cur ? "on" : ""}"${t ? ` title="${esc(t)}"` : ""}>${esc(l)}</button>`).join("")}</div>`;
function onSeg(id, fn) {
  $("#" + id).addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $$(`#${id} button`).forEach((x) => x.classList.toggle("on", x === b)); fn(b.dataset.v);
  });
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

export { seg, onSeg, combo };
