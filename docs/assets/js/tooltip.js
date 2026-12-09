// The hover and tap tooltip that charts and tables share.

import { $ } from "./util.js";

const tip = $("#tooltip");
function showTip(html, ev) {
  tip.innerHTML = html; tip.classList.add("show");
  tip.style.left = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.min(ev.clientY + 14, innerHeight - tip.offsetHeight - 8) + "px";
}
const hideTip = () => tip.classList.remove("show");

export { showTip, hideTip };
