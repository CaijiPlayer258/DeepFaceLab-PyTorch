/* ===== 自定义 tooltip（data-tip）=====
   原生 title 是浏览器画的灰底小字：约 1 秒延迟、不能换行、不跟主题、长得也不像这套 UI。
   这里用事件委托 + 一个固定定位的 div 接管 [data-tip]，延迟 130ms（扫过去不闪），
   下面放不下自动翻到上面，左右也夹在视口里。 */
(function () {
  "use strict";
  var tip = null, timer = 0;

  function ensure() {
    if (tip) return tip;
    tip = document.createElement("div");
    tip.className = "dshtip";
    document.body.appendChild(tip);
    return tip;
  }

  function place(target, text) {
    var t = ensure();
    t.textContent = text;
    /* 先量尺寸再定位：display 一直是 block，靠 opacity 显隐，所以 offsetWidth 有效 */
    t.style.left = "0px";
    t.style.top = "0px";
    var w = t.offsetWidth, h = t.offsetHeight;
    var r = target.getBoundingClientRect();
    var x = r.left + r.width / 2 - w / 2;
    var y = r.bottom + 8;
    if (x < 8) x = 8;
    if (x + w > window.innerWidth - 8) x = window.innerWidth - 8 - w;
    if (y + h > window.innerHeight - 8) y = r.top - 8 - h;   /* 下面放不下 → 翻到上面 */
    if (y < 8) y = 8;
    t.style.left = Math.round(x) + "px";
    t.style.top = Math.round(y) + "px";
    t.classList.add("on");
  }

  function hide() {
    clearTimeout(timer);
    if (tip) tip.classList.remove("on");
  }

  document.addEventListener("mouseover", function (e) {
    var el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (!el) return;
    var text = el.getAttribute("data-tip");
    if (!text) return;
    clearTimeout(timer);
    timer = setTimeout(function () { place(el, text); }, 130);
  });

  document.addEventListener("mouseout", function (e) {
    var el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (el) hide();
  });

  document.addEventListener("mousedown", hide, true);
  window.addEventListener("scroll", hide, true);
  window.addEventListener("resize", hide);
})();
