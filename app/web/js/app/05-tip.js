/* ===== 自定义 tooltip（data-tip）=====
   原生 title 是浏览器画的灰底小字：约 1 秒延迟、不能换行、不跟主题、长得也不像这套 UI。
   这里用事件委托 + 一个固定定位的 div 接管 [data-tip]。

   两种定位模式：
     · 默认 —— 挂在元素正下方（下面放不下翻到上方），适合表单里的 ⚠
     · data-tip-mode="follow" —— 跟着鼠标走，适合侧栏折叠后的图标（鼠标可能停在
       图标的任意位置，锚点会显得飘）
 */
(function () {
  "use strict";
  var tip = null, timer = 0, followEl = null, lastX = 0, lastY = 0;

  function ensure() {
    if (tip) return tip;
    tip = document.createElement("div");
    tip.className = "dshtip";
    document.body.appendChild(tip);
    return tip;
  }

  function clamp(x, y, w, h) {
    /* 右下放不下就往左上翻，再夹进视口 8px */
    if (x + w > window.innerWidth - 8) x = x - w - 28;
    if (x < 8) x = 8;
    if (y + h > window.innerHeight - 8) y = y - h - 36;
    if (y < 8) y = 8;
    return [Math.round(x), Math.round(y)];
  }

  function placeFollow(cx, cy) {
    var t = ensure();
    var p = clamp(cx + 14, cy + 18, t.offsetWidth, t.offsetHeight);
    t.style.left = p[0] + "px";
    t.style.top = p[1] + "px";
  }

  function placeAnchor(el) {
    var t = ensure();
    var w = t.offsetWidth, h = t.offsetHeight;
    var r = el.getBoundingClientRect();
    var x = r.left + r.width / 2 - w / 2;
    var y = r.bottom + 8;
    var p = clamp(x, y, w, h);
    t.style.left = p[0] + "px";
    t.style.top = p[1] + "px";
  }

  function show(el) {
    var text = el.getAttribute("data-tip");
    if (!text) return;
    var t = ensure();
    t.textContent = text;
    t.classList.add("on");
    if (el.getAttribute("data-tip-mode") === "follow") {
      followEl = el;
      placeFollow(lastX || 0, lastY || 0);
    } else {
      followEl = null;
      placeAnchor(el);
    }
  }

  function hide() {
    clearTimeout(timer);
    followEl = null;
    if (tip) tip.classList.remove("on");
  }

  /* ---- 侧栏折叠时，导航图标挂上名字（跟随鼠标）----
     展开态文字就在旁边，再弹一个浮层是噪音，所以只在 .collapsed 下挂。 */
  function syncNavTips() {
    var collapsed = !!document.querySelector(".app.collapsed");
    document.querySelectorAll(".side .nav, .foot .nav").forEach(function (el) {
      var lbl = el.querySelector(".lbl");
      var name = (lbl && lbl.textContent.trim()) || el.getAttribute("title") || "";
      if (!name) return;
      if (collapsed) {
        el.setAttribute("data-tip", name);
        el.setAttribute("data-tip-mode", "follow");
      } else if (el.getAttribute("data-tip-mode") === "follow") {
        el.removeAttribute("data-tip");
        el.removeAttribute("data-tip-mode");
      }
    });
  }

  function boot() {
    var app = document.querySelector(".app");
    if (app) {
      try {
        new MutationObserver(syncNavTips)
          .observe(app, { attributes: true, attributeFilter: ["class"] });
      } catch (e) { /* 老内核没有 MutationObserver 就只同步一次 */ }
    }
    syncNavTips();
  }

  document.addEventListener("mouseover", function (e) {
    var el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (!el) return;
    clearTimeout(timer);
    timer = setTimeout(function () { show(el); }, 130);
  });

  document.addEventListener("mousemove", function (e) {
    lastX = e.clientX;
    lastY = e.clientY;
    if (followEl) placeFollow(lastX, lastY);
  }, { passive: true });

  document.addEventListener("mouseout", function (e) {
    var el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (el) hide();
  });

  document.addEventListener("mousedown", hide, true);
  window.addEventListener("scroll", hide, true);
  window.addEventListener("resize", hide);

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
