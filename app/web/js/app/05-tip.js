/* ===== 自定义 tooltip（data-tip）=====
   原生 title 是浏览器画的灰底小字：约 1 秒延迟、不能换行、不跟主题、长得也不像这套 UI。
   这里用事件委托 + 一个固定定位的 div 接管 [data-tip]。

   两种定位模式：
     · 默认 —— 挂在元素正下方（下面放不下翻到上方），适合表单里的 ⚠
     · data-tip-mode="follow" —— 跟着鼠标走，适合侧栏折叠后的图标

   防闪（踩过的坑）：
     mouseover / mouseout 会冒泡。鼠标在同一个 [data-tip] 元素内部从 svg 滑到 span，
     也会来一对 out+over —— 照直处理就是 hide 再重新计时，于是闪。
     两条闸：
       ① mouseover 认 pending/cur：同一个元素再来一律不管
       ② mouseout 看 relatedTarget：还在这个元素里面就不收
     另外尺寸只在文字变化时量一次（offsetWidth 会强制 reflow，每帧读会卡）。
 */
(function () {
  "use strict";
  var tip = null, timer = 0;
  var cur = null;       /* 当前 tip 对应的元素 */
  var pending = null;   /* 正在等延迟的那个元素 */
  var follow = false, wx = 0, wy = 0, tw = 0, th = 0;

  function ensure() {
    if (tip) return tip;
    tip = document.createElement("div");
    tip.className = "dshtip";
    document.body.appendChild(tip);
    return tip;
  }

  function measure() {
    var t = ensure();
    tw = t.offsetWidth;
    th = t.offsetHeight;
  }

  function clamp(x, y) {
    /* 右下放不下就往左上翻，再夹进视口 8px */
    if (x + tw > window.innerWidth - 8) x = x - tw - 28;
    if (x < 8) x = 8;
    if (y + th > window.innerHeight - 8) y = y - th - 36;
    if (y < 8) y = 8;
    return [Math.round(x), Math.round(y)];
  }

  function place() {
    var t = ensure();
    var x, y;
    if (follow) {
      x = wx + 14; y = wy + 18;
    } else {
      var r = cur.getBoundingClientRect();
      x = r.left + r.width / 2 - tw / 2;
      y = r.bottom + 8;
    }
    var p = clamp(x, y);
    t.style.left = p[0] + "px";
    t.style.top = p[1] + "px";
  }

  /* ★ data-tip-pin="1"：显示后不因 mouseout / mousedown / scroll 消失，
     只有切换界面（调 window.__tipClearPins）才收。
     用于「点一下看详情、内容要留在页面上」的场景（VGG 权重下载进度就是这样）。
     同屏只允许一个 pin：pin 新的会先把旧的 pin 摘掉。 */
  function isPinned(el) {
    return !!(el && el.getAttribute && el.getAttribute("data-tip-pin") === "1");
  }

  function show(el) {
    var text = el.getAttribute("data-tip") || "";
    if (!text) return;
    /* 已经有元素被钉住时，只有同样带 pin 的元素能顶替它。
       否则鼠标从「钉住的 ⚠」滑到旁边任何带 data-tip 的控件，
       钉住的那段说明就被顶掉了 —— 而它的下载进度还在后台跑着。 */
    if (cur && cur !== el && isPinned(cur) && !isPinned(el)) return;
    var t = ensure();
    if (t.textContent !== text) {
      t.textContent = text;
      measure();                       /* 文字变了才量，别的都是读缓存 */
    } else if (!tw || !th) {
      measure();
    }
    cur = el;
    follow = el.getAttribute("data-tip-mode") === "follow";
    place();
    t.classList.add("on");
  }

  function hide(force) {
    /* 被 pin 住的元素不吃「鼠标移开 / 点击 / 滚动」这类自动收起，
       否则用户刚点开下载提示就没了。只有显式 force（切界面）才收。 */
    if (!force && isPinned(cur)) return;
    clearTimeout(timer);
    pending = null;
    cur = null;
    if (tip) tip.classList.remove("on");
  }

  /* 切换界面时由 go() 调用：把所有 pin 摘掉并收起。 */
  window.__tipClearPins = function () {
    try {
      document.querySelectorAll("[data-tip-pin]").forEach(function (el) {
        el.removeAttribute("data-tip-pin");
      });
    } catch (e) { /* 老内核不支持就算了 */ }
    hide(true);
  };

  /* 给某个元素挂上 pin 并立刻显示它的 tip。同屏只留一个。 */
  window.__tipPin = function (el) {
    if (!el) return;
    try {
      document.querySelectorAll("[data-tip-pin]").forEach(function (o) {
        if (o !== el) o.removeAttribute("data-tip-pin");
      });
    } catch (e) { /* 忽略 */ }
    el.setAttribute("data-tip-pin", "1");
    if (!el.getAttribute("data-tip")) return;
    cur = null;                       /* 强制重画，避免 show() 里 cur===el 的早退 */
    show(el);
  };

  /* ---- 侧栏折叠时给导航图标挂名字（跟随鼠标）----
     展开态文字就在旁边，再弹浮层是噪音，所以只在 .collapsed 下挂。 */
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
    if (el === cur || el === pending) return;      /* ★ 同一个元素内部移动：什么都不做 */
    clearTimeout(timer);
    pending = el;
    timer = setTimeout(function () { pending = null; show(el); }, 130);
  });

  document.addEventListener("mouseout", function (e) {
    var el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (!el) return;
    /* ★ 还在这个元素里面（只是换了个子节点）→ 不收 */
    if (e.relatedTarget && el.contains(e.relatedTarget)) return;
    if (el === pending) { clearTimeout(timer); pending = null; }
    if (el === cur) hide();
  });

  document.addEventListener("mousemove", function (e) {
    wx = e.clientX;
    wy = e.clientY;
    if (cur && follow) place();
  }, { passive: true });

  /* ★ 必须包一层。直接把 hide 当处理器绑上去的话，事件对象会落到第一个形参
     force 上（对象是 truthy），于是每次点击/滚动都走了 force=true 那条路，
     把「钉住的提示」一并收掉 —— 这正是「点了就消失」的第二层原因。 */
  document.addEventListener("mousedown", function () { hide(); }, true);
  /* ★ 滚动时除了收提示，还要给「钉住的那条」重新定位。
     
     浮层是 position:fixed（left/top 是 viewport 坐标），滚动时它相对视口不动，
     而它指向的控件会随页面移开 —— 不重算就会看到浮层和控件脱节，滚完才跳回去。
     被 data-tip-pin="1" 钉住的提示（VGG 权重下载进度就是这样）不会因滚动消失，
     所以这条路径是它唯一的跟随机会。place() 内部用 getBoundingClientRect()
     取新位置，follow 模式用最新鼠标坐标，两种模式都对。 */
  window.addEventListener("scroll", function () {
    hide();
    if (cur) place();
  }, true);
  window.addEventListener("resize", function () {
    hide();
    if (cur) place();
  });

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
