/* 设置页「缓存」卡片：扫描 / 清理。

   说明：27-tools-remote.js 末尾已经关闭了 00-core.js 开启的主 IIFE，因此本分片与
   30-* ~ 60-* 一样独立运行在全局作用域。自备局部 $，并通过 window.confirmBox /
   window.toast 复用主 IIFE 导出的弹层与提示（避免外层 $ 不可见导致启动报错）。 */
(function () {
  function $(id) { return document.getElementById(id); }
  function showToast(title, sub, type) {
    if (typeof window.toast === "function") window.toast(title, sub, type);
  }

  var CACHE_LAST = null;

  function cacheFmt(b) {
    if (!b) return "0 B";
    if (b < 1024) return b + " B";
    if (b < 1048576) return (b / 1024).toFixed(1) + " KB";
    return (b / 1048576).toFixed(1) + " MB";
  }

  function cacheRender(d) {
    CACHE_LAST = d;
    var box = $("cacheBox"), tag = $("cacheTag");
    if (!box) return;
    var items = (d && d.items) || [];
    var total = 0;
    var rows = items.map(function (it) {
      total += it.bytes || 0;
      var cnt = it.count ? it.count + " 项" : "无";
      var tip = String((it.sample || []).join("  ·  ")).replace(/"/g, "&quot;");
      var dim = (it.bytes || it.count) ? "" : "color:var(--ink-3);";
      return "<div style=\"display:flex;gap:10px;align-items:baseline;padding:4px 0;" + dim + "\">"
        + "<span style=\"width:120px;flex:none\">" + it.label + "</span>"
        + "<span class=\"mono\" style=\"width:78px;flex:none;text-align:right\">" + cacheFmt(it.bytes || 0) + "</span>"
        + "<span style=\"width:56px;flex:none;color:var(--ink-3)\">" + cnt + "</span>"
        + "<span style=\"flex:1;min-width:0;color:var(--ink-3);overflow:hidden;text-overflow:ellipsis;white-space:nowrap\""
        + " title=\"" + tip + "\">" + (it.note || "") + "</span>"
        + "</div>";
    }).join("");
    box.innerHTML = rows || "没有可清理的缓存";
    if (tag) {
      tag.textContent = total ? cacheFmt(total) : "干净";
      tag.className = "tag " + (total ? "t-yellow" : "t-gray");
    }
  }

  function cacheScan() {
    var box = $("cacheBox");
    if (box) box.textContent = "正在读取缓存清单…";
    fetch("/api/cache/scan").then(function (r) { return r.json(); })
      .then(cacheRender)
      .catch(function (e) {
        var b = $("cacheBox");
        if (b) b.textContent = "读取失败：" + String((e && e.message) || e);
      });
  }

  function cacheDoClean() {
    var btn = $("cacheClean");
    if (btn) { btn.disabled = true; btn.textContent = "清理中…"; }
    fetch("/api/cache/clean", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}"
    })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        showToast("缓存已清理", "释放 " + cacheFmt(d.bytes || 0)
          + (d.restart_required ? " · 重启一次才生效" : ""), "success");
        cacheScan();
      })
      .catch(function (e) { showToast("清理失败", String((e && e.message) || e), "error"); })
      .then(function () {
        var b = $("cacheClean");
        if (b) { b.disabled = false; b.textContent = "清理"; }
      });
  }

  function cacheCleanClick() {
    var total = CACHE_LAST
      ? (CACHE_LAST.items || []).reduce(function (a, it) { return a + (it.bytes || 0); }, 0)
      : 0;
    var msg = "会删掉 " + cacheFmt(total) + " 的字节码 / 预览缓存 / 合成日志 / 旧版备份 / 流水线临时文件。"
      + " 模型、数据集、成片都不动。清完建议重启一次应用。";
    if (typeof window.confirmBox === "function") {
      window.confirmBox("清理缓存", msg, "清理", cacheDoClean);
      return;
    }
    cacheDoClean();          /* 兜底：连确认框都没有就直接清（删的全是可重建的） */
  }

  (function cacheWire() {
    function bind() {
      var s = $("cacheScan"), c = $("cacheClean");
      if (s) s.addEventListener("click", cacheScan);
      if (c) c.addEventListener("click", cacheCleanClick);
      cacheScan();
    }
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", bind);
    } else {
      bind();
    }
  })();
})();
