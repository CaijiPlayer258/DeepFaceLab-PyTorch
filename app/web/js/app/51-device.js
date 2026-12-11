/* 设备自检：关于页那块。调 /api/perf/device，把硬件信息和卷积吞吐画出来。

   为什么要有这块：判断「换 fp16 到底有没有用」，光看训练的 ms/iter 是分辨不出来的
   —— 数据加载、显存带宽、优化器、同步点全掺在里面。纯卷积微基准只换 dtype、不动
   别的东西，量到的才是 GPU 算力本身。

   判据（后端给的 verdict）按「单层 3x3 卷积的合理区间 1.3~2.5 倍」定，不是理论峰值
   的 8 倍 —— 后者是整网聚合值，单层测不出来。
*/
(function () {
  "use strict";

  var busy = false;

  function el(id) { return document.getElementById(id); }

  function row(k, v, mono) {
    return '<tr><td style="width:150px;color:var(--ink-3)">' + k +
           '</td><td' + (mono ? ' class="mono"' : '') + '>' + v + '</td></tr>';
  }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function render(d) {
    var info = el("devInfo");
    var bench = el("devBench");
    var verdict = el("devVerdict");
    if (!info || !bench || !verdict) return;

    var h = "";
    h += row("系统", esc(d.os || "—"));
    h += row("Python", esc(d.python || "—"), true);
    h += row("PyTorch", esc(d.torch || "—"), true);
    if (d.cuda) h += row("CUDA", esc(d.cuda), true);
    if (d.cudnn) h += row("cuDNN", esc(d.cudnn), true);
    h += row("CPU", esc(d.cpu || "—") + (d.cpu_count ? " · " + d.cpu_count + " 核" : ""));
    if (d.ram_gb) h += row("内存", d.ram_gb + " GB");

    (d.gpus || []).forEach(function (g) {
      var cap = "";
      if (d.cap) {
        var tags = [];
        tags.push(d.cap.fp16_tc ? "fp16 TC ✓" : "fp16 TC ✗");
        tags.push(d.cap.bf16 ? "bf16 ✓" : "bf16 ✗");
        tags.push(d.cap.tf32 ? "TF32 ✓" : "TF32 ✗");
        cap = " · " + tags.join(" · ");
      }
      h += row("显卡 " + g.index,
        esc(g.name) + "  <span class=\"mono\">" + esc(g.sm) + "</span> · " +
        g.vram_gb + " GB" + esc(cap));
    });
    info.innerHTML = h;

    var b = '<tr><td style="color:var(--ink-3)">精度</td>' +
            '<td style="color:var(--ink-3)">耗时</td>' +
            '<td style="color:var(--ink-3)">吞吐</td>' +
            '<td style="color:var(--ink-3)">相对 fp32</td></tr>';
    var base = null;
    (d.bench || []).forEach(function (r) {
      if (r.tflops && r.dtype === "fp32") base = r.tflops;
    });
    (d.bench || []).forEach(function (r) {
      var rel = "—";
      if (r.tflops && base) rel = (r.tflops / base).toFixed(2) + "×";
      b += "<tr><td class=\"mono\">" + esc(r.dtype) + "</td>" +
           "<td class=\"mono\">" + (r.ms == null ? esc(r.note || "—") : r.ms + " ms") + "</td>" +
           "<td class=\"mono\">" + (r.tflops == null ? "—" : r.tflops + " TFLOPS") + "</td>" +
           "<td class=\"mono\">" + rel + "</td></tr>";
    });
    bench.innerHTML = b;

    var v = [];
    if (d.verdict) v.push("<b>" + esc(d.verdict) + "</b>");
    (d.notes || []).forEach(function (n) { v.push("· " + esc(n)); });
    v.push('<span style="color:var(--ink-3)">基准：4×256×256×256 通道的 3×3 卷积（309 GFLOP），' +
           '只换 dtype。单层卷积的 fp16/fp32 合理区间是 1.3~2.5 倍；' +
           '整网训练能到 4~8 倍是因为大 batch + 多层摊薄 + 激活内存减半，此处量不到。</span>');
    verdict.innerHTML = v.join("<br>");

    el("devOut").style.display = "";
    var hint = el("devHint");
    if (hint) hint.textContent = "已测得（" + new Date().toLocaleTimeString() + "）";
  }

  function run() {
    if (busy) return;
    var btn = el("devRun"), st = el("devState");
    if (!btn) return;
    busy = true;
    btn.disabled = true;
    var old = btn.textContent;
    btn.textContent = "测量中…";
    if (st) st.textContent = "跑 3 组卷积，约 1 秒";

    fetch("/api/perf/device", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (!d || d.ok === false) throw new Error((d && d.notes && d.notes[0]) || "自检失败");
        render(d);
        if (st) st.textContent = "";
      })
      .catch(function (e) {
        if (st) st.textContent = "失败：" + (e && e.message ? e.message : e);
      })
      .then(function () {
        busy = false;
        btn.disabled = false;
        btn.textContent = old;
      });
  }

  function init() {
    var btn = el("devRun");
    if (btn && !btn.__bound) {
      btn.__bound = true;
      btn.addEventListener("click", run);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
  window.DevSelfTest = { run: run, init: init };
})();
