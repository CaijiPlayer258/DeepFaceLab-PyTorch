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
  var last = null;          // 最后一次结果，复制按钮用

  function el(id) { return document.getElementById(id); }

  /* 把结果拼成一段纯文本，方便贴到 issue / 聊天里。
     刻意用等宽对齐、不用 markdown 表格 —— 微信、QQ、GitHub issue 里都能直接看。 */
  function report(d) {
    var L = [];
    L.push('== 设备自检 ==');
    L.push('系统     : ' + (d.os || '-'));
    L.push('Python   : ' + (d.python || '-'));
    L.push('PyTorch  : ' + (d.torch || '-'));
    if (d.cuda) L.push('CUDA     : ' + d.cuda);
    if (d.cudnn) L.push('cuDNN    : ' + d.cudnn);
    L.push('CPU      : ' + (d.cpu || '-') + (d.cpu_count ? ' / ' + d.cpu_count + ' 核' : ''));
    if (d.ram_gb) L.push('内存     : ' + d.ram_gb + ' GB');
    (d.gpus || []).forEach(function (g) {
      L.push(('GPU ' + g.index).padEnd(9) + ': ' + g.name + ' / ' + g.sm + ' / ' + g.vram_gb + ' GB');
    });
    if (d.cap) {
      L.push('能力     : fp16TC=' + (d.cap.fp16_tc ? 'Y' : 'N') +
             '  bf16=' + (d.cap.bf16 ? 'Y' : 'N') +
             '  TF32=' + (d.cap.tf32 ? 'Y' : 'N'));
    }
    L.push('');
    L.push('卷积基准  4x256x256x256 / 3x3 / 309 GFLOP');
    L.push('精度    耗时         吞吐             相对fp32');
    var base = null;
    (d.bench || []).forEach(function (r) { if (r.dtype === 'fp32' && r.tflops) base = r.tflops; });
    (d.bench || []).forEach(function (r) {
      var rel = (r.tflops && base) ? (r.tflops / base).toFixed(2) + 'x' : '-';
      var ms = (r.ms == null) ? (r.note || '-') : (r.ms + ' ms');
      var tf = (r.tflops == null) ? '-' : (r.tflops + ' TFLOPS');
      L.push(r.dtype.padEnd(7) + ms.padEnd(13) + tf.padEnd(17) + rel);
    });
    L.push('');
    if (d.verdict) L.push('结论: ' + d.verdict);
    (d.notes || []).forEach(function (n) { L.push('提示: ' + n); });
    return L.join('\n');
  }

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
    last = d;
    var cp = el("devCopy");
    if (cp) cp.classList.remove("hide");
    var hint = el("devHint");
    if (hint) hint.textContent = "已测得（" + new Date().toLocaleTimeString() + "）";
  }

  /* 三组基准，每组跑 10 秒（前 5 秒热身丢弃、后 5 秒统计）。
     总时长约 30 秒 —— 太短会量到降频/时钟爬坡这些瞬态（实测同一台机器
     两次点出来的 fp16 倍率能差一倍）。 */
  var TOTAL_S = 30;
  var skelTimer = null;

  function skelStart() {
    var sk = el("devSkel"), out = el("devOut"), bar = el("devSkelBar"), txt = el("devSkelTxt");
    if (sk) sk.classList.remove("hide");
    if (out) out.style.display = "none";
    var t0 = Date.now();
    if (bar) bar.style.width = "0%";
    function tick() {
      var sec = (Date.now() - t0) / 1000;
      // 进度按 30 秒估；超过就卡在 97%，别让它到 100% 却还在跑
      var pct = Math.min(97, sec / TOTAL_S * 100);
      if (bar) bar.style.width = pct.toFixed(1) + "%";
      if (txt) {
        var who = sec < 10 ? "fp32" : (sec < 20 ? "fp16" : "bf16");
        txt.textContent = "已用 " + sec.toFixed(1) + " 秒 · 正在测 " + who +
                          "（每组 10 秒：前 5 秒热身，后 5 秒统计）";
      }
    }
    tick();
    skelTimer = setInterval(tick, 200);
  }

  function skelStop() {
    if (skelTimer) { clearInterval(skelTimer); skelTimer = null; }
    var sk = el("devSkel");
    if (sk) sk.classList.add("hide");
  }

  function run() {
    if (busy) return;
    var btn = el("devRun"), st = el("devState");
    if (!btn) return;
    busy = true;
    btn.disabled = true;
    var old = btn.textContent;
    btn.textContent = "测量中…";
    if (st) st.textContent = "";
    skelStart();

    fetch("/api/perf/device", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(function (d) {
        if (!d || d.ok === false) throw new Error((d && d.notes && d.notes[0]) || "自检失败");
        render(d);
        if (st) st.textContent = "";
      })
      .catch(function (e) {
        skelStop();
        if (st) st.textContent = "失败：" + (e && e.message ? e.message : e);
      })
      .then(function () {
        skelStop();
        busy = false;
        btn.disabled = false;
        btn.textContent = old;
      });
  }

  /* 复制。优先用 navigator.clipboard（需要 https 或 localhost），
     失败退回 textarea + execCommand —— Electron 里 file:// 打开时前者不可用。 */
  function copyOut() {
    if (!last) return;
    var txt = report(last);
    var btn = el("devCopy");
    var st = el("devState");
    function done(ok) {
      if (st) {
        st.textContent = ok ? "已复制到剪贴板" : "复制失败，请手动选中";
        setTimeout(function () { if (st) st.textContent = ""; }, 2500);
      }
    }
    function fallback() {
      var ta = document.createElement("textarea");
      ta.value = txt;
      ta.style.position = "fixed";
      ta.style.left = "-9999px";
      document.body.appendChild(ta);
      ta.select();
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      document.body.removeChild(ta);
      done(ok);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(function () { done(true); }, fallback);
    } else {
      fallback();
    }
  }

  function init() {
    var btn = el("devRun");
    if (btn && !btn.__bound) {
      btn.__bound = true;
      btn.addEventListener("click", run);
    }
    var cp = el("devCopy");
    if (cp && !cp.__bound) {
      cp.__bound = true;
      cp.addEventListener("click", copyOut);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
  window.DevSelfTest = { run: run, init: init };
})();
