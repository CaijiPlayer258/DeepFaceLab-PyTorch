/* 设备自检：关于页那块。
 *
 * 为什么要有这块：判断「换 fp16 到底有没有用」，光看训练的 ms/iter 是分辨不出来的
 * —— 数据加载、显存带宽、优化器、同步点全掺在里面。纯卷积微基准只换 dtype、不动
 * 别的东西，量到的才是 GPU 算力本身。
 *
 * ★ 改成流式加载（b24）：
 *   原来是一次请求跑完三组基准（每组 10 秒，共 30~43 秒），期间界面一片空白，
 *   用户只能干等。现在拆成四个请求：
 *
 *     GET /api/perf/device        毫秒级，环境 + 设备信息
 *     GET /api/perf/bench/fp32    10 秒
 *     GET /api/perf/bench/fp16    10 秒
 *     GET /api/perf/bench/bf16    10 秒
 *
 *   先拿设备信息把上面那张表铺满（几乎是瞬间），再逐个跑基准、算完一个填一行。
 *   用户第一秒就能看到硬件信息，之后每 10 秒多一行结果。
 *
 * 判据（后端给的 verdict）按「单层 3x3 卷积的合理区间 1.3~2.5 倍」定，不是理论峰值
 * 的 8 倍 —— 后者是整网聚合值，单层测不出来。
 */
(function () {
  "use strict";

  var busy = false;
  var last = null;          // 最后一次完整结果，复制按钮用
  var rows = [];            // 已完成的基准行

  function el(id) { return document.getElementById(id); }

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function tr(k, v, mono) {
    return '<tr><td style="width:150px;color:var(--ink-3)">' + k +
           '</td><td' + (mono ? ' class="mono"' : '') + '>' + v + '</td></tr>';
  }

  /* ---------- 上半：环境与设备（毫秒级，先铺满） ---------- */

  function renderInfo(d) {
    var info = el("devInfo");
    if (!info) return;
    var h = "";
    h += tr("系统", esc(d.os || "-"));
    h += tr("Python", esc(d.python || "-"), true);
    h += tr("PyTorch", esc(d.torch || "-"), true);
    if (d.cuda) h += tr("CUDA", esc(d.cuda), true);
    if (d.cudnn) h += tr("cuDNN", esc(d.cudnn), true);
    h += tr("CPU", esc(d.cpu || "-") + (d.cpu_count ? " · " + d.cpu_count + " 核" : ""));
    if (d.ram_gb) h += tr("内存", d.ram_gb + " GB");

    (d.gpus || []).forEach(function (g) {
      var cap = "";
      if (d.cap) {
        cap = " · fp16 TC " + (d.cap.fp16_tc ? "✓" : "✗") +
              " · bf16 " + (d.cap.bf16 ? "✓" : "✗") +
              " · TF32 " + (d.cap.tf32 ? "✓" : "✗");
      }
      h += tr("显卡 " + g.index,
        esc(g.name) + ' <span class="mono">' + esc(g.sm) + "</span> · " +
        g.vram_gb + " GB" + cap);
    });
    info.innerHTML = h;
  }

  /* ---------- 下半：基准表，逐行填 ---------- */

  var BENCH_HEAD =
    '<tr><td style="color:var(--ink-3)">精度</td>' +
    '<td style="color:var(--ink-3)">耗时</td>' +
    '<td style="color:var(--ink-3)">吞吐</td>' +
    '<td style="color:var(--ink-3)">波动</td>' +
    '<td style="color:var(--ink-3)">相对 fp32</td></tr>';

  /* 骨架块：一个灰条 + shimmer 扫描。宽度按列不同，模拟真实数字的长度。 */
  function skel(w, cls) {
    return '<span class="devbar' + (cls ? " " + cls : "") + '" style="width:' + w + 'px"></span>';
  }

  /* 一行基准。
     r === undefined -> 还没轮到，整行是更淡的骨架块
     r === 'running' -> 正在测，整行是亮骨架块 + shimmer
     否则            -> 已完成，显示数字
  */
  function benchRow(name, r) {
    var ms, tf, cv, rel;
    if (r === undefined) {
      // 还没轮到：骨架块但很淡，表示「有这块但还没动」
      return '<tr data-dtype="' + name + '"><td class="mono">' + name + "</td>" +
             '<td>' + skel(56, "dim") + "</td>" +
             '<td>' + skel(78, "dim") + "</td>" +
             '<td>' + skel(38, "dim") + "</td>" +
             '<td>' + skel(46, "dim") + "</td></tr>";
    }
    if (r === "running") {
      // 正在跑：亮骨架块 + shimmer 扫过，这才是「骨架屏」
      return '<tr data-dtype="' + name + '"><td class="mono">' + name + "</td>" +
             '<td>' + skel(56) + "</td>" +
             '<td>' + skel(78) + "</td>" +
             '<td>' + skel(38) + "</td>" +
             '<td>' + skel(46) + "</td></tr>";
    }
    if (r.ok === false) {
      return '<tr data-dtype="' + name + '"><td class="mono">' + name + "</td>" +
             '<td colspan="4" style="color:var(--bad)">' + esc(r.note || "失败") + "</td></tr>";
    }
    if (r.ms == null) {
      // 支持但硬件不支持这个 dtype（比如 sm_70 上的 bf16）
      return '<tr data-dtype="' + name + '"><td class="mono">' + name + "</td>" +
             '<td colspan="4" style="color:var(--ink-3)">' + esc(r.note || "不支持") + "</td></tr>";
    }
    var base = null;
    rows.forEach(function (x) { if (x && x.dtype === "fp32" && x.tflops) base = x.tflops; });
    if (name === "fp32" && r.tflops) base = r.tflops;
    rel = (r.tflops && base) ? (r.tflops / base).toFixed(2) + "×" : "—";
    cv = (r.cv == null) ? "—" : r.cv + "%";
    // 波动大就标黄：>12% 说明这次测得不太稳
    var cvStyle = (r.cv != null && r.cv > 12) ? ' style="color:var(--bad)"' : "";
    return '<tr data-dtype="' + name + '"><td class="mono">' + name + "</td>" +
           '<td class="mono">' + r.ms + " ms</td>" +
           '<td class="mono">' + r.tflops + " TFLOPS</td>" +
           '<td class="mono"' + cvStyle + ">" + cv + "</td>" +
           '<td class="mono">' + rel + "</td></tr>";
  }

  /* 顶部整体进度条：三组共 30 秒，按已完成组数 + 当前组内的秒数推进。
     这是「还要等多久」最直接的答案 —— 表格里的骨架块只说明「在动」，
     进度条说明「还差多少」。
     到 97% 就停住，不假装跑完。 */
  var progTimer = null;
  var progT0 = 0;
  var progDone = 0;
  var PROG_TOTAL_S = 33;        // 三组 5+5 秒 × 3，留点余量

  function progStart() {
    progStop();
    progT0 = Date.now();
    progDone = 0;
    var wrap = el("devProg"), bar = el("devProgBar"), txt = el("devProgTxt");
    if (wrap) wrap.classList.remove("hide");
    if (bar) bar.style.width = "0%";
    function tick() {
      var sec = (Date.now() - progT0) / 1000;
      var pct = Math.min(97, sec / PROG_TOTAL_S * 100);
      if (bar) bar.style.width = pct.toFixed(1) + "%";
      if (txt) {
        var left = Math.max(0, PROG_TOTAL_S - sec);
        txt.textContent = "已完成 " + progDone + "/3 组 · 已用 " + sec.toFixed(1) +
                          " 秒 · 预计还需 " + left.toFixed(0) + " 秒";
      }
    }
    tick();
    progTimer = setInterval(tick, 200);
  }

  function progStep() { progDone = Math.min(3, progDone + 1); }

  function progStop() {
    if (progTimer) { clearInterval(progTimer); progTimer = null; }
  }

  function progHide() {
    progStop();
    var wrap = el("devProg");
    if (wrap) wrap.classList.add("hide");
  }

  var runningName = null;      // 当前正在测的 dtype
  var runningT0 = 0;           // 那一组的开始时间戳
  var pulseTimer = null;

  function paintBench() {
    var t = el("devBench");
    if (!t) return;
    var byName = {};
    rows.forEach(function (r) { if (r && r.dtype) byName[r.dtype] = r; });
    var h = BENCH_HEAD;
    ["fp32", "fp16", "bf16"].forEach(function (n) {
      if (byName[n] !== undefined) {
        h += benchRow(n, byName[n]);
      } else if (n === runningName) {
        h += benchRow(n, "running");
      } else {
        h += benchRow(n, undefined);
      }
    });
    t.innerHTML = h;
  }

  /* 正在测的那行每 200ms 刷一次秒数 —— 让「在干活」这件事可见。 */
  function pulseStart() {
    pulseStop();
    pulseTimer = setInterval(paintBench, 200);
  }

  function pulseStop() {
    if (pulseTimer) { clearInterval(pulseTimer); pulseTimer = null; }
  }

  function paintVerdict(d, notes) {
    var box = el("devVerdict");
    if (!box) return;
    var byName = {};
    rows.forEach(function (r) { if (r && r.dtype) byName[r.dtype] = r; });
    var v = [];
    var f32 = byName.fp32, f16 = byName.fp16;
    if (f32 && f16 && f32.tflops && f16.tflops) {
      var ratio = f16.tflops / f32.tflops;
      var msg;
      if (ratio >= 1.4) {
        msg = "fp16 比 fp32 快 " + ratio.toFixed(1) + " 倍 —— Tensor Core 在工作范围内" +
              "（单层卷积的合理区间是 1.3~2.5，不是理论峰值的 8 倍）。" +
              "如果训练时换 fp16 明显不提速，瓶颈不在 GPU 算力。";
      } else if (ratio >= 1.15) {
        msg = "fp16 比 fp32 快 " + ratio.toFixed(1) + " 倍，偏低。" +
              "可能是 cuDNN 版本旧 / 显存带宽先饱和 / 卡被分片（MIG、vGPU）。";
      } else {
        msg = "fp16 和 fp32 几乎一样快（" + ratio.toFixed(1) + " 倍）—— 这张卡的 fp16 " +
              "对卷积基本没加速，换精度档不会提升训练速度。";
      }
      v.push("<b>" + esc(msg) + "</b>");
    }
    (notes || []).forEach(function (n) { v.push("· " + esc(n)); });
    v.push('<span style="color:var(--ink-3)">基准：4×256×256×256 通道的 3×3 卷积（309 GFLOP），' +
           "只换 dtype，每组跑 10 秒、丢弃前 5 秒取后 5 秒。单层卷积的 fp16/fp32 " +
           "合理区间是 1.3~2.5 倍；整网训练能到 4~8 倍是因为大 batch + 多层摊薄 + " +
           "激活内存减半，此处量不到。</span>");
    box.innerHTML = v.join("<br>");
  }

  /* ---------- 复制 ---------- */

  function report(d) {
    var L = [];
    L.push("== 设备自检 ==");
    L.push("系统     : " + (d.os || "-"));
    L.push("Python   : " + (d.python || "-"));
    L.push("PyTorch  : " + (d.torch || "-"));
    if (d.cuda) L.push("CUDA     : " + d.cuda);
    if (d.cudnn) L.push("cuDNN    : " + d.cudnn);
    L.push("CPU      : " + (d.cpu || "-") + (d.cpu_count ? " / " + d.cpu_count + " 核" : ""));
    if (d.ram_gb) L.push("内存     : " + d.ram_gb + " GB");
    (d.gpus || []).forEach(function (g) {
      L.push(("GPU " + g.index).padEnd(9) + ": " + g.name + " / " + g.sm + " / " + g.vram_gb + " GB");
    });
    if (d.cap) {
      L.push("能力     : fp16TC=" + (d.cap.fp16_tc ? "Y" : "N") +
             "  bf16=" + (d.cap.bf16 ? "Y" : "N") +
             "  TF32=" + (d.cap.tf32 ? "Y" : "N"));
    }
    L.push("");
    L.push("卷积基准  4x256x256x256 / 3x3 / 309 GFLOP（每组 10s，丢前 5s 取后 5s）");
    L.push("精度    耗时         吞吐             波动      相对fp32");
    var base = null;
    (d.bench || []).forEach(function (r) { if (r.dtype === "fp32" && r.tflops) base = r.tflops; });
    (d.bench || []).forEach(function (r) {
      var rel = (r.tflops && base) ? (r.tflops / base).toFixed(2) + "x" : "-";
      var ms = (r.ms == null) ? (r.note || "-") : (r.ms + " ms");
      var tf = (r.tflops == null) ? "-" : (r.tflops + " TFLOPS");
      var cv = (r.cv == null) ? "-" : (r.cv + "%");
      L.push(r.dtype.padEnd(7) + ms.padEnd(13) + tf.padEnd(17) + cv.padEnd(10) + rel);
    });
    L.push("");
    var vd = el("devVerdict");
    if (vd && vd.textContent) L.push("结论: " + vd.textContent.split("基准：")[0].trim());
    (d.notes || []).forEach(function (n) { L.push("提示: " + n); });
    return L.join("\n");
  }

  function copyOut() {
    if (!last) return;
    var txt = report(last);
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

  /* ---------- 主流程：先信息，再逐个基准 ---------- */

  function jget(url) {
    return fetch(url, { cache: "no-store" }).then(function (r) {
      return r.json().then(function (d) {
        if (!r.ok) throw new Error((d && d.detail) || ("HTTP " + r.status));
        return d;
      });
    });
  }

  function run() {
    if (busy) return;
    var btn = el("devRun"), st = el("devState"), out = el("devOut");
    var cp = el("devCopy"), hint = el("devHint");
    if (!btn) return;

    busy = true;
    btn.disabled = true;
    var old = btn.textContent;
    btn.textContent = "测量中…";
    if (st) st.textContent = "";
    rows = [];
    last = null;
    if (cp) cp.classList.add("hide");

    // 先清空并显示容器，表格竖起来（基准行是「排队中」占位）
    if (out) out.style.display = "";
    if (el("devInfo")) el("devInfo").innerHTML = "";
    if (el("devVerdict")) el("devVerdict").innerHTML = "";
    paintBench();
    progStart();

    var info = null;
    var total = Date.now();

    jget("/api/perf/device")
      .then(function (d) {
        info = d;
        if (d.ok === false) throw new Error((d.notes && d.notes[0]) || "自检失败");
        renderInfo(d);
        if (hint) hint.textContent = "硬件信息已加载，开始测速…";
        if (st) st.textContent = "准备测 fp32（每组 10 秒）";
        // 串行跑三组 —— 不能并行：抢显存和算力，每组结果都会失真
        return ["fp32", "fp16", "bf16"].reduce(function (chain, name) {
          return chain.then(function () {
            // 把这一组标成「正在测」——表格里那行会显示脉动条 + 实时秒数，
            // 而不是含糊的「排队中」。
            runningName = name;
            runningT0 = Date.now();
            paintBench();
            pulseStart();
            if (st) st.textContent = "正在测 " + name + "（每组 10 秒：前 5 秒热身，后 5 秒统计）";
            return jget("/api/perf/bench/" + name)
              .then(function (r) {
                runningName = null;
                pulseStop();
                rows.push(r);
                progStep();
                paintBench();
                return r;
              })
              .catch(function (e) {
                runningName = null;
                pulseStop();
                rows.push({ ok: false, dtype: name, note: (e && e.message) || "请求失败" });
                paintBench();
              });
          });
        }, Promise.resolve());
      })
      .then(function () {
        paintVerdict(info, info && info.notes);
        last = {
          os: info.os, python: info.python, torch: info.torch,
          cuda: info.cuda, cudnn: info.cudnn,
          cpu: info.cpu, cpu_count: info.cpu_count, ram_gb: info.ram_gb,
          gpus: info.gpus, cap: info.cap, notes: info.notes,
          bench: rows.filter(function (r) { return r && r.dtype; }),
        };
        progHide();
        if (cp) cp.classList.remove("hide");
        var secs = ((Date.now() - total) / 1000).toFixed(1);
        if (hint) hint.textContent = "已测得（" + new Date().toLocaleTimeString() +
                                     "，耗时 " + secs + " 秒）";
        if (st) st.textContent = "";
      })
      .catch(function (e) {
        runningName = null;
        pulseStop();
        progHide();
        paintBench();
        if (st) st.textContent = "失败：" + (e && e.message ? e.message : e);
      })
      .then(function () {
        runningName = null;
        pulseStop();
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
