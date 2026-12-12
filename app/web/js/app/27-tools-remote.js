  /* ---------- 通知调试 ---------- */
  function dbgToast(n) {
    var title = ($("dbgTitle") || {}).value || "通知";
    var sub = ($("dbgSub") || {}).value || "";
    var ms = parseInt(($("dbgMs") || {}).value, 10);
    var typeEl = document.querySelector("#dbgType > b.on");
    var type = typeEl ? typeEl.getAttribute("data-t") : "success";
    var count = n || 1;
    for (var i = 0; i < count; i++) {
      (function (k) {
        setTimeout(function () {
          var t = count > 1 ? title + " #" + (k + 1) : title;
          toast(t, sub, type, ms);
          updateDbgCount();
        }, k * 120);
      })(i);
    }
  }

  function updateDbgCount() {
    var el = $("dbgCount");
    if (!el) return;
    var n = document.querySelectorAll("#toastroot .toast").length;
    /* 这行是运行时拼的：英文模式下拼完要再翻一次，否则永远是中文 */
    var en = false;
    try { en = window.I18N && window.I18N.get() === "en"; } catch (e) {}
    el.textContent = en ? (n + " messages") : ("当前 " + n + " 条");
  }

  if ($("dbgOne")) {
    $("dbgOne").addEventListener("click", function () { dbgToast(1); });
    $("dbgThree").addEventListener("click", function () { dbgToast(3); });
    $("dbgFive").addEventListener("click", function () { dbgToast(5); });
    $("dbgClear").addEventListener("click", function () {
      document.querySelectorAll("#toastroot .toast").forEach(function (t) { dismissToast(t); });
      updateDbgCount();
    });
    $("dbgLong").addEventListener("click", function () {
      toast("这是一个很长很长的通知标题，用来测试换行和气泡的最大宽度会不会撑破",
        "副标题也很长：workspace\\data_src\\ 里还有 12,408 张没处理，预计需要 18 分钟", "warn", 4200);
      updateDbgCount();
    });
    document.querySelectorAll("#dbgType > b").forEach(function (b) {
      b.addEventListener("click", function () {
        document.querySelectorAll("#dbgType > b").forEach(function (x) { x.classList.remove("on"); });
        b.classList.add("on");
      });
    });
    setInterval(updateDbgCount, 600);
  }

  /* ---------- 横幅调试（Alert / Banner） ---------- */
  /* 复用的是训练页那条常驻横幅的同款类名：.alert + 配色 + .loadbanner。
     这里只是把节点插进调试页的容器，行为（左侧强调条 / 圆点 i / 标题 / ×）与真实一致。 */
  function bnKind() {
    var el = document.querySelector("#bnKind > b.on");
    return el ? el.getAttribute("data-k") : "info";
  }

  function bnRender() {
    var host = $("bnHost");
    if (!host) return;
    var title = ($("bnTitle") || {}).value || "训练提示";
    var body = ($("bnBody") || {}).value || "";
    var kind = bnKind();
    host.innerHTML = "";
    var el = document.createElement("div");
    el.className = "alert " + kind + " loadbanner";
    el.setAttribute("aria-live", "polite");
    var head = document.createElement("div");
    head.className = "alhd";
    head.innerHTML = '<svg class="ic lbico" aria-hidden="true"><use href="#' + (kind === "info" ? "i-info" : (kind === "warn" ? "i-warn" : "i-error")) + '"/></svg>'
      + "<b></b>"
      + '<button class="alx" type="button" title="收起">×</button>';
    head.querySelector("b").textContent = title;
    head.querySelector(".alx").addEventListener("click", function () { host.innerHTML = ""; });
    var bd = document.createElement("div");
    bd.className = "albd";
    bd.textContent = body;
    el.appendChild(head);
    el.appendChild(bd);
    host.appendChild(el);
  }

  if ($("bnShow")) {
    $("bnShow").addEventListener("click", bnRender);
    $("bnHide").addEventListener("click", function () { var h = $("bnHost"); if (h) h.innerHTML = ""; });
    $("bnLong").addEventListener("click", function () {
      var el = $("bnBody");
      if (el) el.value = "预训练结束：inter 已重置为随机初始化，原权重已备份（New416_SAEHD_inter.pth.pretrain-backup、New416_SAEHD_inter_B.pth.pretrain-backup）。"
        + "这次训练的前 2000 步会明显比之前抖，属于正常现象；不想重置可以在参数里把 pretrain_reset_inter 关掉。";
      bnRender();
    });
    document.querySelectorAll("#bnKind > b").forEach(function (b) {
      b.addEventListener("click", function () {
        document.querySelectorAll("#bnKind > b").forEach(function (x) { x.classList.remove("on"); });
        b.classList.add("on");
        bnRender();
      });
    });
  }

  /* ---------- 侧边栏「工具」分组 ---------- */
  var toolGrp = document.getElementById("toolgrp");
  var toolHd = document.getElementById("toolgrpHd");
  var toolBody = document.getElementById("toolgrpBody");

  /* ---------- 折叠态：工具组飞出层 ---------- */
  var FLY = { timer: 0, pinned: false };

  function flyShow(pin) {
    var fly = $("toolFly"), hd = $("toolgrpHd");
    if (!fly || !hd) return;
    if (!document.querySelector(".app").classList.contains("collapsed")) return;
    if (pin) FLY.pinned = true;
    var r = hd.getBoundingClientRect();
    fly.style.left = Math.round(r.right + 6) + "px";
    fly.style.top = Math.round(r.top - 6) + "px";
    var fh = fly.offsetHeight || 200;
    var maxTop = window.innerHeight - fh - 12;
    if (r.top - 6 + fh > maxTop) fly.style.top = Math.max(12, maxTop) + "px";
    fly.classList.add("on");
  }

  function flyHide(delay, force) {
    if (FLY.pinned && !force) return;      /* 钉住时鼠标移开也不收 */
    clearTimeout(FLY.timer);
    FLY.timer = setTimeout(function () {
      var fly = $("toolFly");
      if (fly) fly.classList.remove("on");
      if (force) FLY.pinned = false;
    }, delay === undefined ? 160 : delay);
  }

  function flyToggle() {
    var fly = $("toolFly");
    if (!fly) return;
    if (FLY.pinned && fly.classList.contains("on")) {
      FLY.pinned = false;
      flyHide(0, true);                     /* 再点一次 = 收起 */
    } else {
      flyShow(true);                        /* 第一次点 = 钉住 */
    }
  }

  function flyBind() {
    var hd = $("toolgrpHd"), fly = $("toolFly");
    if (!hd || !fly || hd.dataset.fly) return;
    hd.dataset.fly = "1";

    hd.addEventListener("mouseenter", function () {
      clearTimeout(FLY.timer);
      flyShow(false);
    });
    hd.addEventListener("mouseleave", function () { flyHide(); });
    fly.addEventListener("mouseenter", function () { clearTimeout(FLY.timer); });
    fly.addEventListener("mouseleave", function () { flyHide(); });

    hd.addEventListener("click", function (e) {
      if (!document.querySelector(".app").classList.contains("collapsed")) return;
      e.stopPropagation();
      flyToggle();
    }, true);

    /* 点空白处：解锁并收起 */
    document.addEventListener("click", function (e) {
      if (!fly.classList.contains("on")) return;
      if (fly.contains(e.target) || hd.contains(e.target)) return;
      FLY.pinned = false;
      flyHide(0, true);
    });

    fly.querySelectorAll(".nav.sub").forEach(function (n) {
      n.addEventListener("click", function () {
        go(n.getAttribute("data-go"));
        FLY.pinned = false;
        flyHide(0, true);
      });
    });

    window.addEventListener("resize", function () { FLY.pinned = false; flyHide(0, true); });
  }
  window.flyBind = flyBind;

  /* Esc：关浮层、关隐私幕布（幕布需要密码，Esc 只收起未解锁的临时层） */
  document.addEventListener("keydown", function (e) {
    if (e.key !== "Escape") return;
    var fly = $("toolFly");
    if (fly && fly.classList.contains("on")) {
      FLY.pinned = false;
      flyHide(0, true);
      e.preventDefault();
    }
  });

  function setToolOpen(open) {
    if (!toolGrp || !toolBody) return;
    toolGrp.classList.toggle("closed", !open);
    if (open) {
      toolBody.style.height = "auto";
      toolBody.style.height = toolBody.scrollHeight + "px";   // 展开时现量
      /* 动画结束后交还给 auto，避免多次展开累计出多余空白 */
      setTimeout(function () {
        if (!toolGrp.classList.contains("closed")) toolBody.style.height = "auto";
      }, 260);
    } else {
      toolBody.style.height = "0px";
    }
    try { window.localStorage.setItem("dfl-toolgrp", open ? "1" : "0"); } catch (e) {}
  }
  window.setToolOpen = setToolOpen;

  if (toolHd) {
    toolHd.addEventListener("click", function () {
      setToolOpen(toolGrp.classList.contains("closed"));
    });
  }
  if (toolBody) {
    toolBody.style.height = toolBody.scrollHeight + "px";
    try {
      if (window.localStorage.getItem("dfl-toolgrp") === "0") setToolOpen(false);
    } catch (e) {}

  }

  /* 外部链接：交给系统浏览器，不在 app 里开新窗口 */
  function openExt(url) {
    var br = api();
    if (br && br.openExternal) { br.openExternal(url); return; }
    window.open(url, "_blank");
  }
  window.openExt = openExt;
  document.addEventListener("click", function (e) {
    var a = e.target && e.target.closest ? e.target.closest(".lnk") : null;
    if (!a) return;
    e.preventDefault();
    var url = a.getAttribute("data-url") || a.getAttribute("href");
    if (url) openExt(url);
  });


  if ($("setPass")) {
    $("setPass").value = hidePass();
    $("setPassSave").addEventListener("click", function () {
      try { localStorage.setItem("dfl-hidepass", $("setPass").value.trim()); } catch (e) {}
      toast("已保存", $("setPass").value.trim() ? "隐藏模式密码已更新" : "密码已清空", "success");
    });
  }

  flyBind();
  bindDropPaths();

  if ($("runHide")) $("runHide").addEventListener("click", function () { setCurtain(true); });
  if ($("cunlock")) $("cunlock").addEventListener("click", tryUnlock);
  if ($("cpass")) $("cpass").addEventListener("keydown", function (e) { if (e.key === "Enter") tryUnlock(); });


  function syncWelcomeCap() {
    var en = false;
    try { en = window.I18N && window.I18N.get() === "en"; } catch (e) {}
    var A = $("wCapA"), B = $("wCapB");
    if (A) A.textContent = en ? "Scan with the " : "使用";
    if (B) B.textContent = en ? "app to sign in" : "APP 扫码授权登录";
  }
  window.__syncWelcomeCap = syncWelcomeCap;
  syncWelcomeCap();

  document.querySelectorAll("#wLang b").forEach(function (b) {
    b.addEventListener("click", function () {
      var lg = b.getAttribute("data-lang");
      document.querySelectorAll("#wLang b").forEach(function (x) { x.classList.toggle("on", x === b); });
      if (window.I18N) window.I18N.apply(lg);
      if (window.__syncWelcomeCap) window.__syncWelcomeCap();
    });
  });


  if ($("cfCancel")) $("cfCancel").addEventListener("click", closeConfirm);
  if ($("cfOk")) $("cfOk").addEventListener("click", function () {
    var fn = CF.ok;
    closeConfirm();
    if (fn) fn();
  });
  if ($("confirmBox")) $("confirmBox").addEventListener("click", function (e) {
    if (e.target === $("confirmBox")) closeConfirm();
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape" && $("confirmBox") && $("confirmBox").style.display !== "none") {
      closeConfirm();
      e.preventDefault();
    }
  });


  if ($("aboutLogo")) $("aboutLogo").addEventListener("click", function () { go("debug"); });
  if ($("edCanvas")) { edInit(); edBind(); edDraw(); }

  if ($("wSkip")) $("wSkip").addEventListener("click", authSkip);
  if ($("uLogout")) $("uLogout").addEventListener("click", authLogout);

  /* 头像菜单：折叠态下 [退出] 按钮被隐藏，点头像弹一个小菜单，至少还有条出路。
     展开态下也保留（点头像 = 快捷退出），点别处或按 Esc 关掉。 */
  (function () {
    var av = $("uAvatar"), menu = $("uMenu"), item = $("uMenuLogout");
    if (!av || !menu) return;
    /* 菜单挪到 body 下：侧栏 .side 是 overflow:auto（还会生成包含块），
       留在里面会被裁掉，弹不出来。 */
    document.body.appendChild(menu);

    function close() { menu.classList.remove("on"); }
    function place() {
      var r = av.getBoundingClientRect();
      menu.style.left = Math.round(r.right + 8) + "px";
      menu.style.top = Math.round(r.top - 4) + "px";
    }
    function toggle(e) {
      e.stopPropagation();
      /* 只有折叠态才弹菜单：展开态旁边就有 [退出] 按钮，
         再弹一个"退出登录"就是同一件事说两遍。 */
      var app = document.querySelector(".app");
      if (!app || !app.classList.contains("collapsed")) { close(); return; }
      var on = menu.classList.toggle("on");
      if (on) place();
    }
    av.addEventListener("click", toggle);
    av.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(e); }
    });
    if (item) item.addEventListener("click", function (e) {
      e.stopPropagation();
      close();
      authLogout();
    });
    document.addEventListener("click", close);
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });
  })();

  /* 「保存」：只写参数，不动训练。训练中改的增强类参数会被后端热推给 4.0，立即生效。 */
  var cfgSave = $("cfgSave");

  /* 保存按钮的内联状态：idle / busy / ok / none。
     不用 toast —— toast 弹在右下角，正好压住「恢复默认 / 保存 / 开始训练」
     这一排按钮。保存是个短动作，反馈放在按钮自己身上最合适。 */
  function saveState(kind, note) {
    if (!cfgSave) return;
    if (kind === "busy") {
      cfgSave.disabled = true;
      cfgSave.innerHTML = '<span class="btnspin"></span>保存中';
    } else if (kind === "ok") {
      cfgSave.disabled = false;
      cfgSave.innerHTML = '<span class="btnok">✓</span>已保存';
      clearTimeout(cfgSave.__reset);
      cfgSave.__reset = setTimeout(function () {
        cfgSave.textContent = "保存";
      }, 1600);
    } else if (kind === "none") {
      /* 没有改动 = 正常情况（用户没动过任何控件），不是错误，也不值得弹窗。 */
      cfgSave.disabled = false;
      cfgSave.textContent = "无改动";
      clearTimeout(cfgSave.__reset);
      cfgSave.__reset = setTimeout(function () {
        cfgSave.textContent = "保存";
      }, 1400);
    } else {
      cfgSave.disabled = false;
      cfgSave.textContent = "保存";
    }
    if (note) cfgSave.title = note;
  }

  if (cfgSave) cfgSave.addEventListener("click", function () {
    var m = window.__cfgModel || (window.MODELS || [])[0] || MODELS[0];
    if (!m) { saveState("none", "还没选中模型"); return; }
    var patch = collectCfgPatch("full");   /* 保存不做基线比较，见 26-train-live.js */
    if (!Object.keys(patch).length) {
      console.warn("[cfg] 保存时 patch 为空。__cfgDropped =", window.__cfgDropped,
                   "；页面上的 dirty 行 =", (function () {
        var _b = $("cfgBox");
        if (!_b) return "无 cfgBox";
        var _o = [];
        _b.querySelectorAll("[data-cfg]").forEach(function (el) {
          if (el.dataset.dirty === "1") _o.push(el.dataset.cfg + "=" + el.value);
        });
        return _o.length ? _o : "（一个都没有：事件没打到 [data-cfg] 上）";
      })());
      /* ★ 兜底：正常路径一个键都没收到，但用户确实动过某些行（dirty）时，
         把这些行的当前值强制收进 patch 再试一次。

         为什么需要它：基线比较只要有一处对不上（mul 数值空间、基线没前进、
         控件被重用、dirty 丢失），都会让「用户改了却收不到」，表现就是永远
         「参数还是原来的值」。这里不去猜是哪一处坏了 —— 只要用户动过，
         就把那几行原样推上去，让后端比对 opts、算出真实的 changed。 */
      var _box = $("cfgBox");
      var _forced = {};
      if (_box) _box.querySelectorAll("[data-cfg][data-dirty='1']").forEach(function (el) {
        var k = el.dataset.cfg;
        if (!k || el.dataset.ro === "1") return;
        if (el.tagName === "INPUT") {
          var v = String(el.value).trim();
          if (v === "") return;
          var pv = !isNaN(Number(v)) ? Number(v) : v;
          var mul = Number(el.dataset.mul || 1);
          var mx = el.dataset.max != null ? Number(el.dataset.max) : null;
          if (typeof pv === "number") {
            if (mx != null && pv > mx) pv = mx;
            if (pv < 0) pv = 0;
            if (mul !== 1) pv = Math.round(pv * mul * 1e6) / 1e6;
          }
          _forced[k] = pv;
        } else if (el.tagName === "SELECT") {
          _forced[k] = el.value;
        } else if (el.classList.contains("sw")) {
          _forced[k] = el.classList.contains("on");
        } else if (el.classList.contains("seg")) {
          var on = el.querySelector("b.on");
          if (on) {
            var sv = (on.dataset.v !== undefined ? on.dataset.v : on.textContent.trim());
            var mm = /^([0-9.]+)\s*[（(].*[）)]$/.exec(String(sv));
            _forced[k] = mm ? mm[1] : sv;
          }
        }
      });
      if (Object.keys(_forced).length) {
        patch = _forced;
        if (window.__cfgDropped) window.__cfgDropped.push("（基线比较全落空，按 dirty 强制收取 " + Object.keys(_forced).length + " 项）");
      } else {
        /* 确实一个都收不到：把「哪些键被判成没变、当前值和基线各是什么」挂到 title，
           鼠标停在按钮上就能看到 —— 不用再靠猜。 */
        var _dd = (window.__cfgDropped || []);
        console.warn("[cfg] 连 dirty 行都没有，判定为真没改。");
        saveState("none", "参数还是原来的值" +
          (_dd.length ? ("；判定未变：" + _dd.slice(0, 6).join(" / ")) : "；一个可保存的键都没读到"));
        return;
      }
    }
    console.log("[cfg] 即将提交 patch =", patch);
    saveState("busy");
    fetch("/api/models/" + encodeURIComponent(m.name) + "/config", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ options: patch })
    }).then(function (r) {
      return r.json().then(function (d) {
        if (!r.ok) throw new Error(d.detail || "保存失败");
        return d;
      });
    }).then(function (d) {
      saveState("ok");
      /* 老 dat 一保存就落成新格式了：迁移那行撤掉，转换提示（如果还没有 .pth）留着 */
      try {
        if (window.LegacyNotice) window.LegacyNotice.render(document.getElementById("cfgLegacy"), d.legacy);
      } catch (e2) { /* 提示层失败不影响保存结果 */ }
      /* 结果只写进按钮的 title 和短暂文字，不弹 toast。
         哪种情况需要用户知道，用 title 挂在按钮上，鼠标停在上面就能看。 */
      var hot = d.hot || [], cold = d.need_restart || [];
      var note = "";
      if (d.hot_applied) {
        note = hot.length + " 项即时生效" + (cold.length ? "，要重启训练才生效：" + cold.slice(0, 4).join("、") : "，全部立即生效");
      } else if (hot.length && d.hot_error) {
        note = "已写入文件，但没推给训练进程：" + String(d.hot_error).slice(0, 80);
      } else if (!d.count) {
        note = "参数和文件里的一致";
      } else {
        note = cold.length ? ("要重启训练才生效：" + cold.slice(0, 4).join("、")) : "下次启动训练时生效";
      }
      saveState("ok", note);
      /* ★ 基线提交到刚落盘的值。不做这一步，「再点一次保存」会把同一批改动重新
         发一遍（v0 还停在加载时），后端算出 count=0 → 按钮显示「参数还是原来的值」，
         而且永远不会跳转 —— 用户看到的就是「几次之后永远说没变化」。 */
      try { if (window.commitCfgBaseline) window.commitCfgBaseline(); } catch (e5) {}
      /* 热更新完立刻回训练视图。用户是「改一下 → 应用 → 马上看曲线怎么走」的节奏，
         留在参数页还得再点一次返回。失败时不跳（catch 里不动），方便就地改。
         ★ 双保险：window.go 被四个文件层层 wrap 过（00-core / 40-train-extra /
         41-dataset-cfg / 00-core 的 cvList），任何一层出岔子都会静默不跳；
         所以再补一条直接改 hash 的兜底 —— hashchange 监听器会自己走 go()。 */
      /* 三级兜底：go() → hash → 直接切 .page 的 class。
         前两级都要经过别的分片 wrap 过的函数；第三级只碰 DOM，
         任何 wrap 断掉都拦不住它。 */
      var _jumped = false;
      try { if (window.go) { window.go("run"); _jumped = true; } } catch (e4) { console.warn("[cfg] go(run) 抛错:", e4); }
      setTimeout(function () {
        if (location.hash !== "#run") { location.hash = "run"; }
        setTimeout(function () {
          var run = document.getElementById("p-run");
          var onNow = run && run.classList.contains("on");
          if (!onNow && run) {
            console.warn("[cfg] go/hash 都没切过去，直接切 DOM");
            document.querySelectorAll(".page").forEach(function (x) { x.classList.remove("on"); });
            run.classList.add("on");
            try { if (window.renderCrumbs) window.renderCrumbs("run"); } catch (e6) {}
          }
        }, 250);
      }, 120);
      setTimeout(function () {
        if (location.hash !== "#run") { location.hash = "run"; }
      }, 120);
      if (d && d.count && window.toast) {
        toast(d.hot_applied ? "参数已应用 · 立即生效" : "参数已保存", note || "",
              d.hot_applied ? "success" : "info");
      }
    }).catch(function (e) {
      /* 真正的失败才需要醒目。用 title + 文字，不挡控件。 */
      saveState("none", "保存失败：" + String((e && e.message) || e).slice(0, 100));
      cfgSave.textContent = "保存失败";
      clearTimeout(cfgSave.__reset);
      cfgSave.__reset = setTimeout(function () { cfgSave.textContent = "保存"; }, 2600);
    });
  });

  var cfgStart = $("cfgStart");
  if (cfgStart) cfgStart.addEventListener("click", function () {
    var m = window.__cfgModel || (window.MODELS || [])[0] || MODELS[0];
    var box = document.getElementById("cfgBox");
    if (!m) {
      /* 模型列表还没到位：现拉一次再走 */
      fetch("/api/models").then(function (r) { return r.json(); }).then(function (d) {
        MODELS = d.models || [];
        window.MODELS = MODELS;
        if (window.__cfgStartRetry) return;
        window.__cfgStartRetry = 1;
        var m2 = window.__cfgModel || MODELS[0];
        window.__cfgStartRetry = 0;
        if (m2) { window.__cfgModel = m2; document.getElementById("cfgStart").click(); }
      }).catch(function () { toast("保存失败", "拿不到模型列表", "error"); });
      return;
    }
    if (!box) { openRun(m); return; }

    /* 把页面上改过的值收集起来，写回模型的 _data.dat。
       结构性字段（分辨率 / 架构 / 各维度 / face_type）创建后写不进去，
       传上去后端会整单拒绝 —— 之前"点开始训练没反应"就是死在这一步。 */
    var patch = collectCfgPatch();

    /* 训练已经在跑：这次点击只当作「应用参数」，别再去 startTraining ——
       那会拿 409「已经在训练」当失败，弹一条「训练未启动」，让人以为参数没生效。 */
    var lt0 = window.__lastTrain;
    var liveNow = !!(lt0 && lt0.running && m && lt0.name === m.name);

    cfgStart.disabled = true;

    /* ★ 没改动就不 POST。

       以前无条件发请求，patch 是 {} 时后端返回 400「没有要写入的参数」，
       前端把它当失败，弹一条红色「保存失败」—— 而用户点的是「开始训练」，
       根本没打算保存任何东西。没改动不是错误，这里直接跳到启动流程。 */
    var _patchEmpty = !Object.keys(patch).length;
    var _req = _patchEmpty
      ? Promise.resolve({ count: 0, skipped: true })
      : fetch("/api/models/" + encodeURIComponent(m.name) + "/config", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ options: patch })
        }).then(function (r) {
          return r.json().then(function (d) {
            if (!r.ok) throw new Error(d.detail || "保存失败");
            return d;
          });
        });
    _req.then(function (d) {
      cfgStart.disabled = false;
      if (liveNow) {
        /* 训练中：已经热推了，就地提示，不跳页面、不重启 */
        if (d.count) {
          toast(d.hot_applied ? "已应用 · 立即生效" : "已保存",
            d.hot_applied
              ? ("改动 " + d.count + " 项，" + (d.need_restart && d.need_restart.length
                  ? (d.need_restart.length + " 项要重启才生效") : "全部即时生效"))
              : (d.need_restart && d.need_restart.length
                  ? ("要重启训练才生效：" + d.need_restart.slice(0, 4).join("、"))
                  : "下次启动训练时生效"),
            "success");
        } else {
          toast("没有改动", "参数还是原来的值", "info");
        }
        if (window.markHotRows) window.markHotRows();
        return;
      }
      try {
        if (window.LegacyNotice) window.LegacyNotice.render(document.getElementById("cfgLegacy"), d.legacy);
      } catch (e2) { /* 同上 */ }
      if (d.count) toast("参数已保存", m.name + " · 改动 " + d.count + " 项", "success");
      openRun(m);
      if (window.trainStartingUi) window.trainStartingUi();
      /* 参数落盘之后真的拉起 4.0 的训练进程 */
      if (window.startTraining) {
        window.startTraining(m.name)
          .then(function () {
            toast("训练已启动", m.name + " · 4.0 进程已拉起", "success");
            if (window.trainStartingUi) window.trainStartingUi();
            if (window.pollTrain) window.pollTrain(m);
          })
          .catch(function (e) {
            toast("训练未启动", String((e && e.message) || e).slice(0, 110), "error");
          });
      }
    }).catch(function (e) {
      cfgStart.disabled = false;
      toast("保存失败", String((e && e.message) || e), "error");
    });
  });
  /* ---------- 远程访问（把整个界面开到 0.0.0.0） ---------- */
  var rSw = document.getElementById("remoteSw");
  var rState = document.getElementById("remoteState");
  var rUrl = document.getElementById("remoteUrl");
  var rPort = document.getElementById("remotePort");

  function paintRemote(s) {
    if (!s) return;
    if (rSw) rSw.classList.toggle("on", !!s.enabled);
    if (rState) {
      rState.textContent = s.enabled ? ("已启用 · 端口 " + s.port) : "未启用";
      rState.style.color = s.enabled ? "var(--ok)" : "";
    }
    if (rUrl) rUrl.value = s.enabled ? s.url : "—";
    if (rPort && s.enabled) rPort.value = s.port;
  }

  function loadRemote() {
    fetch("/api/remote").then(function (r) { return r.json(); })
      .then(paintRemote).catch(function () {});
  }
  window.__loadRemote = loadRemote;

  if (rSw && !rSw.dataset.bound) {
    rSw.dataset.bound = "1";
    rSw.addEventListener("click", function () {
      var want = !rSw.classList.contains("on");
      var p = rPort ? (parseInt(rPort.value, 10) || 8002) : 8002;
      rSw.style.opacity = ".5";
      fetch("/api/remote", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: want, port: p })
      }).then(function (r) {
        return r.json().then(function (d) {
          if (!r.ok) throw new Error(d.detail || "设置失败");
          return d;
        });
      }).then(function (d) {
        rSw.style.opacity = "";
        paintRemote(d);
        toast(want ? "远程访问已开启" : "远程访问已关闭",
              want ? ("浏览器打开 " + d.url) : "只在本机可用了",
              want ? "success" : "info");
      }).catch(function (e) {
        rSw.style.opacity = "";
        toast("设置失败", String((e && e.message) || e).slice(0, 110), "error");
      });
    });
  }
  loadRemote();

  var cfgReset = $("cfgReset");
  if (cfgReset) cfgReset.addEventListener("click", function () {
    openCfg(window.__cfgModel || (window.MODELS || [])[0] || MODELS[0]);
  });

  /* 角度可视化：图表切换 + 计算按钮。
     以前这里只有切换，末尾那句 drawAngle() 画的是 anglePoints() 里 gauss(0,22)
     生成的假点 —— 图能出来，但跟用户的数据无关，而且页面上根本没有触发计算的
     按钮。现在数据来自 /api/dataset/angles（后端读 DFLJPG 的 landmarks 算姿态），
     所以一开始不画（会是一张空图），等用户点按钮拿到真数据再画。 */
  document.querySelectorAll("#p-tool-angle .seg b").forEach(function (b, i) {
    b.addEventListener("click", function () {
      ANGLE_MODE = i === 0 ? "scatter" : "grid";
      document.querySelectorAll("#p-tool-angle .seg b").forEach(function (x, k) {
        x.classList.toggle("on", k === i);
      });
      if (ANGLE_LOADED) drawAngle();
    });
  });
  var _angleRunBtn = $("angleRun");
  if (_angleRunBtn) _angleRunBtn.addEventListener("click", angleLoad);

  var procHint = document.querySelector("#p-tool-bili .cardhd .hint");
  if (procHint && procHint.textContent.indexOf("并发") >= 0) procHint.textContent = "并发 " + BILI_JOBS.length;

  var backBtn = $("runBack");
  if (backBtn) backBtn.addEventListener("click", function () { go("train"); });

  loadFace();
  loadAuth().then(function () { renderHome(STATE || { datasets: { src: {}, dst: {} } }, MODELS); });

  renderSteps();
  /* 有 hash 就开到那一页（刷新 / 重启后回到原页），否则回主页 */
  var _bootKey = hashKey();
  go(_bootKey && PAGE_IDS[_bootKey] ? _bootKey : "home");
  loadState();
  if (window.I18N) {
    syncLangSeg(window.I18N.get());
    window.I18N.refresh();
  }
})();
